"""The pipette language: lexer, parser, AST and printers.

Grammar, loosest binding first:

    seq   := par ("|" par)*                  a | b       pipe a into b; stops at the first failure
    par   := cond ("&" cond)*                a & b       same input to both, in parallel; outputs merged
    cond  := post ["?" seq [":" cond]]       c ? a : b   run c as a check, then a if it passed, else b
    post  := atom ("?" | "*" [N] | "**" [N] | "!" | "!!")*
    atom  := "(" seq ")" ["!"|"!!"] [STRING] a group; a trailing string becomes every inner agent's prompt
           | NAME ["!"|"!!"] [STRING]        an agent or a saved pipe, with an optional prompt
           | "@" (REF | STRING) ["!"|"!!"] [STRING]   an existing session: @auth, @"my title", @agy:ID
           | STRING | `shell command` | /regex/flags

`!` lets an agent edit files; `!!` lets it edit files and run commands.

A postfix `?` is a check when the next token cannot start a step, and the
start of a branch (`c ? a : b`) when it can. That one token of lookahead is
the only subtle part of the grammar.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterator, NamedTuple, Optional


class PipeSyntaxError(Exception):
    def __init__(self, msg: str, src: str = "", pos: Optional[int] = None):
        self.msg, self.src, self.pos = msg, src, pos
        super().__init__(self.render())

    def render(self) -> str:
        if self.pos is None or not self.src:
            return self.msg
        start = self.src.rfind("\n", 0, self.pos) + 1
        end = self.src.find("\n", self.pos)
        line = self.src[start : end if end != -1 else len(self.src)]
        return f"{self.msg}\n  {line}\n  {' ' * (self.pos - start)}^"


# --------------------------------------------------------------------------- AST


@dataclass(eq=False)
class Node:
    id: int = field(default=-1, init=False, repr=False, compare=False)


@dataclass(eq=False)
class Seq(Node):
    items: list


@dataclass(eq=False)
class Par(Node):
    items: list


@dataclass(eq=False)
class Loop(Node):
    body: Node
    n: Optional[int] = None  # cap on iterations; None means the default (or forever for **)
    forever: bool = False  # ** keeps going whether or not the body passes


@dataclass(eq=False)
class Cond(Node):
    test: Node
    then: Node
    other: Optional[Node] = None


@dataclass(eq=False)
class Check(Node):
    body: Node


@dataclass(eq=False)
class Agent(Node):
    name: str
    prompt: Optional[str] = None
    write: bool = False  # ! may edit files
    run: bool = False  # !! may also run commands; implies write

    @property
    def session(self) -> bool:
        """An existing session (`@name`) rather than a fresh agent."""
        return self.name.startswith("@")

    @property
    def title(self) -> str:
        name = self.name
        if self.session:
            prefix = "@agy:" if name.startswith("@agy:") else "@"
            ref = name[len(prefix):]
            name = prefix + (ref if re.fullmatch(r"[\w.\-~/]+", ref) else quote(ref))
        return name + ("!!" if self.run else "!" if self.write else "")


@dataclass(eq=False)
class Shell(Node):
    cmd: str


@dataclass(eq=False)
class Regex(Node):
    pattern: str
    flags: str = ""


@dataclass(eq=False)
class Lit(Node):
    text: str


@dataclass(eq=False)
class Pipe(Node):
    """A saved pipe, inlined. Only kept for display; execution uses the canonical form."""

    name: str
    body: Node


def children(n: Node) -> list:
    if isinstance(n, (Seq, Par)):
        return list(n.items)
    if isinstance(n, (Loop, Check, Pipe)):
        return [n.body]
    if isinstance(n, Cond):
        return [n.test, n.then] + ([n.other] if n.other is not None else [])
    return []


def walk(n: Node) -> Iterator[Node]:
    yield n
    for c in children(n):
        yield from walk(c)


# --------------------------------------------------------------------------- lexer


class Tok(NamedTuple):
    kind: str  # NAME STR SHELL REGEX NUM OP EOF
    val: object
    pos: int


NAME_RE = re.compile(r"[A-Za-z_][\w.\-/~]*(?::[\w.\-/~]+)*")
SESSION_RE = re.compile(r"(?:agy:)?[\w.\-~/]*")  # after @: a title, an id or an id prefix
STR_ESCAPES = {"n": "\n", "t": "\t", "\\": "\\", '"': '"', "'": "'"}
REGEX_FLAGS = "imsx"


def _read_delimited(src: str, i: int, close: str, what: str) -> tuple[list, int]:
    """Read from just after an opening delimiter to the matching `close`.
    Returns (raw pieces, index after the close). A backslash keeps the next
    character together with it; callers decide what an escape means."""
    start, n, out = i - 1, len(src), []
    while True:
        if i >= n:
            raise PipeSyntaxError(f"unterminated {what}", src, start)
        ch = src[i]
        if ch == "\\" and i + 1 < n:
            out.append(src[i : i + 2])
            i += 2
            continue
        if ch == close:
            return out, i + 1
        out.append(ch)
        i += 1


def _dedent_continuation(text: str) -> str:
    """A prompt typed across several lines of a .pipe file loses the indentation of its
    continuation lines, so laying out the file neatly doesn't change the prompt."""
    first, *rest = text.split("\n")
    indents = [len(ln) - len(ln.lstrip(" \t")) for ln in rest if ln.strip()]
    cut = min(indents, default=0)
    return "\n".join([first] + [ln[cut:] for ln in rest])


def lex(src: str) -> list:
    toks, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c.isspace():
            i += 1
            continue
        if c == "#":
            j = src.find("\n", i)
            i = n if j == -1 else j
            continue
        start = i
        if c in "\"'":
            raw, i = _read_delimited(src, i + 1, c, "string")
            text = "".join(STR_ESCAPES.get(p[1], p) if len(p) == 2 else p for p in raw)
            toks.append(Tok("STR", _dedent_continuation(text) if "\n" in "".join(raw) else text, start))
        elif c == "`":
            raw, i = _read_delimited(src, i + 1, "`", "shell command (missing closing `)")
            cmd = "".join("`" if p == "\\`" else p for p in raw).strip()
            if not cmd:
                raise PipeSyntaxError("empty shell command", src, start)
            toks.append(Tok("SHELL", cmd, start))
        elif c == "/":
            raw, i = _read_delimited(src, i + 1, "/", "regex (missing closing /)")
            pattern = "".join("/" if p == "\\/" else p for p in raw)
            j = i
            while j < n and src[j] in REGEX_FLAGS:
                j += 1
            flags, i = src[i:j], j
            try:
                re.compile(pattern)
            except re.error as e:
                raise PipeSyntaxError(f"bad regex: {e}", src, start) from None
            toks.append(Tok("REGEX", (pattern, flags), start))
        elif src.startswith("&&", i) or src.startswith("||", i):
            raise PipeSyntaxError(
                f"pipette has no {src[i:i+2]}: `a | b` already stops when a fails, "
                "and `c ? a : b` branches",
                src,
                start,
            )
        elif src.startswith("**", i):
            toks.append(Tok("OP", "**", start))
            i += 2
        elif c in "|&()?:*!":
            toks.append(Tok("OP", c, start))
            i += 1
        elif c == "@":
            m = SESSION_RE.match(src, i + 1)
            ref, i = m.group(), m.end()
            if (not ref or ref == "agy:") and i < n and src[i] in "\"'":
                raw, i = _read_delimited(src, i + 1, src[i], "session title")
                ref += "".join(STR_ESCAPES.get(p[1], p) if len(p) == 2 else p for p in raw)
            if not ref.removeprefix("agy:").strip():
                raise PipeSyntaxError('@ names an existing session: @auth, @"its title" or @agy:ID', src, start)
            toks.append(Tok("NAME", "@" + ref, start))
        elif c.isdigit():
            j = i
            while j < n and src[j].isdigit():
                j += 1
            toks.append(Tok("NUM", int(src[i:j]), start))
            i = j
        else:
            m = NAME_RE.match(src, i)
            if not m:
                hint = " (use `...` for shell commands)" if c in "<>;$" else ""
                raise PipeSyntaxError(f"unexpected character {c!r}{hint}", src, start)
            toks.append(Tok("NAME", m.group(), start))
            i = m.end()
    toks.append(Tok("EOF", None, n))
    return toks


# --------------------------------------------------------------------------- parser

PIPE_NAME_RE = re.compile(r"[A-Za-z_][\w-]*")
MAX_PIPE_DEPTH = 8


class Parser:
    def __init__(self, src: str, resolve: Optional[Callable] = None, depth: int = 0):
        self.src, self.resolve, self.depth = src, resolve, depth
        self.toks = lex(src)
        self.k = 0

    # token helpers
    def peek(self, o: int = 0) -> Tok:
        return self.toks[min(self.k + o, len(self.toks) - 1)]

    def op(self, v: str, o: int = 0) -> bool:
        t = self.peek(o)
        return t.kind == "OP" and t.val == v

    def next(self) -> Tok:
        t = self.toks[self.k]
        self.k += 1
        return t

    def err(self, msg: str, tok: Optional[Tok] = None):
        raise PipeSyntaxError(msg, self.src, (tok or self.peek()).pos)

    def starts_step(self, o: int = 0) -> bool:
        t = self.peek(o)
        return t.kind in ("NAME", "STR", "SHELL", "REGEX") or (t.kind == "OP" and t.val == "(")

    # grammar
    def parse(self) -> Node:
        if self.peek().kind == "EOF":
            self.err("empty pipeline")
        node = self.seq()
        t = self.peek()
        if t.kind != "EOF":
            if self.starts_step():
                self.err("two steps in a row: join them with | (pipe) or & (parallel)")
            self.err(f"unexpected {t.val!r}")
        return node

    def seq(self) -> Node:
        items = [self.par()]
        while self.op("|"):
            self.next()
            items.append(self.par())
        return items[0] if len(items) == 1 else Seq(items)

    def par(self) -> Node:
        items = [self.cond()]
        while self.op("&"):
            self.next()
            items.append(self.cond())
        return items[0] if len(items) == 1 else Par(items)

    def cond(self) -> Node:
        test = self.post()
        if self.op("?") and self.starts_step(1):
            self.next()
            then = self.seq()
            other = None
            if self.op(":"):
                self.next()
                other = self.cond()
            return Cond(test.body if isinstance(test, Check) else test, then, other)
        return test

    def post(self) -> Node:
        node = self.atom()
        while True:
            if self.op("?") and not self.starts_step(1):
                self.next()
                if not isinstance(node, Check):
                    node = Check(node)
            elif self.op("*") or self.op("**"):
                forever = self.next().val == "**"
                n = None
                if self.peek().kind == "NUM":
                    t = self.next()
                    if t.val < 1:
                        self.err("loop count must be at least 1", t)
                    n = t.val
                node = Loop(node, n, forever)
            elif self.op("!"):
                self.grant(node)
            else:
                return node

    def atom(self) -> Node:
        t = self.peek()
        if self.op("("):
            self.next()
            node = self.seq()
            if not self.op(")"):
                self.err("expected ')'")
            self.next()
            return self.modifiers(node)
        if t.kind == "NAME":
            self.next()
            return self.modifiers(self.named(t))
        if t.kind == "STR":
            self.next()
            return Lit(t.val)
        if t.kind == "SHELL":
            self.next()
            return Shell(t.val)
        if t.kind == "REGEX":
            self.next()
            return Regex(*t.val)
        if t.kind == "EOF":
            self.err("pipeline ends early: expected a step")
        self.err(f"expected a step, found {t.val!r}")

    def modifiers(self, node: Node) -> Node:
        if self.op("!"):
            self.grant(node)
        if self.peek().kind == "STR":
            t = self.next()
            if not distribute(node, t.val):
                self.err("no agent without a prompt here to take this prompt", t)
        return node

    def named(self, t: Tok) -> Node:
        name = t.val
        if self.resolve and PIPE_NAME_RE.fullmatch(name):
            body_src = self.resolve(name)
            if body_src is not None:
                if self.depth >= MAX_PIPE_DEPTH:
                    self.err(f"saved pipe {name!r} nests too deeply (does it call itself?)", t)
                try:
                    body = Parser(body_src, self.resolve, self.depth + 1).parse()
                except PipeSyntaxError as e:
                    raise PipeSyntaxError(f"in saved pipe {name!r}: {e.render()}") from None
                return Pipe(name, body)
        return Agent(name)

    def grant(self, node: Node):
        """Consume `!` or `!!` and give that permission to every agent under `node`."""
        tok, bangs = self.peek(), 0
        while self.op("!"):
            self.next()
            bangs += 1
        agents = [a for a in walk(node) if isinstance(a, Agent)]
        if not agents:
            self.err("`!` (may edit files) and `!!` (and run commands) only apply to agents", tok)
        for a in agents:
            a.write = True
            a.run = a.run or bangs >= 2


def distribute(node: Node, prompt: str) -> int:
    """Give `prompt` to every agent under `node` that has none. Returns how many took it."""
    count = 0
    for a in walk(node):
        if isinstance(a, Agent) and a.prompt is None:
            a.prompt = prompt
            count += 1
    return count


def parse(src: str, resolve: Optional[Callable] = None) -> Node:
    node = Parser(src, resolve).parse()
    for k, n in enumerate(walk(node)):
        n.id = k
    return node


# --------------------------------------------------------------------------- printers


def quote(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t") + '"'


def _prec(n: Node) -> int:
    if isinstance(n, Pipe):
        return _prec(n.body)
    return {Seq: 1, Par: 2, Cond: 3}.get(type(n), 4)


def unparse(n: Node) -> str:
    """Canonical source text. parse(unparse(x)) has the same shape as x, saved pipes inlined."""

    def wrap(c: Node, need: int) -> str:
        s = unparse(c)
        return f"({s})" if _prec(c) < need else s

    if isinstance(n, Pipe):
        return unparse(n.body)
    if isinstance(n, Seq):
        return " | ".join(wrap(c, 2) for c in n.items)
    if isinstance(n, Par):
        return " & ".join(wrap(c, 3) for c in n.items)
    if isinstance(n, Cond):
        s = f"{wrap(n.test, 4)} ? {wrap(n.then, 2)}"
        return s + (f" : {wrap(n.other, 3)}" if n.other is not None else "")
    if isinstance(n, Loop):
        body = unparse(n.body)
        if _prec(n.body) < 4 or isinstance(n.body, Loop):
            body = f"({body})"
        return body + ("**" if n.forever else "*") + (str(n.n) if n.n else "")
    if isinstance(n, Check):
        return wrap(n.body, 4) + "?"
    if isinstance(n, Agent):
        return n.title + (f" {quote(n.prompt)}" if n.prompt is not None else "")
    if isinstance(n, Shell):
        return "`" + n.cmd.replace("`", "\\`") + "`"
    if isinstance(n, Regex):
        return "/" + n.pattern.replace("/", "\\/") + "/" + n.flags
    if isinstance(n, Lit):
        return quote(n.text)
    raise TypeError(n)


def short(s: str, width: int = 60) -> str:
    s = " ".join(s.split())
    return s if len(s) <= width else s[: width - 1] + "…"


def tree(n: Node, max_iter: int = 10, detail: Optional[Callable] = None) -> list:
    """Indented plan, one line per node. `detail(agent)` may add what will actually run."""
    lines: list = []

    def label(x: Node) -> str:
        if isinstance(x, Pipe):
            return f"{x.name}  (saved pipe)"
        if isinstance(x, Seq):
            return f"pipe ({len(x.items)} steps, stops at the first failure)"
        if isinstance(x, Par):
            writers = [c for c in x.items if any(isinstance(a, Agent) and a.write and not a.session for a in walk(c))]
            extra = "; each editing branch gets its own git worktree" if len(writers) >= 2 else ""
            return f"parallel ×{len(x.items)} (same input, outputs merged{extra})"
        if isinstance(x, Cond):
            return "branch"
        if isinstance(x, Loop):
            if x.forever:
                return f"repeat {x.n} times" if x.n else "repeat until budget, timeout or stop"
            return f"loop until it passes (max {x.n or max_iter})"
        if isinstance(x, Check):
            if isinstance(x.body, Agent):
                s = f"judge  {short(unparse(x.body))}  (answers VERDICT: PASS/FAIL)"
                return s + (f"\n{detail(x.body)}" if detail else "")
            return "check (pass input through; status only)"
        if isinstance(x, Regex):
            return f"check  {unparse(x)}"
        if isinstance(x, Lit):
            return f"text   {short(unparse(x))}"
        s = short(unparse(x), 70)
        if isinstance(x, Agent) and detail:
            s += f"\n{detail(x)}"
        return s

    def rec(x: Node, prefix: str, tag: str, last: bool, root: bool):
        if isinstance(x, Check) and not isinstance(x.body, Agent) and len(children(x.body)) == 0:
            x_label = f"check  {short(unparse(x.body))}"
            kids = []
        else:
            x_label = label(x)
            kids = [] if isinstance(x, Check) and isinstance(x.body, Agent) else children(x)
        head, *rest = x_label.split("\n")
        branch = "" if root else ("└─ " if last else "├─ ")
        lines.append(prefix + branch + tag + head)
        pad = prefix + ("" if root else ("   " if last else "│  "))
        for extra in rest:
            lines.append(pad + ("│  " if kids else "   ") + extra)
        tags = [""] * len(kids)
        if isinstance(x, Cond):
            tags = ["if: ", "then: ", "else: "][: len(kids)]
            if not isinstance(kids[0], Check):
                kids[0] = Check(kids[0])  # a branch test always runs as a check
        for k, c in enumerate(kids):
            rec(c, pad, tags[k], k == len(kids) - 1, False)

    rec(n, "", "", True, True)
    return lines
