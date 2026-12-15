"""Runs a parsed pipeline.

Data model: every step takes text and returns a Result (text, ok). Checks are
steps that pass their input through untouched and only decide ok; when a check
fails it appends a <feedback> block so whatever runs next (the next loop
iteration, the else branch) can see why.

Durability: every finished leaf step (agent, shell, python) is appended to the
run's journal under a key made of (node id, loop iteration path, hash of its
input). Resuming re-runs the pipeline from the top; steps found in the journal
return their recorded output instantly, so execution fast-forwards to where it
stopped. Because a replayed step returns the same text, everything downstream
sees the same inputs and keys line up.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import agents, sessions
from .agents import AgentError
from .lang import Agent, Check, Cond, Lit, Loop, Node, Par, Pipe, Regex, Seq, Shell, short, unparse
from .store import Budget, LimitExceeded, Run
from .worktree import GitError, Worktrees, isolated_branches, slug


class Interrupted(Exception):
    exit_code = 130


class Stopped(Interrupted):
    pass


class StepError(Exception):
    exit_code = 4


JUDGE_SUFFIX = (
    "\n\nAssess this briefly. Then end your reply with one final line that is exactly "
    "`VERDICT: PASS` or `VERDICT: FAIL`."
)
VERDICT_RE = re.compile(r"^[\W_]*VERDICT[\W_]*(PASS|FAIL)[\W_]*$", re.I | re.M)
TEMPLATE_RE = re.compile(r"\{(task|i|run|log|)\}")
SHELL_TEMPLATE_RE = re.compile(r"\{(i|run)\}")
REGEX_FLAGS = {"i": re.I, "m": re.M, "s": re.S, "x": re.X}
LOG_TAIL = 8000


@dataclass
class Result:
    text: str
    ok: bool = True
    base: Optional[str] = None  # set when a check produced this: the input it passed through
    fb: str = ""  # the <feedback> block a failed check added
    denied: list = field(default_factory=list)  # tool calls the agent was refused permission for


@dataclass(frozen=True)
class Frame:
    iters: tuple = ()
    cwd: Optional[str] = None  # set inside a worktree; None means the run's own directory

    def push(self, i: int) -> "Frame":
        return Frame(self.iters + (i,), self.cwd)

    @property
    def i(self) -> int:
        return self.iters[-1] if self.iters else 1

    @property
    def tag(self) -> str:
        return ".".join(map(str, self.iters))


def parse_verdict(text: str) -> tuple:
    hits = list(VERDICT_RE.finditer(text))
    if not hits:
        return False, text + "\n(no VERDICT line, counted as FAIL)"
    last = hits[-1]
    reasoning = (text[: last.start()] + text[last.end() :]).strip()
    return last.group(1).upper() == "PASS", reasoning


def attach(text: str, blocks: list) -> str:
    blocks = [b for b in blocks if b]
    if not blocks:
        return text
    head = text.rstrip()
    return (head + "\n\n" if head else "") + "\n\n".join(blocks)


def clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def clip_tail(s: str, n: int) -> str:
    s = s.strip()
    return s if len(s) <= n else "…" + s[-(n - 1) :]


def digest(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


class Progress:
    """One line per step on stderr. Each line stands alone, so parallel steps interleave cleanly.
    `verbose` adds a line per tool call; warnings show unless `quiet`, even when progress is off."""

    def __init__(self, on: bool, verbose: bool = False, quiet: bool = False):
        self.on, self.verbose, self.quiet = on, verbose, quiet
        self.lock = threading.Lock()

    def line(self, fr: Frame, s: str):
        if self.on:
            with self.lock:
                print("  " * len(fr.iters) + s, file=sys.stderr, flush=True)

    def activity(self, fr: Frame, s: str):
        if self.verbose:
            self.line(fr, f"    · {s}")

    def warn(self, s: str):
        if not self.quiet:
            with self.lock:
                print(f"pipette: {s}", file=sys.stderr, flush=True)

    @staticmethod
    def where(fr: Frame) -> str:
        return f"  [{fr.tag}]" if fr.iters else ""

    def start(self, label: str, fr: Frame):
        self.line(fr, f"▸ {label}{self.where(fr)}")

    def done(self, label: str, fr: Frame, ok: bool, dur: float, cost: float, cached: bool = False):
        if cached:
            self.line(fr, f"↺ {label}{self.where(fr)}  (from journal)")
            return
        money = f"  ${cost:.4f}" if cost else ""
        self.line(fr, f"{'✓' if ok else '✗'} {label}{self.where(fr)}  {dur:.1f}s{money}")


class Engine:
    def __init__(self, ast: Node, *, task: str, run: Run, budget: Budget, specs: dict, log_path: Path,
                 max_iter: int = 10, parallel: int = 4, deadline: Optional[float] = None,
                 retries: int = 2, retry_delay: float = 10.0, worktrees: Optional[Worktrees] = None,
                 progress: Optional[Progress] = None, env: Optional[dict] = None,
                 cache: Optional[dict] = None, logged: Optional[set] = None, threads: Optional[dict] = None):
        self.ast, self.task, self.run, self.budget, self.specs = ast, task, run, budget, specs
        self.log_path = Path(log_path)
        self.max_iter, self.deadline = max_iter, deadline
        self.retries, self.retry_delay = retries, retry_delay
        self.worktrees = worktrees
        self.progress = progress or Progress(False)
        self.env = env if env is not None else dict(os.environ)
        self.cache = cache or {}
        self.logged = logged if logged is not None else set()
        self.sem = threading.BoundedSemaphore(max(1, parallel))
        self.cancel = threading.Event()
        self.procs: set = set()
        self.plock = threading.Lock()
        self.loglock = threading.Lock()
        self.steps: list = []
        self.threads = dict(threads or {})  # "claude:<session id>" -> the fork this run made of it
        self.tlocks: dict = {}  # one call at a time per session, so a fork is made once and never raced

    # ------------------------------------------------------------------ control

    def run_all(self) -> Result:
        return self.exec(self.ast, self.task, Frame())

    def checkpoint(self):
        if self.cancel.is_set():
            raise Interrupted("interrupted")
        if self.run.stop_requested():
            raise Stopped("stopped by `pipette stop`")
        self.time_left()

    def time_left(self) -> Optional[float]:
        if not self.deadline:
            return None
        left = self.deadline - time.monotonic()  # does not advance while the machine sleeps
        if left <= 0:
            raise LimitExceeded("time limit reached")
        return left

    def abort(self):
        """Stop everything: mark cancelled and terminate every child process group."""
        self.cancel.set()
        with self.plock:
            procs = list(self.procs)
        for p in procs:
            _killpg(p, signal.SIGTERM)
            t = threading.Timer(3.0, _killpg, (p, signal.SIGKILL))
            t.daemon = True
            t.start()

    def run_proc(self, argv: list, stdin: str, env: Optional[dict] = None, cwd: Optional[str] = None,
                 on_line: Optional[Callable] = None) -> tuple:
        """Run a process to the end: (exit code, stdout, stderr). `on_line` gets each stdout line as it arrives."""
        self.checkpoint()
        p = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            encoding="utf-8", errors="replace", env=env or self.env, start_new_session=True, cwd=cwd,
        )
        with self.plock:
            self.procs.add(p)
        try:
            if on_line:
                out, err = _communicate_lines(p, stdin, on_line, self.time_left)
            else:
                out, err = p.communicate(stdin, timeout=self.time_left())
        except (subprocess.TimeoutExpired, LimitExceeded):
            _killpg(p, signal.SIGKILL)
            p.wait()
            raise LimitExceeded("time limit reached") from None
        finally:
            with self.plock:
                self.procs.discard(p)
        if self.cancel.is_set():
            raise Interrupted("interrupted")
        return p.returncode, out, err

    # ------------------------------------------------------------------ evaluation

    def exec(self, n: Node, inp: str, fr: Frame) -> Result:
        if isinstance(n, Seq):
            r = Result(inp)
            for item in n.items:
                r = self.exec(item, r.text, fr)
                if not r.ok:
                    break
            return r
        if isinstance(n, Par):
            return self.par(n, inp, fr)
        if isinstance(n, Loop):
            return self.loop(n, inp, fr)
        if isinstance(n, Cond):
            t = self.check(n.test, inp, fr)
            branch = n.then if t.ok else n.other
            return self.exec(branch, t.text, fr) if branch is not None else t
        if isinstance(n, Check):
            return self.check(n.body, inp, fr)
        if isinstance(n, Agent):
            return self.agent(n, inp, fr, judge=False)
        if isinstance(n, Shell):
            return self.shell(n, inp, fr, check=False)
        if isinstance(n, Regex):
            return self.regex(n, inp)
        if isinstance(n, Lit):
            return Result(self.render(n.text, inp, fr))
        if isinstance(n, Pipe):
            return self.exec(n.body, inp, fr)
        raise TypeError(n)

    def check(self, n: Node, inp: str, fr: Frame) -> Result:
        if isinstance(n, (Check, Pipe)):
            return self.check(n.body, inp, fr)
        if isinstance(n, Agent):
            return self.agent(n, inp, fr, judge=True)
        if isinstance(n, Shell):
            return self.shell(n, inp, fr, check=True)
        r = self.exec(n, inp, fr)
        if r.base == inp:
            return r
        return self.gate(inp, r.ok, short(unparse(n), 40), r.text)

    def gate(self, inp: str, ok: bool, source: str, feedback: str) -> Result:
        if ok:
            return Result(inp, True, base=inp)
        src = source.replace('"', "'")
        block = f'<feedback from="{src}">\n{feedback.strip() or "(no details)"}\n</feedback>'
        return Result(attach(inp, [block]), False, base=inp, fb=block)

    def par(self, n: Par, inp: str, fr: Frame) -> Result:
        results: list = [None] * len(n.items)
        errors: list = []
        labels = branch_labels(n.items)
        isolate = set(isolated_branches(n.items)) if fr.cwd is None else set()  # no worktrees inside worktrees
        if isolate and self.worktrees is None:
            raise StepError("parallel editing agents need a git repo: each one gets its own worktree")

        def work(k: int, child: Node):
            try:
                if k not in isolate:
                    results[k] = self.exec(child, inp, fr)
                    return
                name = f"{n.id}-{k}-{slug(labels[k])}" + (f"-i{fr.tag.replace('.', '-')}" if fr.tag else "")
                path, branch, workdir = self.worktrees.open(name)
                self.progress.line(fr, f"⎇ {labels[k]} works on branch {branch}")
                r = self.exec(child, inp, Frame(fr.iters, str(workdir)))
                note = self.worktrees.close(path, branch, f"pipette: {labels[k]}")
                results[k] = Result(attach(r.text, [note]), r.ok)
            except BaseException as e:  # noqa: BLE001 - re-raised on the main thread below
                errors.append(e)

        threads = [threading.Thread(target=work, args=(k, c), daemon=True) for k, c in enumerate(n.items)]
        for t in threads:
            t.start()
        for t in threads:
            while t.is_alive():
                t.join(0.2)
                if errors and not self.cancel.is_set():
                    self.abort()  # one branch failed: stop the others instead of paying for them
        if errors:
            real = [e for e in errors if not isinstance(e, Interrupted)]
            raise (real or errors)[0]

        ok = all(r.ok for r in results)
        if all(r.base == inp for r in results):  # every branch was a check: stay a check
            blocks = [r.fb for r in results if not r.ok]
            return Result(attach(inp, blocks), ok, base=inp, fb="\n\n".join(blocks))
        parts = []
        for label, r in zip(labels, results):
            body = ("PASS" if r.ok else "FAIL\n" + r.fb) if r.base == inp else r.text.strip()
            parts.append(f"=== {label} ===\n{body}")
        return Result("\n\n".join(parts), ok)

    def loop(self, n: Loop, inp: str, fr: Frame) -> Result:
        cap = n.n or (None if n.forever else self.max_iter)
        cur, r, i = inp, Result(inp), 0
        while cap is None or i < cap:
            i += 1
            self.checkpoint()
            sub = fr.push(i)
            r = self.exec(n.body, cur, sub)
            self.log_iteration(n, sub, r)
            if r.ok and not n.forever:
                return r
            cur = r.text
        if not n.forever:
            return Result(r.text, False)  # out of tries
        return r

    def regex(self, n: Regex, inp: str) -> Result:
        flags = re.M
        for c in n.flags:
            flags |= REGEX_FLAGS[c]
        ok = re.search(n.pattern, inp, flags) is not None
        return self.gate(inp, ok, unparse(n), f"no match for {unparse(n)}")

    # ------------------------------------------------------------------ leaves

    def leaf(self, n: Node, inp: str, fr: Frame, label: str, go: Callable) -> Result:
        self.checkpoint()
        key = f"{n.id}@{fr.tag}#{digest(inp)}"
        rec = self.cache.get(key)
        if rec is not None:
            res = Result(rec["text"], rec["ok"], inp if rec.get("check") else None, rec.get("fb", ""), rec.get("denied", []))
            self.progress.done(label, fr, res.ok, 0, 0, cached=True)
            self._step(n, label, fr, res, 0.0, 0.0, cached=True)
            return res
        self.progress.start(label, fr)
        t0 = time.time()
        self.event("start", key, label=label, iter=fr.tag)

        def note(activity: str):
            self.event("act", key, text=activity)
            self.progress.activity(fr, f"{label.split(' ', 1)[0]} {activity}")

        def failed(e: Exception):
            self.event("fail", key, label=label, iter=fr.tag, text=short(str(e), 300))
            self.progress.line(fr, f"✗ {label}{Progress.where(fr)}  failed")

        try:
            res, cost = go(note)
        except (LimitExceeded, Interrupted, AgentError, StepError, GitError) as e:
            failed(e)
            raise
        except Exception as e:
            failed(e)
            raise StepError(f"{label}: {type(e).__name__}: {e}") from e
        dur = time.time() - t0
        self.run.append({
            "key": key, "id": n.id, "label": label, "iter": fr.tag, "ok": res.ok,
            "check": res.base is not None, "fb": res.fb, "text": res.text,
            "cost": round(cost, 6), "dur": round(dur, 2), "at": round(time.time(), 2),
            **({"denied": res.denied} if res.denied else {}),
        })
        self.progress.done(label, fr, res.ok, dur, cost)
        self._step(n, label, fr, res, dur, cost, cached=False)
        return res

    def event(self, kind: str, key: str, **kw):
        """Journal what an unfinished step is doing, for `pipette log`. Resume ignores these records."""
        self.run.append({"event": kind, "step": key, **kw, "at": round(time.time(), 2)})

    def _step(self, n, label, fr, res, dur, cost, cached):
        self.steps.append({
            "id": n.id, "label": label, "iter": fr.tag, "ok": res.ok, "cached": cached,
            "dur": round(dur, 2), "cost": round(cost, 6), "output": clip(res.text, 4000),
            **({"denied": res.denied} if res.denied else {}),
        })

    def agent(self, n: Agent, inp: str, fr: Frame, judge: bool) -> Result:
        spec = self.specs[n.id]
        label = n.title + (f' "{short(n.prompt, 40)}"' if n.prompt else "") + ("?" if judge else "")

        if spec.kind == "py":
            def go_py(note):
                prompt = self.render(n.prompt, inp, fr) if n.prompt is not None else None
                v = agents.call_py(spec, inp, prompt)
                if v is None or isinstance(v, bool):
                    return self.gate(inp, v is not False, n.name, f"{n.name} returned False"), 0.0
                if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], bool):
                    return self.gate(inp, v[0], n.name, str(v[1])), 0.0
                text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
                return (self.gate(inp, True, n.name, "") if judge else Result(text)), 0.0
            return self.leaf(n, inp, fr, label, go_py)

        def go(note):
            prompt = self.build_prompt(n, inp, fr, judge)
            if not prompt.strip():
                raise StepError(f"{n.name} has nothing to do: give it a prompt or some input")
            out = self.call_with_retries(spec, prompt, n, label, fr, note, key=f"{n.id}@{fr.tag}#{digest(inp)}")
            self.budget.charge(out.cost)
            text = out.text.strip()
            if judge:
                ok, why = parse_verdict(text)
                res = self.gate(inp, ok, n.name, why)
            else:
                res = Result(text)
            res.denied = out.meta.get("denied", [])
            if res.denied:
                hint = agents.denial_hint(res.denied, n.write or spec.write, n.run or spec.run)
                self.progress.warn(denial_line(label, res.denied) + (f". {hint}" if hint else ""))
            return res, out.cost

        return self.leaf(n, inp, fr, label, go)

    def call_with_retries(self, spec, prompt: str, n: Agent, label: str, fr: Frame, note: Callable, key: str = ""):
        if spec.kind != "session":
            return self._call_with_retries(spec, prompt, n, label, fr, note)
        # Keyed by the session, not by how the step names it: @auth and @"auth service" share a fork.
        tkey = f"{spec.session.cli}:{spec.session.id}"
        with self.plock:
            lock = self.tlocks.setdefault(tkey, threading.Lock())
        with lock:
            cwd = spec.session.cwd if spec.session.cwd and os.path.isdir(spec.session.cwd) else fr.cwd
            out = self._call_with_retries(spec, prompt, n, label, fr, note, cwd=cwd,
                                          thread=self.threads.get(tkey),
                                          fork_title=sessions.fork_title(spec.session, self.run.id))
            tid = out.meta.get("thread")
            if tid and self.threads.get(tkey) != tid:
                self.threads[tkey] = tid
                self.event("thread", key, session=n.title.rstrip("!"), of=tkey, id=tid)
            return out

    def _call_with_retries(self, spec, prompt: str, n: Agent, label: str, fr: Frame, note: Callable,
                           cwd: Optional[str] = None, **session):
        """Call an agent; on a transient failure wait 1x, 3x, 9x retry_delay and try again.
        Every attempt counts against the budget."""
        attempt = 0
        while True:
            if spec.counted:
                self.budget.reserve()
            try:
                with self.sem:
                    return agents.call(spec, prompt, perms=agents.permission_args(spec, n.write, n.run),
                                       run=functools.partial(self.run_proc, cwd=cwd or fr.cwd), note=note,
                                       remaining_cost=self.budget.remaining_cost(), timeout=self.time_left(),
                                       **session)
            except AgentError as e:
                if not e.transient or attempt >= self.retries:
                    raise
                attempt += 1
                delay = self.retry_delay * 3 ** (attempt - 1)
                if self.deadline and time.monotonic() + delay >= self.deadline:
                    raise
                self.progress.line(fr, f"↻ {label}{Progress.where(fr)}  {short(str(e), 80)}; "
                                       f"retry {attempt}/{self.retries} in {delay:.0f}s")
                if self.cancel.wait(delay):
                    raise Interrupted("interrupted") from None
                self.checkpoint()

    def build_prompt(self, n: Agent, inp: str, fr: Frame, judge: bool) -> str:
        if n.prompt is None:
            body = inp
        else:
            body = self.render(n.prompt, inp, fr)
            if "{}" not in n.prompt and inp.strip():
                body += f"\n\n<input>\n{inp.strip()}\n</input>"
        return body + (JUDGE_SUFFIX if judge else "")

    def shell(self, n: Shell, inp: str, fr: Frame, check: bool) -> Result:
        cmd = SHELL_TEMPLATE_RE.sub(lambda m: str(fr.i) if m.group(1) == "i" else self.run.id, n.cmd)
        label = f"`{short(cmd, 50)}`" + ("?" if check else "")
        env = dict(self.env, PIPETTE_I=str(fr.i), PIPETTE_ITER=fr.tag)

        def go(note):
            rc, out, err = self.run_proc(["/bin/sh", "-c", cmd], inp, env=env, cwd=fr.cwd)
            if check:
                return self.gate(inp, rc == 0, f"{short(cmd, 40)} (exit {rc})", clip_tail(out + err, 4000)), 0.0
            if rc == 0:
                return Result(out), 0.0
            return Result(out + err, False), 0.0

        return self.leaf(n, inp, fr, label, go)

    # ------------------------------------------------------------------ templates and the loop log

    def render(self, s: str, inp: str, fr: Frame) -> str:
        def var(m: re.Match) -> str:
            k = m.group(1)
            if k == "":
                return inp
            if k == "task":
                return self.task
            if k == "i":
                return str(fr.i)
            if k == "run":
                return self.run.id
            return self.log_text()

        return TEMPLATE_RE.sub(var, s)

    def log_text(self) -> str:
        try:
            text = self.log_path.read_text()
        except OSError:
            text = ""
        if not text.strip():
            return "(no earlier iterations)"
        if len(text) > LOG_TAIL:
            text = text[-LOG_TAIL:]
            cut = text.find("\n## ")
            text = "(earlier entries omitted)\n" + (text[cut + 1 :] if cut != -1 else text)
        return text.strip()

    def log_iteration(self, n: Loop, fr: Frame, r: Result):
        key = f"loop{n.id}@{fr.tag}"
        with self.loglock:
            if key in self.logged:
                return
            self.logged.add(key)
            head = f"## {time.strftime('%Y-%m-%d %H:%M')} · run {self.run.id} · iteration {fr.tag} · {'PASS' if r.ok else 'FAIL'}"
            entry = f"{head}\nloop: {short(unparse(n.body), 100)}\n\n{clip(r.text.strip(), 2000)}\n\n"
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a") as f:
                f.write(entry)
        self.run.append({"logged": key})


def branch_labels(items: list) -> list:
    raw = []
    for c in items:
        if isinstance(c, Agent):
            raw.append(c.name)
        elif isinstance(c, Pipe):
            raw.append(c.name)
        elif isinstance(c, Check) and isinstance(c.body, (Agent, Shell)):
            raw.append(branch_labels([c.body])[0])
        elif isinstance(c, Shell):
            raw.append(short(c.cmd, 30))
        else:
            raw.append(short(unparse(c), 30))
    seen: dict = {}
    out = []
    for label in raw:
        seen[label] = seen.get(label, 0) + 1
        out.append(label if raw.count(label) == 1 else f"{label} #{seen[label]}")
    return out


def denial_line(label: str, denied: list) -> str:
    more = f" and {len(denied) - 3} more" if len(denied) > 3 else ""
    return f"{label} was denied permission for: " + "; ".join(short(d, 80) for d in denied[:3]) + more


def _communicate_lines(p: subprocess.Popen, stdin: str, on_line: Callable, time_left: Callable) -> tuple:
    """Like p.communicate(), but hands each stdout line to on_line as it arrives.
    time_left() raises when the deadline has passed."""
    out, err, errors = [], [], []

    def feed():
        for act in (lambda: p.stdin.write(stdin), p.stdin.close):
            try:
                act()
            except (BrokenPipeError, ValueError):
                pass  # it exited without reading everything

    def read_out():
        for line in p.stdout:
            out.append(line)
            if not errors:
                try:
                    on_line(line)
                except Exception as e:  # noqa: BLE001 - keep draining so the child can't block; re-raised below
                    errors.append(e)

    threads = [threading.Thread(target=t, daemon=True) for t in (feed, read_out, lambda: err.append(p.stderr.read()))]
    for t in threads:
        t.start()
    for t in threads:
        while t.is_alive():
            t.join(0.2)
            time_left()
    p.wait()
    if errors:
        raise errors[0]
    return "".join(out), "".join(err)


def _killpg(p: subprocess.Popen, sig: int):
    if p.poll() is not None:
        return
    try:
        os.killpg(p.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass
