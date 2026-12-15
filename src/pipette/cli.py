"""Command line: run a pipeline, preview it, save it, and manage runs."""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import select
import signal
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import __version__, agents, lang, sessions, store
from .agents import AgentError, Spec, UnknownAgent
from .engine import Engine, Interrupted, Progress, StepError, Stopped, denial_line
from .lang import Agent, PipeSyntaxError
from .store import Budget, Ledger, LimitExceeded, Run
from .worktree import GitError, Worktrees, needs_worktrees
from . import worktree

HELP = """\
pipette: compose AI agents, models and shell commands in one line. Text in, text out.

usage: pipette [options] 'EXPR' [INPUT]     INPUT (or piped stdin) is the input; the result goes to stdout
       pipette [options] -f FILE.pipe [INPUT]        (-f - reads the pipeline from stdin, e.g. a heredoc)
       pipette save NAME 'EXPR' | ls | sessions | runs | log [-f] [RUN] | wait [RUN] | resume [RUN] | stop [RUN]

steps
  claude "prompt"       an agent: claude, claude:opus, codex, codex:MODEL, ollama:MODEL, openai:MODEL, mock
  claude! "fix it"      ! lets an agent edit files (claude: acceptEdits, codex: --full-auto)
  claude!! "run it"     !! lets it edit files and run any shell command (claude: also allows Bash).
                        Without it, claude can only run commands your own settings allow.
  `pytest -q`           shell command: input on stdin, stdout is the output, exit 0 passes
  py:file.py:fn         Python function: str -> str, or -> bool to act as a check
  "text {}"             literal text
  /regex/i              check: passes if the input matches
  NAME                  a saved pipe; NAME "prompt" gives the prompt to its agents
  @auth "question"      an existing Claude Code session, by title or id (`pipette sessions` lists them).
                        The run forks it once and keeps talking to the fork; the session is untouched.
                        @"a long title" quotes a title; @agy:ID continues an agy conversation itself.

combining
  a | b                 b gets a's output; stops at the first failed step
  a & b                 run in parallel on the same input; outputs merged under "=== name ===" headers
  (a & b) "prompt"      every agent in the group gets the prompt
  step?                 check: passes its input through and only decides pass/fail.
                        An agent judge ends its reply with VERDICT: PASS or FAIL. A failed check
                        appends <feedback> to the text, so the next step or iteration sees why.
  c ? a : b             run a if check c passes, else b (": b" is optional)
  (a | b)*  (a | b)*5   repeat until it passes (default max 10); each round gets the last output
  (a)**  (a)**20        repeat regardless of status: until N, the budget, --timeout or `pipette stop`

templates (in prompts and text)
  {} input · {task} the pipeline's original input · {i} loop iteration · {log} loop history · {run} run id
  Shell commands get only {i} and {run}, plus $PIPETTE_I and $PIPETTE_RUN.

options
  -n, --dry-run     show the plan and the exact commands; run nothing
  --bg              run in the background: prints the run id; then `pipette wait RUN` or `pipette log -f RUN`
  --json            print {"ok","exit","output","run","calls","cost_usd","steps",...} instead of text
  --mock            swap every model for a free stand-in
  --max-calls N     agent calls allowed (default 50)     --max-cost USD   dollars allowed (claude reports cost)
  --max-iter N      cap for * loops (default 10)         --timeout 30m    running-time limit
  -j N              agent calls at once (default 4)      --log FILE       history file behind {log}
  --retries N       retries for rate limits, 5xx and dropped connections (default 2; waits 10s, 30s, ...)
  -q, -v            no progress / progress with every tool call claude makes, on stderr

`pipette log` shows what a running step is doing; `log -f` follows it live.
exit: 0 passed · 1 a check failed · 2 bad pipeline · 3 limit reached · 4 a step crashed · 130 interrupted
Every run is journaled; `pipette resume` replays finished steps and carries on. Nested pipettes
(an agent that calls pipette) share the caller's budget, and nesting stops at depth 3.

examples
  pipette 'claude & codex & ollama:qwen3 | claude "Merge these into one best answer to: {task}"' "why is the sky blue?"
  git diff | pipette '(claude:opus & codex) "Review this diff." | claude "Merge these reviews; drop duplicates."'
  pipette '(codex! "Make the tests pass: {task}" | `pytest -q`? | claude "Review the change."?)*5' "fix #42"
  pipette '(@auth "Reply to the api session:" | @api "Reply, or say AGREED." | /AGREED/)*6' "agree on the token format"
"""

SUBCOMMANDS = ("save", "ls", "sessions", "runs", "log", "wait", "resume", "stop", "help")
DEFAULTS = {"max_calls": 50, "max_cost": None, "max_iter": 10, "timeout": None, "parallel": 4, "retries": 2}
RUN_LIMITS = ("max_iter", "timeout", "parallel", "retries")  # kept in meta.json; calls and cost live in the ledger


def err(msg: str):
    print(f"pipette: {msg}", file=sys.stderr)


def parse_duration(s: str) -> float:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*", str(s))
    if not m:
        raise argparse.ArgumentTypeError(f"bad duration {s!r} (try 90s, 30m, 8h)")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def add_limit_args(p: argparse.ArgumentParser):
    p.add_argument("--max-calls", type=int)
    p.add_argument("--max-cost", type=float)
    p.add_argument("--max-iter", type=int)
    p.add_argument("--timeout", type=parse_duration)
    p.add_argument("-j", "--parallel", type=int)
    p.add_argument("--retries", type=int)
    p.add_argument("--json", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")


def limits(args, cfg: store.Config, base: Optional[dict] = None) -> dict:
    out = dict(DEFAULTS)
    out.update({k: v for k, v in cfg.limits.items() if k in DEFAULTS})
    if "timeout" in cfg.limits and isinstance(cfg.limits["timeout"], str):
        out["timeout"] = parse_duration(cfg.limits["timeout"])
    out.update(base or {})
    for k in DEFAULTS:
        v = getattr(args, k, None)
        if v is not None:
            out[k] = v
    return out


# --------------------------------------------------------------------------- preparing a pipeline


@dataclass
class Prepared:
    shown: lang.Node  # as written, saved pipes visible
    canon: str  # canonical text, saved pipes inlined: what runs and what resume re-parses
    ast: lang.Node
    specs: dict
    problems: list
    counted: set  # ids of agent steps that cost budget when run for real (even under --mock)
    worktrees: bool = False  # two or more editing agents run in parallel


def make_resolver(cwd: Path, cfg: store.Config):
    def resolve(name: str) -> Optional[str]:
        if name in agents.BUILTINS or name in cfg.agents:
            return None
        p = store.find_pipe(name, cwd)
        return p.read_text() if p else None

    return resolve


def prepare(src: str, cwd: Path, cfg: store.Config, mock: bool, resolver=None) -> Prepared:
    shown = lang.parse(src, resolver if resolver is not None else make_resolver(cwd, cfg))
    canon = lang.unparse(shown)
    ast = lang.parse(canon)
    specs, problems, counted = {}, [], set()
    for node in lang.walk(ast):
        if not isinstance(node, Agent):
            continue
        try:
            spec = agents.resolve(node.name, cfg.agents)
        except UnknownAgent as e:
            problems.append(str(e))
            continue
        if spec.counted:
            counted.add(node.id)
        if mock and spec.kind != "py":
            spec = Spec(node.name, "mock")
        specs[node.id] = spec
        why = agents.check_available(spec)
        if why:
            problems.append(why)
    wt = needs_worktrees(ast)
    if wt and worktree.head(cwd) is None:
        problems.append("parallel editing agents (!) each get a git worktree: run this in a git repo with a commit")
    return Prepared(shown, canon, ast, specs, list(dict.fromkeys(problems)), counted, wt)


def max_calls(n: lang.Node, counted: set, max_iter: int) -> float:
    def rec(x) -> float:
        if isinstance(x, Agent):
            return 1 if x.id in counted else 0
        if isinstance(x, (lang.Seq, lang.Par)):
            return sum(rec(c) for c in x.items)
        if isinstance(x, (lang.Check, lang.Pipe)):
            return rec(x.body)
        if isinstance(x, lang.Cond):
            return rec(x.test) + max(rec(x.then), rec(x.other) if x.other is not None else 0)
        if isinstance(x, lang.Loop):
            body = rec(x.body)
            times = x.n or (math.inf if x.forever else max_iter)
            return 0 if body == 0 else body * times
        return 0

    return rec(n)


def to_json(n: lang.Node) -> dict:
    d = {"type": type(n).__name__.lower()}
    for k, v in vars(n).items():
        if isinstance(v, lang.Node):
            d[k] = to_json(v)
        elif isinstance(v, list):
            d[k] = [to_json(c) for c in v]
        elif v is not None and v is not False:
            d[k] = v
    return d


def show_plan(p: Prepared, cfg: store.Config, lim: dict, as_json: bool) -> int:
    calls = max_calls(p.ast, p.counted, lim["max_iter"])
    bounded = calls if calls != math.inf else None
    if as_json:
        print(json.dumps({
            "ok": not p.problems, "canonical": p.canon, "problems": p.problems,
            "max_agent_calls": bounded, "limits": lim, "plan": to_json(p.ast),
        }, indent=2))
        return 2 if p.problems else 0

    def detail(a: Agent) -> str:
        try:
            return agents.describe(agents.resolve(a.name, cfg.agents), a.write, a.run)
        except UnknownAgent as e:
            return f"! {e}"

    print("\n".join(lang.tree(p.shown, lim["max_iter"], detail)))
    print()
    print(f"canonical:  {p.canon}")
    cap = "unbounded, so the limits decide" if bounded is None else f"at most {int(bounded)}"
    cost = f"${lim['max_cost']:.2f}" if lim["max_cost"] is not None else "no $ cap"
    tl = f"{lim['timeout']:.0f}s" if lim["timeout"] else "no time limit"
    print(f"agent calls: {cap}   limits: {lim['max_calls']} calls · {cost} · {tl}")
    for prob in p.problems:
        print(f"problem: {prob}")
    return 2 if p.problems else 0


# --------------------------------------------------------------------------- running


SOCKET_GRACE = 0.25  # seconds a socket stdin gets to show data or EOF before we call it "no input"


def stdin_is_piped() -> bool:
    """True when something was piped or redirected in. A terminal or /dev/null is not input.
    Node-based agents (Claude Code's shell among them) give children a socket that never
    closes; reading it would block forever, so a socket counts only if it is readable at once."""
    try:
        fd = sys.stdin.fileno()
        mode = os.fstat(fd).st_mode
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        return isinstance(sys.stdin, io.StringIO)  # tests hand us a StringIO
    if stat.S_ISFIFO(mode) or stat.S_ISREG(mode):
        return True
    if stat.S_ISSOCK(mode):
        return bool(select.select([fd], [], [], SOCKET_GRACE)[0])
    return False


def read_input(arg: Optional[str]) -> str:
    """INPUT if given ('-' means stdin), else whatever is piped in, else nothing."""
    if arg is not None and arg != "-":
        return arg
    if arg == "-" or stdin_is_piped():
        try:
            return sys.stdin.read()
        except (OSError, ValueError):
            return ""
    return ""


def execute(run: Run, p: Prepared, task: str, lim: dict, args, cache=None, logged=None, threads=None) -> int:
    meta = run.meta()
    parents = [x for x in os.environ.get("PIPETTE_LEDGERS", "").split(os.pathsep) if x]
    budget = Budget(Ledger(run.ledger_path), parents)
    depth = int(os.environ.get("PIPETTE_DEPTH", "0") or 0)
    env = dict(os.environ, PIPETTE_RUN=run.id, PIPETTE_DEPTH=str(depth + 1),
               PIPETTE_LEDGERS=os.pathsep.join([str(run.ledger_path)] + parents))
    show = (sys.stderr.isatty() or args.verbose) and not args.quiet
    try:
        trees = Worktrees(Path(meta["cwd"]), meta["git_base"], run.dir / "worktrees", run.id) if meta.get("git_base") else None
    except GitError as e:
        err(str(e))
        return 4
    engine = Engine(
        p.ast, task=task, run=run, budget=budget, specs=p.specs, log_path=Path(meta["log_path"]),
        max_iter=lim["max_iter"], parallel=lim["parallel"],
        retries=lim["retries"], retry_delay=float(os.environ.get("PIPETTE_RETRY_DELAY", "10")), worktrees=trees,
        deadline=time.monotonic() + lim["timeout"] if lim["timeout"] else None,
        progress=Progress(show, args.verbose, args.quiet), env=env, cache=cache, logged=logged, threads=threads,
    )

    def on_signal(signum, frame):
        engine.abort()
        raise KeyboardInterrupt

    old = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
    run.update(status="running", pid=os.getpid())
    t0 = time.time()
    result, error, code, status = None, None, 0, "ok"
    try:
        result = engine.run_all()
        code, status = (0, "ok") if result.ok else (1, "fail")
    except Stopped as e:
        error, code, status = str(e), 130, "stopped"
    except (KeyboardInterrupt, Interrupted):
        error, code, status = "interrupted", 130, "interrupted"
    except LimitExceeded as e:
        error, code, status = str(e), 3, "limit"
    except (AgentError, StepError, GitError) as e:
        error, code, status = str(e), 4, "error"
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        if engine.procs:
            engine.abort()

    elapsed = time.time() - t0
    if result is not None:
        (run.dir / "output.txt").write_text(result.text)
    totals = budget.totals()
    run.update(status=status, exit=code, pid=None, finished=time.time(),
               calls=totals["calls"], cost=totals["cost"], error=error)

    if args.json:
        print(json.dumps({
            "ok": code == 0, "exit": code, "status": status, "output": result.text if result else None,
            "error": error, "run": run.id, "calls": totals["calls"], "cost_usd": round(totals["cost"], 6),
            "elapsed_s": round(elapsed, 2), "log": meta["log_path"], "denied": denials(engine.steps), "steps": engine.steps,
        }, indent=2, ensure_ascii=False))
    elif result is not None and result.text:
        sys.stdout.write(result.text if result.text.endswith("\n") else result.text + "\n")
        sys.stdout.flush()

    if error:
        err(error)
        if code in (3, 4, 130):
            err(f"resume with: pipette resume {run.id}" + ("  (raise --max-calls / --max-cost / --timeout)" if code == 3 else ""))
    if show:
        money = f" · ${totals['cost']:.4f}" if totals["cost"] else ""
        err(f"{status} · {totals['calls']} calls{money} · {elapsed:.1f}s · run {run.id}")
    return code


def denials(steps: list) -> list:
    """Steps whose agent was refused permission for something, with the calls it was refused."""
    return [{"step": s["label"], "iter": s.get("iter", ""), "calls": s["denied"]} for s in steps if s.get("denied")]


def spawn_background(run: Run, args) -> int:
    """Hand a prepared run to a detached `pipette resume --detached`. Its stdout goes to
    stdout.txt and its progress lines to progress.log, both in the run directory."""
    run.update(status="running", pid=None, background=True)
    with open(run.dir / "stdout.txt", "ab") as out, open(run.dir / "progress.log", "ab") as log:
        child = subprocess.Popen(
            [sys.executable, "-m", "pipette", "resume", run.id, "--detached", "-v"],
            stdin=subprocess.DEVNULL, stdout=out, stderr=log, cwd=run.meta()["cwd"], start_new_session=True,
        )
    run.launched(child.pid)
    if args.json:
        print(json.dumps({"ok": True, "run": run.id, "status": "running", "pid": child.pid}))
    else:
        print(run.id)
        if not args.quiet:
            err(f"running in the background (pid {child.pid}). Then: pipette wait {run.id} · "
                f"pipette log -f {run.id} · pipette stop {run.id}")
    return 0


def cmd_run(argv: list) -> int:
    ap = argparse.ArgumentParser(prog="pipette", add_help=False)
    ap.add_argument("expr", nargs="?")
    ap.add_argument("input", nargs="?")
    ap.add_argument("-f", "--file")
    ap.add_argument("-n", "--dry-run", action="store_true")
    ap.add_argument("--bg", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--log")
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--version", action="store_true")
    add_limit_args(ap)
    args = ap.parse_args(argv)
    if args.help:
        print(HELP)
        return 0
    if args.version:
        print(f"pipette {__version__}")
        return 0

    if args.file:
        try:
            src = sys.stdin.read() if args.file == "-" else Path(args.file).read_text()
        except OSError as e:
            err(str(e))
            return 2
        if args.input is not None:
            err("with -f, give at most one INPUT argument")
            return 2
        args.input = args.expr
        if args.file == "-":  # stdin held the pipeline, so it can't hold the input too
            if args.input == "-":
                err("-f - reads the pipeline from stdin, so INPUT can't be - as well")
                return 2
            args.input = args.input or ""
    else:
        src = args.expr
    if not src:
        print(HELP)
        return 2

    def refuse(msg: str, code: int) -> int:
        if args.json:
            print(json.dumps({"ok": False, "exit": code, "status": "refused", "output": None, "error": msg}))
        err(msg)
        return code

    depth = int(os.environ.get("PIPETTE_DEPTH", "0") or 0)
    max_depth = int(os.environ.get("PIPETTE_MAX_DEPTH", "3"))
    if depth >= max_depth:
        return refuse(f"refusing to nest deeper than {max_depth} pipettes (PIPETTE_MAX_DEPTH)", 3)

    cwd = Path.cwd()
    try:
        cfg = store.load_config(cwd)
        p = prepare(src, cwd, cfg, args.mock)
    except (PipeSyntaxError, ValueError) as e:
        return refuse(str(e), 2)
    lim = limits(args, cfg)

    if args.dry_run:
        return show_plan(p, cfg, lim, args.json)
    if p.problems:
        return refuse("\n".join(p.problems), 2)

    task = read_input(args.input)
    log_path = str(Path(args.log).expanduser().resolve()) if args.log else None
    git_base = worktree.head(cwd) if p.worktrees else None
    if git_base and worktree.dirty(cwd) and not args.quiet:
        err("note: uncommitted changes are not in the agents' worktrees; they start from HEAD")
    try:
        run = Run.create({
            "expr": p.canon, "source": src, "task": task, "cwd": str(cwd), "mock": args.mock, "log_path": log_path,
            "git_base": git_base,
            "limits": {k: lim[k] for k in RUN_LIMITS},
        })
        Ledger.create(run.ledger_path, lim["max_calls"], lim["max_cost"])
    except OSError as e:
        return refuse(f"cannot write run state in {store.runs_dir()}: {e.strerror}. In a sandbox, allow that "
                      "directory, or set PIPETTE_HOME to one you can write to", 4)
    if args.bg:
        return spawn_background(run, args)
    return execute(run, p, task, lim, args)


# --------------------------------------------------------------------------- subcommands


def cmd_resume(argv: list) -> int:
    ap = argparse.ArgumentParser(prog="pipette resume", description="Continue a run from its journal.")
    ap.add_argument("run", nargs="?", help="run id, a unique prefix/suffix of one, or omit for the latest")
    ap.add_argument("--bg", action="store_true", help="resume in the background")
    ap.add_argument("--detached", action="store_true", help=argparse.SUPPRESS)  # the background worker itself
    add_limit_args(ap)
    args = ap.parse_args(argv)
    try:
        run = Run.find(args.run)
    except LookupError as e:
        err(str(e))
        return 2
    meta = run.meta()
    if not args.detached and meta.get("status") == "running" and store.pid_alive(meta.get("pid")):
        err(f"run {run.id} is still running (pid {meta['pid']}); `pipette stop {run.id}` first")
        return 2
    try:
        os.chdir(meta["cwd"])
    except OSError as e:
        err(f"cannot enter {meta['cwd']}: {e}")
        return 2
    cfg = store.load_config(Path.cwd())
    try:
        p = prepare(meta["expr"], Path.cwd(), cfg, meta.get("mock", False), resolver=lambda _n: None)
    except PipeSyntaxError as e:
        err(str(e))
        return 2
    if p.problems:
        for prob in p.problems:
            err(prob)
        return 2
    lim = limits(args, cfg, base=meta.get("limits"))
    Ledger(run.ledger_path).set_limits(args.max_calls, args.max_cost)
    led = Ledger(run.ledger_path).read()
    lim["max_calls"], lim["max_cost"] = led.get("max_calls"), led.get("max_cost")
    run.update(limits={k: lim[k] for k in RUN_LIMITS})
    run.stop_path.unlink(missing_ok=True)
    journal = run.journal()
    cache = {r["key"]: r for r in journal if "key" in r}
    logged = {r["logged"] for r in journal if "logged" in r}
    threads = {r["session"]: r["id"] for r in journal if r.get("event") == "thread"}  # forks to keep talking to
    if args.bg:
        return spawn_background(run, args)
    if not args.quiet and not args.detached:
        err(f"resuming {run.id}: {len(cache)} finished steps in the journal")
    return execute(run, p, meta.get("task", ""), lim, args, cache=cache, logged=logged, threads=threads)


def cmd_stop(argv: list) -> int:
    ap = argparse.ArgumentParser(prog="pipette stop", description="Ask a run to stop before its next step.")
    ap.add_argument("run", nargs="?")
    ap.add_argument("--now", action="store_true", help="interrupt the current step too")
    args = ap.parse_args(argv)
    try:
        run = Run.find(args.run) if args.run else next(
            (r for r in Run.all() if r.meta().get("status") == "running" and store.pid_alive(r.meta().get("pid"))), None)
    except LookupError as e:
        err(str(e))
        return 2
    if run is None:
        err("no run is running")
        return 2
    run.stop_path.touch()
    pid = run.meta().get("pid")
    if args.now and store.pid_alive(pid):
        os.kill(pid, signal.SIGINT)
    print(f"{run.id}: {'interrupting now' if args.now else 'will stop before its next step'}")
    return 0


def _age(t: Optional[float]) -> str:
    if not t:
        return "-"
    s = time.time() - t
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if s >= size:
            return f"{int(s // size)}{unit}"
    return f"{int(s)}s"


def cmd_runs(argv: list) -> int:
    ap = argparse.ArgumentParser(prog="pipette runs", description="List recent runs.")
    ap.add_argument("-a", "--all", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    runs = Run.all()[: None if args.all else 20]
    rows = []
    for r in runs:
        m, status = run_state(r)
        led = Ledger(r.ledger_path).read()
        rows.append({"id": r.id, "status": status, "calls": led.get("calls", 0), "cost": led.get("cost", 0.0),
                     "age": _age(m.get("started")), "expr": m.get("source") or m.get("expr", "")})
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        print("no runs yet")
        return 0
    print(f"{'RUN':22} {'STATUS':11} {'CALLS':>5} {'COST':>8} {'AGE':>4}  PIPELINE")
    for x in rows:
        print(f"{x['id']:22} {x['status']:11} {x['calls']:>5} {'$%.3f' % x['cost']:>8} {x['age']:>4}  {lang.short(x['expr'], 70)}")
    return 0


def cmd_sessions(argv: list) -> int:
    ap = argparse.ArgumentParser(prog="pipette sessions",
                                 description="List the agent sessions a pipeline can talk to as @name.")
    ap.add_argument("query", nargs="?", help="only sessions whose title contains this")
    ap.add_argument("-a", "--all", action="store_true", help="every saved session found, not just the latest 20")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    found = sessions.claude_sessions() + sessions.agy_sessions()
    if args.query:
        q = args.query.lower()
        found = [s for s in found if q in s.title.lower() or s.id.startswith(q)]
    titles: dict = {}
    for s in found:
        titles[(s.cli, s.title.lower())] = titles.get((s.cli, s.title.lower()), 0) + 1

    def ref(s: sessions.Session) -> str:
        if s.cli == "agy" or not s.title or titles[(s.cli, s.title.lower())] > 1:
            return ("@agy:" if s.cli == "agy" else "@") + s.id[:8]
        return s.ref

    rows = [{"ref": ref(s), "cli": s.cli, "id": s.id, "title": s.title, "prompt": lang.short(s.prompt, 200),
             "open": s.open, "cwd": s.cwd, "age": _age(s.at) if s.at else ""} for s in found]
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        print("no sessions found" + (f" matching {args.query!r}" if args.query else ""))
        return 0
    home = str(Path.home())
    groups = [("open now", [r for r in rows if r["open"] and r["cli"] == "claude"]),
              ("claude code", [r for r in rows if not r["open"] and r["cli"] == "claude"]),
              ("agy (continues the real conversation)", [r for r in rows if r["cli"] == "agy"])]
    width = min(48, max(len(r["ref"]) for r in rows))
    for name, group in groups:
        shown = group if args.all or args.query or name == "open now" else group[:20]
        if not shown:
            continue
        print(name)
        for r in shown:
            where = (r["cwd"] or "").replace(home, "~", 1)
            about = r["title"] if r["ref"] != sessions.Session(r["cli"], r["id"], r["title"]).ref else ""
            about = about or ("" if r["title"] else r["prompt"] and f"“{r['prompt']}”")
            extra = f"  {lang.short(about, 60)}" if about else ""
            print(f"  {r['ref']:{width}}  {r['age']:>4}  {where}{extra}")
        if len(group) > len(shown):
            print(f"  … {len(group) - len(shown)} more (--all)")
        print()
    print('use one as a step: pipette \'@name "your question"\'. A Claude session is forked, so it is never changed.')
    return 0


def run_state(run: Run) -> tuple:
    """(meta, status) where a 'running' run whose process is gone reads as 'died'."""
    m = run.meta()
    status = m.get("status", "?")
    if status == "running" and m.get("pid") and not store.pid_alive(m["pid"]):
        status = "died"
    return m, status


def cmd_wait(argv: list) -> int:
    ap = argparse.ArgumentParser(prog="pipette wait", description="Wait for a run to finish and print its output.")
    ap.add_argument("run", nargs="?")
    ap.add_argument("--timeout", type=parse_duration, help="give up after this long (exit 124)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        run = Run.find(args.run)
    except LookupError as e:
        err(str(e))
        return 2
    give_up = time.time() + args.timeout if args.timeout else None
    while True:
        meta, status = run_state(run)
        if status != "running":
            break
        if give_up and time.time() >= give_up:
            if args.json:
                print(json.dumps({"ok": False, "exit": 124, "status": "running", "run": run.id}))
            err(f"{run.id} is still running")
            return 124
        time.sleep(0.3)
    out_path = run.dir / "output.txt"
    output = out_path.read_text() if out_path.is_file() else None
    code = 4 if status == "died" else int(meta.get("exit", 4))
    error = f"the run's process died; pipette resume {run.id}" if status == "died" else meta.get("error")
    if args.json:
        led = Ledger(run.ledger_path).read()
        print(json.dumps({"ok": code == 0, "exit": code, "status": status, "output": output, "error": error,
                          "run": run.id, "calls": led.get("calls", 0), "cost_usd": led.get("cost", 0.0),
                          "log": meta.get("log_path"), "denied": denials(finished(run.journal()))},
                         indent=2, ensure_ascii=False))
    else:
        for d in denials(finished(run.journal())):
            err(denial_line(d["step"], d["calls"]))
        if output:
            sys.stdout.write(output if output.endswith("\n") else output + "\n")
        if error:
            err(error)
    return code


def finished(journal: list) -> list:
    return [r for r in journal if "key" in r]


def unfinished(journal: list) -> list:
    """Steps that started and neither finished nor failed, each with the tool calls it has made so far."""
    live: dict = {}
    for r in journal:
        kind = r.get("event")
        if kind == "start":
            live[r["step"]] = {"label": r["label"], "iter": r["iter"], "at": r["at"], "acts": []}
        elif kind == "act" and r["step"] in live:
            live[r["step"]]["acts"].append(r["text"])
        elif kind == "fail":
            live.pop(r["step"], None)
        elif "key" in r:
            live.pop(r["key"], None)
    return list(live.values())


def live_lines(s: dict, running: bool, n: int = 5) -> list:
    """A step in progress: how long, how many tool calls, and the latest few."""
    where = f"[{s['iter']}] " if s.get("iter") else ""
    state = f"running for {_age(s['at'])}" if running else "unfinished"
    acts = s["acts"]
    count = f", {len(acts)} tool call{'s' * (len(acts) != 1)}" if acts else ""
    return [f"  ▸ {where}{s['label']}  {state}{count}"] + [f"      · {lang.short(a, 110)}" for a in acts[-n:]]


def event_line(r: dict) -> Optional[str]:
    """How a journal record reads in `pipette log`, or None if it doesn't show there."""
    where = f"[{r['iter']}] " if r.get("iter") else ""
    if "key" in r:
        return step_line(r)
    if "logged" in r:
        return f"  · iteration {r['logged'].split('@', 1)[1]} done"
    if r.get("event") == "start":
        return f"  ▸ {where}{r['label']}"
    if r.get("event") == "act":
        return f"      · {lang.short(r['text'], 110)}"
    if r.get("event") == "fail":
        return f"  ✗ {where}{r['label']}  failed: {lang.short(r['text'], 160)}"
    if r.get("event") == "thread":
        return f"      · {r['session']} is now session {r['id']}"
    return None


def step_line(s: dict) -> str:
    mark = "✓" if s["ok"] else "✗"
    money = f" ${s['cost']:.4f}" if s.get("cost") else ""
    where = f"[{s['iter']}] " if s.get("iter") else ""
    line = f"  {mark} {where}{s['label']}  {s['dur']}s{money}  → {lang.short(s['text'], 80)}"
    for d in s.get("denied", []):
        line += f"\n      ⚠ denied {lang.short(d, 100)}"
    return line


def follow(run: Run) -> int:
    """Print journal entries as they arrive until the run finishes."""
    meta = run.meta()
    print(f"run {run.id} · {lang.short(meta.get('source') or meta.get('expr'), 200)}", flush=True)
    with open(run.journal_path, "rb") as f:
        while True:
            line = f.readline()
            if line.endswith(b"\n"):
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                text = event_line(rec)
                if text:
                    print(text, flush=True)
                continue
            if line:
                f.seek(-len(line), 1)  # half-written line: read it again once it's complete
            meta, status = run_state(run)
            if status != "running":
                led = Ledger(run.ledger_path).read()
                money = f" · ${led.get('cost', 0):.4f}" if led.get("cost") else ""
                print(f"{status} · {led.get('calls', 0)} calls{money}" + (f" · {meta['error']}" if meta.get("error") else ""))
                return 0
            time.sleep(0.3)


def cmd_log(argv: list) -> int:
    ap = argparse.ArgumentParser(prog="pipette log", description="Show a run's loop history, or its steps.")
    ap.add_argument("run", nargs="?")
    ap.add_argument("-s", "--steps", action="store_true", help="list every step instead")
    ap.add_argument("-f", "--follow", action="store_true", help="print steps and tool calls as they happen, until the run ends")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        run = Run.find(args.run)
    except LookupError as e:
        err(str(e))
        return 2
    if args.follow:
        return follow(run)
    meta, status = run_state(run)
    journal = run.journal()
    live = unfinished(journal)
    if args.json:
        print(json.dumps({"run": run.id, "status": status, "meta": meta, "steps": finished(journal), "unfinished": live},
                         indent=2, ensure_ascii=False))
        return 0
    log = Path(meta["log_path"])
    if not args.steps and log.is_file() and log.read_text().strip():
        print(log.read_text().rstrip())
    else:
        print(f"run {run.id} · {status} · {lang.short(meta.get('source') or meta.get('expr'), 200)}")
        for r in journal:
            if "key" in r or r.get("event") == "fail":
                print(event_line(r))
    for s in live:
        print("\n".join(live_lines(s, status == "running")))
    return 0


def cmd_save(argv: list) -> int:
    ap = argparse.ArgumentParser(prog="pipette save", description="Save a pipeline under a name.")
    ap.add_argument("name")
    ap.add_argument("expr")
    ap.add_argument("-d", "--desc", default="", help="one-line description, shown by `pipette ls`")
    ap.add_argument("--here", action="store_true", help="save in ./.pipette/pipes instead of your config dir")
    args = ap.parse_args(argv)
    cwd = Path.cwd()
    cfg = store.load_config(cwd)
    if not store.PIPE_NAME.fullmatch(args.name):
        err("a pipe name is letters, digits, _ and -, starting with a letter")
        return 2
    if args.name in agents.BUILTINS or args.name in cfg.agents or args.name in SUBCOMMANDS:
        err(f"{args.name!r} is already an agent or command name")
        return 2
    src = Path(args.expr[1:]).read_text() if args.expr.startswith("@") else args.expr
    resolver = make_resolver(cwd, cfg)
    try:
        prepare(src, cwd, cfg, mock=True, resolver=lambda n: None if n == args.name else resolver(n))
    except PipeSyntaxError as e:
        err(str(e))
        return 2
    path = store.save_pipe(args.name, src, cwd, args.here, args.desc)
    print(f"saved {args.name} → {path}")
    return 0


def cmd_ls(argv: list) -> int:
    cwd = Path.cwd()
    cfg = store.load_config(cwd)
    rows = [
        ("claude[:MODEL]", "Claude Code, headless", Spec("claude", "claude")),
        ("codex[:MODEL]", "Codex CLI", Spec("codex", "codex")),
        ("ollama:MODEL", f"Ollama at {os.environ.get('OLLAMA_HOST', 'localhost:11434')}", None),
        ("openai:MODEL", f"OpenAI-compatible at {os.environ.get('OPENAI_BASE_URL', 'api.openai.com')}",
         Spec("openai", "http", key_env="OPENAI_API_KEY")),
        ("py:MOD:FUNC", "Python function (free)", None),
        ("mock[:fail]", "free stand-in that echoes (judges PASS, or FAIL)", None),
    ]
    print("agents")
    for name, desc, spec in rows:
        why = agents.check_available(spec) if spec else None
        print(f"  {name:18} {desc}{'   ✗ ' + why.split(': ', 1)[1] if why else ''}")
    for name in cfg.agents:
        try:
            spec = agents.resolve(name, cfg.agents)
            desc = agents.describe(spec, False)
            why = agents.check_available(spec)
        except UnknownAgent as e:
            desc, why = str(e), None
        print(f"  {name:18} {desc}{'   ✗ ' + why if why else ''}")
    pipes = store.list_pipes(cwd)
    print("\nsaved pipes" + ("" if pipes else "  (none yet: pipette save NAME 'EXPR')"))
    for name, desc, path in pipes:
        print(f"  {name:18} {desc or lang.short(path.read_text(), 60)}")
    print("\nexisting sessions: `pipette sessions` lists the ones you can use as @name")
    if cfg.files:
        print("\nconfig: " + ", ".join(map(str, cfg.files)))
    return 0


def main(argv: Optional[list] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in SUBCOMMANDS:
        cmd, rest = argv[0], argv[1:]
        if cmd == "help":
            print(HELP)
            return 0
        return {"save": cmd_save, "ls": cmd_ls, "runs": cmd_runs, "log": cmd_log, "wait": cmd_wait,
                "resume": cmd_resume, "stop": cmd_stop, "sessions": cmd_sessions}[cmd](rest)
    try:
        return cmd_run(argv)
    except BrokenPipeError:
        return 0


def entry():
    sys.exit(main())
