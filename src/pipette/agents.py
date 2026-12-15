"""Agent adapters. Every agent is text in, text out; adapters differ in how they are called.

Built in:
    claude[:MODEL]     Claude Code headless: claude -p (reports cost and what it is doing)
    codex[:MODEL]      Codex CLI: codex exec
    ollama:MODEL       any model served by Ollama (OpenAI-compatible endpoint on OLLAMA_HOST)
    openai:MODEL       an OpenAI-compatible endpoint: OPENAI_BASE_URL, OPENAI_API_KEY
    py:MODULE:FUNC     a Python function str -> str | bool | (bool, str); free, not counted as a call
    mock[:fail]        echoes its prompt, judges PASS (or FAIL); for trying pipelines at no cost
    @NAME, @agy:ID     an existing Claude Code session (forked) or agy conversation (see sessions.py)

Config agents (config.toml) name one of these with defaults, or wrap any CLI:

    [agents.fixer]                [agents.qwen]                       [agents.gemini]
    use = "claude:sonnet"         url = "http://localhost:8080/v1"    cmd = "gemini -p {prompt}"
    write = true                  model = "qwen3-coder"
    system = "Make minimal fixes."

A `cmd` agent gets the prompt on stdin unless an argument contains {prompt}.
"""
from __future__ import annotations

import difflib
import importlib
import importlib.util
import inspect
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

from . import sessions
from .store import LimitExceeded

BUILTINS = ("claude", "codex", "ollama", "openai", "py", "mock")


class UnknownAgent(Exception):
    exit_code = 2


class AgentError(Exception):
    """An agent call failed. `transient` failures (rate limits, overload, dropped
    connections) are worth retrying; the rest would fail the same way again."""

    exit_code = 4

    def __init__(self, msg: str, transient: bool = False):
        super().__init__(msg)
        self.transient = transient


TRANSIENT_RE = re.compile(
    r"rate.?limit|too many requests|\b(?:408|429|500|502|503|504|529)\b|overloaded|timed? ?out|temporar"
    r"|connection (?:reset|refused|closed|error)|ECONNRESET|network error|stream disconnected|try again",
    re.I,
)
TRANSIENT_HTTP = {408, 409, 425, 429}


def looks_transient(text: str) -> bool:
    return bool(TRANSIENT_RE.search(text or ""))


@dataclass
class Spec:
    name: str
    kind: str  # claude codex http cmd py mock session
    model: Optional[str] = None
    url: Optional[str] = None
    key_env: Optional[str] = None
    argv: list = field(default_factory=list)
    target: Optional[str] = None
    system: Optional[str] = None
    write: bool = False
    run: bool = False
    args: list = field(default_factory=list)
    write_args: list = field(default_factory=list)  # cmd agents: added for !
    run_args: list = field(default_factory=list)  # cmd agents: added for !! (default: write_args)
    timeout: Optional[float] = None
    retry: bool = False  # cmd agents: treat every failure as transient
    price: Optional[tuple] = None  # http agents: ($ per 1M input tokens, $ per 1M output tokens)
    session: Optional[sessions.Session] = None  # session agents: the session to fork or continue

    @property
    def counted(self) -> bool:
        """Whether a call costs budget. Python functions and mocks are free."""
        return self.kind not in ("py", "mock")


@dataclass
class Out:
    text: str
    cost: float = 0.0
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- resolution


def resolve(name: str, cfg_agents: dict, _seen: tuple = ()) -> Spec:
    if name.startswith("@"):
        try:
            return Spec(name, "session", session=sessions.find(name))
        except sessions.SessionNotFound as e:
            raise UnknownAgent(str(e)) from None
    base, _, variant = name.partition(":")
    variant = variant or None
    if base in cfg_agents:
        if base in _seen:
            raise UnknownAgent(f"agent {base!r} is defined in terms of itself")
        c = cfg_agents[base]
        if "use" in c:
            spec = resolve(c["use"], cfg_agents, _seen + (base,))
            if variant:
                spec.model = variant
        elif "url" in c:
            spec = Spec(name, "http", model=variant or c.get("model"), url=c["url"], key_env=c.get("key_env"))
        elif "cmd" in c:
            spec = Spec(name, "cmd", argv=shlex.split(c["cmd"]) if isinstance(c["cmd"], str) else list(c["cmd"]))
        elif "py" in c:
            spec = Spec(name, "py", target=c["py"])
        else:
            raise UnknownAgent(f"agent {base!r} in config needs one of: use, url, cmd, py")
        spec = replace(spec, name=name)
        if "system" in c:
            spec.system = c["system"]
        if "write" in c:
            spec.write = bool(c["write"])
        if "run" in c:
            spec.run = bool(c["run"])
        if "args" in c:
            spec.args = list(spec.args) + list(c["args"])
        if "write_args" in c:
            spec.write_args = list(c["write_args"])
        if "run_args" in c:
            spec.run_args = list(c["run_args"])
        if "timeout" in c:
            spec.timeout = float(c["timeout"])
        if "retry" in c:
            spec.retry = bool(c["retry"])
        if "price" in c:
            spec.price = tuple(float(x) for x in c["price"])
        return spec

    if base == "claude":
        return Spec(name, "claude", model=variant)
    if base == "codex":
        return Spec(name, "codex", model=variant)
    if base == "mock":
        return Spec(name, "mock", model=variant)
    if base in ("ollama", "openai", "py") and not variant:
        example = {"ollama": "ollama:llama3.2", "openai": "openai:gpt-4.1-mini", "py": "py:mymodule:func"}[base]
        raise UnknownAgent(f"{base} needs a {'function' if base == 'py' else 'model'}, e.g. {example}")
    if base == "ollama":
        host = os.environ.get("OLLAMA_HOST", "localhost:11434")
        host = host if "://" in host else "http://" + host
        return Spec(name, "http", model=variant, url=host.rstrip("/") + "/v1")
    if base == "openai":
        url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        return Spec(name, "http", model=variant, url=url, key_env="OPENAI_API_KEY")
    if base == "py":
        return Spec(name, "py", target=variant)

    known = list(BUILTINS) + list(cfg_agents)
    near = difflib.get_close_matches(base, known, n=1)
    hint = f"; did you mean {near[0]!r}?" if near else ""
    raise UnknownAgent(f"unknown agent or saved pipe {name!r}{hint} (`pipette ls` lists them)")


def check_available(spec: Spec) -> Optional[str]:
    """A reason this agent cannot run here, or None. Cheap: no network, no imports."""
    exe = {"claude": "claude", "codex": "codex"}.get(spec.kind) or (spec.argv[0] if spec.kind == "cmd" else None)
    if spec.kind == "session":
        exe = spec.session.cli
    if exe and not shutil.which(exe):
        return f"{spec.name}: `{exe}` is not on PATH"
    if spec.kind == "http" and spec.key_env and not os.environ.get(spec.key_env):
        return f"{spec.name}: set {spec.key_env}"
    if spec.kind == "py":
        mod, _ = _split_target(spec.target)
        if _is_path(mod) and not Path(mod).expanduser().is_file():
            return f"{spec.name}: no file {mod}"
    return None


def permission_args(spec: Spec, write: bool, run: bool) -> list:
    """The flags that turn `!` (edit files) and `!!` (edit files and run commands) into permissions."""
    run = run or spec.run
    write = write or spec.write or run
    if spec.kind == "session" and spec.session.cli == "agy":
        return ["--dangerously-skip-permissions"] if run else ["--mode", "accept-edits"] if write else []
    if spec.kind in ("claude", "session"):
        # Headless Claude Code denies whatever would prompt, and acceptEdits still prompts for most commands.
        return (["--permission-mode", "acceptEdits"] if write else []) + (["--allowedTools", "Bash"] if run else [])
    if spec.kind == "codex":  # --full-auto already runs commands, inside codex's own sandbox
        return ["--full-auto"] if write else []
    if spec.kind == "cmd":
        return (run and spec.run_args) or (spec.write_args if write else [])
    return []


def describe(spec: Spec, write: bool, run: bool = False) -> str:
    """What will actually run, for `pipette -n`."""
    perms = permission_args(spec, write, run)
    flags = " " + shlex.join(perms) if perms else ""
    if spec.kind == "claude":
        s = "claude -p" + (f" --model {spec.model}" if spec.model else "") + flags
    elif spec.kind == "codex":
        s = "codex exec" + (f" -m {spec.model}" if spec.model else "") + flags + " -"
    elif spec.kind == "http":
        s = f"POST {spec.url}/chat/completions  model={spec.model}"
    elif spec.kind == "cmd":
        s = shlex.join(spec.argv) + flags
    elif spec.kind == "py":
        s = f"python {spec.target}  (free)"
    elif spec.kind == "session":
        se = spec.session
        title = f'"{se.title}" ' if se.title else ""
        where = f", in {se.cwd}" if se.cwd else ""
        if se.cli == "agy":
            return f"$ agy -p --conversation {se.id}{flags}  (continues {title}itself: agy cannot fork)"
        return (f"$ claude -p --resume {se.id[:8]}… --fork-session{flags}  "
                f"(forks the {'open' if se.open else 'saved'} session {title.strip()}{where}; "
                "later calls in the run continue the fork)")
    else:
        s = "mock: no model is called"
    if spec.args and spec.kind in ("claude", "codex", "cmd"):
        s += " " + shlex.join(spec.args)
    return "$ " + s


# --------------------------------------------------------------------------- calling

Runner = Callable[..., tuple]  # (argv, stdin, on_line=None) -> (returncode, stdout, stderr)


def _tail(s: str, n: int = 1500) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else "…" + s[-n:]


def call(spec: Spec, prompt: str, *, perms: list, run: Runner, remaining_cost: Optional[float] = None,
         timeout: Optional[float] = None, note: Callable = lambda activity: None,
         thread: Optional[str] = None, fork_title: str = "") -> Out:
    """Call an agent. `perms` are its permission_args; `note` hears what it is doing, if it says.
    A session agent continues `thread` (a fork made earlier in this run) or, with none, forks
    the session; the fork's id comes back as meta["thread"]."""
    if spec.system and spec.kind not in ("claude", "http"):
        prompt = f"{spec.system}\n\n{prompt}"
    if spec.kind == "claude":
        return _claude(spec, prompt, perms, run, remaining_cost, note)
    if spec.kind == "session" and spec.session.cli == "agy":
        return _agy_session(spec, prompt, perms, run)
    if spec.kind == "session":
        resume = ["--resume", thread] if thread else ["--resume", spec.session.id, "--fork-session"]
        if not thread and fork_title:
            resume += ["--name", fork_title]
        return _claude(spec, prompt, perms, run, remaining_cost, note, resume)
    if spec.kind == "codex":
        return _codex(spec, prompt, perms, run)
    if spec.kind == "http":
        return _http(spec, prompt, spec.timeout or timeout)
    if spec.kind == "cmd":
        return _cmd(spec, prompt, perms, run)
    if spec.kind == "mock":
        return _mock(spec, prompt)
    raise AgentError(f"{spec.name}: cannot be called as a model")


# The input field that best says what a tool call is about, most telling first.
TOOL_SUBJECT = ("command", "file_path", "notebook_path", "pattern", "url", "query", "description", "skill", "path")


def tool_label(name: str, inp) -> str:
    """One line for a tool call: `Bash: python3 calc.py`, `Edit: src/app.py`."""
    inp = inp if isinstance(inp, dict) else {}
    subject = next((str(inp[k]) for k in TOOL_SUBJECT if inp.get(k)), "")
    cwd = os.getcwd() + os.sep
    subject = " ".join(subject.removeprefix(cwd).split())
    if len(subject) > 160:
        subject = subject[:159] + "…"
    return f"{name}: {subject}" if subject else name


def _claude(spec: Spec, prompt: str, perms: list, run: Runner, remaining_cost: Optional[float], note: Callable,
            resume: Optional[list] = None) -> Out:
    # stream-json (which needs --verbose) is one JSON event per line; the last is the result
    argv = ["claude", "-p", "--output-format", "stream-json", "--verbose"] + (resume or ["--no-session-persistence"])
    if spec.model:
        argv += ["--model", spec.model]
    argv += perms
    if remaining_cost is not None:
        argv += ["--max-budget-usd", f"{max(remaining_cost, 0.01):.2f}"]
    if spec.system:
        argv += ["--append-system-prompt", spec.system]
    argv += spec.args
    results, plain = [], []

    def on_line(line: str):
        try:
            ev = json.loads(line)
        except ValueError:
            ev = None
        if not isinstance(ev, dict):
            plain.append(line)
        elif ev.get("type") == "result":
            results.append(ev)
        elif ev.get("type") == "assistant":
            for block in (ev.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    note(tool_label(block.get("name", "tool"), block.get("input")))

    rc, _, err = run(argv, prompt, on_line=on_line)
    if not results:  # the CLI died or never reached the API
        why = _tail(err or "".join(plain)) or "no result"
        raise AgentError(f"{spec.name} exited {rc} without a result: {why}", transient=True)
    d = results[-1]
    cost = float(d.get("total_cost_usd") or 0)
    if d.get("is_error") or d.get("subtype", "success") != "success":
        why = str(d.get("result") or d.get("subtype") or "error")
        if "budget" in str(d.get("subtype", "")):
            raise LimitExceeded(f"{spec.name} stopped at the cost limit")
        status = d.get("api_error_status")
        transient = (isinstance(status, int) and (status in TRANSIENT_HTTP or status >= 500)) or looks_transient(why)
        raise AgentError(f"{spec.name}: {_tail(why)}", transient=transient)
    denied = [tool_label(x.get("tool_name", "tool"), x.get("tool_input")) for x in d.get("permission_denials") or []]
    meta = {"denied": list(dict.fromkeys(denied))}
    if resume and d.get("session_id"):
        meta["thread"] = d["session_id"]
    return Out(str(d.get("result", "")), cost, meta)


def _agy_session(spec: Spec, prompt: str, perms: list, run: Runner) -> Out:
    argv = ["agy", "-p", prompt, "--conversation", spec.session.id, "--output-format", "json"] + perms
    rc, out, err = run(argv, "")
    try:
        d = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
    except ValueError:
        d = {}
    if rc != 0 or not isinstance(d, dict) or str(d.get("status", "")).upper() != "SUCCESS":
        why = (d.get("error") or d.get("response") or "") if isinstance(d, dict) else ""
        why = _tail(str(why) or err or out) or f"exited {rc}"
        raise AgentError(f"{spec.name}: {why}", transient=looks_transient(why))
    return Out(str(d.get("response", "")).strip(), 0.0, {"thread": d.get("conversation_id") or spec.session.id})


def denial_hint(denied: list, write: bool, run: bool) -> str:
    """Which marker would have allowed these calls, if one would."""
    tools = {d.split(":", 1)[0] for d in denied}
    if "Bash" in tools and not run:
        return "`!!` after the agent's name lets it run commands"
    if tools & {"Edit", "Write", "NotebookEdit"} and not write:
        return "`!` after the agent's name lets it edit files"
    return ""


def _codex(spec: Spec, prompt: str, perms: list, run: Runner) -> Out:
    fd, last = tempfile.mkstemp(prefix="pipette-codex-", suffix=".txt")
    os.close(fd)
    try:
        argv = ["codex", "exec", "--skip-git-repo-check", "--output-last-message", last]
        if spec.model:
            argv += ["-m", spec.model]
        argv += perms + spec.args + ["-"]
        rc, out, err = run(argv, prompt)
        if rc != 0:
            raise AgentError(f"{spec.name} exited {rc}: {_tail(err or out)}", transient=looks_transient(err + out))
        text = Path(last).read_text().strip()
        return Out(text or out.strip())
    finally:
        Path(last).unlink(missing_ok=True)


THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.S)


def _http(spec: Spec, prompt: str, timeout: Optional[float]) -> Out:
    messages = ([{"role": "system", "content": spec.system}] if spec.system else []) + [
        {"role": "user", "content": prompt}
    ]
    body = json.dumps({"model": spec.model, "messages": messages}).encode()
    headers = {"Content-Type": "application/json"}
    if spec.key_env and os.environ.get(spec.key_env):
        headers["Authorization"] = f"Bearer {os.environ[spec.key_env]}"
    url = spec.url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout or 900) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        transient = e.code in TRANSIENT_HTTP or e.code >= 500
        detail = _tail(e.read().decode(errors="replace"), 400)
        raise AgentError(f"{spec.name}: HTTP {e.code} from {url}: {detail}", transient=transient) from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise AgentError(f"{spec.name}: cannot reach {url}: {getattr(e, 'reason', e)}", transient=True) from None
    try:
        text = d["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise AgentError(f"{spec.name}: unexpected response: {_tail(json.dumps(d), 400)}") from None
    usage = d.get("usage") or {}
    cost = 0.0
    if spec.price:
        cost = (usage.get("prompt_tokens", 0) * spec.price[0] + usage.get("completion_tokens", 0) * spec.price[1]) / 1e6
    return Out(THINK_RE.sub("", text), cost, {"usage": usage})


def _cmd(spec: Spec, prompt: str, perms: list, run: Runner) -> Out:
    argv = spec.argv + perms + spec.args
    if any("{prompt}" in a for a in argv):
        argv, stdin = [a.replace("{prompt}", prompt) for a in argv], ""
    else:
        stdin = prompt
    rc, out, err = run(argv, stdin)
    if rc != 0:
        raise AgentError(f"{spec.name} exited {rc}: {_tail(err or out)}", transient=spec.retry)
    return Out(out.strip())


def _mock(spec: Spec, prompt: str) -> Out:
    lines = [ln for ln in prompt.strip().splitlines() if ln.strip()]
    text = f"[{spec.name}] {lines[0][:100] if lines else '(empty prompt)'}"
    if "VERDICT: PASS" in prompt:  # asked to judge
        text += "\nVERDICT: " + ("FAIL" if spec.model == "fail" else "PASS")
    return Out(text)


# --------------------------------------------------------------------------- python steps


def _split_target(target: str) -> tuple:
    if ":" in target:
        mod, fn = target.rsplit(":", 1)
    else:
        mod, _, fn = target.rpartition(".")
    return mod, fn


def _is_path(mod: str) -> bool:
    return mod.endswith(".py") or "/" in mod


_PY_CACHE: dict = {}


def load_py(target: str) -> Callable:
    if target in _PY_CACHE:
        return _PY_CACHE[target]
    mod_name, fn_name = _split_target(target)
    if not mod_name or not fn_name:
        raise AgentError(f"py:{target}: write py:module:function or py:path/to/file.py:function")
    if _is_path(mod_name):
        path = Path(mod_name).expanduser().resolve()
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if not spec or not spec.loader:
            raise AgentError(f"py:{target}: cannot load {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    else:
        if os.getcwd() not in sys.path:
            sys.path.insert(0, os.getcwd())
        mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name, None)
    if not callable(fn):
        raise AgentError(f"py:{target}: {fn_name} is not a function in {mod_name}")
    _PY_CACHE[target] = fn
    return fn


def call_py(spec: Spec, text: str, prompt: Optional[str]):
    fn = load_py(spec.target)
    if prompt is not None:
        try:
            n_params = len(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            n_params = 2
        if n_params >= 2:
            return fn(text, prompt)
    return fn(text)
