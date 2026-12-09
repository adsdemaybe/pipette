"""Agent adapters. Every agent is text in, text out; adapters differ in how they are called.

Built in:
    claude[:MODEL]     Claude Code headless: claude -p --output-format json (reports cost)
    codex[:MODEL]      Codex CLI: codex exec
    ollama:MODEL       any model served by Ollama (OpenAI-compatible endpoint on OLLAMA_HOST)
    openai:MODEL       an OpenAI-compatible endpoint: OPENAI_BASE_URL, OPENAI_API_KEY
    py:MODULE:FUNC     a Python function str -> str | bool | (bool, str); free, not counted as a call
    mock[:fail]        echoes its prompt, judges PASS (or FAIL); for trying pipelines at no cost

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
    kind: str  # claude codex http cmd py mock
    model: Optional[str] = None
    url: Optional[str] = None
    key_env: Optional[str] = None
    argv: list = field(default_factory=list)
    target: Optional[str] = None
    system: Optional[str] = None
    write: bool = False
    args: list = field(default_factory=list)
    write_args: list = field(default_factory=list)
    timeout: Optional[float] = None
    retry: bool = False  # cmd agents: treat every failure as transient
    price: Optional[tuple] = None  # http agents: ($ per 1M input tokens, $ per 1M output tokens)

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
        if "args" in c:
            spec.args = list(spec.args) + list(c["args"])
        if "write_args" in c:
            spec.write_args = list(c["write_args"])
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
    if exe and not shutil.which(exe):
        return f"{spec.name}: `{exe}` is not on PATH"
    if spec.kind == "http" and spec.key_env and not os.environ.get(spec.key_env):
        return f"{spec.name}: set {spec.key_env}"
    if spec.kind == "py":
        mod, _ = _split_target(spec.target)
        if _is_path(mod) and not Path(mod).expanduser().is_file():
            return f"{spec.name}: no file {mod}"
    return None


def describe(spec: Spec, write: bool) -> str:
    """What will actually run, for `pipette -n`."""
    w = write or spec.write
    if spec.kind == "claude":
        s = "claude -p --output-format json"
        s += f" --model {spec.model}" if spec.model else ""
        s += " --permission-mode acceptEdits" if w else ""
    elif spec.kind == "codex":
        s = "codex exec" + (f" -m {spec.model}" if spec.model else "") + (" --full-auto" if w else "") + " -"
    elif spec.kind == "http":
        s = f"POST {spec.url}/chat/completions  model={spec.model}"
    elif spec.kind == "cmd":
        s = shlex.join(spec.argv + (spec.write_args if w else []))
    elif spec.kind == "py":
        s = f"python {spec.target}  (free)"
    else:
        s = "mock: no model is called"
    if spec.args and spec.kind in ("claude", "codex", "cmd"):
        s += " " + shlex.join(spec.args)
    return "$ " + s


# --------------------------------------------------------------------------- calling

Runner = Callable[..., tuple]  # (argv, stdin, timeout=None) -> (returncode, stdout, stderr)


def _tail(s: str, n: int = 1500) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else "…" + s[-n:]


def call(spec: Spec, prompt: str, *, write: bool, run: Runner, remaining_cost: Optional[float] = None,
         timeout: Optional[float] = None) -> Out:
    w = write or spec.write
    if spec.system and spec.kind not in ("claude", "http"):
        prompt = f"{spec.system}\n\n{prompt}"
    if spec.kind == "claude":
        return _claude(spec, prompt, w, run, remaining_cost)
    if spec.kind == "codex":
        return _codex(spec, prompt, w, run)
    if spec.kind == "http":
        return _http(spec, prompt, spec.timeout or timeout)
    if spec.kind == "cmd":
        return _cmd(spec, prompt, w, run)
    if spec.kind == "mock":
        return _mock(spec, prompt)
    raise AgentError(f"{spec.name}: cannot be called as a model")


def _claude(spec: Spec, prompt: str, write: bool, run: Runner, remaining_cost: Optional[float]) -> Out:
    argv = ["claude", "-p", "--output-format", "json", "--no-session-persistence"]
    if spec.model:
        argv += ["--model", spec.model]
    if write:
        argv += ["--permission-mode", "acceptEdits"]
    if remaining_cost is not None:
        argv += ["--max-budget-usd", f"{max(remaining_cost, 0.01):.2f}"]
    if spec.system:
        argv += ["--append-system-prompt", spec.system]
    argv += spec.args
    rc, out, err = run(argv, prompt)
    try:
        d = json.loads(out)
    except ValueError:
        if rc != 0:  # no JSON at all: the CLI died or never reached the API
            raise AgentError(f"{spec.name} exited {rc}: {_tail(err or out)}", transient=True) from None
        return Out(out.strip())
    cost = float(d.get("total_cost_usd") or 0)
    if d.get("is_error") or d.get("subtype", "success") != "success":
        why = str(d.get("result") or d.get("subtype") or "error")
        if "budget" in str(d.get("subtype", "")):
            raise LimitExceeded(f"{spec.name} stopped at the cost limit")
        status = d.get("api_error_status")
        transient = (isinstance(status, int) and (status in TRANSIENT_HTTP or status >= 500)) or looks_transient(why)
        raise AgentError(f"{spec.name}: {_tail(why)}", transient=transient)
    return Out(str(d.get("result", "")), cost, {"session": d.get("session_id"), "turns": d.get("num_turns")})


def _codex(spec: Spec, prompt: str, write: bool, run: Runner) -> Out:
    fd, last = tempfile.mkstemp(prefix="pipette-codex-", suffix=".txt")
    os.close(fd)
    try:
        argv = ["codex", "exec", "--skip-git-repo-check", "--output-last-message", last]
        if spec.model:
            argv += ["-m", spec.model]
        if write:
            argv += ["--full-auto"]
        argv += spec.args + ["-"]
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


def _cmd(spec: Spec, prompt: str, write: bool, run: Runner) -> Out:
    argv = spec.argv + (spec.write_args if write else []) + spec.args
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
