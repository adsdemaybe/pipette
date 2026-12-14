"""Everything pipette keeps on disk: config, saved pipes, runs, journals and budget ledgers.

    ~/.config/pipette/config.toml          agents and default limits   (./.pipette/config.toml overrides)
    ~/.config/pipette/pipes/NAME.pipe      saved pipes                 (./.pipette/pipes/ is searched first)
    ~/.local/state/pipette/runs/ID/        one directory per run:
        meta.json      the canonical expression, input, cwd, limits and status
        journal.jsonl  every finished step (the resume cache), every logged loop iteration, and
                       events saying what unfinished steps are doing
        ledger.json    calls and dollars spent, with the limits (shared with nested pipettes)
        log.md         the loop history that {log} reads, unless --log names another file
        STOP           created by `pipette stop`; loops halt before their next step

PIPETTE_HOME moves both trees under one directory (handy for tests).
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import secrets
import shutil
import threading
import time
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


class LimitExceeded(Exception):
    exit_code = 3


# --------------------------------------------------------------------------- locations


def config_dir() -> Path:
    if os.environ.get("PIPETTE_HOME"):
        return Path(os.environ["PIPETTE_HOME"])
    return Path(os.environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser() / "pipette"


def state_dir() -> Path:
    if os.environ.get("PIPETTE_HOME"):
        return Path(os.environ["PIPETTE_HOME"]) / "state"
    return Path(os.environ.get("XDG_STATE_HOME") or "~/.local/state").expanduser() / "pipette"


def runs_dir() -> Path:
    return state_dir() / "runs"


# --------------------------------------------------------------------------- config


@dataclass
class Config:
    agents: dict = field(default_factory=dict)
    limits: dict = field(default_factory=dict)
    files: list = field(default_factory=list)


def load_config(cwd: Path) -> Config:
    cfg = Config()
    for path in (config_dir() / "config.toml", cwd / ".pipette" / "config.toml"):
        if not path.is_file():
            continue
        try:
            data = tomllib.loads(path.read_text())
        except tomllib.TOMLDecodeError as e:
            raise ValueError(f"{path}: {e}") from None
        cfg.agents.update(data.get("agents", {}))
        cfg.limits.update(data.get("limits", {}))
        cfg.files.append(path)
    return cfg


# --------------------------------------------------------------------------- saved pipes

PIPE_NAME = re.compile(r"[A-Za-z_][\w-]*")


def pipe_dirs(cwd: Path) -> list:
    return [cwd / ".pipette" / "pipes", config_dir() / "pipes"]


def find_pipe(name: str, cwd: Path) -> Optional[Path]:
    for d in pipe_dirs(cwd):
        p = d / f"{name}.pipe"
        if p.is_file():
            return p
    return None


def save_pipe(name: str, src: str, cwd: Path, here: bool, desc: str = "") -> Path:
    d = pipe_dirs(cwd)[0 if here else 1]
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}.pipe"
    header = f"# {desc}\n" if desc else ""
    path.write_text(header + src.strip() + "\n")
    return path


def list_pipes(cwd: Path) -> list:
    seen, out = set(), []
    for d in pipe_dirs(cwd):
        for p in sorted(d.glob("*.pipe")) if d.is_dir() else []:
            if p.stem in seen:
                continue
            seen.add(p.stem)
            first = p.read_text().lstrip().splitlines()[:1]
            desc = first[0][1:].strip() if first and first[0].startswith("#") else ""
            out.append((p.stem, desc, p))
    return out


# --------------------------------------------------------------------------- ledgers and budget


@contextmanager
def _locked_json(path: Path):
    with open(path, "r+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        data = json.load(f)
        yield data
        f.seek(0)
        f.truncate()
        json.dump(data, f)
        f.flush()


class Ledger:
    """Calls and dollars spent, plus their limits, in a JSON file that any process can lock."""

    def __init__(self, path: Path):
        self.path = Path(path)

    @classmethod
    def create(cls, path: Path, max_calls: Optional[int], max_cost: Optional[float]) -> "Ledger":
        path.write_text(json.dumps({"calls": 0, "cost": 0.0, "max_calls": max_calls, "max_cost": max_cost}))
        return cls(path)

    def read(self) -> dict:
        try:
            with open(self.path) as f:
                fcntl.flock(f, fcntl.LOCK_SH)  # a writer truncates first; never read it half-written
                return json.load(f)
        except (OSError, ValueError):
            return {"calls": 0, "cost": 0.0, "max_calls": None, "max_cost": None}

    def set_limits(self, max_calls=None, max_cost=None):
        with _locked_json(self.path) as d:
            if max_calls is not None:
                d["max_calls"] = max_calls
            if max_cost is not None:
                d["max_cost"] = max_cost


class Budget:
    """Debits this run's ledger and the ledgers of every pipette above it (PIPETTE_LEDGERS)."""

    def __init__(self, own: Ledger, parents: list):
        self.own = own
        self.ledgers = [own] + [Ledger(p) for p in parents if Path(p).is_file()]

    def reserve(self):
        """Count one agent call, or refuse it if any ledger is out of calls or dollars."""
        for led in self.ledgers:
            with _locked_json(led.path) as d:
                if d["max_calls"] is not None and d["calls"] >= d["max_calls"]:
                    who = "this run" if led is self.own else "a parent pipette"
                    raise LimitExceeded(f"call limit reached ({d['calls']}/{d['max_calls']} for {who})")
                if d["max_cost"] is not None and d["cost"] >= d["max_cost"]:
                    who = "this run" if led is self.own else "a parent pipette"
                    raise LimitExceeded(f"cost limit reached (${d['cost']:.2f}/${d['max_cost']:.2f} for {who})")
        for led in self.ledgers:
            with _locked_json(led.path) as d:
                d["calls"] += 1

    def charge(self, cost: float):
        if not cost:
            return
        for led in self.ledgers:
            with _locked_json(led.path) as d:
                d["cost"] = round(d["cost"] + cost, 6)

    def remaining_cost(self) -> Optional[float]:
        left = [d["max_cost"] - d["cost"] for d in map(Ledger.read, self.ledgers) if d.get("max_cost") is not None]
        return min(left) if left else None

    def totals(self) -> dict:
        return self.own.read()


# --------------------------------------------------------------------------- runs


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


class Run:
    def __init__(self, path: Path):
        self.dir = Path(path)
        self.id = self.dir.name
        self._lock = threading.Lock()

    meta_path = property(lambda self: self.dir / "meta.json")
    journal_path = property(lambda self: self.dir / "journal.jsonl")
    ledger_path = property(lambda self: self.dir / "ledger.json")
    stop_path = property(lambda self: self.dir / "STOP")

    @classmethod
    def create(cls, meta: dict) -> "Run":
        root = runs_dir()
        root.mkdir(parents=True, exist_ok=True)
        run = cls(root / new_run_id())
        run.dir.mkdir()
        meta = {"id": run.id, "started": time.time(), "status": "running", **meta}
        if not meta.get("log_path"):
            meta["log_path"] = str(run.dir / "log.md")
        run._write_meta(meta)
        run.journal_path.touch()
        return run

    @classmethod
    def find(cls, ref: Optional[str] = None) -> "Run":
        root = runs_dir()
        ids = sorted((p.name for p in root.iterdir() if (p / "meta.json").is_file()), reverse=True) if root.is_dir() else []
        if not ids:
            raise LookupError("no runs yet")
        if not ref or ref == "last":
            return cls(root / ids[0])
        hits = [i for i in ids if i == ref] or [i for i in ids if i.startswith(ref) or i.endswith(ref)]
        if len(hits) != 1:
            raise LookupError(f"no run matches {ref!r}" if not hits else f"{ref!r} matches {len(hits)} runs")
        return cls(root / hits[0])

    @staticmethod
    def all() -> list:
        root = runs_dir()
        if not root.is_dir():
            return []
        return [Run(p) for p in sorted(root.iterdir(), reverse=True) if (p / "meta.json").is_file()]

    def meta(self) -> dict:
        return json.loads(self.meta_path.read_text())

    def _write_meta(self, m: dict):
        """Replace meta.json in one step: `pipette wait` and `log` read it while the run writes it."""
        tmp = self.dir / "meta.json.tmp"
        tmp.write_text(json.dumps(m, indent=2))
        os.replace(tmp, self.meta_path)

    @contextmanager
    def _editing_meta(self):
        """Read, change and write meta.json while no other thread or process can."""
        with self._lock:
            fd = os.open(self.dir, os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                m = self.meta()
                yield m
                self._write_meta(m)
            finally:
                os.close(fd)

    def update(self, **kw):
        with self._editing_meta() as m:
            m.update(kw)

    def launched(self, pid: int):
        """Record a background worker's pid, unless it has already recorded it or finished."""
        with self._editing_meta() as m:
            if m.get("status") == "running" and not m.get("pid"):
                m["pid"] = pid

    def append(self, rec: dict):
        line = json.dumps(rec, ensure_ascii=False)
        with self._lock, open(self.journal_path, "a") as f:
            f.write(line + "\n")
            f.flush()

    def journal(self) -> list:
        out = []
        for line in self.journal_path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass  # a line torn by a crash is just a step to redo
        return out

    def stop_requested(self) -> bool:
        return self.stop_path.exists()

    def remove(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
