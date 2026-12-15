"""Existing agent sessions as pipeline steps: `@name`.

`@auth "why did you drop the retry?"` asks the Claude Code session titled "auth". The
first call in a run forks the session (`claude -p --resume ID --fork-session`): the fork
knows everything the session knew, and the session itself is never touched, even while it
is open. Later calls to `@auth` in the same run continue that fork, so in a loop it
remembers the earlier rounds. The fork works in the session's own folder.

`@agy:ID` continues an Antigravity conversation. agy cannot fork, so this adds turns to
the real conversation; the `agy:` prefix is how you opt in to that.

Where sessions come from:
    claude agents --json --all      open sessions, interactive and background
    ~/.claude/projects/*/*.jsonl    saved transcripts; a title is the latest custom-title,
                                    agent-name or ai-title record, and the folder is `cwd`
    agy conversations list          Antigravity conversations
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

FORK_MARK = " (pipette fork)"  # forks are titled "<title> (pipette fork)" and never matched or listed
SCAN = 300  # most recent transcripts read for titles
TAIL = 256 * 1024  # bytes read from the end of each transcript
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
TITLE_KEYS = (("custom-title", "customTitle"), ("agent-name", "agentName"), ("ai-title", "aiTitle"))


class SessionNotFound(Exception):
    exit_code = 2


@dataclass
class Session:
    cli: str  # claude | agy
    id: str  # the id the CLI resumes
    title: str = ""
    cwd: Optional[str] = None
    open: bool = False  # running now (interactive or background)
    short: str = ""  # background id, for claude sessions started with --bg
    at: float = 0.0  # last activity, epoch seconds
    prompt: str = ""  # the last prompt typed into it: a description when it has no title

    @property
    def ref(self) -> str:
        """How to write this session in a pipeline."""
        prefix = "@agy:" if self.cli == "agy" else "@"
        name = self.title if self.cli == "claude" and self.title else self.id
        return prefix + (name if re.fullmatch(r"[\w.\-~/]+", name) else json.dumps(name))


def claude_home() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")


def _run(argv: list, timeout: float = 15) -> Optional[str]:
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


CWD_RE = re.compile(r'"(?:cwd|relocatedCwd)":\s*"((?:[^"\\]|\\.)*)"')
KIND_RE = re.compile(r'^\{\s*"type":\s*"(custom-title|agent-name|ai-title|last-prompt)"')


def _tail(path: Path) -> list:
    """The last TAIL bytes of a transcript, as whole lines."""
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - TAIL))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []
    return lines[1:] if size > TAIL else lines  # the first line was cut


def _from_transcript(path: Path) -> Session:
    s = Session("claude", path.stem)
    try:
        s.at = path.stat().st_mtime
    except OSError:
        pass
    titles: dict = {}
    for line in _tail(path):
        k = KIND_RE.match(line)
        if k:
            try:
                rec = json.loads(line)
            except ValueError:
                rec = {}
            if k.group(1) == "last-prompt":
                s.prompt = str(rec.get("lastPrompt") or "") or s.prompt
            else:
                key = dict(TITLE_KEYS)[k.group(1)]
                titles[k.group(1)] = str(rec.get(key) or "") or titles.get(k.group(1), "")
        m = CWD_RE.search(line)
        if m:
            try:
                s.cwd = json.loads(f'"{m.group(1)}"')
            except ValueError:
                pass
    s.title = next((titles[k] for k, _ in TITLE_KEYS if titles.get(k)), "")
    return s


def transcripts(limit: int = SCAN) -> list:
    root = claude_home() / "projects"
    try:
        files = [p for p in root.glob("*/*.jsonl") if UUID_RE.match(p.stem)]
    except OSError:
        return []
    files.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    return files[:limit]


def transcript_path(session_id: str) -> Optional[Path]:
    root = claude_home() / "projects"
    hits = list(root.glob(f"*/{session_id}.jsonl")) if UUID_RE.match(session_id) else []
    return hits[0] if hits else None


def claude_open() -> list:
    out = _run(["claude", "agents", "--json", "--all"])
    try:
        rows = json.loads(out) if out else []
    except ValueError:
        rows = []
    sessions = []
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict) or not r.get("sessionId"):
            continue
        state = r.get("state") or r.get("status") or ""
        sessions.append(Session(
            "claude", r["sessionId"], r.get("name") or "", r.get("cwd"),
            open=r.get("kind") == "interactive" or state not in ("done", "stopped", "exited"),
            short=r.get("id") or "", at=(r.get("startedAt") or 0) / 1000,
        ))
    return sessions


def claude_sessions(limit: int = SCAN) -> list:
    """Open sessions first, then saved ones, newest first; one entry per session id."""
    by_id: dict = {}
    for s in claude_open():
        by_id[s.id] = s
    for path in transcripts(limit):
        t = _from_transcript(path)
        s = by_id.get(t.id)
        if s is None:
            by_id[t.id] = t
            continue
        s.title = s.title or t.title
        s.cwd = s.cwd or t.cwd
        s.prompt = t.prompt
        s.at = max(s.at, t.at)
    found = [s for s in by_id.values() if not s.title.endswith(FORK_MARK)]
    return sorted(found, key=lambda s: (not s.open, -s.at))


AGY_ROW = re.compile(r"^([0-9a-f]{8}-[0-9a-f-]{27})\s+\S+\s+\S+\s+(\d{4}-\d\d-\d\d \d\d:\d\d)\s+(\S+)\s+(.*)$")


def agy_sessions() -> list:
    out = _run(["agy", "conversations", "list", "--limit", "0", "--sort", "age"])
    found = []
    for line in (out or "").splitlines():
        m = AGY_ROW.match(line.strip())
        if not m:
            continue
        cid, when, status, title = m.groups()
        try:
            at = time.mktime(time.strptime(when, "%Y-%m-%d %H:%M"))
        except ValueError:
            at = 0.0
        title = "" if title.strip() == "(untitled)" else title.strip()
        found.append(Session("agy", cid, title, None, open=status not in ("idle", ""), at=at))
    return sorted(found, key=lambda s: -s.at)


def split_ref(ref: str) -> tuple:
    """`@agy:ID` -> ("agy", "ID"); `@auth` -> ("claude", "auth")."""
    ref = ref.removeprefix("@")
    if ref.startswith("agy:"):
        return "agy", ref[4:]
    return "claude", ref


_FOUND: dict = {}


def find(ref: str) -> Session:
    """The session a pipeline's `@ref` names: an exact id, an id prefix (6+ characters),
    an exact title, or a title fragment that only one session has. Case is ignored."""
    key = (str(claude_home()), ref)
    if key in _FOUND:
        return _FOUND[key]
    cli, name = split_ref(ref)
    if not name:
        raise SessionNotFound(f"{ref}: name a session after the @ (`pipette sessions` lists them)")
    if cli == "claude" and UUID_RE.match(name.lower()):
        path = transcript_path(name.lower())
        s = _from_transcript(path) if path else Session("claude", name.lower())
        _FOUND[key] = s
        return s
    pool = claude_sessions() if cli == "claude" else agy_sessions()
    if cli == "agy" and UUID_RE.match(name.lower()) and not any(s.id == name.lower() for s in pool):
        pool.append(Session("agy", name.lower()))
    s = pick(ref, name, pool)
    _FOUND[key] = s
    return s


def pick(ref: str, name: str, pool: list) -> Session:
    low = name.lower()
    tiers = [
        [s for s in pool if s.id == low or s.short == low],
        [s for s in pool if s.title.lower() == low],
        [s for s in pool if len(low) >= 6 and (s.id.startswith(low) or (s.short and s.short.startswith(low)))],
        [s for s in pool if low in s.title.lower()],
    ]
    for hits in tiers:
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            names = "; ".join(f"{s.title or '(untitled)'} [{s.id[:8]}]" for s in hits[:5])
            more = f" and {len(hits) - 5} more" if len(hits) > 5 else ""
            raise SessionNotFound(f"{ref} matches {len(hits)} sessions: {names}{more}. "
                                  "Use more of the title, or an id from `pipette sessions`")
    raise SessionNotFound(f"no session matches {ref} (`pipette sessions` lists them)")


def fork_title(s: Session, run_id: str) -> str:
    return f"{s.title or s.id[:8]} · {run_id}{FORK_MARK}"
