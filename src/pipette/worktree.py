"""Git worktrees, so parallel editing agents don't trample each other.

When a parallel group has two or more branches containing an editing agent
(`!`), each such branch runs in its own worktree on a new branch
`pipette/<run>/<name>`, started from the commit that was HEAD when the run
began. When the branch finishes, anything it left uncommitted is committed,
the worktree directory is removed and the branch is kept. Its output gets a
note naming the branch, so a later step can compare branches with git diff.

Everything is idempotent for resume: an existing worktree or branch is
reused instead of created again.
"""
from __future__ import annotations

import re
import subprocess
import threading
from pathlib import Path
from typing import Optional

from .lang import Agent, Node, walk

_lock = threading.Lock()  # concurrent `git worktree add` calls race on .git/worktrees


class GitError(Exception):
    exit_code = 4


def git(args: list, cwd, check: bool = True) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {(r.stderr or r.stdout).strip()}")
    return r.stdout


def head(cwd) -> Optional[str]:
    """The commit HEAD points at, or None outside a git repo (or in one with no commits)."""
    r = subprocess.run(["git", "rev-parse", "--verify", "--quiet", "HEAD"], cwd=cwd, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def dirty(cwd) -> bool:
    return bool(git(["status", "--porcelain"], cwd, check=False).strip())


def writer_branches(items: list) -> list:
    """Indexes of the branches that contain an editing agent. Sessions (`@name`) do not count:
    they always work in their own folder."""
    return [k for k, c in enumerate(items) if any(isinstance(a, Agent) and a.write and not a.session for a in walk(c))]


def isolated_branches(items: list) -> list:
    """The branches that get worktrees: the writers, when there are at least two of them."""
    w = writer_branches(items)
    return w if len(w) >= 2 else []


def needs_worktrees(ast: Node) -> bool:
    from .lang import Par

    return any(isinstance(n, Par) and isolated_branches(n.items) for n in walk(ast))


def slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:30] or "branch"


class Worktrees:
    def __init__(self, cwd: Path, base: str, root: Path, run_id: str):
        self.top = Path(git(["rev-parse", "--show-toplevel"], cwd).strip())
        self.rel = Path(cwd).resolve().relative_to(self.top.resolve())  # run from a subdirectory? mirror it
        self.base, self.root, self.run_id = base, Path(root), run_id
        has_ident = git(["config", "user.email"], self.top, check=False).strip()
        self.ident = [] if has_ident else ["-c", "user.name=pipette", "-c", "user.email=pipette@localhost"]

    def open(self, name: str) -> tuple:
        """Create (or reuse) the worktree `name`. Returns (worktree root, branch, directory to work in)."""
        branch = f"pipette/{self.run_id}/{name}"
        path = self.root / name
        with _lock:
            if not (path / ".git").exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                known = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"],
                                       cwd=self.top, capture_output=True).returncode == 0
                if known:
                    git(["worktree", "add", "--quiet", str(path), branch], self.top)
                else:
                    git(["worktree", "add", "--quiet", "-b", branch, str(path), self.base], self.top)
        return path, branch, path / self.rel

    def close(self, path: Path, branch: str, message: str) -> str:
        """Commit leftovers, remove the worktree, keep the branch. Returns a note for the output."""
        git(["add", "-A"], path)
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=path).returncode != 0:
            git([*self.ident, "commit", "--quiet", "--no-verify", "-m", message], path)
        stat = git(["diff", "--shortstat", self.base, branch], self.top).strip()
        with _lock:
            git(["worktree", "remove", "--force", str(path)], self.top)
        return f"[work is on git branch {branch}: {stat or 'no changes'}]"
