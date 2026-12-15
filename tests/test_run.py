"""End-to-end runs through the CLI. Only shell steps, mock agents and tiny `cmd` agents: no model is called."""
import io
import json
import os
import sys
from pathlib import Path

import pytest

from pipette.cli import main
from pipette.store import Run

CONFIG = """
[agents.echo]          # a counted agent that just echoes its prompt
cmd = "cat"

[agents.gate]          # fails until ok.flag exists
cmd = ["sh", "-c", "test -f ok.flag && cat"]

[agents.upper]
cmd = ["sh", "-c", "tr a-z A-Z"]
"""


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PIPETTE_HOME", str(tmp_path / "home"))
    for var in ("PIPETTE_DEPTH", "PIPETTE_LEDGERS", "PIPETTE_RUN"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "config.toml").write_text(CONFIG)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    return tmp_path


def run(capsys, *argv, stdin=None):
    if stdin is not None:
        sys.stdin = io.StringIO(stdin)
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def run_json(capsys, *argv, **kw):
    code, out, err = run(capsys, "--json", *argv, **kw)
    return code, json.loads(out)


def test_shell_pipe_and_input_arg(capsys):
    assert run(capsys, '"hello" | `tr a-z A-Z`')[:2] == (0, "HELLO\n")
    assert run(capsys, "`wc -w | tr -d ' '`", "a b c")[:2] == (0, "3\n")
    assert run(capsys, "`sort`", stdin="b\na\n")[:2] == (0, "a\nb\n")


def test_parallel_merges_with_headers(capsys):
    code, out, _ = run(capsys, 'mock:a & mock:b & `echo shell`', "question")
    assert code == 0
    assert "=== mock:a ===\n[mock:a] question" in out
    assert "=== echo shell ===\nshell" in out


def test_group_prompt_reaches_every_agent(capsys):
    code, out, _ = run(capsys, '(mock:a & mock:b) "critique: {}"', "draft")
    assert out.count("critique: draft") == 2


def test_checks_pass_input_through(capsys):
    assert run(capsys, '"abc" | /b/ | `cat`')[:2] == (0, "abc\n")
    code, out, _ = run(capsys, '"abc" | /zzz/ | `cat`')
    assert code == 1 and out.startswith("abc") and "no match" in out
    code, out, _ = run(capsys, '"draft" | `echo tests broke; exit 1`?')
    assert code == 1 and "draft" in out and '<feedback from="echo tests broke; exit 1 (exit 1)">' in out


def test_parallel_checks_stay_a_check(capsys):
    code, out, _ = run(capsys, '"x" | (`true`? & /x/)')
    assert (code, out) == (0, "x\n")
    code, out, _ = run(capsys, '"x" | (`echo bad; false`? & /y/)')
    assert code == 1 and out.count("<feedback") == 2


def test_judges(capsys):
    assert run(capsys, '"essay" | mock "good?"?')[:2] == (0, "essay\n")
    code, out, _ = run(capsys, '"essay" | mock:fail "good?"?')
    assert code == 1 and '<feedback from="mock:fail">' in out


def test_branch(capsys):
    assert run(capsys, '/yes/ ? "took A: {}" : "took B"', "yes")[1] == "took A: yes\n"
    assert run(capsys, '/yes/ ? "took A" : "took B: {}"', "no")[1].startswith("took B: no")
    code, out, _ = run(capsys, '/yes/ ? "A"', "no")
    assert code == 1


def test_loop_until_pass_feeds_back_and_logs(capsys, home):
    code, out, _ = run(capsys, '(`echo x >> n.txt; wc -l < n.txt | tr -d " "` | `test $(wc -l < n.txt) -ge 3`?)*')
    assert (code, out) == (0, "3\n")
    log = Path(Run.find().meta()["log_path"]).read_text()
    assert log.count("## ") == 3 and "iteration 3 · PASS" in log


def test_loop_gives_up(capsys):
    code, out, _ = run(capsys, '(`echo nope; false`?)*2', "start")
    assert code == 1 and out.startswith("start") and out.count("<feedback") == 2  # each round's feedback rides along


def test_forever_loop_counts_and_templates(capsys):
    code, out, _ = run(capsys, '("{task}#{i}")**3', "t")
    assert (code, out) == (0, "t#3\n")


def test_log_template_sees_earlier_iterations(capsys):
    code, out, _ = run(capsys, '("round {i}; history: {log}")**2')
    assert "round 2" in out and "iteration 1 · PASS" in out and "round 1; history: (no earlier iterations)" in out


def test_call_limit_then_resume_with_more(capsys):
    code, data = run_json(capsys, "--max-calls", "3", '(echo "ping {i}")**')
    assert code == 3 and data["status"] == "limit" and data["calls"] == 3
    code, out, err = run(capsys, "resume", "--max-calls", "5")
    assert code == 3 and "3 finished steps" in err
    ledger = json.loads(Run.find().ledger_path.read_text())
    assert ledger["calls"] == 5


def test_resume_replays_finished_steps(capsys):
    code, _, err = run(capsys, '`echo run >> side.txt; echo data` | gate')
    assert code == 4 and "resume with" in err
    Path("ok.flag").touch()
    code, out, _ = run(capsys, "resume")
    assert (code, out) == (0, "data\n")
    assert Path("side.txt").read_text() == "run\n"  # the side effect did not run twice


def test_stop_file_halts_a_forever_loop(capsys):
    code, data = run_json(capsys, '(`touch "$PIPETTE_HOME/state/runs/$PIPETTE_RUN/STOP"; echo hi`)**')
    assert code == 130 and data["status"] == "stopped"


def test_json_output(capsys):
    code, data = run_json(capsys, '"a" | upper', )
    assert code == 0 and data["ok"] and data["output"] == "A" and data["calls"] == 1
    assert [s["label"] for s in data["steps"]] == ["upper"]


def test_python_steps(capsys, tmp_path):
    mod = tmp_path / "work" / "steps.py"
    mod.write_text("def shout(t):\n    return t.upper()\n\ndef short(t):\n    return len(t) < 5\n")
    assert run(capsys, "py:steps.py:shout", "hi")[:2] == (0, "HI\n")
    assert run(capsys, "py:steps:short", "hi")[:2] == (0, "hi\n")
    assert run(capsys, "py:steps.py:short", "far too long")[0] == 1


def test_nested_pipette_shares_the_budget(capsys, monkeypatch):
    monkeypatch.setenv("PY", sys.executable)
    code, data = run_json(capsys, '`"$PY" -m pipette \'echo "inner"\'` | echo')
    assert code == 0 and data["output"] == "inner"
    assert data["calls"] == 2  # the inner pipette's call was charged to the outer run too


def test_depth_limit(capsys, monkeypatch):
    monkeypatch.setenv("PIPETTE_DEPTH", "3")
    assert run(capsys, '"x"')[0] == 3


def test_dry_run_and_problems(capsys):
    code, out, _ = run(capsys, "-n", '(echo "a" | `pytest`?)*4')
    assert code == 0 and "loop until it passes (max 4)" in out and "at most 4" in out
    code, data = run_json(capsys, "-n", "nosuchagent")
    assert code == 2 and "unknown agent" in data["problems"][0]
    assert run(capsys, "nosuchagent")[0] == 2
    assert run(capsys, "a &&")[0] == 2


def test_save_and_reuse(capsys):
    assert run(capsys, "save", "duo", "mock:a & mock:b", "-d", "two mocks")[0] == 0
    code, out, _ = run(capsys, 'duo "q: {}"', "x")
    assert code == 0 and out.count("q: x") == 2
    _, out, _ = run(capsys, "ls")
    assert "duo" in out and "two mocks" in out
    assert run(capsys, "save", "claude", "mock")[0] == 2


def test_mock_flag_replaces_models(capsys):
    code, out, _ = run(capsys, "--mock", 'claude "hi" | codex "there"')
    assert code == 0 and out.startswith("[codex] there")


def test_runs_and_log_commands(capsys):
    run(capsys, '("{i}")**2')
    code, out, _ = run(capsys, "runs")
    assert code == 0 and "ok" in out
    code, out, _ = run(capsys, "log")
    assert code == 0 and "iteration 2" in out
    code, out, _ = run(capsys, "log", "--steps")
    assert code == 0


def test_input_argument_wins_over_stdin(capsys):
    assert run(capsys, "`cat`", "from arg", stdin="from pipe")[1] == "from arg\n"
    assert run(capsys, "`cat`", "-", stdin="from pipe")[1] == "from pipe\n"


def test_dry_run_counts_real_calls_under_mock(capsys):
    code, out, _ = run(capsys, "-n", "--mock", "(claude & codex)*3")
    assert code == 0 and "at most 6" in out


def test_examples_parse(capsys, repo):  # compete.pipe needs a git repo
    root = Path(__file__).resolve().parents[1] / "examples"
    for f in root.glob("*.pipe"):
        assert run(capsys, "-n", "--mock", "-f", str(f))[0] == 0, f


def test_json_errors_are_json(capsys):
    code, data = run_json(capsys, "a &&")
    assert code == 2 and data["ok"] is False and "no &&" in data["error"]
    code, data = run_json(capsys, "nosuchagent")
    assert code == 2 and "unknown agent" in data["error"]


# --------------------------------------------------------------------------- HTTP agents and retries

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


@pytest.fixture
def fake_llm(monkeypatch):
    """An OpenAI-compatible server. Queue HTTP statuses in `.fail`; it answers "echo: <prompt>"."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.requests.append(body)
            if server.fail:
                self.send_response(server.fail.pop(0))
                self.end_headers()
                self.wfile.write(b'{"error": "nope"}')
                return
            prompt = body["messages"][-1]["content"]
            reply = {"choices": [{"message": {"content": f"<think>hmm</think>echo: {prompt}"}}],
                     "usage": {"prompt_tokens": 1000, "completion_tokens": 500}}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.fail = [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Path(".pipette").mkdir(exist_ok=True)
    Path(".pipette/config.toml").write_text(
        f'[agents.local]\nurl = "http://127.0.0.1:{server.server_port}/v1"\nmodel = "tiny"\nprice = [2.0, 10.0]\n'
        '[agents.flaky]\ncmd = ["sh", "-c", "if [ -f tried ]; then cat; else touch tried; exit 1; fi"]\nretry = true\n'
    )
    monkeypatch.setenv("PIPETTE_RETRY_DELAY", "0.01")
    yield server
    server.shutdown()


def test_http_agent_strips_thinking_and_prices_tokens(capsys, fake_llm):
    code, data = run_json(capsys, 'local "say hi"')
    assert code == 0 and data["output"] == "echo: say hi"
    assert fake_llm.requests[0]["model"] == "tiny"
    assert data["cost_usd"] == pytest.approx((1000 * 2.0 + 500 * 10.0) / 1e6)


def test_transient_errors_are_retried(capsys, fake_llm):
    fake_llm.fail = [503, 429]
    code, data = run_json(capsys, 'local "hi"')
    assert code == 0 and data["output"] == "echo: hi"
    assert data["calls"] == 3  # every attempt is charged


def test_retries_give_up_and_permanent_errors_do_not_retry(capsys, fake_llm):
    fake_llm.fail = [503, 503, 503]
    code, data = run_json(capsys, "--retries", "1", 'local "hi"')
    assert code == 4 and "HTTP 503" in data["error"] and data["calls"] == 2
    fake_llm.fail = [400]
    code, data = run_json(capsys, 'local "hi"')
    assert code == 4 and data["calls"] == 1


def test_cmd_agent_marked_retry(capsys, fake_llm):
    code, data = run_json(capsys, 'flaky "x"')
    assert code == 0 and data["output"] == "x" and data["calls"] == 2


# --------------------------------------------------------------------------- background runs


def test_background_run_then_wait(capsys):
    code, data = run_json(capsys, "--bg", '"hi" | `tr a-z A-Z`')
    assert code == 0 and data["status"] == "running"
    code, out, _ = run(capsys, "wait", data["run"])
    assert (code, out) == (0, "HI\n")


def test_background_stop_wait_and_follow(capsys):
    code, out, _ = run(capsys, "-q", "--bg", '(`sleep 0.2; echo tick {i}`)**')
    run_id = out.strip()
    code, out, err = run(capsys, "wait", run_id, "--timeout", "0.5")
    assert code == 124 and "still running" in err
    assert run(capsys, "stop", run_id)[0] == 0
    code, out, _ = run(capsys, "wait", run_id)
    assert code == 130
    code, out, _ = run(capsys, "log", "-f", run_id)
    assert code == 0 and "tick 1" in out and "iteration 1 done" in out and out.rstrip().endswith("stopped by `pipette stop`")


def test_background_resume(capsys):
    code, _, _ = run(capsys, "--max-calls", "1", '(echo "ping {i}")**')
    assert code == 3
    code, out, _ = run(capsys, "resume", "-q", "--bg", "--max-calls", "3")
    assert code == 0
    assert run(capsys, "wait", out.strip())[0] == 3
    assert json.loads(Run.find().ledger_path.read_text())["calls"] == 3


# --------------------------------------------------------------------------- worktrees for parallel editors

import subprocess


@pytest.fixture
def repo(monkeypatch):
    for k, v in {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                 "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_GLOBAL": "/dev/null"}.items():
        monkeypatch.setenv(k, v)
    g = lambda *a: subprocess.run(["git", *a], check=True, capture_output=True, text=True).stdout
    g("init", "-q", "-b", "main")
    Path("README").write_text("hi\n")
    Path(".pipette").mkdir()
    Path(".pipette/config.toml").write_text(
        '[agents.writer]\ncmd = ["sh", "-c", "echo \\"$(cat)\\" > \\"$(basename $PWD).txt\\"; echo wrote in $PWD"]\n'
    )
    g("add", "-A")
    g("commit", "-qm", "init")
    return g


def test_parallel_editors_get_their_own_worktrees(capsys, repo):
    code, out, _ = run(capsys, '(writer! "plan A" & writer! "plan B") | `cat`')
    assert code == 0, out
    branches = repo("branch", "--list", "pipette/*").split()
    assert len(branches) == 2
    assert out.count("[work is on git branch pipette/") == 2 and "1 file changed" in out
    for b in branches:  # each branch has its own commit with its own file
        assert len(repo("diff", "--name-only", "main", b).split()) == 1
    assert repo("status", "--porcelain").strip() == ""  # the main checkout is untouched
    assert len(repo("worktree", "list").splitlines()) == 1  # worktrees removed, branches kept


def test_single_editor_works_in_place(capsys, repo):
    code, out, _ = run(capsys, 'writer! "only one" & mock "reader"')
    assert code == 0 and "work is on git branch" not in out
    assert repo("branch", "--list", "pipette/*").strip() == ""
    assert "?? " in repo("status", "--porcelain")  # it wrote here


def test_parallel_editors_need_git(capsys):
    Path(".pipette").mkdir()
    Path(".pipette/config.toml").write_text('[agents.writer]\ncmd = "cat"\n')
    code, data = run_json(capsys, '(writer! & writer!)', "x")
    assert code == 2 and "git" in data["error"]
    code, out, _ = run(capsys, "-n", '(writer! "a" & writer! "b")')
    assert "own git worktree" in out


def test_socket_stdin_that_never_closes_is_not_input(capsys, monkeypatch):
    import socket
    import time

    ours, theirs = socket.socketpair()
    monkeypatch.setattr(sys, "stdin", ours.makefile("r"))
    t0 = time.time()
    code, out, _ = run(capsys, '"no input: [{}]"')
    assert (code, out) == (0, "no input: []\n") and time.time() - t0 < 5
    theirs.close()
    ours.close()


def test_socket_stdin_with_data_is_input(capsys, monkeypatch):
    import socket

    ours, theirs = socket.socketpair()
    theirs.sendall(b"piped text")
    theirs.close()
    monkeypatch.setattr(sys, "stdin", ours.makefile("r"))
    assert run(capsys, "`cat`")[:2] == (0, "piped text\n")
    ours.close()


# --------------------------------------------------------------------------- what a claude step reports

FAKE_CLAUDE = """#!{python}
import json, sys, time
prompt = sys.stdin.read()
def emit(**ev): print(json.dumps(ev), flush=True)
def tool(name, **inp): emit(type="assistant", message={{"content": [{{"type": "tool_use", "name": name, "input": inp}}]}})
emit(type="system", subtype="init")
tool("Read", file_path="notes.md")
tool("Bash", command="python3 calc.py")
if "hang" in prompt: time.sleep(60)
if "die" in prompt: sys.exit("boom")
allowed = "Bash" in sys.argv
denials = [] if allowed else [{{"tool_name": "Bash", "tool_input": {{"command": "python3 calc.py"}}}}] * 2
emit(type="result", subtype="success", is_error=False, result="ran it" if allowed else "could not run it",
     total_cost_usd=0.25, permission_denials=denials)
"""


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    exe = tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    exe.write_text(FAKE_CLAUDE.format(python=sys.executable))
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{exe.parent}{os.pathsep}{os.environ['PATH']}")


def test_denied_tool_calls_are_reported(capsys, fake_claude):
    code, out, err = run(capsys, 'claude! "go"')
    assert (code, out) == (0, "could not run it\n")
    assert "denied permission for: Bash: python3 calc.py" in err and "`!!`" in err
    assert "denied Bash: python3 calc.py" in run(capsys, "log")[1]
    assert json.loads(run(capsys, "wait", "--json")[1])["denied"][0]["calls"] == ["Bash: python3 calc.py"]
    assert run(capsys, "-q", 'claude "go"')[2] == ""


def test_double_bang_lets_claude_run_commands(capsys, fake_claude):
    code, data = run_json(capsys, 'claude!! "go"')
    assert code == 0 and data["output"] == "ran it" and data["denied"] == [] and data["cost_usd"] == 0.25


def test_run_args_for_cmd_agents(capsys):
    Path(".pipette").mkdir()
    Path(".pipette/config.toml").write_text(
        '[agents.show]\ncmd = ["echo", "base"]\nwrite_args = ["edit"]\nrun_args = ["run"]\n'
        '[agents.old]\ncmd = ["echo", "base"]\nwrite_args = ["edit"]\n')
    for expr, want in (("show", "base"), ("show!", "base edit"), ("show!!", "base run"), ("old!!", "base edit")):
        assert run(capsys, expr, "x")[:2] == (0, want + "\n")


def test_verbose_shows_tool_calls(capsys, fake_claude):
    assert "· claude Read: notes.md" in run(capsys, "-v", 'claude "go"')[2]


def test_claude_without_a_result_fails_and_shows_in_log(capsys, fake_claude):
    code, data = run_json(capsys, "--retries", "0", 'claude "die"')
    assert code == 4 and "boom" in data["error"]
    assert "failed: claude exited 1 without a result: boom" in run(capsys, "log")[1]


def test_timeout_kills_a_streaming_step(capsys, fake_claude):
    import time

    t0 = time.time()
    code, data = run_json(capsys, "--timeout", "1", 'claude "hang"')
    assert code == 3 and "time limit" in data["error"] and time.time() - t0 < 10


def test_log_shows_what_a_running_step_is_doing(capsys, fake_claude):
    import time

    run_id = run(capsys, "-q", "--bg", 'claude "hang"')[1].strip()
    for _ in range(100):
        out = run(capsys, "log", run_id)[1]
        if "2 tool calls" in out:
            break
        time.sleep(0.1)
    assert "running for" in out and "· Read: notes.md" in out and "· Bash: python3 calc.py" in out
    run(capsys, "stop", "--now", run_id)
    assert run(capsys, "wait", run_id)[0] == 130


# --------------------------------------------------------------------------- calling from scripts and sandboxes


def test_pipeline_from_stdin(capsys):
    code, out, _ = run(capsys, "-f", "-", "in", stdin='"it\'s `code`: {}" | `cat`')
    assert (code, out) == (0, "it's `code`: in\n")
    assert run(capsys, "-f", "-", "-", stdin='"x"')[0] == 2


def test_unwritable_state_dir_is_explained(capsys, tmp_path, monkeypatch):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("PIPETTE_HOME", str(tmp_path / "file"))
    code, data = run_json(capsys, '"x"')
    assert code == 4 and "PIPETTE_HOME" in data["error"]


def test_run_files_are_never_seen_half_written(home):
    import threading

    from pipette.store import Ledger

    r = Run.create({"expr": "x" * 20000})
    led = Ledger.create(r.ledger_path, 5, 1.0)
    done = threading.Event()

    def write():
        for k in range(300):
            r.update(n=k)
            led.set_limits(max_calls=5)
        done.set()

    t = threading.Thread(target=write)
    t.start()
    while not done.is_set():
        assert Run(r.dir).meta()["status"] == "running"
        assert led.read()["max_cost"] == 1.0
    t.join()


def test_launcher_does_not_overwrite_a_finished_background_run(home):
    r = Run.create({"expr": "x"})
    r.update(status="ok", pid=None, exit=0)
    r.launched(12345)
    assert r.meta()["status"] == "ok" and r.meta()["pid"] is None


# --------------------------------------------------------------------------- existing sessions (@name)

FAKE_SESSION_CLAUDE = """#!{python}
import json, os, sys, uuid
state = os.environ["FAKE_STATE"]
args = sys.argv[1:]
if args[:1] == ["agents"]:
    print(os.environ.get("FAKE_AGENTS", "[]"))
    sys.exit()
with open(os.path.join(state, "calls.jsonl"), "a") as f:
    f.write(json.dumps({{"argv": args, "cwd": os.getcwd()}}) + "\\n")
sid = args[args.index("--resume") + 1]
history = os.path.join(state, sid)
seen = open(history).read().splitlines() if os.path.exists(history) else []
if "--fork-session" in args:
    sid = str(uuid.uuid4())
seen.append(sys.stdin.read().strip().splitlines()[0])
open(os.path.join(state, sid), "w").write("\\n".join(seen))
print(json.dumps({{"type": "result", "subtype": "success", "is_error": False, "session_id": sid,
                  "result": " / ".join(seen), "total_cost_usd": 0.01}}))
"""

FAKE_AGY = """#!{python}
import json, sys
args = sys.argv[1:]
if args[:2] == ["conversations", "list"]:
    print("Saved conversations: 1\\n\\nID  SIZE  MODIFIED  STATUS  TITLE")
    print("f9f177ec-048f-45e0-8520-e1c010c1dafe  1.0 KB    2026-12-14 10:00  idle    Codeword game")
    sys.exit()
cid = args[args.index("--conversation") + 1]
print(json.dumps({{"conversation_id": cid, "status": "SUCCESS", "response": "agy heard: " + args[1] + " " + " ".join(args[2:])}}))
"""

AUTH = "11111111-2222-3333-4444-555555555555"
API = "66666666-7777-8888-9999-000000000000"


def transcript(root, sid, title, cwd, kind="custom-title", key="customTitle"):
    folder = root / "projects" / "-some-project"
    folder.mkdir(parents=True, exist_ok=True)
    lines = [{"type": "user", "cwd": str(cwd), "sessionId": sid, "message": {"content": "hi"}},
             {"type": kind, key: title, "sessionId": sid}]
    (folder / f"{sid}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


@pytest.fixture
def fake_sessions(tmp_path, monkeypatch):
    from pipette import sessions

    monkeypatch.setattr(sessions, "_FOUND", {})
    bin_dir, state, claude_dir = tmp_path / "sbin", tmp_path / "state", tmp_path / "claude-home"
    for d in (bin_dir, state, claude_dir):
        d.mkdir()
    for name, src in (("claude", FAKE_SESSION_CLAUDE), ("agy", FAKE_AGY)):
        (bin_dir / name).write_text(src.format(python=sys.executable))
        (bin_dir / name).chmod(0o755)
    (state / AUTH).write_text("auth knows: retry was dropped on purpose")
    (state / API).write_text("api knows: port 8417")
    auth_dir, api_dir = tmp_path / "auth-project", tmp_path / "api-project"
    auth_dir.mkdir()
    api_dir.mkdir()
    transcript(claude_dir, AUTH, "auth service", auth_dir)
    transcript(claude_dir, API, "api gateway", api_dir, kind="ai-title", key="aiTitle")
    transcript(claude_dir, "99999999-2222-3333-4444-555555555555", "auth service · old (pipette fork)", auth_dir)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_STATE", str(state))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_dir))
    monkeypatch.setenv("FAKE_AGENTS", json.dumps([
        {"kind": "interactive", "status": "idle", "sessionId": API, "name": "api gateway", "cwd": str(api_dir),
         "startedAt": 0}]))

    def calls():
        return [json.loads(x) for x in (state / "calls.jsonl").read_text().splitlines()]

    return {"state": state, "calls": calls, "auth_dir": auth_dir, "api_dir": api_dir}


def test_session_step_forks_once_and_keeps_talking_to_the_fork(capsys, fake_sessions):
    code, out, _ = run(capsys, '@"auth service" "first" | @auth "second"')
    assert code == 0
    assert out == "auth knows: retry was dropped on purpose / first / second\n"
    first, second = fake_sessions["calls"]()
    assert first["argv"][first["argv"].index("--resume") + 1] == AUTH and "--fork-session" in first["argv"]
    assert "(pipette fork)" in first["argv"][first["argv"].index("--name") + 1]
    fork = second["argv"][second["argv"].index("--resume") + 1]
    assert fork != AUTH and "--fork-session" not in second["argv"] and "--no-session-persistence" not in second["argv"]
    assert first["cwd"] == second["cwd"] == str(fake_sessions["auth_dir"])  # works in the session's own folder
    assert (fake_sessions["state"] / AUTH).read_text() == "auth knows: retry was dropped on purpose"  # untouched
    assert f'@"auth service" is now session {fork}' in run(capsys, "log", "-f")[1]


def test_two_sessions_talk_in_a_loop(capsys, fake_sessions):
    code, data = run_json(capsys, '(@auth "to api: {}" | @api "to auth: {}" | /to auth/)*3', "hello")
    assert code == 0 and data["calls"] == 2
    assert data["output"] == "api knows: port 8417 / to auth: auth knows: retry was dropped on purpose / to api: hello"
    code, data = run_json(capsys, '(@auth "round {i}" | /round 3/)*5')
    assert code == 0 and data["output"].endswith("round 1 / round 2 / round 3")  # the fork remembers every round


def test_resume_continues_the_same_fork(capsys, fake_sessions):
    code, _, _ = run(capsys, "-q", "--max-calls", "1", '@auth "one" | @auth "two"')
    assert code == 3
    code, out, _ = run(capsys, "resume", "-q", "--max-calls", "3")
    assert code == 0 and out.endswith("/ one / two\n")
    forks = [c for c in fake_sessions["calls"]() if "--fork-session" in c["argv"]]
    assert len(forks) == 1


def test_session_resolution_and_preview(capsys, fake_sessions):
    code, out, _ = run(capsys, "-n", '@api "q"')
    assert code == 0 and f"--resume {API[:8]}… --fork-session" in out and "open session" in out
    assert run(capsys, "-n", f'@{AUTH[:8]} "q"')[0] == 0  # an id prefix
    assert run(capsys, "-n", f'@{AUTH} "q"')[0] == 0  # a full id
    code, out, _ = run(capsys, "-n", '@nothing "q"')
    assert code == 2 and "no session matches @nothing" in out
    transcript(Path(os.environ["CLAUDE_CONFIG_DIR"]), "12121212-2222-3333-4444-555555555555", "auth worker", "/x")
    code, out, _ = run(capsys, "-n", '@"auth" "q"')
    assert code == 2 and "matches 2 sessions" in out  # forks are never matched, so only 2


def test_sessions_command_lists_open_saved_and_agy(capsys, fake_sessions):
    code, out, _ = run(capsys, "sessions")
    assert code == 0
    assert out.index("open now") < out.index('@"api gateway"') < out.index('@"auth service"')
    assert "@agy:f9f177ec" in out and "Codeword game" in out and "pipette fork" not in out
    rows = json.loads(run(capsys, "sessions", "auth", "--json")[1])
    assert [(r["ref"], r["cwd"]) for r in rows] == [('@"auth service"', str(fake_sessions["auth_dir"]))]


def test_agy_session_continues_the_conversation(capsys, fake_sessions):
    code, out, _ = run(capsys, '@agy:f9f177ec! "hi"')
    assert code == 0 and out.startswith("agy heard: hi --conversation f9f177ec-048f-45e0-8520-e1c010c1dafe")
    assert "--mode accept-edits" in out
    assert "agy cannot fork" in run(capsys, "-n", '@agy:f9f177ec "q"')[1]


def test_editing_sessions_in_parallel_need_no_worktree(capsys, fake_sessions):
    code, out, _ = run(capsys, "-n", '@auth! "a" & @api! "b"')
    assert code == 0 and "worktree" not in out
