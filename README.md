# pipette

A tiny pipe language for composing AI agents from the terminal. Think `jq` for agent loops.

```sh
# ask three models, have a fourth merge the answers
pipette 'claude & codex & ollama:qwen3 | claude "Merge these into one best answer to: {task}"' "why is the sky blue?"

# two reviewers in parallel on a diff, then one merged review
git diff | pipette '(claude:opus & codex) "Review this diff." | claude "Merge these reviews; drop duplicates."'

# fix until the tests pass and a reviewer approves, at most 5 rounds
pipette '(codex! "Make the tests pass: {task}" | `pytest -q`? | claude "Review the change. Approve only if correct."?)*5' "fix #42"
```

Everything is text in, text out. Input comes from the `INPUT` argument or a pipe, the result goes to stdout, and progress goes to stderr. So pipette works inside ordinary shell pipelines, and shell commands work inside pipette.

## Install

```sh
uv tool install --editable .      # puts `pipette` on your PATH
pipette help                      # the whole language on one screen
```

Requires Python 3.11+ and no other packages. To use agents, install the CLIs you want: [Claude Code](https://code.claude.com) (`claude`), Codex (`codex`), [Ollama](https://ollama.com), or anything else you can call from a shell.

## The language

| You write | It means |
|---|---|
| `claude "prompt"` | an agent step. Others: `claude:opus`, `codex`, `codex:MODEL`, `ollama:MODEL`, `openai:MODEL`, `mock` |
| `claude! "fix it"` | `!` lets the agent edit files (claude: `acceptEdits`, codex: `--full-auto`) |
| `claude!! "run it"` | `!!` lets the agent edit files and run any shell command |
| `` `pytest -q` `` | shell command: input on stdin, stdout is the output, exit 0 means pass |
| `py:tools.py:fn` | Python function: `str -> str`, or `-> bool` to act as a check |
| `"text {}"` | literal text |
| `/regex/i` | check: passes if the input matches |
| `a \| b` | b gets a's output; stops at the first failed step |
| `a & b` | same input to both, run in parallel; outputs merged under `=== name ===` headers |
| `(a & b) "prompt"` | every agent in the group gets the prompt |
| `step?` | check: passes its input through unchanged and only decides pass/fail |
| `c ? a : b` | run `a` if check `c` passes, else `b` (`: b` optional) |
| `(a \| b)*` / `*5` | repeat until it passes (default max 10) |
| `(a \| b)**` / `**20` | repeat regardless of status, until N, the budget, `--timeout` or `pipette stop` |
| `NAME` | a saved pipe; `NAME "prompt"` gives the prompt to its agents |
| `@auth "question"` | an existing Claude Code session, by title or id; `@"a long title"`, `@agy:ID` ([below](#talking-to-existing-sessions)) |

Prompts and text can use these templates: `{}` (the input), `{task}` (the pipeline's original input), `{i}` (the loop iteration), `{log}` (the loop history) and `{run}` (the run id). Shell commands get only `{i}` and `{run}`, so input text is never pasted into a shell command. They also see `$PIPETTE_I` and `$PIPETTE_RUN`.

An agent with a prompt gets `prompt` followed by the input in `<input>` tags. If the prompt contains `{}`, the input goes there instead. An agent with no prompt is given the input as its prompt.

Precedence, loosest first: `|`, then `&`, then `? :`, then the postfixes `? * ** ! !!`. So `a | b & c | d` is `a | (b & c) | d`. A branch's then-part extends to the `:`, and its else-part is a single step. Use parentheses for anything longer. In a shell, wrap the expression in single quotes and use double quotes inside it.

### Checks, verdicts and feedback

Fix loops depend on this rule. A **check** decides pass or fail but does not change the text:

- `` `pytest -q`? `` passes on exit 0.
- `/LGTM/` passes on a match.
- `claude "Is this correct?"?` is a judge. pipette asks it to end with `VERDICT: PASS` or `VERDICT: FAIL`, and a missing verdict counts as FAIL.

When a check fails, pipette appends the reason to the text:

```
<the text that was checked>

<feedback from="pytest -q (exit 1)">
FAILED test_parse.py::test_empty - IndexError ...
</feedback>
```

`|` stops at the first failure, so in `(fix | test? | review?)*` a test failure skips the review. The fixer's next round then receives its own last output plus the test failures.

### Permissions: nothing, `!`, `!!`

Nobody is there to approve a prompt in a headless run, so Claude Code refuses anything it would normally ask about.

| You write | Claude can |
|---|---|
| `claude` | read, search, and run the commands your own Claude settings already allow |
| `claude!` | also edit files. It still can't run most commands, such as `python3 script.py` |
| `claude!!` | also run any shell command (`--allowedTools Bash`). Deny rules in your settings still apply |

When Claude is refused something, pipette says so on stderr, in `pipette log`, and in the `denied` field of `--json`. The step still counts as passed, because the agent did answer, so check `denied` before trusting an answer that depended on running something.

To allow only some commands, define an agent in the config (see `analyst` below). For Codex, `!!` is the same as `!`, since `--full-auto` already runs commands inside Codex's own sandbox. For your own `cmd` agents, `!!` adds `run_args`, or `write_args` if there are none.

### Parallel editing agents

When a parallel group has two or more branches with an editing agent (`!`), each of those branches runs in its own `git worktree` on a new branch, `pipette/<run>/<name>`, started from HEAD. When a branch finishes, pipette commits whatever it left uncommitted (skipping hooks), removes the worktree, keeps the branch, and appends a note naming the branch to that branch's output. Your checkout is never touched, and a later step can compare the branches (`examples/compete.pipe`):

```
(claude! "Implement this: {task}" & codex! "Implement this: {task}")
| `for b in $(git branch --list "pipette/{run}/*" --format="%(refname:short)"); do echo "=== $b"; git diff HEAD...$b; done`
| claude "These diffs are competing implementations of: {task}. Pick the better branch and say why."
```

A single editing agent works in place, as usual. Uncommitted changes in your checkout are not copied into the worktrees, and pipette prints a reminder when there are some. Python steps run inside pipette's own process, so they stay in the original directory.

### Talking to existing sessions

`@name` is a session you already have: one open in another terminal, one running in the background, or one you closed last week. `pipette sessions` lists them, and the ones open now come first.

```sh
pipette sessions                                   # what you can address, newest first
pipette '@auth "Why did you drop the retry in the client?"'
git diff | pipette '@auth "Does this break anything you built?" & @api "Same question."'
pipette '(@auth "Reply to the API session:" | @api "Reply in one line, or say AGREED." | /AGREED/)*6' "agree on the token format"
```

- **The session is never changed.** The first `@auth` in a run forks the session with `claude -p --resume ID --fork-session`, so the fork starts with everything the session knew. Later `@auth` steps in the same run continue that fork, so in a loop each side remembers the earlier rounds. `pipette resume` continues the same fork too. The original transcript is untouched, and an open session doesn't see anything happen.
- **Name it however is easiest.** A session can be written as its exact title, an id or an id prefix of 6 or more characters, or a piece of its title that only one session has. Quote titles with spaces: `@"TensorFlow learning to JAX"`. A name that matches several sessions is an error that lists them.
- **It works in the session's own folder,** whatever directory you run pipette from. `@auth!` lets the fork edit files there, and `@auth!!` lets it run commands. Editing sessions running in parallel don't get worktrees.
- **Forks are named `<title> · <run> (pipette fork)`,** so they're easy to tell apart in `claude --resume`. They never match `@name` and don't appear in `pipette sessions`.
- **Cost.** A fork carries the session's whole history, so the first question to a long session costs more than a fresh `claude` step. The fork uses your default Claude model. `--max-cost` still applies.
- **agy.** `@agy:ID` (an id or prefix from `pipette sessions`) continues an Antigravity conversation. agy has no fork, so this adds turns to the real conversation, and you choose that by writing `agy:`. `!` maps to `--mode accept-edits` and `!!` to `--dangerously-skip-permissions`.

A message to a session that is open, which it sees and answers itself, is not supported yet. Claude Code can deliver those between sessions, but the sender has to stay running until the reply comes back.

## Saving one-liners

```sh
pipette save trio 'claude & codex & ollama:qwen3' -d "three opinions"
pipette 'trio "Critique this plan." | claude "Merge the critiques."' "$(cat plan.md)"
pipette -f examples/fixloop.pipe "the date parser drops timezones"
```

Saved pipes live in `~/.config/pipette/pipes/` (or `./.pipette/pipes/` with `--here`). Each is plain pipette text and can use other saved pipes. `pipette ls` lists agents and saved pipes.

## Agents and config

The built-in agents need no setup. `~/.config/pipette/config.toml` (or `./.pipette/config.toml`) adds your own agents and default limits:

```toml
[limits]
max_calls = 100
max_cost = 5.0          # dollars; only agents that report cost count (claude does)
max_iter = 10
timeout = "2h"

[agents.fixer]          # a named variant of a built-in agent
use = "claude:sonnet"
write = true
system = "Make the smallest change that fixes the problem."

[agents.analyst]        # can run Python but not other commands, and can't use the edit tools
use = "claude"
args = ["--allowedTools", "Bash(python3 *)"]

[agents.qwen]           # any OpenAI-compatible endpoint: llama.cpp, vLLM, LM Studio...
url = "http://localhost:8080/v1"
model = "qwen3-coder"
price = [0.20, 0.60]    # optional: $ per 1M input/output tokens, so --max-cost counts it

[agents.agy]            # Antigravity CLI; the prompt goes wherever {prompt} appears
cmd = ["agy", "-p", "{prompt}", "--print-timeout", "15m"]
write_args = ["--mode", "accept-edits"]           # added when the step has !
run_args = ["--dangerously-skip-permissions"]     # added instead when it has !!

[agents.gemini]         # any CLI: the prompt goes on stdin, or wherever {prompt} appears
cmd = ["gemini", "-p", "{prompt}"]
write_args = ["--yolo"] # added when the step has !
retry = true            # treat its failures as transient (see --retries)
```

`--mock` swaps every model for a free stand-in, which is handy for checking that a loop's shape is right.

## Runs, budgets, resume

Every run gets a directory in `~/.local/state/pipette/runs/<id>/` holding the canonical pipeline, the input, a journal of every step, a ledger of calls and dollars, and the loop log.

- **Resume.** `pipette resume [RUN]` re-runs the pipeline from the top. Steps already in the journal return their recorded output instantly, so the run fast-forwards to where it stopped and continues. A step that was running when the run stopped is run again, and side effects that already finished are not repeated. After a limit stops a run, `pipette resume --max-calls 200` continues it with a bigger budget.
- **Background.** `pipette --bg 'EXPR'` checks the pipeline, starts it detached, and prints only the run id. Then `pipette wait RUN` prints its output and exits with its exit code (or 124 if `--timeout` runs out first), and `pipette log -f RUN` follows it live. `pipette resume --bg` continues a run in the background.
- **Stop.** `pipette stop` asks the latest running run to stop before its next step. `--now` also interrupts the current step. Ctrl-C does the same thing. Either way the run can be resumed.
- **Log.** Each loop iteration's outcome is appended to the run's `log.md`, and `{log}` gives the latest entries to a prompt. `--log RESEARCH.md` points this at a file you choose, so you can keep it across runs, in the repo, where agents can read it too. `pipette log` prints it, and `pipette log --steps` lists every step.
- **Watching a step.** `pipette log` also shows each step still in progress: how long it has run, how many tool calls it has made and the latest five. `pipette log -f` prints tool calls as they happen, and so does `-v` on the run itself. Only `claude` steps report tool calls; for other agents you see the elapsed time.
- **Retries.** Rate limits, 5xx errors, overloads and dropped connections are retried after 10s, then 30s (`--retries`, default 2). Every attempt counts against the budget. Errors that would fail the same way again, like a bad request or a missing CLI, are not retried.
- **Limits.** `--max-calls` (default 50) caps agent calls, `--max-cost` caps dollars, `--timeout` caps running time (time the machine spends asleep doesn't count), and `--max-iter` caps `*` loops. `pipette -n` shows the worst-case number of calls before you spend anything.
- **Sleep.** A sleeping laptop pauses the run, and calls in flight may drop and be retried. On macOS, start long runs with `caffeinate -i pipette ...` to prevent idle sleep. With `--bg`, use `caffeinate -i pipette wait RUN`.
- **Nesting.** Agents may call pipette themselves. A nested pipette charges the calls and dollars it spends to every pipette above it, so an agent cannot get around the top-level budget. Nesting stops at depth 3 (`PIPETTE_MAX_DEPTH`).

Exit codes: `0` passed · `1` a check failed (or a `*` loop ran out of rounds) · `2` bad pipeline or unknown agent · `3` a limit was reached · `4` a step crashed · `130` interrupted or stopped · `124` `pipette wait --timeout` gave up while the run continues.

## For agents calling pipette

Paste this into a `CLAUDE.md` or `AGENTS.md`:

```md
`pipette` runs model pipelines in one line; `pipette help` shows the whole syntax.
- Second opinion: pipette --json 'codex "Review this plan. List concrete problems only."' "$(cat plan.md)"
- Parallel opinions: pipette --json '(claude:opus & codex) "<question>" | claude "Merge these."'
- Use -n first to check syntax and see the worst-case number of calls. Always pass --max-calls and --max-cost.
- --json returns {ok, exit, output, error, run, calls, cost_usd, steps}. Exit codes: 0 pass, 1 check failed,
  2 bad pipeline, 3 limit, 4 crash.
- claude can only read, claude! can also edit files, claude!! can also run commands. Use claude!! if the agent must
  run scripts or tests itself. A non-empty "denied" in the JSON means it was refused something it tried.
- Long prompts, or prompts with backticks or quotes: use a quoted heredoc so the shell leaves them alone.
  As the input: pipette --json claude <<'EOF' ... EOF.  As the whole pipeline: pipette --json -f - <<'EOF' ... EOF
- Run pipette outside your command sandbox: it writes to ~/.local/state/pipette, and the agent CLIs it starts need
  the network and their own config directories.
- Ask another session what it knows: `pipette sessions --json` lists them; `pipette --json '@"its title" "question"'` asks
  a copy of it, so the session itself is never changed.
- Anything that may outlast your shell timeout: RUN=$(pipette --bg '...'), then `pipette wait $RUN --timeout 5m`
  (exit 124 means still running; wait again) and `pipette log $RUN` to see what it is doing right now.
```

## The three motivating loops

**Ensemble with cross-critique** (`examples/ensemble.pipe`):

```
(claude & codex & ollama:qwen3)
| (claude & codex & ollama:qwen3) "Here are answers from three models to: {task}
    Point out each answer's mistakes, then give your own best answer."
| claude "Using these critiques, write the single best final answer to: {task}"
```

**Fix/review loop** (`examples/fixloop.pipe`):

```
(codex! "Make the failing tests pass. Task: {task}"
 | `pytest -q`?
 | claude "Review the uncommitted change (git diff). Approve only if it is correct and minimal."?
)*5
```

**Long-running research loop** (`examples/research.pipe`). Run it with a log file and a budget, for example `pipette --log RESEARCH.md --max-cost 20 --timeout 8h -f examples/research.pipe "raise recall@10"`:

```
(
  claude "You lead research on this repo. Goal: {task}
          Propose ONE small, concrete experiment that is not in this log of earlier attempts:
          {log}"
  | claude:opus "Is this idea worth trying, genuinely new compared to the log, and small enough for one commit?"
    ? ( `git switch -q main && git switch -qc idea/{run}-{i}`?
      | codex! "Implement this idea on the current branch and commit it. Reply with the idea in one line, then what you changed."
      | `pytest -q`? )
    : "REJECTED: {}"
)**
```

Each round, the proposer sees the log, which records every earlier idea: rejected ones with the judge's reasons, and implemented ones with their test results. Approved ideas get their own branch. The loop runs until the budget, the timeout or `pipette stop`, and `pipette resume` picks it back up.

## Design notes

These are the choices that shape the language, and why:

- **One namespace of steps, four sigils.** Names are agents or saved pipes, backticks are shell, quotes are text, slashes are regexes. The whole grammar fits in `pipette help`, so a person or an agent can learn it in a minute.
- **`|` stops at the first failure.** This is `&&`-like rather than Unix pipe semantics: with paid agents downstream, carrying on after a failed step wastes money. Use `c ? a : b` to handle a failure.
- **Checks pass their input through, and failures carry feedback.** With that rule, a fixer, a test check and a judge compose into a loop without temp files or variables. The loop feeds each round's output, feedback included, into the next round.
- **One `?` serves as both postfix and branch.** `x?` is a check when nothing that could start a step follows it, and `x ? a : b` is a branch when something does. One token of lookahead keeps both short.
- **A parallel group can share one prompt.** `(a & b & c) "prompt"` avoids typing the prompt three times. Saved pipes take prompts the same way.
- **Durability by journal replay, not snapshots.** A step's identity is its position in the canonical pipeline, its loop iteration and a hash of its input. Re-running with recorded outputs reproduces every input downstream, so resuming needs no saved interpreter state. The canonical text has saved pipes inlined, so editing a saved pipe does not break a resume.
- **Budgets live in a chain of ledgers.** Nested pipettes find their ancestors' ledgers through `PIPETTE_LEDGERS` and charge each of them, which bounds the cost of agents calling pipette calling agents.

### Known limits and next steps

- `claude` steps run full Claude Code, so each call carries its agent context. That cost about $0.005 per call on Haiku and about $0.10 for a first Sonnet call in testing, mostly prompt-cache writes. Prefer `claude:haiku` or a local model for cheap text steps. In testing, `--tools ""` and `--system-prompt` made calls much larger, not smaller.
- Codex doesn't report dollars, so only `--max-calls` limits it. HTTP agents count dollars only when their config sets `price`.
- Fresh agents (`claude`, `codex`) forget everything between loop rounds; only the text carries over. Sessions (`@name`) do remember, because each run keeps talking to the same fork.
- Session titles are read from Claude Code's own transcript files (`~/.claude/projects`, the latest 300). If Claude Code changes that format, `@` by title stops working, but `@<session id>` keeps working.
- The final step's output is printed when it finishes; it does not stream.
- The `codex` adapter follows the documented `codex exec` flags but has not been run against a real Codex install yet.
