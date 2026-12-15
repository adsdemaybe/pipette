import pytest

from pipette.lang import (Agent, Check, Cond, Lit, Loop, Par, PipeSyntaxError, Pipe, Regex, Seq, Shell, parse,
                          unparse)


def test_pipe_binds_looser_than_parallel():
    n = parse("a | b & c | d")
    assert isinstance(n, Seq) and len(n.items) == 3
    assert isinstance(n.items[1], Par) and [x.name for x in n.items[1].items] == ["b", "c"]


def test_postfix_check_vs_branch():
    n = parse("a? | b")
    assert isinstance(n.items[0], Check)
    n = parse('a "ok?" ? b : c')
    assert isinstance(n, Cond) and n.test.prompt == "ok?" and n.other.name == "c"
    n = parse('a "ok?"? ? b')  # an explicit check as the test is the same thing
    assert isinstance(n, Cond) and isinstance(n.test, Agent) and n.other is None


def test_then_branch_runs_to_colon_and_else_binds_tight():
    n = parse('x | j ? a | b : c | d')
    assert isinstance(n, Seq) and len(n.items) == 3
    cond = n.items[1]
    assert isinstance(cond, Cond) and isinstance(cond.then, Seq) and cond.other.name == "c"
    assert n.items[2].name == "d"


def test_loops():
    n = parse("(a | b)*3")
    assert isinstance(n, Loop) and n.n == 3 and not n.forever
    n = parse("(a)**")
    assert isinstance(n, Loop) and n.forever and n.n is None
    n = parse("a* *")  # a loop of a loop is not "forever"
    assert isinstance(n, Loop) and isinstance(n.body, Loop) and not n.forever


def test_prompt_and_write_modifiers():
    n = parse('codex! "fix"')
    assert n.write and n.prompt == "fix"
    n = parse('codex "fix"!')
    assert n.write
    n = parse('(a & b "own") "shared"')
    assert [x.prompt for x in n.items] == ["shared", "own"]
    n = parse("(a & b)!")
    assert all(x.write for x in n.items)
    assert not any(x.run for x in n.items)


def test_double_bang_also_grants_commands():
    n = parse('claude!! "go"')
    assert n.write and n.run and unparse(n) == 'claude!! "go"'
    n = parse("(claude! & codex)!")  # a group's ! does not add up with an agent's own
    assert [(x.write, x.run) for x in n.items] == [(True, False)] * 2
    n = parse("(claude! & codex)!!")
    assert unparse(n) == "claude!! & codex!!"


def test_tokens():
    n = parse(r'"say \"hi\"\n" | `echo \`x\`` | /a\/b/i | py:./tools/x.py:fn | ollama:qwen2.5-coder:7b')
    lit, sh, rx, py, ol = n.items
    assert lit.text == 'say "hi"\n'
    assert sh.cmd == "echo `x`"
    assert (rx.pattern, rx.flags) == ("a/b", "i")
    assert py.name == "py:./tools/x.py:fn"
    assert ol.name == "ollama:qwen2.5-coder:7b"


def test_comments_and_newlines():
    n = parse("""
        # ask two models
        claude &   # first
        codex
        | claude "merge"
    """)
    assert isinstance(n, Seq) and isinstance(n.items[0], Par)


@pytest.mark.parametrize("src", [
    'a | b & c | d',
    '(a | b) & c',
    '(claude & codex) "q" | claude "merge {}"',
    '(codex! "fix: {task}" | `pytest -q`? | claude "review"?)*5',
    '(claude "idea {log}" | claude "worth it?" ? (`git switch -c x-{i}`? | claude! "do it") : "SKIP: {}")**',
    'a ? b : c ? d : e',
    '(a*)*',
    '/x\\/y/i? | "a\\"b"',
    '(a | b)? | c',
    'x ? (a & b) : c',
    '@"a b" "q" | @agy:x & @y!! | (@z & @"w v")! "p"',
])
def test_unparse_round_trips(src):
    once = unparse(parse(src))
    assert unparse(parse(once)) == once
    shapes = lambda n: [type(x).__name__ for x in __import__("pipette.lang", fromlist=["walk"]).walk(n)]
    assert shapes(parse(once)) == shapes(parse(src))


@pytest.mark.parametrize("src,msg", [
    ("", "empty"),
    ("claude codex", "two steps in a row"),
    ("a && b", "no &&"),
    ("a || b", "no ||"),
    ('claude "oops', "unterminated string"),
    ("`echo hi`!", "only apply to agents"),
    ("(a | b", "expected ')'"),
    ("a |", "ends early"),
    ("a > out.txt", "use `...`"),
    ("/[/", "bad regex"),
    ('"x" "y"', "two steps in a row"),
    ('`ls` "prompt"', "two steps in a row"),
])
def test_errors(src, msg):
    with pytest.raises(PipeSyntaxError) as e:
        parse(src)
    assert msg in str(e.value)


def test_saved_pipes_inline_and_take_prompts():
    pipes = {"trio": "claude & codex & mock", "rev": 'trio "review this" | claude "merge"'}
    n = parse('rev', pipes.get)
    assert isinstance(n, Pipe) and isinstance(n.body.items[0], Pipe)
    canon = unparse(n)
    assert canon == 'claude "review this" & codex "review this" & mock "review this" | claude "merge"'
    n = parse('trio "q"', pipes.get)
    assert all(a.prompt == "q" for a in n.body.items)


def test_recursive_pipe_is_an_error():
    with pytest.raises(PipeSyntaxError, match="nests too deeply"):
        parse("loop", {"loop": "a | loop"}.get)


def test_multiline_prompts_lose_layout_indentation():
    n = parse('''claude "first line
          second line
            indented more"''')
    assert n.prompt == "first line\nsecond line\n  indented more"


def test_sessions():
    a = parse('@auth "why?"')
    assert isinstance(a, Agent) and a.name == "@auth" and a.session and a.prompt == "why?"
    assert parse('@"my long title"!! "go"').title == '@"my long title"!!'
    assert parse('@agy:abc123 "q"').name == "@agy:abc123"
    assert parse('@agy:"Some Title"').title == '@agy:"Some Title"'
    assert parse("@1031c727").name == "@1031c727"
    loop = parse('(@a "x" | @b "y" | /AGREED/)*5')
    assert isinstance(loop, Loop) and [x.name for x in loop.body.items[:2]] == ["@a", "@b"]
    for src in ('@ "x"', "@", '@agy: "x"', '@"" "x"'):
        with pytest.raises(PipeSyntaxError, match="existing session"):
            parse(src)
