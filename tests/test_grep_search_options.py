import pytest

from openagent.core.types import ToolCall
from openagent.tools.fs import GrepSearchTool
from openagent.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_default_search_is_literal(tmp_path):
    (tmp_path / "sample.py").write_text("aXXb\na.*b\n", encoding="utf-8")
    result = await GrepSearchTool(tmp_path).execute(query="a.*b")
    assert result.output == "sample.py:2: a.*b"


@pytest.mark.asyncio
@pytest.mark.parametrize("case_sensitive,expected", [
    (True, ["sample.py:1: def foo():"]),
    (False, ["sample.py:1: def foo():", "sample.py:2: DEF BAR():"]),
])
async def test_regex_search_supports_anchors_groups_and_case_option(tmp_path, case_sensitive, expected):
    (tmp_path / "sample.py").write_text("def foo():\nDEF BAR():\ndef baz():\n", encoding="utf-8")
    registry = ToolRegistry([GrepSearchTool(tmp_path)])
    result = await registry.execute_call(ToolCall(id="search", name="grep_search", arguments={
        "query": r"^def (foo|bar)\b", "regex": True, "case_sensitive": case_sensitive,
    }))
    assert not result.is_error
    assert result.output.splitlines() == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("path", [".", "src", "src/main.py"])
@pytest.mark.parametrize("include", [["src/**/*.py"], [r"src\**\*.py"]])
async def test_file_filters_use_workspace_relative_paths_and_skip_excluded_reads(tmp_path, monkeypatch, path, include):
    import openagent.tools.fs as fs

    for name in ["src/main.py", "src/skip.py", "src/main.js", "tests/test_main.py"]:
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.write_text("needle\n", encoding="utf-8")
    original = fs._read_bounded
    opened = []

    def read(target):
        opened.append(target.relative_to(tmp_path).as_posix())
        return original(target)

    monkeypatch.setattr(fs, "_read_bounded", read)
    result = await GrepSearchTool(tmp_path).execute(
        query="needle", path=path, include=include, exclude=["**/skip.py"],
    )
    assert not result.is_error
    assert result.output == "src/main.py:1: needle"
    assert opened == ["src/main.py"]


@pytest.mark.asyncio
async def test_invalid_regex_returns_tool_error(tmp_path):
    result = await GrepSearchTool(tmp_path).execute(query="(", regex=True)
    assert result.is_error
    assert "regex" in result.output.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [
    {"include": "*.py"}, {"exclude": [1]}, {"include": ["../*.py"]},
    {"max_results": 0}, {"max_results": 5001}, {"max_results": True},
])
async def test_invalid_search_options_are_rejected(tmp_path, options):
    result = await GrepSearchTool(tmp_path).execute(query="needle", **options)
    assert result.is_error


@pytest.mark.asyncio
@pytest.mark.parametrize("max_results", [1, 3, 501])
async def test_result_limit_can_be_lowered_or_raised(tmp_path, max_results):
    (tmp_path / "many.txt").write_text("needle\n" * 510, encoding="utf-8")
    result = await GrepSearchTool(tmp_path).execute(query="needle", max_results=max_results)
    lines = [line for line in result.output.splitlines() if line.startswith("many.txt:")]
    assert len(lines) == max_results
    assert "truncated" in result.output.lower()
    assert result.metadata.get("truncated") is True


@pytest.mark.asyncio
async def test_default_result_limit_remains_500(tmp_path):
    (tmp_path / "many.txt").write_text("needle\n" * 501, encoding="utf-8")
    result = await GrepSearchTool(tmp_path).execute(query="needle")
    assert len([row for row in result.output.splitlines() if row.startswith("many.txt:")]) == 500
    assert "truncated at 500 matches" in result.output


@pytest.mark.asyncio
async def test_zero_width_regex_matches_each_line_once(tmp_path):
    (tmp_path / "lines.txt").write_text("a\n\nb\n", encoding="utf-8")
    result = await GrepSearchTool(tmp_path).execute(query="^", regex=True)
    assert result.output.splitlines() == ["lines.txt:1: a", "lines.txt:2: ", "lines.txt:3: b"]


@pytest.mark.asyncio
async def test_line_excerpt_reports_truncation(tmp_path):
    (tmp_path / "line.txt").write_text("needle " + "x" * 3000, encoding="utf-8")
    result = await GrepSearchTool(tmp_path).execute(query="needle")
    assert result.output.endswith(" ... [line truncated]")
    assert result.metadata.get("truncated") is True


@pytest.mark.asyncio
async def test_excluded_subtree_does_not_spend_scan_budget(tmp_path, monkeypatch):
    monkeypatch.setattr("openagent.tools.fs.MAX_SCAN_ITEMS", 3)
    directory = tmp_path / "a_excluded"
    directory.mkdir()
    for index in range(10):
        (directory / f"{index}.txt").write_text("needle", encoding="utf-8")
    (tmp_path / "z.py").write_text("needle", encoding="utf-8")
    result = await GrepSearchTool(tmp_path).execute(query="needle", exclude=["a_excluded/**"])
    assert result.output == "z.py:1: needle"
    assert not result.metadata.get("truncated")


@pytest.mark.asyncio
@pytest.mark.parametrize("include", ["src/**/*.py", "s?c/**/*.py"])
async def test_include_prunes_unrelated_subtrees_before_the_scan_limit(tmp_path, monkeypatch, include):
    monkeypatch.setattr("openagent.tools.fs.MAX_SCAN_ITEMS", 3)
    unrelated = tmp_path / "a_unrelated"
    unrelated.mkdir()
    for index in range(5):
        (unrelated / f"{index}.py").write_text("needle", encoding="utf-8")
    source = tmp_path / "src"
    source.mkdir()
    (source / "wanted.py").write_text("needle", encoding="utf-8")

    result = await GrepSearchTool(tmp_path).execute(query="needle", include=[include])

    assert result.output == "src/wanted.py:1: needle"
    assert not result.metadata.get("truncated")


@pytest.mark.asyncio
async def test_file_exclusion_does_not_prune_a_similarly_named_directory(tmp_path):
    directory = tmp_path / "module.py"
    directory.mkdir()
    (directory / "keep.js").write_text("needle", encoding="utf-8")
    result = await GrepSearchTool(tmp_path).execute(query="needle", exclude=["**/*.py"])
    assert result.output == "module.py/keep.js:1: needle"


@pytest.mark.asyncio
async def test_exact_result_limit_is_not_reported_as_truncated(tmp_path):
    (tmp_path / "two.txt").write_text("needle\nneedle\n", encoding="utf-8")
    result = await GrepSearchTool(tmp_path).execute(query="needle", max_results=2)
    assert result.output.splitlines() == ["two.txt:1: needle", "two.txt:2: needle"]
    assert "truncated" not in result.output.lower()


@pytest.mark.asyncio
async def test_regex_timeout_skips_entire_file_and_continues_search(tmp_path):
    (tmp_path / "a_slow.txt").write_text("a\n" + "a" * 100000 + "!\n", encoding="utf-8")
    (tmp_path / "b_fast.txt").write_text("a\n", encoding="utf-8")
    result = await GrepSearchTool(tmp_path).execute(query=r"(a+)+$", regex=True)
    assert not result.is_error
    assert "timed out" in result.output.lower()
    assert "a_slow.txt" in result.output
    assert "a_slow.txt:1:" not in result.output
    assert "b_fast.txt:1: a" in result.output
    assert result.metadata.get("truncated") is True


@pytest.mark.asyncio
async def test_unicode_output_byte_cap_is_reported(tmp_path):
    (tmp_path / "large.txt").write_text(("needle " + "한" * 1500 + "\n") * 100, encoding="utf-8")
    result = await GrepSearchTool(tmp_path).execute(query="needle")
    assert len(result.output.encode("utf-8")) <= 100000
    assert "truncated" in result.output.lower()
    assert result.metadata.get("truncated") is True
