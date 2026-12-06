"""Sandboxed filesystem tools for OpenAgent.

Strictly confines file operations to a configured workspace root directory.

Copyright 2026 The OpenAgent Contributors
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import errno
import fnmatch
import os
import shutil
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from itertools import islice
from pathlib import Path
from time import monotonic
from typing import Any

import regex as regex_engine

from openagent.core.types import ToolParam
from openagent.tools.base import DangerLevel, Tool, ToolResult, bounded_output

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_SCAN_ITEMS = 10000
MAX_OUTPUT_CHARS = 100000
MAX_READ_LINES = 2000
MAX_GREP_RESULTS = 5000
GREP_REGEX_FILE_TIMEOUT = 0.05
DEFAULT_IGNORES = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", ".tox"}


def _read_bounded(target: Path) -> bytes:
    with target.open("rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("File exceeds 2 MB size limit")
    return data


@dataclass
class _ScanStatus:
    truncated: bool = False

    def format_results(self, matches: list[str], no_matches: str) -> str:
        if not matches:
            matches = [f"{no_matches} in scanned entries." if self.truncated else f"{no_matches}."]
        notice = ""
        if self.truncated:
            notice = f"[Scan truncated at {MAX_SCAN_ITEMS} entries. Results may be incomplete.]\n"
        return notice + "\n".join(matches)[: MAX_OUTPUT_CHARS - len(notice)]


def _walk(
    root: Path, workspace: Path, status: _ScanStatus | None = None,
    *, include_globs: list[str] | None = None, exclude_subtrees: list[str] | None = None,
) -> Iterator[Path]:
    """Bound traversal and prune dependency directories and symlinks before descent."""
    def visit_directory(path: Path) -> bool:
        if not include_globs and not exclude_subtrees:
            return True
        rel = path.relative_to(workspace).as_posix()
        if any(_glob_matches(rel, pattern) for pattern in exclude_subtrees or []):
            return False
        return path == workspace or not include_globs or any(
            _glob_matches(rel, pattern, allow_descendants=True) for pattern in include_globs
        )

    if not visit_directory(root):
        return
    count = 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        parent = Path(directory)
        dirs[:] = sorted(
            d for d in dirs if d not in DEFAULT_IGNORES and not (parent / d).is_symlink()
            and visit_directory(parent / d)
        )
        for name in sorted(dirs + files):
            item = parent / name
            if item.is_symlink() or not item.resolve().is_relative_to(workspace):
                continue
            if count >= MAX_SCAN_ITEMS:
                if status is not None:
                    status.truncated = True
                return
            yield item
            count += 1


def _glob_matches(path: str, pattern: str, *, allow_descendants: bool = False) -> bool:
    """Match a relative path, or check whether a directory may contain a match."""
    parts = tuple(path.split("/"))
    tokens = tuple(pattern.replace("\\", "/").split("/"))

    @cache
    def match(i: int, j: int) -> bool:
        if j == len(tokens):
            return i == len(parts) and not allow_descendants
        if allow_descendants and i == len(parts):
            return True
        if tokens[j] == "**":
            return match(i, j + 1) or (i < len(parts) and match(i + 1, j))
        return i < len(parts) and fnmatch.fnmatchcase(parts[i], tokens[j]) and match(i + 1, j + 1)

    return match(0, 0)


def _atomic_write(target: Path, content: str, overwrite: bool = True) -> None:
    """Write UTF-8 bytes without newline translation; publish only complete content."""
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        if target.exists():
            shutil.copymode(target, temporary)
        if overwrite:
            os.replace(temporary, target)
        else:
            # Hard-link publication preserves exclusive-create semantics under races.
            try:
                os.link(temporary, target)
            except OSError as exc:
                if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM, errno.EXDEV) and getattr(exc, "winerror", None) not in (1, 17, 50):
                    raise
                # Fallback is exclusive, but readers may observe the copy in progress.
                with target.open("xb") as output:
                    try:
                        with temporary.open("rb") as source:
                            shutil.copyfileobj(source, output)
                        output.flush()
                        os.fsync(output.fileno())
                    except BaseException:
                        output.close()
                        target.unlink(missing_ok=True)
                        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def resolve_sandboxed_path(workspace_root: Path, path: str | Path) -> Path:
    """Resolve a path relative to workspace_root and ensure it does not escape.

    Raises PermissionError if path resolves outside workspace_root.
    """
    ws_root = workspace_root.resolve()
    target = Path(path)
    if not target.is_absolute():
        target = ws_root / target
    target = target.resolve()

    if not target.is_relative_to(ws_root):
        raise PermissionError(
            f"Access denied: path '{path}' resolves outside workspace root '{ws_root}'"
        )
    return target


class BaseFSTool(Tool):
    """Base class for filesystem tools with sandbox root."""

    def __init__(self, workspace_root: Path | str) -> None:
        super().__init__()
        self.workspace_root = Path(workspace_root).resolve()

    def _resolve(self, path: str | Path) -> Path:
        return resolve_sandboxed_path(self.workspace_root, path)

    def preflight(self, **kwargs: Any) -> None:
        """Check cheap write preconditions before reserving checkpoint storage."""

    def _preflight_text_file(self, path: str | Path) -> None:
        target = self._resolve(path)
        if not target.is_file():
            raise ValueError("Path is not a regular file")
        if target.stat().st_size > MAX_FILE_BYTES:
            raise ValueError("File exceeds 2 MB size limit")


class ReadFileTool(BaseFSTool):
    """Tool to read files with 1-indexed line viewing."""

    name = "read_file"
    description = "Read lines from a file within the workspace with 1-indexed line viewing."
    danger: DangerLevel = "none"

    def __init__(self, workspace_root: Path | str) -> None:
        super().__init__(workspace_root)
        self.params = [
            ToolParam(name="path", type="string", description="Path to file"),
            ToolParam(
                name="offset",
                type="integer",
                description="1-indexed starting line number",
                required=False,
                default=1,
            ),
            ToolParam(
                name="limit",
                type="integer",
                description=f"Maximum number of lines to return (up to {MAX_READ_LINES})",
                required=False,
                default=MAX_READ_LINES,
            ),
        ]

    async def execute(self, **kwargs: Any) -> ToolResult:
        call_id = str(kwargs.get("call_id", ""))
        path = str(kwargs.get("path", ""))
        offset = int(kwargs.get("offset", 1))
        limit = max(1, min(int(kwargs.get("limit", MAX_READ_LINES)), MAX_READ_LINES))

        if not path:
            return ToolResult(call_id=call_id, output="Parameter 'path' is required.", is_error=True)

        try:
            target = self._resolve(path)
        except PermissionError as exc:
            return ToolResult(call_id=call_id, output=str(exc), is_error=True)

        if not target.exists():
            return ToolResult(
                call_id=call_id,
                output=f"File not found: '{path}'",
                is_error=True,
            )
        if not target.is_file():
            return ToolResult(
                call_id=call_id,
                output=f"Path is not a regular file: '{path}'",
                is_error=True,
            )

        try:
            if target.stat().st_size > MAX_FILE_BYTES:
                raise ValueError("File exceeds 2 MB size limit")
            data = _read_bounded(target)
            if b"\x00" in data[:8192]:
                raise ValueError("Binary files cannot be read as text")
            content = data.decode("utf-8", errors="replace")
        except Exception as exc:
            return ToolResult(
                call_id=call_id,
                output=f"Error reading file '{path}': {exc}",
                is_error=True,
            )

        lines = content.splitlines()
        total_lines = len(lines)
        start_idx = max(1, offset)
        if start_idx > total_lines:
            if total_lines == 0 and start_idx == 1:
                return ToolResult(call_id=call_id, output="[File is empty.]")
            noun = "line" if total_lines == 1 else "lines"
            return ToolResult(
                call_id=call_id,
                output=f"[Offset {start_idx} is past EOF. File has {total_lines} {noun}.]",
            )

        end_idx = min(start_idx - 1 + limit, total_lines)
        selected_lines = lines[start_idx - 1 : end_idx]
        formatted = [f"{i}: {line}" for i, line in enumerate(selected_lines, start=start_idx)]
        output = "\n".join(formatted)
        notice = ""
        if end_idx < total_lines:
            notice = f"[Showing lines {start_idx}-{end_idx} of {total_lines}. Continue with offset={end_idx + 1}.]\n"
        if len(notice) + len(output) > MAX_OUTPUT_CHARS:
            notice = f"[Output truncated at {MAX_OUTPUT_CHARS} characters. Started at line {start_idx} of {total_lines}.]\n"
        return ToolResult(call_id=call_id, output=notice + output[: MAX_OUTPUT_CHARS - len(notice)])


class WriteFileTool(BaseFSTool):
    """Tool to write files within workspace, auto-creating parent directories."""

    name = "write_file"
    description = "Write text content to a file within the workspace."
    danger: DangerLevel = "write"

    def __init__(self, workspace_root: Path | str) -> None:
        super().__init__(workspace_root)
        self.params = [
            ToolParam(name="path", type="string", description="Path to file"),
            ToolParam(name="content", type="string", description="Text content to write"),
            ToolParam(
                name="overwrite",
                type="boolean",
                description="Whether to overwrite existing file",
                required=False,
                default=True,
            ),
        ]

    @staticmethod
    def _validate_target(target: Path, path: str, content: str, overwrite: bool) -> None:
        if target.exists() and not overwrite:
            raise FileExistsError(f"File already exists: '{path}'. Set overwrite=True to overwrite.")
        if target.is_dir():
            raise ValueError(f"Target path '{path}' is a directory.")
        if len(content.encode("utf-8")) > MAX_FILE_BYTES:
            raise ValueError("File exceeds 2 MB size limit")

    def preflight(self, **kwargs: Any) -> None:
        path = str(kwargs.get("path", ""))
        if not path:
            raise ValueError("Parameter 'path' is required.")
        self._validate_target(self._resolve(path), path, str(kwargs.get("content", "")), bool(kwargs.get("overwrite", True)))

    async def execute(self, **kwargs: Any) -> ToolResult:
        call_id = str(kwargs.get("call_id", ""))
        path = str(kwargs.get("path", ""))
        content = str(kwargs.get("content", ""))
        overwrite = bool(kwargs.get("overwrite", True))

        if not path:
            return ToolResult(call_id=call_id, output="Parameter 'path' is required.", is_error=True)

        try:
            target = self._resolve(path)
        except PermissionError as exc:
            return ToolResult(call_id=call_id, output=str(exc), is_error=True)

        try:
            self._validate_target(target, path, content, overwrite)
        except (ValueError, FileExistsError) as exc:
            return ToolResult(call_id=call_id, output=str(exc), is_error=True)

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write(target, content, overwrite=overwrite)
        except Exception as exc:
            return ToolResult(
                call_id=call_id,
                output=f"Error writing file '{path}': {exc}",
                is_error=True,
            )

        return ToolResult(
            call_id=call_id,
            output=f"Successfully wrote {len(content)} characters to {path}",
        )


class EditFileTool(BaseFSTool):
    """Tool for precise string replacement with uniqueness validation."""

    name = "edit_file"
    description = (
        "Replace an exact string in a file with new text. The target string must be unique."
    )
    danger: DangerLevel = "write"

    def __init__(self, workspace_root: Path | str) -> None:
        super().__init__(workspace_root)
        self.params = [
            ToolParam(name="path", type="string", description="Path to file"),
            ToolParam(
                name="old_str",
                type="string",
                description="Exact text to replace (must appear exactly once)",
            ),
            ToolParam(name="new_str", type="string", description="Replacement text"),
        ]

    def preflight(self, **kwargs: Any) -> None:
        if not kwargs.get("old_str"):
            raise ValueError("Parameter 'old_str' cannot be empty.")
        self._preflight_text_file(kwargs.get("path", ""))

    async def execute(self, **kwargs: Any) -> ToolResult:
        call_id = str(kwargs.get("call_id", ""))
        path = str(kwargs.get("path", ""))
        old_str = str(kwargs.get("old_str", ""))
        new_str = str(kwargs.get("new_str", ""))

        if not path:
            return ToolResult(call_id=call_id, output="Parameter 'path' is required.", is_error=True)
        if not old_str:
            return ToolResult(call_id=call_id, output="Parameter 'old_str' cannot be empty.", is_error=True)

        try:
            target = self._resolve(path)
        except PermissionError as exc:
            return ToolResult(call_id=call_id, output=str(exc), is_error=True)

        if not target.exists():
            return ToolResult(
                call_id=call_id,
                output=f"File not found: '{path}'",
                is_error=True,
            )
        if not target.is_file():
            return ToolResult(
                call_id=call_id,
                output=f"Path is not a regular file: '{path}'",
                is_error=True,
            )

        try:
            content = _read_bounded(target).decode("utf-8")
        except Exception as exc:
            return ToolResult(
                call_id=call_id,
                output=f"Error reading file '{path}': {exc}",
                is_error=True,
            )

        crlf_only = "\r\n" in content and content.count("\r\n") == content.count("\n")
        if crlf_only:
            old_str = old_str.replace("\r\n", "\n").replace("\n", "\r\n")
            new_str = new_str.replace("\r\n", "\n").replace("\n", "\r\n")
        occurrences = content.count(old_str)
        if occurrences == 0:
            return ToolResult(
                call_id=call_id,
                output=f"Target string not found in '{path}'.",
                is_error=True,
            )
        if occurrences > 1:
            return ToolResult(
                call_id=call_id,
                output=f"Target string found {occurrences} times in '{path}'. Must be unique.",
                is_error=True,
            )

        new_content = content.replace(old_str, new_str, 1)
        try:
            if len(new_content.encode("utf-8")) > MAX_FILE_BYTES:
                raise ValueError("Edited file exceeds 2 MB size limit")
            _atomic_write(target, new_content)
        except Exception as exc:
            return ToolResult(
                call_id=call_id,
                output=f"Error writing edited file '{path}': {exc}",
                is_error=True,
            )

        return ToolResult(call_id=call_id, output=f"Successfully edited '{path}'.")


class ListDirectoryTool(BaseFSTool):
    """Tool to list directory contents."""

    name = "list_directory"
    description = "List files and directories in a given path within the workspace."
    danger: DangerLevel = "none"

    def __init__(self, workspace_root: Path | str) -> None:
        super().__init__(workspace_root)
        self.params = [
            ToolParam(
                name="path",
                type="string",
                description="Path to directory",
                required=False,
                default=".",
            ),
            ToolParam(
                name="recursive",
                type="boolean",
                description="Whether to list recursively",
                required=False,
                default=False,
            ),
            ToolParam(
                name="max_items",
                type="integer",
                description="Maximum number of items to return",
                required=False,
                default=200,
            ),
        ]

    async def execute(self, **kwargs: Any) -> ToolResult:
        call_id = str(kwargs.get("call_id", ""))
        path = str(kwargs.get("path", "."))
        recursive = bool(kwargs.get("recursive", False))
        max_items = max(1, min(int(kwargs.get("max_items", 200)), 1000))

        try:
            target = self._resolve(path)
        except PermissionError as exc:
            return ToolResult(call_id=call_id, output=str(exc), is_error=True)

        if not target.exists() or not target.is_dir():
            return ToolResult(
                call_id=call_id,
                output=f"Directory not found: '{path}'",
                is_error=True,
            )

        try:
            source = _walk(target, self.workspace_root) if recursive else (p for p in target.iterdir() if not p.is_symlink())
            entries = list(islice(source, max_items + 1))
        except Exception as exc:
            return ToolResult(
                call_id=call_id,
                output=f"Error reading directory '{path}': {exc}",
                is_error=True,
            )

        total = len(entries)
        items_slice = entries[:max_items]
        lines = []
        for entry in items_slice:
            try:
                rel = entry.relative_to(target)
                if entry.is_dir():
                    lines.append(f"[DIR]  {rel}/")
                else:
                    lines.append(f"[FILE] {rel} ({entry.stat().st_size} bytes)")
            except Exception:
                continue

        if total > max_items:
            lines.append(f"... (truncated, showing {max_items} items)")

        output = "\n".join(lines) if lines else "(empty directory)"
        return ToolResult(call_id=call_id, output=output)


class GlobFindTool(BaseFSTool):
    """Tool to find files matching a glob pattern within the workspace."""

    name = "glob_find"
    description = "Find files matching a glob pattern within the workspace."
    danger: DangerLevel = "none"

    def __init__(self, workspace_root: Path | str) -> None:
        super().__init__(workspace_root)
        self.params = [
            ToolParam(
                name="pattern",
                type="string",
                description="Glob pattern (e.g. *.py, **/*.md)",
            ),
            ToolParam(
                name="path",
                type="string",
                description="Base path to search from",
                required=False,
                default=".",
            ),
        ]

    async def execute(self, **kwargs: Any) -> ToolResult:
        call_id = str(kwargs.get("call_id", ""))
        pattern = str(kwargs.get("pattern", ""))
        path = str(kwargs.get("path", "."))

        try:
            target = self._resolve(path)
        except PermissionError as exc:
            return ToolResult(call_id=call_id, output=str(exc), is_error=True)

        if not target.exists() or not target.is_dir():
            return ToolResult(
                call_id=call_id,
                output=f"Directory not found: '{path}'",
                is_error=True,
            )

        scan = _ScanStatus()
        try:
            if not pattern or Path(pattern).is_absolute() or ".." in Path(pattern).parts:
                raise ValueError("Pattern must stay within the search directory")
            matches = [
                p for p in _walk(target, self.workspace_root, scan)
                if _glob_matches(p.relative_to(target).as_posix(), pattern)
            ]
        except Exception as exc:
            return ToolResult(
                call_id=call_id,
                output=f"Invalid glob pattern or error: {exc}",
                is_error=True,
            )

        rel_paths = []
        for m in matches:
            try:
                if m.resolve().is_relative_to(self.workspace_root):
                    rel_paths.append(str(m.relative_to(target)))
            except Exception:
                continue

        return ToolResult(call_id=call_id, output=scan.format_results(rel_paths[:1000], "No files matched pattern"))


class GrepSearchTool(BaseFSTool):
    """Tool to search file content matching a query string."""

    name = "grep_search"
    description = "Search workspace files using literal text or a bounded regex, with optional file globs."
    danger: DangerLevel = "none"

    def __init__(self, workspace_root: Path | str) -> None:
        super().__init__(workspace_root)
        self.params = [
            ToolParam(
                name="query",
                type="string",
                description="Text or pattern to search for",
                min_length=1,
            ),
            ToolParam(
                name="path",
                type="string",
                description="Base path to search from",
                required=False,
                default=".",
            ),
            ToolParam(
                name="case_sensitive",
                type="boolean",
                description="Whether the search is case-sensitive",
                required=False,
                default=True,
            ),
            ToolParam("regex", "boolean", "Interpret query as a regex (50 ms budget per file)",
                      required=False, default=False),
            ToolParam("include", "array", "File globs relative to workspace root; empty means all files",
                      required=False, items={"type": "string"}),
            ToolParam("exclude", "array", "File globs to exclude, relative to workspace root",
                      required=False, items={"type": "string"}),
            ToolParam("max_results", "integer", "Maximum matching lines (1-5000, default 500)",
                      required=False, default=500),
        ]

    async def execute(self, **kwargs: Any) -> ToolResult:
        call_id = str(kwargs.get("call_id", ""))
        query = str(kwargs.get("query", ""))
        if not query.strip():
            return ToolResult(call_id=call_id, output="Query must not be empty.", is_error=True)
        path = str(kwargs.get("path", "."))
        case_sensitive = bool(kwargs.get("case_sensitive", True))
        use_regex = kwargs.get("regex", False)
        max_results = kwargs.get("max_results", 500)
        filters: dict[str, list[str]] = {}
        try:
            if type(use_regex) is not bool:
                raise ValueError("regex must be a boolean")
            if type(max_results) is not int or not 1 <= max_results <= MAX_GREP_RESULTS:
                raise ValueError(f"max_results must be an integer between 1 and {MAX_GREP_RESULTS}")
            for key in ("include", "exclude"):
                patterns = kwargs.get(key, [])
                if not isinstance(patterns, list) or any(not isinstance(p, str) or not p for p in patterns):
                    raise ValueError(f"{key} must be an array of nonempty file globs")
                patterns = [p.replace("\\", "/") for p in patterns]
                if any(Path(p).is_absolute() or ".." in Path(p).parts for p in patterns):
                    raise ValueError(f"{key} globs must be relative to the workspace root")
                filters[key] = patterns
            pattern = (regex_engine.compile(
                query, regex_engine.VERSION0 | (0 if case_sensitive else regex_engine.IGNORECASE),
            ) if use_regex else None)
        except (ValueError, regex_engine.error) as exc:
            return ToolResult(call_id=call_id, output=f"Invalid search options or regex: {exc}", is_error=True)

        try:
            target = self._resolve(path)
        except PermissionError as exc:
            return ToolResult(call_id=call_id, output=str(exc), is_error=True)

        if not target.exists():
            return ToolResult(
                call_id=call_id,
                output=f"Directory not found: '{path}'",
                is_error=True,
            )

        matches: list[str] = []
        timeouts: list[str] = []
        result_limit = False
        truncated_lines = False
        scan = _ScanStatus()
        subtrees = [p for p in filters["exclude"] if p == "**" or p.endswith("/**")]
        target_files = (_walk(target, self.workspace_root, scan, include_globs=filters["include"],
                              exclude_subtrees=subtrees)
                        if target.is_dir() else [target])

        query_cmp = query if case_sensitive else query.lower()

        for f in target_files:
            if not f.is_file():
                continue
            try:
                if not f.resolve().is_relative_to(self.workspace_root):
                    continue
                rel = f.relative_to(self.workspace_root).as_posix()
                if filters["include"] and not any(_glob_matches(rel, p) for p in filters["include"]):
                    continue
                if any(_glob_matches(rel, p) for p in filters["exclude"]):
                    continue
            except Exception:
                continue
            try:
                if f.stat().st_size > MAX_FILE_BYTES:
                    continue
                data = _read_bounded(f)
                if b"\x00" in data[:8192]:
                    continue
                content = data.decode("utf-8", errors="replace")
            except Exception:
                continue

            file_matches: list[str] = []
            file_truncated = False
            remaining = max_results - len(matches)
            deadline = monotonic() + GREP_REGEX_FILE_TIMEOUT
            try:
                for idx, line in enumerate(content.splitlines(), start=1):
                    if pattern is not None:
                        budget = deadline - monotonic()
                        if budget <= 0:
                            raise TimeoutError
                        matched = pattern.search(line, timeout=budget) is not None
                    else:
                        matched = query_cmp in (line if case_sensitive else line.lower())
                    if matched:
                        excerpt = line[:2000]
                        if len(line) > 2000:
                            excerpt += " ... [line truncated]"
                            file_truncated = True
                        file_matches.append(f"{rel}:{idx}: {excerpt}")
                        if len(file_matches) > remaining:
                            break
            except TimeoutError:
                timeouts.append(rel)
                continue
            matches.extend(file_matches[:remaining])
            truncated_lines = truncated_lines or file_truncated
            if len(file_matches) > remaining:
                result_limit = True
                break

        notices = []
        if scan.truncated:
            notices.append(f"[Scan truncated at {MAX_SCAN_ITEMS} entries. Results may be incomplete.]")
        if result_limit:
            notices.append(f"[Results truncated at {max_results} matches. Results may be incomplete.]")
        if timeouts:
            examples = ", ".join(timeouts[:10]) + (", ..." if len(timeouts) > 10 else "")
            notices.append(f"[Regex timed out; skipped {len(timeouts)} file(s): {examples}. Results may be incomplete.]")
        if not matches:
            matches = ["No matches found for query in scanned entries." if scan.truncated or timeouts
                       else "No matches found for query."]
        text = "\n".join([*notices, *matches])
        output = bounded_output(text)
        incomplete = scan.truncated or result_limit or bool(timeouts) or truncated_lines or output != text
        return ToolResult(call_id=call_id, output=output,
                          metadata={"truncated": True} if incomplete else {})


class DeleteFileTool(BaseFSTool):
    """Delete a regular file within the workspace; never remove directories."""
    name = "delete_file"
    description = "Delete a file within the workspace."
    danger: DangerLevel = "write"

    def __init__(self, workspace_root: Path | str) -> None:
        super().__init__(workspace_root)
        self.params = [ToolParam(name="path", type="string", description="File to delete")]

    async def execute(self, **kwargs: Any) -> ToolResult:
        call_id = str(kwargs.get("call_id", ""))
        try:
            target = self._resolve(kwargs.get("path", ""))
            if not target.is_file():
                raise ValueError("Path is not a regular file")
            target.unlink()
            return ToolResult(call_id, "Successfully deleted file.")
        except Exception as exc:
            return ToolResult(call_id, str(exc), True)


class MoveFileTool(BaseFSTool):
    """Move a regular file, refusing to overwrite any existing destination."""
    name = "move_file"
    description = "Move or rename a file within the workspace without overwriting."
    danger: DangerLevel = "write"

    def __init__(self, workspace_root: Path | str) -> None:
        super().__init__(workspace_root)
        self.params = [ToolParam(name="source", type="string", description="Source file"), ToolParam(name="destination", type="string", description="Destination file")]

    @staticmethod
    def _validate_paths(source: Path, destination: Path) -> None:
        if not source.is_file():
            raise ValueError("Source is not a regular file")
        if destination.exists():
            raise FileExistsError("Destination already exists")

    def preflight(self, **kwargs: Any) -> None:
        self._validate_paths(self._resolve(kwargs.get("source", "")), self._resolve(kwargs.get("destination", "")))

    async def execute(self, **kwargs: Any) -> ToolResult:
        call_id = str(kwargs.get("call_id", ""))
        try:
            source = self._resolve(kwargs.get("source", ""))
            destination = self._resolve(kwargs.get("destination", ""))
            self._validate_paths(source, destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, destination)
            except OSError as exc:
                if exc.errno not in (errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM) and getattr(exc, "winerror", None) not in (1, 17, 50):
                    raise
                # Exclusive creation preserves the no-overwrite contract across drives.
                with destination.open("xb") as output:
                    try:
                        with source.open("rb") as input_file:
                            shutil.copyfileobj(input_file, output)
                        output.flush()
                        os.fsync(output.fileno())
                    except BaseException:
                        output.close()
                        destination.unlink(missing_ok=True)
                        raise
                try:
                    shutil.copystat(source, destination)
                except BaseException:
                    destination.unlink(missing_ok=True)
                    raise
            try:
                source.unlink()
            except BaseException:
                destination.unlink(missing_ok=True)
                raise
            return ToolResult(call_id, "Successfully moved file.")
        except Exception as exc:
            return ToolResult(call_id, str(exc), True)


def create_fs_tools(workspace_root: Path | str) -> list[Tool]:
    """Create all standard sandboxed filesystem tools bound to the workspace root."""
    from openagent.tools.patch import ApplyPatchTool

    return [
        ReadFileTool(workspace_root),
        WriteFileTool(workspace_root),
        EditFileTool(workspace_root),
        ListDirectoryTool(workspace_root),
        GlobFindTool(workspace_root),
        GrepSearchTool(workspace_root),
        DeleteFileTool(workspace_root),
        MoveFileTool(workspace_root),
        ApplyPatchTool(workspace_root),
    ]
