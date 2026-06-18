"""
extract.py
==========
Walk a codebase of .py files and extract every function and method as a
self-contained snippet (signature + body + location), saved to JSON.

Primary parser is Python's `ast` module (accurate). If a file has a syntax
error, we fall back to a regex scan so a single broken file doesn't sink the
whole run.

Run:
    python src/extract.py
"""

from __future__ import annotations

import ast
import json
import logging
import re
from pathlib import Path

from config import (
    CODEBASE_DIR,
    EXTRACTED_JSON,
    MAX_FILE_LINES,
    MAX_FUNC_LINES,
    SKIP_DIRS,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("extract")


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------
def iter_py_files(root: Path):
    """Yield every .py file under root, skipping junk directories."""
    for path in sorted(root.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        yield path


# ---------------------------------------------------------------------------
# AST extraction
# ---------------------------------------------------------------------------
def build_signature(node: ast.AST) -> str:
    """Reconstruct a clean `def name(args) -> ret:` line from an AST node."""
    kw = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args = ast.unparse(node.args)  # 3.9+
    ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{kw} {node.name}({args}){ret}:"


def make_record(node: ast.AST, source: str, qualname: str, rel_path: str) -> dict:
    """Turn one function node into a snippet record."""
    segment = ast.get_source_segment(source, node) or ""
    lines = segment.splitlines()
    truncated = len(lines) > MAX_FUNC_LINES
    code = "\n".join(lines[:MAX_FUNC_LINES])
    if truncated:
        code += "\n    # ... (truncated)"
    return {
        "file_path": rel_path,
        "function_name": qualname,
        "signature": build_signature(node),
        "code": code,
        "start_line": getattr(node, "lineno", -1),
    }


def collect(node: ast.AST, source: str, prefix: str, rel_path: str, out: list[dict]) -> None:
    """Recursively collect functions, tracking class/function qualified names.

    Handles top-level functions, class methods (prefixed with ClassName.),
    nested functions, and functions defined inside control-flow blocks.
    """
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qualname = prefix + child.name
            out.append(make_record(child, source, qualname, rel_path))
            collect(child, source, qualname + ".", rel_path, out)  # nested funcs
        elif isinstance(child, ast.ClassDef):
            collect(child, source, prefix + child.name + ".", rel_path, out)
        else:
            collect(child, source, prefix, rel_path, out)


# ---------------------------------------------------------------------------
# Regex fallback (for files that won't parse)
# ---------------------------------------------------------------------------
_DEF_RE = re.compile(r"^(\s*)(async\s+def|def)\s+(\w+)\s*\(")


def regex_extract(source: str, rel_path: str) -> list[dict]:
    """Best-effort extraction when ast.parse fails on a file."""
    out: list[dict] = []
    lines = source.splitlines()
    for i, line in enumerate(lines):
        m = _DEF_RE.match(line)
        if not m:
            continue
        indent = len(m.group(1))
        name = m.group(3)
        body = [line]
        # grab following lines until we dedent back to (or past) the def's level
        for j in range(i + 1, min(i + 1 + MAX_FUNC_LINES, len(lines))):
            nxt = lines[j]
            if nxt.strip() and (len(nxt) - len(nxt.lstrip())) <= indent:
                break
            body.append(nxt)
        out.append(
            {
                "file_path": rel_path,
                "function_name": name,
                "signature": line.strip().rstrip("\\").strip(),
                "code": "\n".join(body),
                "start_line": i + 1,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def extract_file(path: Path, rel_path: str) -> list[dict]:
    """Extract snippets from one file, handling all the edge cases."""
    try:
        source = path.read_text(encoding="utf-8", errors="ignore")
    except Exception as exc:
        logger.warning("Could not read %s (%s) — skipping.", rel_path, exc)
        return []

    if not source.strip():
        return []  # empty file

    if source.count("\n") + 1 > MAX_FILE_LINES:
        logger.info("Skipping %s (>%d lines).", rel_path, MAX_FILE_LINES)
        return []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        logger.info("Syntax error in %s — using regex fallback.", rel_path)
        return regex_extract(source, rel_path)

    records: list[dict] = []
    collect(tree, source, "", rel_path, records)
    return records


def run_extraction() -> int:
    """Full extraction pass. Writes EXTRACTED_JSON. Returns snippet count."""
    CODEBASE_DIR.mkdir(parents=True, exist_ok=True)
    files = list(iter_py_files(CODEBASE_DIR))
    if not files:
        logger.warning("No .py files found in %s. Add a repo and re-run.", CODEBASE_DIR)
        EXTRACTED_JSON.parent.mkdir(parents=True, exist_ok=True)
        EXTRACTED_JSON.write_text("[]", encoding="utf-8")
        return 0

    all_records: list[dict] = []
    for path in files:
        rel = path.relative_to(CODEBASE_DIR).as_posix()
        all_records.extend(extract_file(path, rel))

    # count "repos" = immediate subdirectories of the codebase folder
    repos = {p.relative_to(CODEBASE_DIR).parts[0] for p in files
             if len(p.relative_to(CODEBASE_DIR).parts) > 1}
    n_repos = len(repos) or 1

    EXTRACTED_JSON.parent.mkdir(parents=True, exist_ok=True)
    EXTRACTED_JSON.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    logger.info(
        "Extracted %d functions from %d files in %d repo(s). -> %s",
        len(all_records), len(files), n_repos, EXTRACTED_JSON,
    )
    return len(all_records)


if __name__ == "__main__":
    run_extraction()
