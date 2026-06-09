"""
tool_scanner.py
---------------
Scans ``src/agent/tools/*.py`` (relative to the project root) and extracts
@tool-decorated function information using the AST — no imports required,
so it works even when LangChain / the agent environment is not installed.

Returned structure per tool::

    {
        "name":             str,   # tool name (from decorator arg or func name)
        "description":      str,   # first non-blank line of the docstring
        "full_description": str,   # entire docstring
        "parameters": [
            {"name": str, "type": str, "description": str},
            ...
        ],
        "source_file":      str,   # basename of the .py file
    }
"""

from __future__ import annotations

import ast
import glob
import os


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def find_tools_dir(project_root: str) -> str | None:
    """Return the first existing tools directory candidate under *project_root*."""
    candidates = [
        os.path.join(project_root, "src", "agent", "tools"),
        os.path.join(project_root, "agent", "tools"),
        os.path.join(project_root, "tools"),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return None


def scan_tools(project_root: str) -> list[dict]:
    """
    Walk ``<project_root>/src/agent/tools/*.py`` and return a list of tool
    info dicts (one per @tool-decorated function found).
    """
    tools_dir = find_tools_dir(project_root)
    if tools_dir is None:
        return []

    tools: list[dict] = []
    for py_file in sorted(glob.glob(os.path.join(tools_dir, "*.py"))):
        if os.path.basename(py_file).startswith("_"):
            continue          # skip __init__.py, __pycache__, etc.
        tools.extend(_parse_file(py_file))
    return tools


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_file(filepath: str) -> list[dict]:
    """Extract @tool-decorated function info from one Python file via AST."""
    try:
        with open(filepath, encoding="utf-8") as f:
            source = f.read()
        tree = ast.parse(source, filename=filepath)
    except Exception:
        return []

    tools: list[dict] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        tool_name = _tool_name(node)
        if tool_name is None:
            continue

        docstring = ast.get_docstring(node) or ""
        params = _extract_params(node, docstring)

        tools.append({
            "name": tool_name,
            "description": _first_line(docstring),
            "full_description": docstring,
            "parameters": params,
            "source_file": os.path.basename(filepath),
        })
    return tools


def _tool_name(node: ast.FunctionDef) -> str | None:
    """Return the tool name if *node* has a @tool / @tool('name') decorator."""
    for deco in node.decorator_list:
        # bare @tool
        if isinstance(deco, ast.Name) and deco.id == "tool":
            return node.name
        # @tool(...)  or  @something.tool(...)
        if isinstance(deco, ast.Call):
            func = deco.func
            is_tool = (isinstance(func, ast.Name) and func.id == "tool") or (
                isinstance(func, ast.Attribute) and func.attr == "tool"
            )
            if not is_tool:
                continue
            # @tool('explicit_name')
            if deco.args and isinstance(deco.args[0], ast.Constant):
                return str(deco.args[0].value)
            # @tool(name='explicit_name')
            for kw in deco.keywords:
                if kw.arg == "name" and isinstance(kw.value, ast.Constant):
                    return str(kw.value.value)
            return node.name   # fallback: use the Python function name
    return None


def _extract_params(node: ast.FunctionDef, docstring: str) -> list[dict]:
    """
    Build a parameter list from the function signature + the docstring
    ``Args:`` section.
    """
    arg_desc: dict[str, str] = _parse_args_section(docstring)

    params: list[dict] = []
    for arg in node.args.args:
        if arg.arg in ("self", "cls"):
            continue
        type_str = ""
        if arg.annotation:
            try:
                type_str = ast.unparse(arg.annotation)   # Python 3.9+
            except Exception:
                pass
        params.append({
            "name": arg.arg,
            "type": type_str,
            "description": arg_desc.get(arg.arg, ""),
        })
    return params


def _parse_args_section(docstring: str) -> dict[str, str]:
    """
    Extract ``param_name → description`` mappings from the *Args* section
    of a Google-style docstring.

    Handles formats:
        city (str): The city …
        city: The city …
    """
    result: dict[str, str] = {}
    in_args = False
    current: str | None = None

    for line in docstring.splitlines():
        stripped = line.strip()

        # Detect the start of the Args section
        if stripped.lower() in ("args:", "arguments:", "parameters:"):
            in_args = True
            current = None
            continue

        if not in_args:
            continue

        # A non-indented line that is NOT blank ends the Args section
        if stripped and not line.startswith(" ") and not line.startswith("\t"):
            in_args = False
            continue

        if not stripped:
            continue

        # Try "param (type): description" or "param: description"
        colon_pos = stripped.find(":")
        if colon_pos > 0:
            candidate = stripped[:colon_pos]
            # Strip the optional "(type)" part
            paren = candidate.find("(")
            if paren != -1:
                candidate = candidate[:paren]
            candidate = candidate.strip()
            # Looks like a param name if it has no spaces after stripping
            if candidate and " " not in candidate:
                current = candidate
                result[current] = stripped[colon_pos + 1:].strip()
                continue

        # Continuation line for the current param
        if current:
            result[current] = (
                result.get(
                    current,
                    "") +
                " " +
                stripped).strip()

    return result


def _first_line(text: str) -> str:
    """Return the first non-blank line of *text*."""
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return ""
