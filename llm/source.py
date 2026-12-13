"""
The guide shows its own code next to the text that explains it. This module finds that code:
every file in llm/, with the line range of each function, class and method. The web page
(and the pre-renderer, scripts/prerender.mjs) slice the text by those ranges, so an excerpt
can never drift from what is actually running.

    python -m llm.source        # print the index as JSON
"""

from __future__ import annotations

import ast
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = "https://github.com/NathanFeeser/noise-to-reason"


@lru_cache(maxsize=4)
def source_index(repo_url: str = DEFAULT_REPO) -> dict:
    files = {}
    for path in sorted((ROOT / "llm").glob("*.py")):
        text = path.read_text()
        if not text.strip():
            continue
        symbols = {}

        def walk(body, prefix=""):
            for node in body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    first = min([node.lineno] + [d.lineno for d in node.decorator_list])
                    symbols[prefix + node.name] = [first, node.end_lineno]
                    if isinstance(node, ast.ClassDef):
                        walk(node.body, prefix + node.name + ".")

        walk(ast.parse(text).body)
        files[f"llm/{path.name}"] = {"text": text, "symbols": symbols}
    return {"repo": repo_url, "branch": "main", "files": files}


if __name__ == "__main__":
    print(json.dumps(source_index()))
