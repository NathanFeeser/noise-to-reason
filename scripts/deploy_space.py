"""
Publish Noise to Reason to a Hugging Face Space (Docker SDK). The Space builds the Dockerfile and serves
the guide read-only, with the trained `default` run.

    pip install huggingface_hub
    hf auth login                                   # paste a token with "write" access
    python scripts/deploy_space.py YOUR-NAME/noise-to-reason

The first run creates the Space (public). Later runs replace its files with your current ones, in one commit.
No git or git-lfs needed: the checkpoints (~95 MB) are uploaded as large files by huggingface_hub.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ["Dockerfile", ".dockerignore", "requirements.txt", "llm", "web", "runs/default"]
SKIP_PARTS = {"__pycache__", ".DS_Store"}

# Hugging Face reads the Space's settings from the YAML block at the top of its README
SPACE_HEADER = """---
title: Noise to Reason
emoji: 🧭
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: A visual, runnable guide to building a modern LLM
---

"""


def files_to_upload() -> list[Path]:
    out = []
    for item in INCLUDE:
        p = ROOT / item
        if p.is_file():
            out.append(p)
        else:
            out += [f for f in sorted(p.rglob("*")) if f.is_file() and not SKIP_PARTS & set(f.parts) and f.suffix != ".pyc"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("space", help="YOUR-NAME/SPACE-NAME, e.g. someone/noise-to-reason")
    ap.add_argument("--private", action="store_true", help="create the Space as private (only you can see it)")
    ap.add_argument("--dry-run", action="store_true", help="list what would be uploaded, upload nothing")
    a = ap.parse_args()

    files = files_to_upload()
    readme = (SPACE_HEADER + (ROOT / "README.md").read_text()).encode()
    total = sum(f.stat().st_size for f in files) + len(readme)
    print(f"{len(files) + 1} files, {total / 1e6:.1f} MB")
    if a.dry_run:
        for f in files:
            print("  ", f.relative_to(ROOT))
        return

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi()
    print(f"logged in as {api.whoami()['name']}")
    api.create_repo(a.space, repo_type="space", space_sdk="docker", private=a.private, exist_ok=True)

    ops = [CommitOperationAdd(path_in_repo=str(f.relative_to(ROOT)), path_or_fileobj=str(f)) for f in files]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme))
    keep = {op.path_in_repo for op in ops} | {".gitattributes"}
    ops += [CommitOperationDelete(path_in_repo=p) for p in api.list_repo_files(a.space, repo_type="space") if p not in keep]

    api.create_commit(a.space, repo_type="space", operations=ops, commit_message="Deploy Noise to Reason")
    print(f"done: https://huggingface.co/spaces/{a.space}  (the first build takes a few minutes)")


if __name__ == "__main__":
    main()
