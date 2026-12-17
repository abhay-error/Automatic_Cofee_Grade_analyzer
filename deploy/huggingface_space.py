"""Deploy the website to a free Hugging Face Space (Docker, 16 GB RAM, CPU) in one command.

    pip install huggingface_hub
    huggingface-cli login          # once, with a token that can write
    python deploy/huggingface_space.py --name coffee-bean-grader

Prints the live URL when it is done. The Space builds from the repo's Dockerfile and downloads the
fine-tuned weights from this project's GitHub release at build time.
"""
import argparse
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
HEADER = """---
title: Coffee Bean Grader
emoji: ☕
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 8000
pinned: false
license: mit
short_description: Grade green coffee beans A to D from a photo
---

"""
IGNORE = ["data/*", "crops/*", "models/candidates/*", "models/transformer/*", ".git/*", ".venv/*", "__pycache__/*", "*.pyc", ".github/*"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="coffee-bean-grader")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    api = HfApi()
    user = api.whoami()["name"]
    repo = f"{user}/{a.name}"
    api.create_repo(repo, repo_type="space", space_sdk="docker", private=a.private, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "README.md").write_text(HEADER + (ROOT / "README.md").read_text(encoding="utf-8"), encoding="utf-8")
        api.upload_folder(folder_path=str(ROOT), repo_id=repo, repo_type="space", ignore_patterns=IGNORE + ["README.md"])
        api.upload_file(path_or_fileobj=str(Path(tmp) / "README.md"), path_in_repo="README.md", repo_id=repo, repo_type="space")
    print(f"Deployed. Building now; it goes live in a few minutes at https://huggingface.co/spaces/{repo}")


if __name__ == "__main__":
    main()
