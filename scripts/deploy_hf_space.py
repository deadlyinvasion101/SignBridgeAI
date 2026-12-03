"""Package and push a lean, <10MB-per-file Hugging Face Spaces Docker bundle.

Usage:
    python scripts/deploy_hf_space.py <hf-username>/<space-name>
    python scripts/deploy_hf_space.py deadlyinvasion101/SignBridgeAI --push
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent

# Runtime assets strictly needed for cloud Docker build (all individual files < 10 MB;
# checkpoints/best.pt (29 MB) is fetched automatically inside Dockerfile from GitHub raw).
COPY_ITEMS = [
    "Dockerfile",
    ".dockerignore",
    "requirements-cloud.txt",
    ".env.example",
    ".streamlit/config.toml",
    "app",
    "src",
    "configs/default.yaml",
    "configs/pilot25.yaml",
    "configs/vocabulary.csv",
    "models/mediapipe",
    "checkpoints/phase2_alphabet",
    "logs/test_evaluation_report.json",
    "logs/training_history.csv",
    "logs/confusion_matrix.png",
    "logs/training_curves.png",
]


def stage_space_bundle(dest_dir: Path) -> None:
    """Copy lean runtime files and the Hugging Face Space README frontmatter."""
    for rel in COPY_ITEMS:
        src = REPO_ROOT / rel
        if not src.exists():
            print(f"[WARN] Missing optional item: {rel}")
            continue
        dst = dest_dir / rel
        if src.is_dir():
            shutil.copytree(
                src,
                dst,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
                dirs_exist_ok=True,
            )
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    space_readme = REPO_ROOT / "deploy" / "huggingface" / "README.md"
    shutil.copy2(space_readme, dest_dir / "README.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and optionally push SignBridge AI to a Hugging Face Docker Space.")
    parser.add_argument("space_id", help="Target Space ID, e.g. deadlyinvasion101/SignBridgeAI")
    parser.add_argument("--push", action="store_true", help="Initialize Git and force-push staged bundle directly to Hugging Face Space")
    parser.add_argument("--out", default="", help="Optional output folder path (defaults to a temporary directory)")
    args = parser.parse_args()

    remote_url = f"https://huggingface.co/spaces/{args.space_id}"
    tmp_ctx = tempfile.TemporaryDirectory() if not args.out else None
    stage_dir = Path(args.out).resolve() if args.out else Path(tmp_ctx.name)
    stage_dir.mkdir(parents=True, exist_ok=True)

    stage_space_bundle(stage_dir)

    oversized = [p for p in stage_dir.rglob("*") if p.is_file() and p.stat().st_size >= 10 * 1024 * 1024]
    total_mb = sum(p.stat().st_size for p in stage_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"Staged Space bundle at: {stage_dir} ({total_mb:.2f} MB total, files >=10MB: {len(oversized)})")
    if oversized:
        for p in oversized:
            print(f"  [WARNING >=10MB]: {p.relative_to(stage_dir)} ({p.stat().st_size / 1048576:.2f} MB)")

    if args.push:
        subprocess.run(["git", "init", "-b", "main"], cwd=stage_dir, check=True)
        subprocess.run(["git", "add", "-A"], cwd=stage_dir, check=True)
        subprocess.run(["git", "commit", "-m", "Deploy SignBridge AI Docker Space"], cwd=stage_dir, check=True)
        subprocess.run(["git", "remote", "add", "space", remote_url], cwd=stage_dir, check=True)
        subprocess.run(["git", "push", "--force", "-u", "space", "main"], cwd=stage_dir, check=True)
        print(f"Live Space deployed at: {remote_url}")
    else:
        print(f"To push manually:\n  cd \"{stage_dir}\"\n  git init -b main && git add -A && git commit -m \"Deploy Space\"\n  git remote add space {remote_url} && git push --force -u space main")


if __name__ == "__main__":
    main()
