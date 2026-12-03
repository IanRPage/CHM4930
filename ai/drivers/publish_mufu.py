"""Build or publish a tagged Hugging Face release from the promoted MuFu run."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from huggingface_hub import HfApi

from baseline.benchmark import PROMOTED_PATH, resolve_run_dir
from baseline.results import load_results
from mufu.hub import (
    BUMP_PARTS,
    TAG_PATTERN,
    VERSION_FILE,
    load_version,
    model_card,
    next_tag,
    upload_version,
)

repo_id = "CHM4930/mufu"
run_id = ""  # empty -> promoted default run
model_name = "mufu"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=BUMP_PARTS)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--upload", action="store_true")
    parser.add_argument("--tag")
    parser.add_argument("--require-onnx", action="store_true")
    args = parser.parse_args()
    if args.dry_run and not args.tag:
        parser.error("--dry-run requires an explicit --tag")
    if args.tag and not TAG_PATTERN.fullmatch(args.tag):
        parser.error("--tag must match vMAJOR.MINOR.PATCH")

    if not PROMOTED_PATH.exists():
        raise SystemExit(f"Missing {PROMOTED_PATH}; run promote_mufu.py first.")
    run_dir = resolve_run_dir(run_id, model=model_name)
    if args.dry_run:
        target_tag = args.tag
    else:
        api = HfApi()
        target_tag = args.tag or next_tag(api, repo_id, args.part)
    version = load_version(
        run_dir / "checkpoints",
        model_name,
        verify_git=True,
        require_onnx=args.require_onnx,
    )
    card = model_card(
        version,
        target_tag,
        load_results(),
        pd.read_csv(run_dir / "ensemble_metrics.csv"),
        repo_id,
    )
    if not args.upload:
        card.save(run_dir / "README.md")
        print(f"dry run: wrote {run_dir / 'README.md'} as {target_tag}")
        for name in sorted(
            [
                VERSION_FILE,
                "README.md",
                *(p.name for p in version.files),
                *(rel for rel, _ in version.extra_files),
            ]
        ):
            print(name)
    else:
        upload_version(api, repo_id, version, target_tag, card)
        promoted = json.loads(PROMOTED_PATH.read_text())
        promoted["tag"] = target_tag
        PROMOTED_PATH.write_text(json.dumps(promoted, indent=2) + "\n")
        print(f"published https://huggingface.co/{repo_id}/tree/{target_tag}")


if __name__ == "__main__":
    main()
