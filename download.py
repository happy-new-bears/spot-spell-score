from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_REPO = "happy-new-bears/spot-spell-score"
DATA_REPO = "happy-new-bears/spot-spell-score-features"
MODEL_REVISION = "a4ce2171cfe933e90d2eb24799c6cb3560a9b674"
DATA_REVISION = "1d4d21685f6799ee280e2900788629766ae2cd0e"
ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(
        description="Download model resources and FineFS features."
    )
    parser.add_argument("--only", choices=["all", "models", "data"], default="all")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "resources")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    if args.only in {"all", "models"}:
        snapshot_download(
            MODEL_REPO,
            revision=MODEL_REVISION,
            local_dir=args.model_dir,
            allow_patterns=[
                "checkpoints/*",
                "exemplars/*",
                "assets/*",
                "resources.json",
            ],
        )
    if args.only in {"all", "data"}:
        snapshot_download(
            DATA_REPO,
            repo_type="dataset",
            revision=DATA_REVISION,
            local_dir=args.data_dir,
        )


if __name__ == "__main__":
    main()
