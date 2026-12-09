from __future__ import annotations

import argparse
from pathlib import Path

from runtime import (
    common_args,
    configure,
    evaluate_score,
    export_predictions,
    score_config,
    spot_config,
)


def main():
    parser = argparse.ArgumentParser(
        description="Run Spot, Spell, and Score from input features."
    )
    parser.add_argument(
        "--stage", choices=["all", "spot-spell", "score"], default="all"
    )
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--spot-checkpoint", type=Path)
    parser.add_argument("--score-checkpoint", type=Path)
    parser.add_argument("--exemplars", type=Path)
    parser.add_argument("--predictions-dir", type=Path)
    parser.add_argument("--spot-config", type=Path)
    parser.add_argument("--score-config", type=Path)
    common_args(parser)
    args = parser.parse_args()
    if args.stage == "all" and args.config:
        parser.error("Use --spot-config and --score-config for the full pipeline.")
    configure(args)
    predictions = (
        args.predictions_dir.resolve()
        if args.predictions_dir
        else args.data_dir / "predictions/spot_spell"
    )
    if args.stage in {"all", "spot-spell"}:
        cfg = spot_config(args)
        predictions = export_predictions(
            cfg,
            args.spot_checkpoint or args.model_dir / "checkpoints/spot_spell.pt",
            args.output_dir / "spot_spell/predictions",
            args.device,
            args.split,
            args.num_workers,
        )
    if args.stage in {"all", "score"}:
        cfg = score_config(args, predictions)
        evaluate_score(
            args,
            cfg,
            predictions,
            args.score_checkpoint or args.model_dir / "checkpoints/score.pt",
            args.exemplars or args.model_dir / "exemplars/score_exemplars.pt",
        )


if __name__ == "__main__":
    main()
