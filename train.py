from __future__ import annotations

import argparse
from pathlib import Path

from runtime import (
    common_args,
    configure,
    export_predictions,
    run_entry,
    save_config,
    score_config,
    spot_config,
)


def main():
    parser = argparse.ArgumentParser(description="Train Spot + Spell, then Score.")
    parser.add_argument("--stage", required=True, choices=["spot-spell", "score"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--predictions-dir", type=Path)
    common_args(parser)
    args = parser.parse_args()
    configure(args)
    if args.stage == "spot-spell":
        from spot_spell.train import train

        cfg = spot_config(args)
        directory = args.output_dir / "spot_spell"
        save_config(cfg, directory / "config.yaml")
        checkpoint = train(cfg, args.device, directory)
        export_predictions(
            cfg,
            checkpoint,
            directory / "predictions",
            args.device,
            split="all",
            num_workers=args.num_workers,
        )
    else:
        from score.export_exemplars import export_exemplars

        predictions = args.predictions_dir.resolve() if args.predictions_dir else None
        cfg = score_config(args, predictions)
        directory = args.output_dir / "score"
        config = directory / "config.yaml"
        if predictions:
            cfg["paths"]["index"] = str(directory / "index_score.csv")
            save_config(cfg, config)
            run_entry("score.build_index", ["--config", config])
        save_config(cfg, config)
        run_entry("score.train", ["--config", config])
        export_exemplars(
            directory / "best.pt",
            cfg,
            directory / "exemplars/score_exemplars.pt",
            args.device,
            cfg["train"]["batch_size"],
            args.num_workers,
        )


if __name__ == "__main__":
    main()
