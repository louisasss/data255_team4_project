"""Ablation 2 (band groups): train ResNet-18 on RGB+NIR (4 bands).

RGB and all-13-band runs are NOT trained here: they are the main comparison
runs (same model, init, recipe, budgets, seeds), so the report reuses them.

Run from the project root:
    python -m scripts.run_ablation2 --one     # time a single run first (rgb_nir, 10/class, seed 1)
    python -m scripts.run_ablation2           # all 9 runs (3 budgets x 3 seeds)
    python -m scripts.run_ablation2 --init random_new   # same 9 runs with another first-layer init

Each finished run is saved right away to results/runs/<run_id>.csv and its
per-epoch curve to results/curves/<run_id>.csv. Runs that already have a
results file are skipped, so if it stops (laptop sleeps, Ctrl+C) just run the
same command again to continue.
"""
import argparse
import time
from pathlib import Path

from src.experiment_grid import ExperimentConfig, BUDGETS, SEEDS
from src.main_comparison import prepare_run
from src.runner import load_train_config, train_and_evaluate, write_row, write_curves

BANDS = "rgb_nir"
INITS = ["mean_rgb_rescaled", "random_new", "learned_1x1"]  # use the same init as the frozen 13-band arm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--one", action="store_true",
                        help="run only rgb_nir, 10 images/class, seed 1 (to measure time)")
    parser.add_argument("--init", default="mean_rgb_rescaled", choices=INITS,
                        help="first-layer init for the 4-band model (default: mean_rgb_rescaled)")
    args = parser.parse_args()

    if args.one:
        configs = [ExperimentConfig(BANDS, 10, 1, init_strategy=args.init)]
    else:
        configs = [ExperimentConfig(BANDS, b, s, init_strategy=args.init)
                   for b in BUDGETS for s in SEEDS]

    train_cfg = load_train_config()
    print(f"Training recipe: {train_cfg}, init: {args.init}")
    total_start = time.perf_counter()

    for i, config in enumerate(configs, 1):
        out_path = Path("results/runs") / f"{config.run_id}.csv"
        if out_path.exists():
            print(f"[{i}/{len(configs)}] {config.run_id}: already done, skipping")
            continue

        print(f"\n[{i}/{len(configs)}] {config.run_id}: starting")
        prep = prepare_run(config)
        row, history = train_and_evaluate(prep["model"], prep["train_data"], prep["val_data"],
                                          config, train_cfg=train_cfg)
        write_row(row, out_path)
        write_curves(history, Path("results/curves") / f"{config.run_id}.csv")
        print(f"[{i}/{len(configs)}] {config.run_id}: val accuracy {row['accuracy']:.4f} "
              f"(best epoch {row['best_val_epoch']}), {row['train_time_s'] / 60:.1f} min -> saved {out_path}")

    print(f"\nAll done in {(time.perf_counter() - total_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
