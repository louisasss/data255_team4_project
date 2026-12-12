"""Summarize the RGB-versus-13-band main comparison.

Reads saved result CSVs only and doesn't load data, build models, or start training.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


COMPARISON_BANDS = ("rgb", "all")
REQUIRED_COLUMNS = {"model", "bands", "budget", "seed", "accuracy", "macro_f1"}
MAIN_RUN_COLUMNS = REQUIRED_COLUMNS | {"pretrained", "init_strategy", "preset"}
BUDGETS = (10, 50, 250)
SEEDS = (1, 2, 3)


def load_main_comparison_runs(input_dir="results/runs"):
    """Load only the 18 finalized runs for the primary paired comparison.

    Main comparison is RGB vs all 13 bands initialized with the
    RGB-filter rescaling strategy. The random-new and learned-1x1 runs are
    initialization-ablation runs and are intentionally excluded here.
    """
    input_dir = Path(input_dir)
    paths = sorted(input_dir.glob("rgb_b*_s*.csv"))
    paths += sorted(input_dir.glob("all_mean_rgb_rescaled_b*_s*.csv"))
    if not paths:
        raise FileNotFoundError(f"No main-comparison CSVs found in {input_dir}")

    frames = [pd.read_csv(path) for path in paths]
    runs = pd.concat(frames, ignore_index=True)
    missing = MAIN_RUN_COLUMNS - set(runs.columns)
    if missing:
        raise ValueError(f"Run files are missing columns: {sorted(missing)}")

    rgb = runs[
        (runs["bands"] == "rgb")
        & (runs["pretrained"] == "imagenet")
        & (runs["preset"] == "default")
    ]
    all_bands = runs[
        (runs["bands"] == "all")
        & (runs["pretrained"] == "imagenet")
        & (runs["init_strategy"] == "mean_rgb_rescaled")
        & (runs["preset"] == "default")]

    selected = pd.concat([rgb, all_bands], ignore_index=True)

    expected_pairs = {(budget, seed) for budget in BUDGETS for seed in SEEDS}
    actual_counts = selected.groupby(["budget", "seed"]).size()
    duplicate_pairs = actual_counts[actual_counts != 2]
    actual_pairs = set(actual_counts.index)
    if actual_pairs != expected_pairs or not duplicate_pairs.empty:
        missing_pairs = sorted(expected_pairs - actual_pairs)
        raise ValueError(
            "Expected exactly one RGB and one all-band run for every budget/seed; "
            f"missing pairs: {missing_pairs}, invalid counts: {duplicate_pairs.to_dict()}"
        )

    return selected.sort_values(["budget", "seed", "bands"]).reset_index(drop=True)


def _summarize_dataframe(df, output_dir):
    # Write summary tables for a dataframe containing RGB/all rows
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Result file is missing columns: {sorted(missing)}")

    comparison = df[df["bands"].isin(COMPARISON_BANDS)].copy()
    if comparison.empty:
        raise ValueError("Result file contains no rgb/all comparison rows")

    summary = (
        comparison.groupby(["model", "bands", "budget"], as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            n_seeds=("seed", "nunique"),
        )
    )

    pair_keys = ["model", "budget", "seed"]
    paired = comparison.pivot_table(
        index=pair_keys,
        columns="bands",
        values=["accuracy", "macro_f1"],
        aggfunc="first",
    ).dropna()
    paired.columns = [f"{metric}_{bands}" for metric, bands in paired.columns]
    paired = paired.reset_index()
    paired["accuracy_all_minus_rgb"] = paired["accuracy_all"] - paired["accuracy_rgb"]
    paired["macro_f1_all_minus_rgb"] = paired["macro_f1_all"] - paired["macro_f1_rgb"]

    if "run_id" in comparison.columns:
        run_ids = comparison.pivot_table(
            index=pair_keys, columns="bands", values="run_id", aggfunc="first"
        ).reset_index()
        run_ids = run_ids.rename(
            columns={"rgb": "run_id_rgb", "all": "run_id_all"}
        )
        paired = paired.merge(run_ids, on=pair_keys, how="left")

    recall_columns = [column for column in comparison.columns if column.startswith("recall_")]
    per_class = pd.DataFrame()
    if recall_columns:
        per_class = (
            comparison.groupby(["model", "bands", "budget"], as_index=False)[recall_columns]
            .agg(["mean", "std"])
        )
        per_class.columns = [
            "_".join(part for part in column if part)
            if isinstance(column, tuple) else column
            for column in per_class.columns
        ]
        per_class = per_class.reset_index(drop=True)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "rgb_vs_all_summary.csv", index=False)
    paired.to_csv(output_dir / "rgb_vs_all_paired.csv", index=False)
    if not per_class.empty:
        per_class.to_csv(output_dir / "per_class_recall_summary.csv", index=False)

    return summary, paired, per_class

def summarize_results(input_path=None, output_dir="results"):
    """Summarize the finalized main runs and write CSVs to the output directory.
    -- Default input_path is the filtered ResNet main comparison, but a baseline CSV can be passed explicitly.
    """
    if input_path is None:
        return _summarize_dataframe(load_main_comparison_runs(), output_dir)
    return _summarize_dataframe(pd.read_csv(input_path), output_dir)


def plot_main_comparison(summary, paired, out_path="results/figures/rgb_vs_all_paired_comparison.png"):
    # Create a report-ready accuracy and paired-delta figure
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), width_ratios=[1.35, 1])
    styles = {
        "rgb": ("#2a78d6", "o", "RGB"),
        "all": ("#1baf7a", "^", "All 13 bands"),
    }

    for bands, (color, marker, label) in styles.items():
        data = summary[summary["bands"] == bands].sort_values("budget")
        axes[0].errorbar(
            data["budget"], data["accuracy_mean"], yerr=data["accuracy_std"],
            color=color, marker=marker, linewidth=2, capsize=3, label=label
        )

    delta = (
        paired.groupby("budget", as_index=False)["accuracy_all_minus_rgb"]
        .agg(delta_mean="mean", delta_std="std")
        .sort_values("budget")
    )
    axes[1].errorbar(
        delta["budget"], delta["delta_mean"], yerr=delta["delta_std"],
        color="#8b5cf6", marker="o", linewidth=2, capsize=3
    )
    axes[1].axhline(0, color="#8f8f8f", linewidth=1)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(list(BUDGETS))
        ax.set_xticklabels([str(budget) for budget in BUDGETS])
        ax.minorticks_off()
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#e4e3df")
        ax.spines["bottom"].set_color("#e4e3df")
        ax.set_xlabel("Labeled images per class")

    axes[0].set_title("Validation accuracy", loc="left", fontsize=11)
    axes[0].set_ylabel("Accuracy (mean ± SD, 3 seeds)")
    axes[0].legend(frameon=False)
    axes[1].set_title("Paired improvement", loc="left", fontsize=11)
    axes[1].set_ylabel("All 13 bands − RGB")
    fig.suptitle(
        "RGB versus 13-band ResNet-18 comparison", x=0.02, ha="left", fontsize=12
    )
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def run_main_comparison(input_dir="results/runs", output_dir="results"):
    # Aggregate the finalized main-comparison runs and write all outputs
    runs = load_main_comparison_runs(input_dir)
    summary, paired, per_class = _summarize_dataframe(runs, output_dir)
    delta_summary = (
        paired.groupby("budget", as_index=False)["accuracy_all_minus_rgb"]
        .agg(delta_mean="mean", delta_std="std", n_pairs="count",
             delta_min="min", delta_max="max")
        .sort_values("budget")
    )
    output_dir = Path(output_dir)
    delta_summary.to_csv(output_dir / "rgb_vs_all_delta_summary.csv", index=False)
    figure_path = plot_main_comparison(
        summary, paired, output_dir / "figures" / "rgb_vs_all_paired_comparison.png"
    )
    print(f"Paired runs: {len(paired)}")
    print(f"Saved {output_dir / 'rgb_vs_all_summary.csv'}")
    print(f"Saved {output_dir / 'rgb_vs_all_paired.csv'}")
    print(f"Saved {output_dir / 'rgb_vs_all_delta_summary.csv'}")
    print(f"Saved {figure_path}")
    return summary, paired, delta_summary, per_class


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", default="results/runs",
        help="Directory containing finalized per-run CSV files",
    )
    parser.add_argument(
        "--output-dir", default="results",
        help="Directory for summary CSVs and the comparison figure",
    )
    args = parser.parse_args()
    run_main_comparison(args.input_dir, args.output_dir)
