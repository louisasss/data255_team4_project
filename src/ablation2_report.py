"""Ablation 2 report: RGB vs RGB+NIR vs all 13 bands (ResNet-18, validation set).

Reads results/runs/*.csv only (no training). RGB and all-13 rows come from the
main comparison; RGB+NIR rows from scripts/run_ablation2.py.
Run from the project root:
    python -m src.ablation2_report
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.plots import BAND_STYLE, TEXT, MUTED, GRID

ORDER = ["rgb", "rgb_nir", "all"]


def load_runs(runs_dir="results/runs"):
    files = sorted(Path(runs_dir).glob("*.csv"))
    if not files:
        raise SystemExit(f"No result files in {runs_dir}/ yet")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[(df["eval_split"] == "val") & (df["bands"].isin(ORDER))]
    # keep only the ImageNet runs with the shared init, so Ablation 1 runs
    # (random_new, learned_1x1) and SSL4EO runs don't get mixed in
    if "pretrained" in df.columns:
        df = df[df["pretrained"].fillna("imagenet") == "imagenet"]
    if "init_strategy" in df.columns:
        init = df["init_strategy"].fillna("")
        df = df[(df["bands"] == "rgb") | (init == "mean_rgb_rescaled")]
    return df


def summarize(df):
    summary = (df.groupby(["bands", "budget"])
                 .agg(acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
                      f1_mean=("macro_f1", "mean"), n_seeds=("seed", "nunique"))
                 .reset_index())
    summary["bands"] = pd.Categorical(summary["bands"], ORDER, ordered=True)
    return summary.sort_values(["budget", "bands"])


def paired_gains(df):
    # same budget + same seed = same training images, so differences are paired
    wide = df.pivot_table(index=["budget", "seed"], columns="bands",
                          values="accuracy", aggfunc="first")
    out = pd.DataFrame(index=wide.index)
    if {"rgb", "rgb_nir"} <= set(wide.columns):
        out["nir_gain (rgb_nir - rgb)"] = wide["rgb_nir"] - wide["rgb"]
    if {"rgb_nir", "all"} <= set(wide.columns):
        out["other9_gain (all - rgb_nir)"] = wide["all"] - wide["rgb_nir"]
    if {"rgb", "all"} <= set(wide.columns):
        out["total_gain (all - rgb)"] = wide["all"] - wide["rgb"]
    return out.dropna().reset_index()


def plot(summary, out_path="results/figures/ablation2_band_groups.png"):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    budgets = sorted(summary["budget"].unique())
    for bands in ORDER:
        d = summary[summary["bands"] == bands].sort_values("budget")
        if d.empty:
            continue
        st = BAND_STYLE[bands]
        ax.errorbar(d["budget"], d["acc_mean"], yerr=d["acc_std"], color=st["color"],
                    marker=st["marker"], markersize=7, linewidth=2, capsize=3, label=st["label"])
        last = d.iloc[-1]
        ax.annotate(st["label"], (last["budget"], last["acc_mean"]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.minorticks_off()
    ax.set_xlim(budgets[0] * 0.8, budgets[-1] * 2.6)
    ax.set_xlabel("Labeled training images per class", color=MUTED)
    ax.set_ylabel("Validation accuracy (mean ± std over seeds)", color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Ablation 2: ResNet-18 accuracy by band group", loc="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    df = load_runs()
    summary = summarize(df)
    print("Runs found per band group:", df.groupby("bands")["run_id"].count().to_dict())
    print("\nValidation accuracy by band group and budget:")
    print(summary.round(4).to_string(index=False))

    gains = paired_gains(df)
    if not gains.empty:
        print("\nPaired gains per seed (same training images):")
        print(gains.round(4).to_string(index=False))
        print("\nMean gains per budget:")
        print(gains.groupby("budget").mean(numeric_only=True).drop(columns="seed").round(4).to_string())

    Path("results").mkdir(exist_ok=True)
    summary.to_csv("results/ablation2_summary.csv", index=False)
    gains.to_csv("results/ablation2_paired_gains.csv", index=False)
    print("\nSaved results/ablation2_summary.csv and results/ablation2_paired_gains.csv")
    plot(summary)
