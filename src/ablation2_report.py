"""Ablation 2 report: RGB vs RGB+NIR vs all 13 bands (ResNet-18, validation set).

Reads results/runs/*.csv only (no training). RGB and all-13 rows come from the
main comparison; RGB+NIR rows from scripts/run_ablation2.py.
Run from the project root:
    python -m src.ablation2_report                    # 4- and 13-band models with mean_rgb_rescaled
    python -m src.ablation2_report --init random_new  # 4- and 13-band models with random_new
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.plots import BAND_STYLE, TEXT, MUTED, GRID

ORDER = ["rgb", "rgb_nir", "all"]


def load_runs(runs_dir="results/runs", init="mean_rgb_rescaled"):
    files = sorted(Path(runs_dir).glob("*.csv"))
    if not files:
        raise SystemExit(f"No result files in {runs_dir}/ yet")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[(df["eval_split"] == "val") & (df["bands"].isin(ORDER))]
    # keep only ImageNet runs, and for 4/13 bands only the chosen init, so the
    # other Ablation 1 inits and SSL4EO runs don't get mixed in
    if "pretrained" in df.columns:
        df = df[df["pretrained"].fillna("imagenet") == "imagenet"]
    if "init_strategy" in df.columns:
        chosen = init
        init = df["init_strategy"].fillna("")
        df = df[(df["bands"] == "rgb") | (init == chosen)]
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


def plot(summary, df, out_path="results/figures/ablation2_band_groups.png", init=""):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4),
                                  gridspec_kw={"width_ratios": [1.15, 1]})
    budgets = sorted(summary["budget"].unique())

    # left: accuracy per band group (legend instead of end labels, which overlap)
    for bands in ORDER:
        d = summary[summary["bands"] == bands].sort_values("budget")
        if d.empty:
            continue
        st = BAND_STYLE[bands]
        ax.errorbar(d["budget"], d["acc_mean"], yerr=d["acc_std"], color=st["color"],
                    marker=st["marker"], markersize=7, linewidth=2, capsize=3, label=st["label"])
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.minorticks_off()
    ax.set_xlim(budgets[0] * 0.75, budgets[-1] * 1.35)
    ax.set_xlabel("Labeled training images per class", color=MUTED)
    ax.set_ylabel("Validation accuracy (mean ± std, 3 seeds)", color=MUTED)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Accuracy by band group", loc="left", fontsize=11, color=TEXT)

    # right: paired gain over RGB (same budget + seed = same training images)
    wide = df.pivot_table(index=["budget", "seed"], columns="bands",
                          values="accuracy", aggfunc="first")
    x = range(len(budgets))
    for j, bands in enumerate(["rgb_nir", "all"]):
        if bands not in wide.columns or "rgb" not in wide.columns:
            continue
        st = BAND_STYLE[bands]
        off = -0.13 if j == 0 else 0.13
        gains = (wide[bands] - wide["rgb"]) * 100
        means = []
        for i, b in enumerate(budgets):
            g = gains.loc[b].dropna()
            means.append(g.mean())
            ax2.scatter([i + off] * len(g), g, color=st["color"], s=18, alpha=0.45,
                        edgecolor="none", zorder=2)
        ax2.plot([i + off for i in x], means, color=st["color"], marker=st["marker"],
                 markersize=8, linewidth=0, label=st["label"] + " − RGB", zorder=3)
        for i, m in zip(x, means):
            ax2.annotate(f"{m:+.1f}", (i + off, m), xytext=(9, 0), textcoords="offset points",
                         va="center", fontsize=8.5, color=TEXT)
    ax2.axhline(0, color=MUTED, linewidth=1)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels([str(b) for b in budgets])
    ax2.set_xlim(-0.5, len(budgets) - 0.3)
    ax2.set_xlabel("Labeled training images per class", color=MUTED)
    ax2.set_ylabel("Gain over RGB (accuracy points)", color=MUTED)
    ax2.legend(frameon=False, loc="upper right", fontsize=9)
    ax2.set_title("Paired gain over RGB (dots = seeds, marker = mean)", loc="left",
                  fontsize=11, color=TEXT)

    for a in (ax, ax2):
        a.grid(axis="y", color=GRID, linewidth=0.8)
        for side in ["top", "right"]:
            a.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            a.spines[side].set_color(GRID)
        a.tick_params(colors=MUTED)
    fig.suptitle(f"Ablation 2: ResNet-18 by band group ({init} init, validation)",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", default="mean_rgb_rescaled",
                        choices=["mean_rgb_rescaled", "random_new", "learned_1x1"])
    args = parser.parse_args()
    tag = args.init

    pd.set_option("display.width", 160)
    df = load_runs(init=args.init)
    summary = summarize(df)
    print(f"Init for 4- and 13-band models: {args.init}")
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
    summary.to_csv(f"results/ablation2_summary_{tag}.csv", index=False)
    gains.to_csv(f"results/ablation2_paired_gains_{tag}.csv", index=False)
    print(f"\nSaved results/ablation2_summary_{tag}.csv and results/ablation2_paired_gains_{tag}.csv")
    plot(summary, df, out_path=f"results/figures/ablation2_band_groups_{tag}.png", init=args.init)
