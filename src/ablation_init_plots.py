from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from src.ablation_init import init_ablation_configs, BUDGETS
from src.models import INIT_STRATEGIES

def load_runs(runs_dir="results/runs"):
    #read only the ablation run files
    frames = []
    for config in init_ablation_configs():
        path = Path(runs_dir) / f"{config.run_id}.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError("no ablation runs found, run python -m src.ablation_init first")
    return pd.concat(frames, ignore_index=True)

def summarize(runs):
    #mean and std over seeds for each strategy and budget
    return (
        runs.groupby(["init_strategy", "budget"], as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            n_seeds=("seed", "nunique"),
        )
    )

def plot(summary, out_path):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for strategy in INIT_STRATEGIES:
        d = summary[summary["init_strategy"] == strategy].sort_values("budget")
        if d.empty:
            continue
        ax.errorbar(d["budget"], d["accuracy_mean"], yerr=d["accuracy_std"].fillna(0), marker="o", linewidth=2, capsize=3, label=strategy)
    ax.set_xscale("log")
    ax.set_xticks(BUDGETS)
    ax.set_xticklabels([str(b) for b in BUDGETS])
    ax.minorticks_off()
    ax.set_xlabel("Labeled training images per class")
    ax.set_ylabel("Validation accuracy (mean ± std, 3 seeds)")
    ax.set_title("Ablation 1: 13-band first-layer init strategy", loc="left", fontsize=11)
    ax.grid(axis="y")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    runs = load_runs()
    runs.to_csv("results/ablation_init_val.csv", index=False)
    print(f"saved results/ablation_init_val.csv ({len(runs)} runs)")
    summary = summarize(runs)
    summary.to_csv("results/ablation_init_summary_val.csv", index=False)
    print("saved results/ablation_init_summary_val.csv")
    print(summary.round(4).to_string(index=False))
    plot(summary, "results/figures/ablation_init_acc_vs_budget.png")