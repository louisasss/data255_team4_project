from dataclasses import dataclass
from pathlib import Path
from src.data import get_dataset
from src.models import build_model, INIT_STRATEGIES
from src.main_comparison import channels_for
from src.runner import set_seed, load_train_config, train_and_evaluate, write_row, write_curves

BUDGETS = (10, 50, 250)
SEEDS = (1, 2, 3)

@dataclass(frozen=True)
class InitAblationConfig:
    init_strategy: str
    budget: int
    seed: int
    bands: str = "all"
    eval_split: str = "val"

    @property
    def run_id(self):
        # init strategy is in the id so these runs do not overwrite main comparison runs
        return f"{self.bands}_{self.init_strategy}_b{self.budget}_s{self.seed}"

def init_ablation_configs(strategies=INIT_STRATEGIES, budgets=BUDGETS, seeds=SEEDS):
    # 3 strategies x 3 budgets x 3 seeds = 27 runs
    return [
        InitAblationConfig(init_strategy=strategy, budget=budget, seed=seed)
        for budget in budgets
        for seed in seeds
        for strategy in strategies
    ]

def run_one(config, val_data, train_cfg):
    # same training images for every strategy for the budget and seed pairs
    train_data = get_dataset("train", config.bands, config.budget, config.seed)

    # same seed -> same starting weights for the random parts
    set_seed(config.seed)
    model = build_model(channels_for(config.bands), config.init_strategy, pretrained=True)

    # runner returns the result row and the per-epoch curves
    row, history = train_and_evaluate(model, train_data, val_data, config, train_cfg=train_cfg)
    return row, history

def main():
    train_cfg = load_train_config()
    val_data = get_dataset("val", "all")

    for config in init_ablation_configs():
        path = Path(f"results/runs/{config.run_id}.csv")
        if path.exists():
            print(f"skipping {config.run_id} (already done)")
            continue
        row, history = run_one(config, val_data, train_cfg)
        write_row(row, path)
        write_curves(history, f"results/curves/{config.run_id}.csv")
        print(f"saved {path}")

if __name__ == "__main__":
    main()