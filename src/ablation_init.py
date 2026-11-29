from dataclasses import dataclass
from src.models import INIT_STRATEGIES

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

if __name__ == "__main__":
    for config in init_ablation_configs():
        print(config.run_id)
