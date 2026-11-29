# Reproducible experiment definitions for the main comparison that defines the RGB-versus-13-band experiment matrix. Training remains
# in the shared runner once the model and runner interfaces are finalized.
#maps config -> run_id as follows:
#("rgb", 10, 1) ->	rgb_b10_s1 (unchanged)
#("all", 10, 1)	->	all_mean_rgb_rescaled_b10_s1
#("all", 10, 1, init_strategy="random_new")	->	all_random_new_b10_s1
#("all", 10, 1, pretrained="ssl4eo", preset="ssl4eo_zscore") ->	all_ssl4eo_zscore_b10_s1

from dataclasses import asdict, dataclass
from src.data import PRESETS

BANDS = ("rgb", "all")
BUDGETS = (10, 50, 250)
SEEDS = (1, 2, 3)

@dataclass(frozen=True)
class ExperimentConfig:
    bands: str
    budget: int
    seed: int
    eval_split: str = "val"
    pretrained: str = "imagenet"    #imagenet | ssl4eo
    init_strategy: str | None = None    # 4/13-band ImageNet only; defaults to mean_rgb_rescaled
    preset: str = "default"     # get_dataset preset value; ssl4eo runs need an ssl4eo_* preset

    def __post_init__(self):
        if self.pretrained not in ("imagenet", "ssl4eo"):
            raise ValueError(f"pretrained must be 'imagenet' or 'ssl4eo', got {self.pretrained}")

        if self.pretrained == "ssl4eo":
            if self.bands != "all":
                raise ValueError("ssl4eo runs need bands='all'")
            if self.init_strategy is not None:
                raise ValueError("init_strategy does not apply to ssl4eo runs")
            if self.preset == "default" or self.preset not in PRESETS:
                raise ValueError(f"ssl4eo runs need an ssl4eo_* preset, got {self.preset}")
        else:
            if self.preset != "default":
                raise ValueError("imagenet runs use preset='default'")
            if self.bands == "rgb" and self.init_strategy is not None:
                raise ValueError("init_strategy does not apply to rgb runs")
            if self.bands != "rgb" and self.init_strategy is None:
                object.__setattr__(self, "init_strategy", "mean_rgb_rescaled")

    @property
    def run_id(self):
        if self.pretrained == "ssl4eo":
            tag = self.preset
        else:
            tag = self.init_strategy
        budget = "full" if self.budget is None else self.budget
        parts = [self.bands, tag, f"b{budget}", f"s{self.seed}"]
        return "_".join(p for p in parts if p)

    def as_dict(self):
        values = asdict(self)
        values["run_id"] = self.run_id
        return values

def main_comparison_configs():
    #Return all 18 RGB/13-band comparison configurations
    return [
        ExperimentConfig(bands=bands, budget=budget, seed=seed)
        for bands in BANDS
        for budget in BUDGETS
        for seed in SEEDS
    ]


if __name__ == "__main__":
    for config in main_comparison_configs():
        print(config.run_id, config.as_dict())
