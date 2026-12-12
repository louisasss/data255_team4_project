import sys
from src.experiment_grid import ExperimentConfig
from src.main_comparison import prepare_run
from src.runner import train_and_evaluate, write_row, write_curves

bands, budget, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
if len(sys.argv) > 4:
    config = ExperimentConfig(bands, budget, seed, pretrained="ssl4eo", preset=sys.argv[4])
else:
    config = ExperimentConfig(bands, budget, seed)
prep = prepare_run(config)
row, history = train_and_evaluate(prep["model"], prep["train_data"], prep["val_data"], config)
write_row(row, f"results/runs/{config.run_id}.csv")
write_curves(history, f"results/curves/{config.run_id}.csv")
print(row["accuracy"], row["best_val_epoch"], row["train_time_s"])