import csv
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from src.data import get_dataset
from src.models import build_model
from src.metrics import compute_metrics, bootstrap_accuracy_ci, CLASSES
from src.experiment_grid import ExperimentConfig
from src.main_comparison import channels_for, PRETRAINED_ARG
from src.runner import get_device

# frozen list of models to test, decided on validation before running this
BUDGETS = (10, 50, 250)
SEEDS = (1, 2, 3)
FROZEN_CONFIGS = (
    [ExperimentConfig("rgb", b, s) for b in BUDGETS for s in SEEDS]
    + [ExperimentConfig("all", b, s, init_strategy="random_new") for b in BUDGETS for s in SEEDS]
    + [ExperimentConfig("all", b, s, pretrained="ssl4eo", preset="ssl4eo_div10k") for b in BUDGETS for s in SEEDS]
    + [ExperimentConfig("rgb_nir", b, s, init_strategy="random_new") for b in BUDGETS for s in SEEDS]
)

OUT_DIR = Path("results/test")

@torch.no_grad()
def predict(model, loader, device):
    # collect true labels and predicted labels for the whole test set
    model.eval()
    y_true, y_pred = [], []
    for images, labels in loader:
        outputs = model(images.to(device))
        y_true += labels.tolist()
        y_pred += outputs.argmax(dim=1).cpu().tolist()
    return y_true, y_pred

def test_one(config, device):
    # rebuild the same model as in training, then load its best validation checkpoint
    model = build_model(channels_for(config.bands), config.init_strategy, pretrained=PRETRAINED_ARG[config.pretrained])
    state = torch.load(f"checkpoints/{config.run_id}.pt", map_location="cpu")
    model.load_state_dict(state)
    model.to(device)
    test_data = get_dataset("test", config.bands, preset=config.preset)
    loader = DataLoader(test_data, batch_size=64, shuffle=False, num_workers=0)
    y_true, y_pred = predict(model, loader, device)
    metrics = compute_metrics(y_true, y_pred)
    ci_low, ci_high = bootstrap_accuracy_ci(y_true, y_pred)
    row = {
        "run_id": config.run_id,
        "bands": config.bands,
        "budget": config.budget,
        "seed": config.seed,
        "pretrained": config.pretrained,
        "init_strategy": config.init_strategy or "",
        "preset": config.preset,
        "eval_split": "test",
        "accuracy": metrics["accuracy"],
        "accuracy_ci_low": ci_low,
        "accuracy_ci_high": ci_high,
        "macro_f1": metrics["macro_f1"],
    }
    for name in CLASSES:
        row[f"recall_{name}"] = metrics[f"recall_{name}"]
    return row

def write_row(row, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

def combine_results():
    # join every finished test file into one table
    files = sorted(OUT_DIR.glob("*.csv"))
    if not files:
        return
    rows = []
    for path in files:
        with path.open() as f:
            rows += list(csv.DictReader(f))
    with open("results/test_final.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved results/test_final.csv ({len(rows)} runs)")

def main():
    device = get_device()
    for config in FROZEN_CONFIGS:
        out_path = OUT_DIR / f"{config.run_id}.csv"

        # each model is tested only once
        if out_path.exists():
            print(f"skipping {config.run_id} (already tested)")
            continue

        # checkpoints only exist on the laptop that trained them
        if not Path(f"checkpoints/{config.run_id}.pt").exists():
            print(f"skipping {config.run_id} (no checkpoint on this computer)")
            continue
        row = test_one(config, device)
        write_row(row, out_path)
        print(f"{config.run_id}: test accuracy {row['accuracy']:.4f}")
    combine_results()

if __name__ == "__main__":
    main()
