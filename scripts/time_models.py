"""Measure parameter count and inference latency for each model variant.
Run from the project root:  python -m scripts.time_models
Uses random inputs, so it times the model only (no data loading or preprocessing).
"""
import csv
import platform
import time
from pathlib import Path

import torch

from src.models import build_model, count_parameters
from src.runner import get_device, set_seed

#one entry per variant
MODELS = [
    # (bands, in_channels, init_strategy)
    ("rgb", 3, None),
    ("rgb_nir", 4, "mean_rgb_rescaled"),
    ("all", 13, "random_new"),
    ("all", 13, "mean_rgb_rescaled"),
    ("all", 13, "learned_1x1"),
]
BATCH_SIZES = [1, 64] # 1=latency for single image, 64 = matches training
WARMUP = 10
REPEATS = 50


def sync(device):
    """Wait for the GPU to finish all queued work."""
    if device == "cuda":
        torch.cuda.synchronize() #make python wait until GPU is finished
    elif device == "mps":
        torch.mps.synchronize()


@torch.no_grad() #torch decorator to turn off gradient tracking
def time_model(model, in_channels, batch_size, device):
    """Median seconds for one forward pass of a batch."""
    x = torch.randn(batch_size, in_channels, 64, 64, device=device) #create fake batch on GPU

    for _ in range(WARMUP): #run first forward passes untimed because of additional GPU set up time
        model(x)
    sync(device)

    times = []
    for _ in range(REPEATS):
        start = time.perf_counter() #time each repeat separately
        model(x)
        sync(device)
        times.append(time.perf_counter() - start) #append times with each repeat time

    times.sort()
    return times[len(times) // 2] #median not mean because one slow run would affect the mean more than median


def main():
    set_seed(1) # make randomly initialized layers the same
    device = get_device()
    rows = []

    for bands, in_channels, init in MODELS:
        model = build_model(in_channels, init, pretrained=True).to(device).eval()
        params = count_parameters(model)

        for batch_size in BATCH_SIZES:
            median_s = time_model(model, in_channels, batch_size, device)
            row = {
                "bands": bands,
                "in_channels": in_channels,
                "init_strategy": init or "",
                "params": params,
                "batch_size": batch_size,
                "median_ms_per_batch": median_s * 1000,
                "ms_per_image": median_s * 1000 / batch_size,
                "images_per_s": batch_size / median_s, #throughput
                "device": device,
                "torch_version": torch.__version__, #record specs
                "machine": platform.platform(), #record specs
            }
            rows.append(row)
            print(f"{bands:8s} {init or '-':18s} bs={batch_size:3d}  "
                  f"{row['median_ms_per_batch']:7.2f} ms/batch  {row['images_per_s']:8.1f} img/s  "
                  f"params={params:,}")

    out_path = Path(f"results/timing_{device}.csv") #so running on other machines does not over write results
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()