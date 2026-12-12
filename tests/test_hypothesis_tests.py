import pandas as pd
import pytest

from src.hypothesis_tests import paired_deltas


def test_paired_deltas_filters_initialization_and_ssl4eo_rows():
    rows = []
    for budget in [10, 50, 250]:
        for seed in [1, 2, 3]:
            shared = {
                "model": "resnet18",
                "budget": budget,
                "seed": seed,
            }
            rows.extend([
                {
                    **shared,
                    "bands": "rgb",
                    "accuracy": 0.60,
                    "pretrained": "imagenet",
                    "init_strategy": "",
                    "preset": "default",
                },
                {
                    **shared,
                    "bands": "all",
                    "accuracy": 0.65,
                    "pretrained": "imagenet",
                    "init_strategy": "mean_rgb_rescaled",
                    "preset": "default",
                },
                {
                    **shared,
                    "bands": "all",
                    "accuracy": 0.90,
                    "pretrained": "imagenet",
                    "init_strategy": "random_new",
                    "preset": "default",
                },
                {
                    **shared,
                    "bands": "all",
                    "accuracy": 0.95,
                    "pretrained": "ssl4eo",
                    "init_strategy": "",
                    "preset": "ssl4eo_zscore",
                },
            ])

    paired = paired_deltas(pd.DataFrame(rows))

    assert len(paired) == 9
    assert paired["delta_all_minus_rgb"].tolist() == pytest.approx([0.05] * 9)


def test_paired_deltas_requires_run_metadata():
    results = pd.DataFrame([
        {"model": "resnet18", "bands": "rgb", "budget": 10, "seed": 1, "accuracy": 0.6},
        {"model": "resnet18", "bands": "all", "budget": 10, "seed": 1, "accuracy": 0.7},
    ])

    with pytest.raises(ValueError, match="requires finalized run metadata"):
        paired_deltas(results)
