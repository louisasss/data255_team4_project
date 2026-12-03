# Results schema

One CSV per run, written by `src/runner.py` to `results/runs/<run_id>.csv` (one header line, one row). Column order is fixed as listed below.

## run_id format

`{bands}_{tag}_b{budget}_s{seed}`, where tag is the init strategy (4/13-band ImageNet), the preset (SSL4EO), or omitted (RGB). 

Examples: `rgb_b10_s1`, `all_mean_rgb_rescaled_b10_s1`, `all_ssl4eo_zscore_b10_s1`. `budget` is `full` for the full training set. 

Defined in `src/experiment_grid.py`.

## Columns

| Column | Type | Description |
|---|---|---|
| run_id | str | Run identifier (see format above) |
| model | str | Backbone, currently always `resnet18` |
| bands | str | `rgb`, `rgb_nir`, or `all` |
| budget | int / empty | Images per class (10, 50, 250); empty = full training set |
| seed | int | Seed for both subset selection and training (1, 2, 3) |
| eval_split | str | Split the metrics are computed on; `val` until Week 6 |
| pretrained | str | Weights source: `imagenet` or `ssl4eo` |
| init_strategy | str / empty | First-layer init for 4/13-band ImageNet runs (`random_new`, `mean_rgb_rescaled`, `learned_1x1`); empty for rgb and ssl4eo |
| preset | str | `get_dataset` preset: `default`, `ssl4eo_zscore`, or `ssl4eo_div10k` |
| best_val_epoch | int | Epoch (0-indexed) with the highest validation accuracy; ties keep the earlier epoch |
| accuracy | float | Overall accuracy at best_val_epoch (primary metric) |
| macro_f1 | float | Macro-averaged F1 at best_val_epoch |
| recall_<Class> | float | Per-class recall, one column for each of the 10 classes, in `src.metrics.CLASSES` order |
| val_loss | float | Average validation cross-entropy at best_val_epoch |
| train_time_s | float | Wall-clock seconds for the whole training loop, **including** per-epoch validation |
| params | int | Total parameter count (`src.models.count_parameters`) |
| device | str | `mps`, `cuda`, or `cpu` |
| checkpoint | str | Path to the saved best-validation weights (not committed to git) |

## Rules

- Metrics are always taken from the best-validation epoch, never the last epoch.
- The test set is not evaluated until Week 6. Test metrics will be added as
  separate rows with `eval_split = test`, using the saved checkpoint.
- Column names match `results/baseline_val.csv` where they overlap, so
  `src/compare_results.py` can read both.
- Results from stub or smoke-test runs are never written to `results/`.

## Curves

One CSV per run, written by `src/runner.py` (`write_curves`) to `results/curves/<run_id>.csv`, one row per epoch.

| Column | Type | Description |
|---|---|---|
| run_id | str | Same run_id as the run's result row |
| epoch | int | Epoch (0-indexed) |
| train_loss | float | Average training cross-entropy over the epoch |
| train_acc | float | Training accuracy over the epoch |
| val_loss | float | Validation cross-entropy at the end of the epoch |
| val_acc | float | Validation accuracy at the end of the epoch |

**Note:** `train_loss` and `train_acc` are averaged over augmented batches while the weights are still updating, so they are not directly comparable to `val_loss` and `val_acc`, which are measured on unaugmented validation data at the end of each epoch.