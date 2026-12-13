# Beyond RGB: Using Extra Satellite Bands for Land-Use Classification

**DATA 255 Deep Learning, Final Project — Team 4**

**Team Members:**

- Sang Ah Lee
- Natalie Leung
- Kazi Samina Maraj Mumu
- Louisa Stumpf


## Project Overview

Land-use classification from satellite imagery usually relies on standard RGB inputs, but Sentinel-2 images also contain additional spectral bands, including near-infrared and short-wave infrared. Using them with an ImageNet-pretrained model requires learning new input weights, and it is unclear whether this pays off when only a few labeled images are available.

**Research question:** When training an ImageNet-pretrained model on EuroSAT, how does the benefit of using all 13 Sentinel-2 bands instead of RGB change as the number of labeled training images decreases?

Using the EuroSAT multispectral dataset (10 land-use classes, 27,000 images), we compare ResNet-18 models trained on RGB and 13-band inputs on identical training subsets of 10, 50, and 250 labeled images per class, with three random seeds each. We define Δn as the mean test accuracy of the 13-band model minus that of the RGB model at n labeled images per class, and examine three hypotheses:

- **H0:** Δn is within run-to-run variation.
- **H1:** Δn is positive and grows as n shrinks.
- **H2:** Δn peaks at a mid-range budget and shrinks at the smallest budgets.

The project includes:

- a **reference baseline** (Random Forest and Logistic Regression on per-band statistics) and a **strong baseline** (ImageNet-pretrained ResNet-18 on RGB)
- the **main investigation**, a ResNet-18 whose first convolution is expanded to 13 bands
- two **controlled ablations**: first-layer initialization strategies and band groups (RGB, RGB+NIR, all 13 bands)
- an **SSL4EO diagnostic comparison**, using ResNet-18 weights pretrained on Sentinel-2 imagery, to test whether small-budget differences come from the extra bands or from the ImageNet-initialized input layer
- **computational reporting**: parameter counts, training time, and inference latency

Primary metric is accuracy, with macro-F1 and per-class recall as secondary metrics. Model selection uses the validation set only, and the test set is reserved for the final evaluation.

## Dataset

**Dataset:** EuroSAT Multispectral (EuroSAT-MS)  
**Source:** https://zenodo.org/records/7711810

The dataset contains approximately 27,000 satellite images across 10 land-use classes.

- **Image dimensions:** 64 × 64 pixels
- **RGB inputs:** B4 (Red), B3 (Green), B2 (Blue)
- **Multispectral inputs:** All 13 Sentinel-2 bands

### Dataset Splits

We use the predefined TorchGeo EuroSAT train/validation/test splits:

| Split | Number of Images |
|---|---:|
| Training | 16,200 |
| Validation | 5,400 |
| Test | 5,400 |
| **Total** | **27,000** |

The splits were verified to contain no overlapping image file paths.

Balanced training subsets are generated using **10, 50, and 250 images per class**, with random seeds **1, 2, and 3**. RGB and 13-band models use identical selected samples for each budget and seed.

Per-band normalization statistics are calculated using the training split only and applied consistently across all splits.


## Experimental Setup

### Compared approaches
1. **Reference baseline:** Random Forest and Logistic Regression using per-band statistics, run on RGB, RGB+NIR, and 13-band inputs at every budget and seed (`python -m src.baseline`, evaluated on validation only).
2. **Strong baseline:** ImageNet-pretrained ResNet-18 using RGB inputs (B4, B3, B2).
3. **Main investigation:** ImageNet-pretrained ResNet-18 with the first convolution expanded to accept all 13 Sentinel-2 bands, using the `random_new` first-layer init. Thepretrained RGB filters are copied into B4/B3/B2 while the other 10 bands start random. `random_new` was chosen with the rule agreed before the 40-epoch runs. It had the highest mean validation accuracy across budgets 10/50/250 with `random_new` scoring 0.884, `mean_rgb_rescaled` scoring 0.883, and `learned_1x1` scoring 0.880. The three inits were within about 1.5 points at every budget, so we note that this is a close tie. This is recorded in `configs/train_config.yaml`.
4. **SSL4EO diagnostic comparison:** ResNet-18 pretrained on SSL4EO-S12 (13 bands), used to test whether small-budget differences come from the extra bands or from the ImageNet-initialized input layer.

### Controlled settings
- **Identical:** 
  - TorchGeo train/val/test split
  - seeded subsets for each budget and seed
  - normalization statistics (training split only). **Exception:** The SSL4EO diagnostic uses the `ssl4eo_div10k` preset (band reordering to match the pretrained first layer, and reflectance scaled by 1/10,000 instead of per-band z-score). The preset was chosen over `ssl4eo_zscore` on validation accuracy at b10, seed 1.
  - RGB and 13-band models use the same selected images for each budget and seed
- **Training recipe:** AdamW, lr 1e-4, weight decay 1e-4, batch size 64, up to 40 epochs, random horizontal and vertical flips (train only), all layers fine-tuned. Recipe selected once and reused for all compared approaches, without separate tuning.
- **Training length:** all runs were first trained for 10 epochs. At 10 and 50 images per class every run peaked at its last epoch and validation accuracy was still rising. Therefore, we changed the `max_epochs` to 40 for every run before any test evaluation. The 10-epoch runs are kept in `results/runs_10ep/` for reference.
- **Label budgets:** 10, 50, and 250 images per class  
- **Random seeds:** 1, 2, 3 (controls subset selection and training initialization)

### Model selection and the test set
- **Checkpoint:** Epoch with the best validation accuracy
- **Learning rate:** Picked from 1e-4, 3e-4, and 1e-3 on validation accuracy (average of the RGB and 13-band models, full training data, seed 1; searched with 10-epoch runs)
- **13-band first-layer init:** `random_new`, picked on validation accuracy (see "Compared approaches")
- **Test set:** The test set is not used for any selection; it is used for final evaluation only

### Metrics
- **Primary metric:** Classification accuracy  
- **Secondary metrics:** Macro-F1 and per-class recall

### Additional studies
- **First-layer initialization ablation:** three initializations (`random_new`, `learned_1x1`, `mean_rgb_rescaled`) for the 13-band model at budgets 10, 50, and 250, 3 seeds each.
  - `random_new`: pretrained R/G/B filters copied into B4/B3/B2, the other 10 bands start with random weights.
  - `mean_rgb_rescaled`: the other 10 bands start as the average RGB filter and all weights are scaled by 3/13. This makes the first layer's output have the same scale as with 3 inputs.
  - `learned_1x1`: a 1×1 convolution maps 13 bands to 3 channels before the unchanged pretrained ResNet. It starts by passing B4/B3/B2 through so it's similar to how the RGB model orginially started.
- **Band-group ablation:** RGB vs RGB+NIR vs all 13 bands at budgets 10, 50, and 250, 3 seeds each.
- **Computational trade-offs:** parameter counts, training time, and inference latency. Training times come from different machines and are only comparable within one machine; latency was measured on a single machine (`results/timing_mps.csv`).

### Hardware and software
| Runs | Run by | Machine | Device | Software |
| :--- | :--- | :--- | :--- | :--- |
| RGB (strong baseline), SSL4EO diagnostic, timing and latency | Louisa | MacBook Pro (Mac16,8), Apple M4 Pro, 12 cores (8P + 4E), 24 GB, macOS 27.2.1 | MPS | Python 3.12.12, torch 2.15.0, torchvision 0.29.2, torchgeo 0.10.1, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1 |
| 13-band runs (init ablation, main-comparison 13-band arm), learning-rate search, 13-band test evaluation | Natalie | Microsoft Windows 11 Home Computer, AMD Ryzen 5 7600X 6-Core Processor (6 cores, 12 processors), 16BG RAM | AMD Ryzen 5 7600X 6-Core Processor | Python 3.14.7, torch 2.15.0, torchvision 0.29.2+, torchgeo 0.10.1, scikit-learn 1.9.1, numpy 2.5.3, pandas 3.1.0 |
| RGB+NIR band-group ablation (9 runs), reference baseline (RF, LogReg) | Samina | MacBook Pro (Mac17,2), Apple M5, 10 cores (4P + 6E), 24 GB, macOS 26.2 | MPS (ResNet-18 runs), CPU (reference baseline) | Python 3.14.6, torch 2.15.0, torchvision 0.29.2, torchgeo 0.10.1, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1 |
| Paired RGB vs. 13-band analysis and hypothesis summaries | Sang Ah | MacBook Air (Mac15,12), Apple M3, 8-core CPU, 16 GB, macOS 26.6.2 | CPU (analysis only) | Python 3.14.7, pandas 3.1.1, NumPy 2.5.5, Matplotlib 3.11.2 |


## Project Structure

```text
data255_team4_project/
├── configs/
│   └── train_config.yaml                       # Training recipe: ResNet-18, AdamW, lr 1e-4, batch size 64, `max_epochs` 40, checkpoint on best val accuracy, 13-band init `random_new`
├── src/
│   ├── ablation_init_plots.py                  # Summary CSVs and accuracy-vs-budget figure for the init ablation
│   ├── ablation_init.py                        # Runs the init-strategy ablation (3 inits x 3 budgets x 3 seeds)
│   ├── baseline.py                             # Reference baseline: random forest and logistic regression on per-band statistics
│   ├── compare_results.py                      # Summary table for the RGB vs 13-band main comparison
│   ├── confusion_check.py                      # Checks that confusion-matrix patterns hold across budgets and seeds
│   ├── confusion.py                            # Confusion matrices for the reference baseline
│   ├── data.py                                 # Dataset loading, band selection, normalization, presets
│   ├── error_gallery.py                        # Annotated success and failure examples for the baseline
│   ├── examples.py                             # One representative validation image per class
│   ├── experiment_grid.py                      # Experiment configs and `run_id` naming
│   ├── hypothesis_tests.py                     # Paired H0/H1/H2 evidence (delta per budget and seed)
│   ├── main_comparison.py                      # Adapter connecting the experiment grid to the runner
│   ├── metrics.py                              # Accuracy, macro-F1, per-class recall
│   ├── models.py                               # ResNet-18 builder: RGB, RGB+NIR, 13-band first-layer init strategies, SSL4EO weights
│   ├── plots.py                                # Shared plotting helpers
│   ├── runner.py                               # Training and evaluation loop, seeding, val-based checkpointing, CSV logging
│   └── subsets.py                              # Seeded, balanced label-budget subsets and manifests
├── scripts/
│   ├── check_data.py                           # Verifies the data pipeline (shapes, matching samples, splits, manifests)
│   ├── check_models.py                         # Builds the 13-band models for each init strategy as a sanity check
│   ├── check_rgb_nir.py                        # Checks the RGB+NIR (4-band) option
│   ├── check_ssl4eo_data.py                    # Checks the SSL4EO band reordering
│   ├── evaluate_test.py                        # One-time held-out test evaluation of the frozen best-validation checkpoints
│   ├── pick_training_config.py                 # Learning-rate selection (writes results/lr_search.csv)
│   ├── plot_curves.py                          # Plots training and validation curves
│   ├── run_one.py                              # Run one experiment: `bands budget seed [preset]`
│   └── time_models.py                          # Parameter counts and inference latency (MPS)
├── artifacts/                                  # Normalization statistics and subset manifests
│   ├── normalization.json
│   └── manifests/
│       ├── train_10_seed1.json
│       ├── train_10_seed2.json
│       ├── train_10_seed3.json
│       ├── train_50_seed1.json
│       ├── train_50_seed2.json
│       ├── train_50_seed3.json
│       ├── train_250_seed1.json
│       ├── train_250_seed2.json
│       └── train_250_seed3.json
├── tests/                                      # Tests for the experiment grid and adapter
│   ├── test_main_comparison_adapter.py
│   └── test_main_comparison.py
├── results/
│   ├── ablation_init_summary_val_10ep.csv
│   ├── ablation_init_summary_val.csv
│   ├── ablation_init_val_10ep.csv
│   ├── ablation_init_val.csv
│   ├── baseline_val.csv
│   ├── confusion_check_val.csv
│   ├── lr_search.csv
│   ├── schema.md
│   ├── test_final.csv                          # All held-out test results in one table
│   ├── timing_mps.csv
│   ├── curves/
│   ├── curves_10ep/
│   ├── figures/
│   ├── predictions/
│   ├── runs/
│   ├── runs_10ep/
│   └── test/                                   # One test-result CSV per frozen model
├── checkpoints/                                # Best-validation weights, gitignored (see "Checkpoints")
├── docs/
│   ├── 255_group4_project_progress_report.pdf
│   ├── 255_group4_project_proposal.pdf
│   └── 255_group4_project_report.pdf
├── requirements.txt
├── README.md
└── .gitignore
```


## Installation

Clone the repository:

```bash
git clone https://github.com/louisasss/data255_team4_project.git
cd data255_team4_project
```

Create and activate a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows (PowerShell), activate it with `.venv\Scripts\activate`.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The EuroSAT multispectral dataset is approximately 1.93 GB and is downloaded automatically through TorchGeo when first accessed.


## Data Pipeline

The data pipeline loads EuroSAT multispectral images, selects the requested spectral bands, applies normalization, and generates balanced training subsets.

### Verify the Data Pipeline

Run:

```bash
python -m scripts.check_data
```

The verification script checks:

- RGB and 13-band image shapes and labels.
- Matching samples between RGB and multispectral datasets.
- Validation and test dataset loading.
- Saved subset manifests across label budgets and random seeds.

### Using the Dataset

```python
from src.data import get_dataset

# Training datasets: 50 images per class, seed 1
train_rgb = get_dataset("train", "rgb", 50, 1)
train_ms = get_dataset("train", "all", 50, 1)

# Validation and test datasets
val_rgb = get_dataset("val", "rgb")
test_rgb = get_dataset("test", "rgb")
```

Each dataset returns normalized image tensors and class labels.

- **RGB image shape:** `(3, 64, 64)`
- **Multispectral image shape:** `(13, 64, 64)`
- **Labels:** Integers from 0 to 9

### Verify the Model Module

```bash
python -m scripts.check_models
```

Uses fake images, so it does not need the dataset. It checks that every model outputs 10 class scores and that the pretrained RGB filters are in B4/B3/B2 for each init strategy. It also ensures that `random_new` and `learned_1x1` start out having the same outputs as the RGB model.


## Running experiments

Run all commands from the repository root with the virtual environment active. The first run downloads the EuroSAT dataset (about 1.93 GB) through TorchGeo.

### Run one experiment
General format to run one experiment: 
```bash
python -m scripts.run_one <bands> <budget> <seed> [preset]
```

Arguments:
- `<bands>`: `rgb` (B4, B3, B2) or `all` (all 13 Sentinel-2 bands)
- `<budget>`: labeled training images per class (10, 50, or 250)
- `<seed>`: 1, 2, or 3. It controls subset selection and training initialization.
- `[preset]`: optional. Only for SSL4EO (`ssl4eo_div10k` or `ssl4eo_zscore`); leave it out for ImageNet runs.

Each run trains for up to 40 epochs and keeps the epoch with the best validation accuracy.

RGB (strong baseline):
```bash
python -m scripts.run_one rgb 10 1
```

13-band (ImageNet-pretrained, default first-layer init `mean_rgb_rescaled`). The main comparison uses the `random_new` 13-band runs, which come from the init ablation below, not from `run_one`:
```bash
python -m scripts.run_one all 10 1
```

SSL4EO diagnostic comparison:
```bash
python -m scripts.run_one all 10 1 ssl4eo_div10k
```

**Outputs:**
- Metrics: `results/runs/<run_id>.csv` (column definitions in `results/schema.md`)
- Per-epoch curves: `results/curves/<run_id>.csv`
- Best-validation weights: `checkpoints/<run_id>.pt` (gitignored, not committed; see "Checkpoints")

### Full grids

**Init ablation** (3 initialization strategies × 3 budgets × 3 seeds = 27 runs, 13-band inputs; skips runs that already exist, so it can be stopped and restarted):
```bash
python -m src.ablation_init
```
Each run writes `results/runs/<run_id>.csv`, `results/curves/<run_id>.csv`, and `checkpoints/<run_id>.pt`. The `all_random_new_*` runs are also the 13-band arm of the main comparison.

Summarize the runs into `results/ablation_init_val.csv`, `results/ablation_init_summary_val.csv`, and `results/figures/ablation_init_acc_vs_budget.png`:
```bash
python -m src.ablation_init_plots
```

**RGB and SSL4EO grids:** loop over budgets 10, 50, 250 and seeds 1, 2, 3, calling `run_one` for each and skipping any run whose CSV already exists in `results/runs/`. The existence check uses a relative path, so run these from the repository root.

RGB (9 runs):
```bash
sh -c 'for b in 10 50 250; do for s in 1 2 3; do [ -f results/runs/rgb_b${b}_s${s}.csv ] && continue; python -m scripts.run_one rgb $b $s; done; done'
```

SSL4EO with the `ssl4eo_div10k` preset (9 runs):
```bash
sh -c 'for b in 10 50 250; do for s in 1 2 3; do [ -f results/runs/all_ssl4eo_div10k_b${b}_s${s}.csv ] && continue; python -m scripts.run_one all $b $s ssl4eo_div10k; done; done'
```

**RGB+NIR band-group ablation** (RGB vs RGB+NIR vs all 13 bands):
Only the 9 RGB+NIR runs are trained here. The RGB and 13-band (`random_new`) runs are reused from the main comparison, since they use the same recipe, budgets, seeds and training images.
```bash
python -m scripts.run_ablation2 --one --init random_new   # optional: time one run (10/class, seed 1)
python -m scripts.run_ablation2 --init random_new         # all 9 runs; runs with an existing results file are skipped
python -m src.ablation2_report --init random_new          # summary table, paired per-seed gains and figure
```
Outputs: `results/runs/rgb_nir_random_new_b{10,50,250}_s{1,2,3}.csv`, `results/curves/rgb_nir_random_new_*.csv`, `results/ablation2_summary_random_new.csv`, `results/ablation2_paired_gains_random_new.csv` and `results/figures/ablation2_band_groups_random_new.png`. The 9 runs took 46.8 min in total on MPS (Apple M5).

Validation accuracy (mean ± std over 3 seeds):

| Images/class | RGB | RGB+NIR | All 13 bands |
| :--- | :--- | :--- | :--- |
| 10 | 0.772 ± 0.020 | 0.791 ± 0.016 | 0.783 ± 0.021 |
| 50 | 0.912 ± 0.005 | 0.916 ± 0.002 | 0.912 ± 0.007 |
| 250 | 0.950 ± 0.001 | 0.955 ± 0.002 | 0.957 ± 0.002 |

Adding NIR to RGB gave +1.8 pp at 10/class (positive in all 3 seeds) and +0.4 pp at 50 and 250/class. The other 9 bands added little on top of RGB+NIR (−0.7, −0.3 and +0.2 pp).

### Other entry points

**Reference baseline** (Random Forest and Logistic Regression on per-band statistics, validation only; writes `results/baseline_val.csv`):
```bash
python -m src.baseline
```

**Learning-rate search** (1e-4, 3e-4, 1e-3 for RGB and 13-band on the full training split; writes `results/lr_search.csv`; `--quick` runs a small smoke test and `--epochs N` sets the epoch count, default 10):
```bash
python -m scripts.pick_training_config
```

**Model timing** (parameter counts and inference latency on random inputs; writes `results/timing_mps.csv`):
```bash
python -m scripts.time_models
```

**Training curves** (loss and accuracy for the given run IDs; writes `results/figures/curves_b250_s1.png`, overwriting it on each call):
```bash
python -m scripts.plot_curves <run_id> [<run_id> ...]
```

### Analysis and final evaluation

**Main comparison** (paired Δn per budget and seed, H0/H1/H2 evidence, per-class recall):

After the finalized runs are present in `results/runs/`, run:

```bash
PYTHONPATH=. python -m src.compare_results
```

This pairs each RGB run with the matching `random_new` 13-band run at the same label budget and seed, and writes paired rows, summary statistics, delta statistics, and a report-ready figure to `results/`. The `all_mean_rgb_rescaled`, `all_learned_1x1`, and SSL4EO runs are excluded because they belong to the separate ablation and pretraining analyses.

To generate the exploratory H0/H1/H2 evidence tables from the same filtered pairs, run:

```bash
PYTHONPATH=. python -m src.hypothesis_tests
```

`compare_results` also writes per-class recall (mean and standard deviation across seeds, per budget) to `results/per_class_recall_summary.csv`.

**Held-out test evaluation** (run once, after the configuration is frozen):

Place the best-validation checkpoints in `checkpoints/` (see "Checkpoints"), then run:

```bash
python -m scripts.evaluate_test
```

The script tests the frozen models listed in `FROZEN_CONFIGS` for RGB, 13-band `random_new`, and SSL4EO `ssl4eo_div10k`, each at budgets 10/50/250 and seeds 1–3. For each one, it rebuilds the model, loads `checkpoints/<run_id>.pt` (no training), and scores it on the test split.

- Outputs: one CSV per model in `results/test/<run_id>.csv` (accuracy with a 95% bootstrap confidence interval, macro-F1, per-class recall), combined into `results/test_final.csv`.
- Each model is tested only once. It was made so that it skips the models that have a file in `results/test/` already.

## Results

All ResNet-18 results use 40 epochs and the best validation checkpoint. Values are mean ± standard deviation over seeds 1–3. Full per run results are in `results/runs/` (validation) and `results/test_final.csv` (test).

### Main comparison (test accuracy)

| Model | 10 / class | 50 / class | 250 / class |
| :--- | :--- | :--- | :--- |
| RGB (ImageNet) | 0.781 ± 0.014 | 0.912 ± 0.005 | 0.948 ± 0.002 |
| 13 bands, `random_new` (ImageNet) | 0.789 ± 0.017 | 0.917 ± 0.005 | 0.956 ± 0.002 |
| Δn (13 bands − RGB, paired by seed) | +0.008 ± 0.019 | +0.005 ± 0.001 | +0.008 ± 0.004 |
| SSL4EO-S12, 13 bands (diagnostic) | 0.900 ± 0.004 | 0.954 ± 0.006 | 0.970 ± 0.002 |

With ImageNet pretraining, 13 bands are slightly better than RGB at 50 and 250 images per class. Δ10 is within run to run variation. Δn does not grow as n shrinks, so H1 is not supported. SSL4EO is much better at small budgets. In the pretraining, we found that the gain cannot be attributed to the extra bands alone.

### First-layer initialization ablation (validation accuracy, 40 epochs)

| Init | 10 / class | 50 / class | 250 / class |
| :--- | :--- | :--- | :--- |
| `random_new` | 0.783 ± 0.021 | 0.912 ± 0.007 | 0.957 ± 0.002 |
| `mean_rgb_rescaled` | 0.787 ± 0.016 | 0.909 ± 0.001 | 0.954 ± 0.003 |
| `learned_1x1` | 0.772 ± 0.020 | 0.912 ± 0.004 | 0.955 ± 0.001 |

The three inits are within about 1.5 points at every budget. With 10 epochs (`results/ablation_init_summary_val_10ep.csv`), `mean_rgb_rescaled` was last at every budget and about 4 points behind at 10/class; training for 40 epochs removed that gap, so the earlier difference came from undertraining.

### Band-group ablation
Validation accuracy (mean ± standard deviation over 3 seeds). The 4-band and 13-band models both use the `random_new` init. Commands are under "Running experiments".

| Images/class | RGB | RGB+NIR | All 13 bands |
| :--- | :--- | :--- | :--- |
| 10 | 0.772 ± 0.020 | 0.791 ± 0.016 | 0.783 ± 0.021 |
| 50 | 0.912 ± 0.005 | 0.916 ± 0.002 | 0.912 ± 0.007 |
| 250 | 0.950 ± 0.001 | 0.955 ± 0.002 | 0.957 ± 0.002 |

Adding NIR to RGB gave +1.8 points at 10 images per class (positive in all 3 seeds) and +0.4 points at 50 and 250. The other 9 bands added little on top of RGB+NIR (−0.7, −0.3 and +0.2 points).

## Reproducibility

### What is fixed
- **Splits:** the predefined TorchGeo EuroSAT train/validation/test splits.
- **Subsets:** balanced label-budget subsets (10, 50, 250 images per class) for seeds 1, 2, 3, recorded in `artifacts/manifests/`. RGB and 13-band models train on identical images for each budget and seed.
- **Normalization:** per-band statistics from the training split only, in `artifacts/normalization.json`.
- **Training recipe:** `configs/train_config.yaml`. Each experiment is identified by a `run_id` (for example `rgb_b10_s1`, `all_ssl4eo_div10k_b10_s1`) defined in `src/experiment_grid.py`.
- **Seeds:** control subset selection and training initialization (`src/runner.py`).

### Saved results
- One metrics CSV per run in `results/runs/` and per-epoch curves in `results/curves/`; column definitions are in `results/schema.md`.
- Summaries and figures are rebuilt from these CSVs (see "Running experiments").
- `results/runs_10ep/` and `results/curves_10ep/` hold earlier 10-epoch runs that were superseded by the 40-epoch runs; they are kept for reference and are not used in the reported results.
- Validation results are in `results/runs/`. The test set was evaluated once, after the configuration was frozen. It was never used for model selection. The test results are in `results/test/` and `results/test_final.csv`.

### Checkpoints
Model weights are not committed as `checkpoints/` is listed in `.gitignore` because the files are large (about 45 MB each). The best-validation checkpoints for the reported models are shared in a Google Drive folder instead:

**Checkpoint download:** [Checkpoint Google Drive link](https://drive.google.com/drive/folders/1zBE40Zof0wHn_ZjUf_g5OP2FZS0kv5Zf?usp=drive_link)

| Drive folder | Contents | Trained by |
| :--- | :--- | :--- |
| `checkpoints_40ep_13band_natalie` | 13-band init-ablation runs (`all_random_new_*`, `all_mean_rgb_rescaled_*`, `all_learned_1x1_*`), 40 epochs | Natalie |
| `checkpoints_40ep_louisa` | RGB and SSL4EO runs (`rgb_*`, `all_ssl4eo_div10k_*`) | Louisa |
| `checkpoints_40ep_rgbnir_samina` | RGB+NIR runs (`rgb_nir_random_new_*`) | Samina |

To use them, download the `.pt` files into `checkpoints/` at the repository root without renaming them (the scripts look for `checkpoints/<run_id>.pt`). Then `python -m scripts.evaluate_test` can re-score them.

### Hardware caveat
Runs were produced on different machines (see "Hardware and software"). Fixed seeds do not guarantee bit-identical results across devices (MPS, CUDA, CPU), so a reproduced accuracy may differ slightly from the reported one. We treat a reproduction as successful if it agrees within the seed-to-seed variation reported for that budget.

### Cross-member reproduction check
A team member who did not write a component reproduces at least one of its reported results and records the outcome here.

| Result | Component author | Reproduced by | Command | Reported | Reproduced | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Paired RGB vs 13-band comparison (validation accuracy, 9 pairs) | Sang Ah | Louisa | `PYTHONPATH=. python -m src.compare_results` | Committed files in `results/` (`rgb_vs_all_paired.csv`, `rgb_vs_all_summary.csv`, `rgb_vs_all_delta_summary.csv`, figure) | Identical; `git status` clean after rerun. Spot check, b10 seed 1: RGB 0.7946, 13-band 0.7954, matching the run CSVs | Reproduces the analysis from the saved run CSVs. It does not retrain models, so it does not depend on hardware |
| Band-group ablation, RGB+NIR runs (validation accuracy, 9 runs) | Samina | Louisa | `python -m src.ablation2_report --init random_new` | Committed `results/ablation2_summary_random_new.csv`, `results/ablation2_paired_gains_random_new.csv` and `results/figures/ablation2_band_groups_random_new.png` | Identical; `git status` clean after rerun. RGB+NIR mean validation accuracy 0.791 / 0.916 / 0.955 at 10 / 50 / 250 images per class | Reproduces the report from the saved run CSVs. It does not retrain models, so it does not depend on hardware |
| RGB ResNet-18 validation accuracy across budgets (9 runs) | Louisa | Sang Ah | `PYTHONPATH=. python -m src.compare_results` | Saved RGB run CSVs in `results/runs/` | Matches the RGB mean ± SD in `results/rgb_vs_all_summary.csv`: 10/class 0.7724 ± 0.0201; 50/class 0.9116 ± 0.0051; 250/class 0.9505 ± 0.0009 | ImageNet-pretrained ResNet-18; validation split; budgets 10/50/250; seeds 1–3. Recomputed from supplied CSVs and there was no retraining or discrepancies |


## Attribution

### Data
- **EuroSAT** (Helber et al., 2019), multispectral version, from https://zenodo.org/records/7711810. The EuroSAT repository is MIT-licensed. The imagery originates from Copernicus Sentinel-2 data, so the Copernicus Sentinel data terms also apply.
- **Train/validation/test splits:** the standard split from Neumann et al. (2019), as provided by the TorchGeo EuroSAT loader.

### Models and weights
- **ImageNet-pretrained ResNet-18** from torchvision (He et al., 2016).
- **SSL4EO-S12 pretrained ResNet-18** (Wang et al., 2023), loaded through TorchGeo (`ResNet18_Weights.SENTINEL2_ALL_MOCO`). The weights are distributed on Hugging Face (`torchgeo/resnet18_sentinel2_all_moco`) under CC BY 4.0, per the model card, and originate from https://github.com/zhu-xlab/SSL4EO-S12. TorchGeo's code is MIT-licensed.

### Libraries
PyTorch and torchvision, TorchGeo (EuroSAT loader and SSL4EO weights), scikit-learn (Random Forest and Logistic Regression), pandas, NumPy, Matplotlib, PyYAML, rasterio. Versions are listed under "Hardware and software".

### Our own work
Label-budget subset sampling and manifests, the first-layer adaptation strategies (`random_new`, `learned_1x1`, `mean_rgb_rescaled`), the training and evaluation runner, the experiment grid, the ablations, the paired-seed analysis, and all result analysis, figures, and documentation.


## AI-assistance disclosure

We used AI tools for the purposes listed below. The team remains responsible for designing the investigation, verifying the implementation, running the experiments, interpreting the results, and writing the report. Experiments were run by team members on their own machines, and no results were generated or altered by AI tools.

| Team member | Tool | Purpose | Affected components | How the output was checked |
| :--- | :--- | :--- | :--- | :--- |
| Louisa | Anthropic Claude Sonnet 5.5 | Guidance on git and run commands, review for PRs and results summaries, drafting PR descriptions, team chat messages, and README | `scripts/run_one.py` (optional preset argument), `README.md` (tree file comments, section organization and drafting, content requirements, reference citations), PR descriptions | Ran suggested commands myself and inspected results, tested config before full training, reviewed and edited all suggested text |
| Sang Ah | OpenAI Codex (GPT-6 Luna) | Had guidance on git and branch, debugging help, and asking for clarification on PRs and requirements. | `src/compare_results.py`, `src/hypothesis_tests.py`, `tests/test_main_comparison.py`, `tests/test_hypothesis_tests.py`, generated comparison and hypothesis CSVs and figure in `results/` | Ran the comparison and hypothesis commands on the supplied run CSVs and confirmed 9 matched RGB/`random_new` pairs and checked summary values. Made sure to inspect the figures for data accuracy |
| Natalie | Anthropic Claude Opus 5.5 | Help writing and debugging code, explaining errors and design choices, guidence on README sections for clarifying choices | `src/models.py` (13-band first-layer init strategies), `scripts/check_models.py`, `scripts/pick_training_config.py`, `src/ablation_init.py`, `src/ablation_init_plots.py`, `scripts/evaluate_test.py`, `README.md` (model, ablation, test-evaluation, results and checkpoint sections) | Ran `check_models` and all training and evaluation scripts for debugging help in order to help with decreasing run time for init runs, ensured code pulled from runner to use in scripts created work with previous versions of the draft test |
| Samina | Anthropic Claude (Opus 5.5) | Learning the concepts and tools (git, PRs, the training pipeline, paired comparisons); help writing and debugging code; drafting text (report sections, slides, PR descriptions, team messages). My own work: I ran all my experiments on my laptop (reference baseline: 54 runs; RGB+NIR: 9 runs at 10 epochs, then 9 reruns at 40 epochs after the team switched), checked every result, resolved the merge conflict on PR #10 and verified it with the check scripts, reviewed teammates' PRs, uploaded my checkpoints, and took part in the team's design decisions (band groups, 40 epochs, `random_new` init) | `src/metrics.py`, `src/baseline.py`, `src/plots.py`, `src/confusion.py`, `src/confusion_check.py`, `src/examples.py`, `src/error_gallery.py`, RGB+NIR support in `src/data.py` and `src/models.py`, `scripts/check_rgb_nir.py`, `scripts/run_ablation2.py`, `src/ablation2_report.py`, README (my sections), report sections (error analysis, Ablation 2), slides 6, 10 and 11 | Ran every script myself and checked outputs against the saved run CSVs; ran `check_rgb_nir` and a timed run before the full runs; checked figures and report numbers against the result CSVs; reviewed all suggested text and only reported numbers from my own runs |

**Earlier use (project proposal):** AI was used to brainstorm project ideas and help find candidate datasets; the data sources were validated by the team, and the proposal was written by the team.


## References

- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32.
- Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 248–255.
- Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *The Annals of Statistics, 7*(1), 1–26.
- EuroSAT multispectral dataset (EuroSAT-MS). Zenodo. https://zenodo.org/records/7711810. Contains modified Copernicus Sentinel-2 data.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778.
- Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 12*(7), 2217–2226.
- Neumann, M., Pinto, A. S., Zhai, X., & Houlsby, N. (2019). In-domain representation learning for remote sensing. *arXiv*. https://doi.org/10.48550/arXiv.1911.06721
- Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., … Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems 32*.
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Stewart, A. J., Robinson, C., Corley, I. A., Ortiz, A., Lavista Ferres, J. M., & Banerjee, A. (2022). TorchGeo: Deep learning with geospatial data. In *Proceedings of the 30th International Conference on Advances in Geographic Information Systems (SIGSPATIAL '22)*.
- TorchGeo Contributors. (n.d.). *torchgeo.datamodules.eurosat* (Version 0.8.0.dev0) [Source code documentation]. Retrieved November 29, 2026, from https://mytorchgeo.readthedocs.io/en/latest/_modules/torchgeo/datamodules/eurosat.html
- TorchVision maintainers and contributors. (2016). *TorchVision: PyTorch's computer vision library* [Computer software]. https://github.com/pytorch/vision
- Wang, Y., Braham, N. A. A., Xiong, Z., Liu, C., Albrecht, C. M., & Zhu, X. X. (2023). SSL4EO-S12: A large-scale multimodal, multitemporal dataset for self-supervised learning in Earth observation. *IEEE Geoscience and Remote Sensing Magazine, 11*(3), 98–106.
