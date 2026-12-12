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
3. **Main investigation:** ImageNet-pretrained ResNet-18 with the first convolution expanded to accept all 13 Sentinel-2 bands. **TODO: init for main comparison `random_new` or `mean_rgb_rescaled` TBD by team**
4. **SSL4EO diagnostic comparison:** ResNet-18 pretrained on SSL4EO-S12 (13 bands), used to test whether small-budget differences come from the extra bands or from the ImageNet-initialized input layer.

### Controlled settings
- **Identical:** 
  - TorchGeo train/val/test split
  - seeded subsets for each budget and seed
  - normalization statistics (training split only). **Exception:** The SSL4EO diagnostic uses the `ssl4eo_div10k` preset (band reordering to match the pretrained first layer, and reflectance scaled by 1/10,000 instead of per-band z-score). The preset was chosen over `ssl4eo_zscore` on validation accuracy at b10, seed 1.
  - RGB and 13-band models use the same selected images for each budget and seed
- **Training recipe:** AdamW, lr 1e-4, weight decay 1e-4, batch size 64, up to 40 epochs, random horizontal and vertical flips (train only), all layers fine-tuned. Recipe selected once and reused for all compared approaches, without separate tuning.
- **Label budgets:** 10, 50, and 250 images per class  
- **Random seeds:** 1, 2, 3 (controls subset selection and training initialization)

### Model selection and the test set
- **Checkpoint:** Epoch with the best validation accuracy
- **Learning rate:** Picked from 1e-4, 3e-4, and 1e-3 on validation accuracy (average of the RGB and 13-band models, full training data, seed 1)
- **Test set:** The test set is not used for any selection; it is used for final evaluation only

### Metrics
- **Primary metric:** Classification accuracy  
- **Secondary metrics:** Macro-F1 and per-class recall

### Additional studies
- **First-layer initialization ablation:** three initializations (`random_new`, `learned_1x1`, `mean_rgb_rescaled`) for the 13-band model at budgets 10, 50, and 250, 3 seeds each.
- **Band-group ablation:** RGB vs RGB+NIR vs all 13 bands at budgets 10, 50, and 250, 3 seeds each.
- **Computational trade-offs:** parameter counts, training time, and inference latency. Training times come from different machines and are only comparable within one machine; latency was measured on a single machine (`results/timing_mps.csv`).

### Hardware and software
| Runs | Run by | Machine | Device | Software |
| :--- | :--- | :--- | :--- | :--- |
| RGB (strong baseline), SSL4EO diagnostic, timing and latency | Louisa | MacBook Pro (Mac16,8), Apple M4 Pro, 12 cores (8P + 4E), 24 GB, macOS 27.2.1 | MPS | Python 3.12.12, torch 2.15.0, torchvision 0.29.2, torchgeo 0.10.1, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1 |
| 13-band runs (init ablation, main-comparison 13-band arm) | Natalie | - | - | - |
| RGB+NIR ablation | Samina | - | - | - |
| Reference baseline (RF, LogReg) | Samina | - | - | - |


## Project Structure

```text
data255_team4_project/
├── configs/
│   └── train_config.yaml                       # Training recipe: ResNet-18, AdamW, lr 1e-4, batch size 64, `max_epochs` 40, checkpoint on best val accuracy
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
│   ├── timing_mps.csv
│   ├── curves/
│   ├── curves_10ep/
│   ├── figures/
│   ├── predictions/
│   ├── runs/
│   └── runs_10ep/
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


## Reproducibility

The project uses fixed TorchGeo dataset splits, balanced label-budget sampling, and predefined random seeds to support reproducible comparisons.

Training subsets are recorded in `artifacts/manifests/`, and training-only normalization statistics are stored in `artifacts/normalization.json`.

The held-out test set is reserved for final evaluation and is not used for model selection or hyperparameter tuning.

## References

- Helber, P., et al. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.*
- Neumann, M., et al. (2019). *In-Domain Representation Learning for Remote Sensing.*
- Stewart, A. J., et al. (2022). *TorchGeo: Deep Learning with Geospatial Data.*
- Wang, Y., et al. (2023). *SSL4EO-S12.*