# Effect of Deep Learning Training Policy on Greenhouse Gas Emissions and Carbon Efficiency for Chest Radiograph Classification

Code and analysis scripts for reproducing the experiments described in:

> Dietrich N, McShannon D, Huisman M, Doo FX, Hanneman K. Effect of Deep Learning Training Policy on Greenhouse Gas Emissions and Carbon Efficiency for Chest Radiograph Classification. *Canadian Association of Radiologists Journal* 2026.

## Overview

This repository provides scripts to train three CNN architectures (ResNet-50, DenseNet-121, EfficientNet-B0) on the CheXpert chest radiograph dataset while tracking CO₂-equivalent emissions and energy consumption using CodeCarbon. Three training policies are compared:

1. **Retrospective optimal** — train for 20 epochs, select the checkpoint with minimum validation loss
2. **Early stopping (patience 10)** — halt training after 10 epochs without validation loss improvement
3. **Fixed 20 epochs** — deploy the epoch-20 model directly without checkpoint selection

Because emissions and validation loss are logged at every epoch for every model and seed, the analysis scripts also reproduce a sensitivity analysis over early-stopping patience values (3, 5, 10) and maximum training durations (15, 20 epochs) without any retraining.

## Requirements

- Python 3.11+
- PyTorch 2.1+
- CUDA-compatible GPU (experiments used NVIDIA A100-SXM4-80GB)
- ~50 GB disk space for CheXpert dataset

### Installation

```bash
git clone https://github.com/radiology-research-team/ghg-training-policies.git
cd ghg-training-policies
pip install -r requirements.txt
```

## Dataset

The CheXpert dataset is publicly available:

> Irvin J, Rajpurkar P, Ko M, et al. CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison. AAAI 2019.
> DOI: [10.71718/y7pj-4v93](https://doi.org/10.71718/y7pj-4v93)

1. Download and extract CheXpert to a local directory
2. Update `data_root` in `configs/config.yaml` to point to your CheXpert directory

The dataset is filtered to anteroposterior (AP) projections. Uncertain labels (−1) are masked and excluded from loss and metric calculations on a per-label basis. Patient-level 80/15/5 train/validation/test splits are generated with a fixed random state.

## Configuration

All experimental parameters are defined in `configs/config.yaml`. Key settings you may wish to modify:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `carbon.intensity` | 170 | Grid carbon intensity (g CO₂eq/kWh). Change to your region. |
| `carbon.country_iso_code` | CAN | ISO code for CodeCarbon |
| `training.seeds` | [42, 123, 256, 512, 1024] | Random seeds for reproducibility |
| `training.epochs` | 21 | Number of epochs (0-20, where epoch 0 is pretrained baseline) |
| `training.batch_size` | 128 | Batch size |
| `training.optimizer` | AdamW | Optimizer (learning rate 1e-4, weight decay 1e-4) |
| `training.img_size` | 224 | Input image size (224 × 224) |

Energy consumption (Wh) is reported alongside emissions and is derived from CO₂eq using the configured grid intensity as `[CO₂eq (g) ÷ 170 g CO₂eq/kWh] × 1000`. Because energy is grid-independent, emissions under a different grid can be estimated by multiplying the reported energy by the local carbon intensity.

## Running the Experiments

### Training

```bash
python train.py --config configs/config.yaml
```

This trains all three architectures across all five seeds (15 runs total), logging per-epoch metrics and CodeCarbon emissions.

### Generate figures

```bash
python analysis/generate_figures.py --results_dir results/ --output_dir figures/
```

### Generate tables

```bash
python analysis/generate_tables.py --results_dir results/ --output_dir tables/
```

### Statistical analysis (p-values, carbon efficiency, energy, EPA equivalencies, sensitivity analysis)

```bash
python analysis/statistical_analysis.py --results_dir results/
```

This reproduces the paired t-tests (Bonferroni-corrected), mean differences with 95% confidence intervals, carbon efficiency (AUC/kg CO₂eq), energy consumption (Wh), smartphone-charge equivalencies, and the patience/maximum-epoch sensitivity analysis reported in the supplement.

## Output Structure

```
logs/
├── resnet_seed42/
│   ├── epoch_metrics.csv
│   ├── per_label_metrics.csv
│   └── codecarbon/
├── resnet_seed123/
│   └── ...
├── densenet_seed42/
│   └── ...
└── ...

results/
├── metrics_overall.csv
├── metrics_per_label.csv
├── loss_per_epoch.csv
└── gpu_hours.csv

figures/
├── Figure1_training_curves.pdf
├── Figure2_cumulative_co2.pdf
├── Figure3_perlabel_heatmap.pdf
└── Figure4_carbon_efficiency.pdf

tables/
├── Table1_carbon_emissions.csv
├── Table2_performance_retro.csv
├── Table3_performance_fixed20.csv
├── Table4_carbon_efficiency.csv
└── TableS5_sensitivity_patience.csv
```

## Reproducibility Notes

- All experiments use deterministic settings (`torch.use_deterministic_algorithms(True)`, `cudnn.benchmark=False`)
- Epoch 0 records pretrained baseline performance (no training)
- Test and validation sets are evaluated at every epoch (0–20) for all runs, enabling the post-hoc sensitivity analysis without retraining
- Patient-level splits are fixed (seed 42) to prevent data leakage
- Training seeds (42, 123, 256, 512, 1024) control weight initialization and data shuffle order
- CodeCarbon tracks emissions per training and validation segment per epoch
- Carbon efficiency is reported as AUC/kg CO₂eq (macro-AUC per kilogram of CO₂-equivalent emissions); as AUC is not a ratio-scale measure, this is treated as a secondary, exploratory metric, with absolute emissions, energy, and performance as the primary outcomes

## Citation

If you use this code, please cite:

```bibtex
@article{dietrich2026training_policy,
  title   = {Effect of Deep Learning Training Policy on Greenhouse Gas Emissions and Carbon Efficiency for Chest Radiograph Classification},
  author  = {Dietrich, Nicholas and McShannon, David and Huisman, Merel and Doo, Florence X. and Hanneman, Kate},
  journal = {Canadian Association of Radiologists Journal},
  year    = {2026}
}
```

## License

MIT License
