# Effect of Deep Learning Training Policy on Greenhouse Gas Emissions and Carbon Efficiency for Chest Radiograph Classification

Code and analysis scripts for reproducing the experiments described in:

> **Effect of Deep Learning Training Policy on Greenhouse Gas Emissions and Carbon Efficiency for Chest Radiograph Classification**

## Overview

This repository provides scripts to train three CNN architectures (ResNet-50, DenseNet-121, EfficientNet-B0) on the CheXpert chest radiograph dataset while tracking CO₂-equivalent emissions using CodeCarbon. Three training policies are compared:

1. **Retrospective optimal** — train for 20 epochs, select the checkpoint with minimum validation loss
2. **Early stopping (patience 10)** — halt training after 10 epochs without validation loss improvement
3. **Fixed 20 epochs** — deploy the epoch-20 model directly without checkpoint selection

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

## Configuration

All experimental parameters are defined in `configs/config.yaml`. Key settings you may wish to modify:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `carbon.intensity` | 170 | Grid carbon intensity (g CO₂eq/kWh). Change to your region. |
| `carbon.country_iso_code` | CAN | ISO code for CodeCarbon |
| `training.seeds` | [42, 123, 256, 512, 1024] | Random seeds for reproducibility |
| `training.epochs` | 21 | Number of epochs (0-20, where epoch 0 is pretrained baseline) |
| `training.batch_size` | 128 | Batch size |
| `data.data_root` | ./data/chexpert | Path to CheXpert dataset |

### Adjusting Carbon Intensity

To estimate emissions under different grid conditions, update `carbon.intensity` in the config:

| Region | Approximate g CO₂eq/kWh |
|--------|--------------------------|
| Canada (national avg) | 170 |
| Quebec (hydro) | ~5 |
| Saskatchewan (fossil) | ~600 |
| United States (avg) | ~390 |
| Germany | ~350 |
| France (nuclear) | ~60 |

Source: [Ember Electricity Data Explorer](https://ember-energy.org/data/electricity-data-explorer/)

## Usage

### Run all experiments (15 training runs: 3 architectures × 5 seeds)

```bash
python scripts/run_all.py --config configs/config.yaml
```

### Run a single experiment

```bash
python scripts/train.py --config configs/config.yaml --model resnet --seed 42
```

### Compile results from logs

```bash
python analysis/compile_results.py --log_dir logs/ --output_dir results/
```

### Generate figures and tables

```bash
python analysis/generate_figures.py --results_dir results/ --output_dir figures/
python analysis/generate_tables.py --results_dir results/ --output_dir tables/
```

### Statistical analysis (p-values, carbon efficiency, EPA equivalencies)

```bash
python analysis/statistical_analysis.py --results_dir results/
```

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
└── ...
```

## Reproducibility Notes

- All experiments use deterministic settings (`torch.use_deterministic_algorithms(True)`, `cudnn.benchmark=False`)
- Epoch 0 records pretrained baseline performance (no training)
- Patient-level splits are fixed (seed 42) to prevent data leakage
- Training seeds (42, 123, 256, 512, 1024) control weight initialization and data shuffle order
- CodeCarbon tracks emissions per training and validation segment per epoch
- Carbon efficiency is reported as AUC/kg CO₂eq (macro-AUC per kilogram of CO₂-equivalent emissions)

## Citation

```
[BLINDED FOR PEER REVIEW]
```

## License

MIT License
