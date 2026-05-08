# GotenNet-Opt

This repository contains the implementation of GotenNet-Opt for predicting optical spectra on the OptiMate3B dataset and the GNNOpt dataset.

## Structure

```
GotenNetOpt/
├── gnnopt_dataset/
│   ├── data/                  # Dataset files and split indices
│   ├── models/                # Model checkpoints including baseline
│   ├── utils/                 # Utility functions from the GNNOpt repository
│   ├── gotenNet.py            # GotenNet model architecture
│   ├── readout.py             # Readout layer
│   ├── train.py               # Training script
│   └── evaluation.py          # Evaluation and comparison against GNNOpt baseline
│
└── optimate3b_dataset/
    ├── data/                  # Dataset files and preprocessed graph datasets
    ├── runs/                  # Training checkpoints and logs
    ├── gotenNet.py            # GotenNet model architecture
    ├── readout.py             # Readout layer
    ├── config_IPA.py          # Training configuration for IPA
    ├── config_RPA.py          # Fine-tuning configuration for RPA
    ├── train_IPA.py           # IPA training script
    ├── train_RPA.py           # RPA fine-tuning script
    └── evaluation.py          # Evaluation script
```

# OptiMate3B Dataset

## Data Setup
The OptiMate3B dataset requires external data files that are **not included in the repository** due to their size. You must download them manually before running any scripts.

## Required Files
### `data/data.pckl`
A pickled pandas DataFrame containing crystal structure entries and their computed dielectric properties.
Each row represents one material and must contain the following fields:
| Field | Type | Description |
|---|---|---|
| `mat_id` | `str` | Material identifier |
| `structure` | `pymatgen.Structure` | Crystal structure object |
| `ipa_indirect_gap` | `float` | Indirect band gap (eV) |
| `ipa_direct_gap` | `float` | Direct band gap (eV) |
| `ipa_epsI_0/1/2` | `float` or `np.ndarray` | Imaginary dielectric tensor components |
| `ipa_epsR_0/1/2` | `float` or `np.ndarray` | Real dielectric tensor components |

### `data/database_RPA/`
A directory of JSON files, each representing a `ComputedStructureEntry` with RPA-level dielectric spectra. Each file must contain the fields `rpa_epsI`, `rpa_epsR`, `rpa_kppa`, `ipa_indirect_gap`, `ipa_direct_gap`, and `mat_id`. Used by `build_rpa.py` to swap IPA labels for RPA labels on the pre-built graphs.

---
## Where to Download
> [Download data.pckl from Figshare](https://figshare.com/articles/dataset/Data_for_evaluating_OptiMate3B/30257551?file=58427512)

Once downloaded, place the file at:

data/data.pckl

> [Download database_RPA from Figshare](https://figshare.com/articles/dataset/Dielectric_Function_of_Semiconductors_and_Insulators_under_the_Independent_Particle_Approximation_and_the_Random_Phase_Approximation/30257689?file=58427713)

Once downloaded, place the directory at:

data/database_RPA/

---
## After Downloading
Run the graph construction script to preprocess the data:
```bash
python data/build_ipa.py
```
This will read `data/data.pckl`, filter materials by band gap, build cutoff-radius graphs (cutoff = 6.0 Å), and save the processed dataset to `data/dataset_cutoff_ipa.pckl`.

Then run the RPA script to build the RPA dataset:
```bash
python data/build_rpa.py
```
This will read `data/database_RPA/`, filter materials by band gap, and build the RPA dataset by deep-copying the IPA graphs and replacing their labels with RPA dielectric spectra. The result is saved to `data/dataset_cutoff_rpa.pckl`.

---
## Filtering Applied
The preprocessing scripts automatically drop:
- Materials with `ipa_indirect_gap < 0.1 eV` (metals / near-zero gap)
- Materials with `ipa_direct_gap > 10 eV` (very wide band gap insulators)
- The material with `mat_id == "agm005546161"` (RPA only)

---
## Code

The model architecture is implemented in `gotenNet.py`, with the readout layer defined in `readout.py`.

### Training

Training and fine-tuning are configured via `config_IPA.py` and `config_RPA.py` respectively. Each config file defines two objects: a training hyperparameter dictionary and a `GotenNetConfig` object controlling the model architecture (feature dimensionality, number of layers, cutoff radius, etc.).

#### IPA training

Edit `config_IPA.py` to set your dataset path, training hyperparameters, and experiment name, then launch training with:

```bash
python train_IPA.py
```

#### RPA fine-tuning

RPA fine-tuning starts from a trained IPA checkpoint. Set `source_checkpoint` in `config_RPA.py` to point to the best checkpoint from your IPA run (e.g. `./runs/exp_1/checkpoints/best.ckpt`), then launch with:

```bash
python train_RPA.py
```

### Evaluation

Once a run is complete, `evaluation.py` loads the test set predictions and computes evaluation metrics for either IPA or RPA runs:

```bash
python evaluation.py
```

# GNNOpt dataset

## Data

The GNNOpt dataset and pre-defined train/validation/test splits are sourced from the [GNNOpt repository](https://github.com/nguyen-group/GNNOpt). Download the following files and place them in the `data/` directory:

- `absorption_mp_data.pkl`
- `idx_train_240406.txt`
- `idx_valid_240406.txt`
- `idx_test_240406.txt`

To evaluate against the GNNOpt baseline, also download the following pretrained model files from the [GNNOpt repository](https://github.com/nguyen-group/GNNOpt) and place them in the `models/` directory:

- `model_eps1_240406.torch`
- `model_eps2_240406.torch`

## Code

The model architecture is implemented in `gotenNet.py`, with the readout layer defined in `readout.py`.

### Training

`train_gotennet_gnnopt.py` trains GotenNet from scratch on the GNNOpt dataset, replicating the original data pipeline, train/validation/test split, and training setup. It supports two targets: `eps1` (real dielectric) and `eps2` (imaginary dielectric). Run training with:

```bash
python train.py \
    --data_file data/absorption_mp_data.pkl \
    --idx_dir   data \
    --target    eps1
```

The final checkpoint and training history are saved to `gotennet_gnnopt_last.pt` and `gotennet_gnnopt_history.txt` respectively.

### Evaluation

`evaluation.py` loads a saved GotenNet checkpoint and evaluates it on the test set, computing R², MSE, and relative-error density metrics. It also loads the original GNNOpt baseline model and evaluates it on the same split for a direct comparison. Run evaluation with:

```bash
python evaluation.py \
    --checkpoint gotennet_gnnopt_last.pt \
    --data_file  data/absorption_mp_data.pkl \
    --target     eps1
```