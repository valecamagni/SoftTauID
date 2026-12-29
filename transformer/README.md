# Soft Tau Transformer

This directory contains the Soft Tau Transformer (STT) model, training and inference scripts, and an export utility. The model performs three tasks: tau identification, transverse momentum regression and binary charge classification.

## Environment

The software environment is provided by the CERN LCG view on CVMFS. From the root of the SoftTauID repository, start a clean shell and run:

```bash
source environments/transformer/activate.sh
```

This activates `LCG_107_cuda/x86_64-el9-gcc11-opt`. Use a separate shell from the preprocessing environment (`LCG_110`).

| Dependency | Version |
| --- | --- |
| Python | 3.11.9 |
| PyTorch | 2.5.1 |
| CUDA (PyTorch build) | 12.5 |
| NumPy | 1.26.4 |
| pandas | 2.2.2 |
| h5py | 3.11.0 |
| Matplotlib | 3.8.3 |
| mplhep | 0.3.31 |
| tqdm | 4.66.1 |

No additional installation is needed for the tested LCG view.

```bash
python -c "import torch, h5py, numpy, pandas; print(torch.__version__); print('CUDA:', torch.version.cuda); print('GPU available:', torch.cuda.is_available())"
```

Use a GPU-enabled computing node for CUDA execution. The inference and weights export can also run on CPU.

## Repository structure

| File | Purpose |
| --- | --- |
| `config.py` | Model and training hyperparameters; optionally load a saved training configuration. |
| `dataset.py` | HDF5 datasets for training and chunked inference. |
| `model_TPMT.py` | Transformer architecture, pooling, output heads and multi-task loss. |
| `utils_modelTPMT.py` | Particle embedding and Transformer encoder components. |
| `utils.py` | Training, validation, evaluation and HDF5 schema checks. |
| `run.py` | Train the model on signal and background datasets. |
| `inference.py` | Evaluate a trained checkpoint or exported model weights on a test HDF5 dataset. |
| `export.py` | Export only the trained model weights and buffers. |
| `pretrained/SoftTauID.pth` | Provided pretrained model parameters and buffers. |
| `pretrained/config.json` | Matching architecture and training hyperparameters. |

## Input data and model configuration

The inputs are the HDF5 files produced by the scripts in `create_dataset/`. See the dataset creation README for the feature ordering and HDF5 format.

The default input shape is `(N_jets, 16, 10)`: 16 constituents per jet, each described by 10 features. Signal and background training inputs are stored separately. Test inputs also contain file, event and cluster identifiers, together with reconstructed and generator-level information.

The default model uses the following parameters:

| Parameter | Default |
| --- | --- |
| Constituent embedding dimensions | 128, 512, 128 |
| Encoder layers | 1 |
| Attention heads | 8 |
| Feed-forward dimension | 512 |
| Dropout | 0.1 |
| Pooling | Attention |
| Maximum constituents | 16 |
| Batch size | 512 |
| Maximum epochs | 200 |
| Learning rate | 0.0001 |
| Optimizer | Adam |
| LR scheduler patience | 10 |
| Early stopping patience | 15 |
| Random seed | 42 |
| Classification loss weight | 10 |
| pT regression loss weight | 0.01 |
| Charge classification loss weight | 1 |

The identification and charge heads use binary cross-entropy with logits. The pT head uses mean squared error. The pT and charge losses are evaluated only for genuine tau candidates.

The command-line option `--config` can load a saved training `config.json`. Its recognized hyperparameters override the defaults in `config.py`. Data paths and checkpoint selection are supplied separately on the command line.

## 1. Training

The training script reads the signal and background HDF5 files, concatenates the jets, and performs a random 80% training / 20% validation split. The original implementation uses a jet-level split, not an event-level group split.

The input training samples must be independent of the test sample. The HDF5 training datasets are loaded into memory.

For example, define the paths to your actual HDF5 files:

```bash
BASE_DIR="/path/to/production"

SIGNAL_H5="$BASE_DIR/hdf5/ScoutPFTaus_pt5-60_signal_balance_varpt_reco_ptbins11_maxjets35000_const16.h5"
BACKGROUND_H5="$BASE_DIR/hdf5/ScoutPFTaus_pt5-60_background_balance_varpt_reco_ptbins11_maxjets35000_const16.h5"

TRAIN_OUTPUT="$BASE_DIR/trainings/softtau_model"
```

Adjust the HDF5 filenames to those produced by your run of `merge_train.py`.

```bash
python transformer/run.py \
    --signal-h5 "$SIGNAL_H5" \
    --background-h5 "$BACKGROUND_H5" \
    --output-dir "$TRAIN_OUTPUT" \
    --device cuda
```

### Parameters

| Argument | Description |
| --- | --- |
| `--signal-h5` | Required. Signal training HDF5 file. |
| `--background-h5` | Required. Background training HDF5 file. |
| `--output-dir` | Required. Directory for the training run; it must be new or empty. |
| `--config` | Optional. A saved training configuration JSON. |
| `--device` | `auto` (default), `cpu` or `cuda`. |
| `--num-workers` | Number of DataLoader workers (default: 4). |
| `--epochs` | Optional override of the configured maximum number of epochs. |

### Output

```text
softtau_model/
├── config.json
├── loss_history.json
├── loss_total.pdf
├── loss_components.pdf
└── weights/
    ├── tmodel_00.pt
    └── ...
```

Checkpoints are saved whenever the total validation loss improves. A checkpoint contains the model state dictionary, optimizer state dictionary and zero-based epoch index. Training uses learning rate reduction and early stopping based on validation loss.

The configuration, input paths, seed and main runtime versions are recorded. Fixed seeds help reproducibility, but exact training results are not guaranteed across hardware and software configurations.

## 2. Inference

Inference accepts either a training checkpoint (`.pt`) or a standalone exported state dictionary (`.pth`). No retraining is required.

### Use the provided pretrained model

The repository includes:

- `transformer/pretrained/SoftTauID.pth`: pretrained weights exported from the original training checkpoint `tmodel_61.pt`.
- `transformer/pretrained/config.json`: the matching model configuration, without machine-specific data paths.

After cloning the repository, activate the Transformer environment and specify the test HDF5 file and output CSV:

```bash
source environments/transformer/activate.sh

BASE_DIR="/path/to/production"
sample=m50

python transformer/inference.py \
    --input "$BASE_DIR/hdf5/${sample}_test.h5" \
    --weights transformer/pretrained/SoftTauID.pth \
    --config transformer/pretrained/config.json \
    --output "$BASE_DIR/inference/${sample}_nomuonele.csv" \
    --device auto
```

This command uses the published model directly. Keep the weights and matching configuration together.

### Use a custom training checkpoint

Alternatively, select the directory of a previously trained model, its configuration and a test HDF5 file:

```bash
BASE_DIR="/path/to/production"
MODEL_DIR="/path/to/trained/model"
sample=m50

INPUT_FILE="$BASE_DIR/hdf5/${sample}_test.h5"
WEIGHTS="$MODEL_DIR/weights/tmodel_61.pt"
OUTPUT_FILE="$BASE_DIR/inference/${sample}_nomuonele.csv"
```

```bash
python transformer/inference.py \
    --input "$INPUT_FILE" \
    --weights "$WEIGHTS" \
    --config "$MODEL_DIR/config.json" \
    --output "$OUTPUT_FILE" \
    --device cuda
```

Use the checkpoint and configuration appropriate for the selected model. Set `--device cpu` if no GPU is available; `--device auto` selects CUDA when available and CPU otherwise.

### Parameters

| Argument | Description |
| --- | --- |
| `--input` | Required. Test HDF5 file from `merge_test.py`. |
| `--weights` | Required. Training checkpoint containing `model_state_dict` (.pt), or exported model state dictionary (.pth). |
| `--config` | Optional. Matching configuration JSON; recommended for pretrained weights and existing checkpoints. |
| `--output` | Required. Full path of the output CSV. |
| `--device` | `auto` (default), `cpu` or `cuda`. |
| `--chunk-size` | Number of input jets read from HDF5 at a time (default: 10,000). |
| `--include-ele-mu` | Optional. Disable the default leading electron/muon candidate rejection. |

### Candidate selection

By default, the inference dataset excludes candidates whose first constituent is classified as an electron or muon. This reproduces the original analysis selection. It is not an event-level lepton veto.

To retain those candidates, add `--include-ele-mu` and choose a different output filename.

### Output

The output CSV contains one row per selected jet, including:

| Columns | Description |
| --- | --- |
| `labels`, `charge_labels` | Generator-level identification and binary charge labels. |
| `class_prob`, `charge_prob` | Sigmoid outputs of the two classification heads. |
| `pt_pred` | Regressed jet transverse momentum. |
| `pt_reco`, `eta_reco`, `phi_reco`, `mass_reco` | Reconstructed jet kinematics. |
| `pt_gen`, `eta_gen`, `phi_gen`, `mass_gen` | Generator-level kinematics. |
| `file`, `event`, `jet` | File, event and cluster identifiers. |
| `genvtx`, `status_gen` | Generator-level vertex and status. |
| `vzleading` | First nonzero constituent vz value (zero if none exists). This is derived from the input features, not a model regression output. |

A JSON sidecar (e.g. `m50_nomuonele.csv.json`) records the model configuration, input and weights paths, SHA-256 hash of the weights file, device, software versions, selection and number of evaluated jets.

The output directory is created automatically. The reported inference timing measures batched model forward passes, excluding other pipeline operations. Use `/usr/bin/time -p` before the inference command to measure the full execution time.

## 3. Export trained weights

`export.py` extracts the model state dictionary from a training checkpoint and saves it in a standalone `.pth` file on CPU.

```bash
python transformer/export.py \
    --weights "$WEIGHTS" \
    --config "$MODEL_DIR/config.json" \
    --output "$BASE_DIR/export/SoftTauID.pth"
```

| Argument | Description |
| --- | --- |
| `--weights` | Required. Original training checkpoint. |
| `--config` | Optional. Model configuration JSON. |
| `--output` | Required. Full output path of the exported state dictionary. |

The exported file contains the model parameters and buffers, but not the optimizer state or epoch. Retain the original checkpoint and model configuration for reproducibility.

The exported state dictionary can be passed directly to `inference.py` using `--weights`, together with the matching configuration JSON. The original training checkpoint remains supported.

## Validation status

- Environment: verified on CERN lxplus with the LCG 107 CUDA view.
- Inference: successfully executed on a newly produced m50 test HDF5 using the existing `tmodel_61.pt` checkpoint.
- Weights export: successfully executed in the validated environment.
- Full training: the original training procedure is retained, but a complete training run has not been repeated after the refactoring.

**Note:** Inference and export overwrite files at the specified output path. Use distinct filenames when comparing different models, selections or software versions.