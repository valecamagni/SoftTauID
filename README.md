# SoftTauID

**Machine-learning-based identification and reconstruction of soft hadronically decaying tau leptons for CMS Phase-2 L1 Scouting.**

![CMS Phase-2](https://img.shields.io/badge/CMS-Phase--2-005B96)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C)
![CLUEstering](https://img.shields.io/badge/CLUEstering-2.11.0-257C49)

[Overview](#overview) · [Workflow](#workflow) · [Quick start](#quick-start) · [Automation](#automation-and-tests) · [Pretrained model](#pretrained-model) · [Reproducibility](#reproducibility)

![Soft tau reconstruction strategy: L1 PF candidates are clustered by CLUE and the Soft Tau Transformer predicts tau identification, charge and transverse momentum for each jet.](assets/tau_pipeline.webp)

## Overview

Low-transverse-momentum hadronically decaying tau leptons are challenging to identify with conventional trigger algorithms. SoftTauID investigates an alternative reconstruction and identification strategy for the CMS Phase-2 Level-1 Scouting system, targeting soft tau signatures such as low-mass resonance decays to tau pairs.

The approach combines:

- **CLUE clustering:** reconstruct tau candidates (`ScoutPFTaus`) from Level-1 particle-flow candidates prior to PUPPI.
- **Soft Tau Transformer (STT):** perform per-candidate multi-task identification, transverse-momentum regression and binary charge classification.
- **Physics analysis:** select tau pairs and reconstruct their visible invariant mass, with a comparison to Level-1 NNPuppiTaus.
- **Statistical analysis:** construct signal and background mass templates and CMS Combine datacards for expected exclusion limits.

The repository implements the analysis on simulated FastPUPPI performance ROOT ntuples. The conceptual diagram above illustrates the intended L1 Scouting reconstruction strategy; it does not imply that this repository runs directly on scouting boards.

## Workflow

```mermaid
flowchart TD
    A["FastPUPPI • perfNano ROOT"] --> B["CLUE clustering + preprocessing"]
    B --> C["Parquet · PF constituents"]
    C --> D["Balanced training HDF5"]
    C --> E["Independent test HDF5"]
    D --> F["STT training"]
    F --> G["Trained weights"]
    P["Provided pretrained model"] --> H["STT inference"]
    G --> H
    E --> H
    H --> I["Jet-level predictions · CSV"]
    A --> J["Tau-pair selection + mass analysis"]
    I --> J
    J --> K["Selected events · mass CSVs and plots"]
    K --> L["ROOT templates + datacards"]
    L --> M["CMS Combine · expected limits"]
```

| Stage | Input | Output | Documentation |
| --- | --- | --- | --- |
| 1. Preprocessing | FastPUPPI ROOT ntuples | Parquet files containing reconstructed candidates | [Preprocessing](preprocess/README.md) |
| 2. Dataset creation | Parquet files | Training/test HDF5 datasets | [Dataset creation](create_dataset/README.md) |
| 3. Training | Signal and background HDF5 | Model checkpoints, configuration, loss plots | [Transformer](transformer/README.md#1-training) |
| 4. Inference | Test HDF5 and model weights | Jet-level prediction CSV and metadata | [Transformer](transformer/README.md#2-inference) |
| 5. Physics analysis | Prediction CSV and matching FastPUPPI ROOT ntuples | Selected events, mass distributions | [Analysis](analysis/README.md) |
| 6. Statistical analysis | Selected-event CSVs | ROOT templates and Combine datacards | [Combine](analysis/combine/README.md) |

The pretrained model is included, so inference and subsequent analysis do **not** require retraining.

## Repository layout

```text
SoftTauID/
├── environments/             # Reproducible CERN LCG environments
│   ├── preprocessing/
│   └── transformer/
├── preprocess/               # CLUE clustering and Parquet production
│   └── submission/           # Local and HTCondor execution
├── create_dataset/           # Balanced training and independent test HDF5
├── transformer/              # STT training, inference and export
│   └── pretrained/           # Published weights and model configuration
├── analysis/                 # Pair selection and visible-mass analysis
│   └── combine/              # Statistical templates and datacards
├── workflow/                 # Configurable scientific workflow
├── tests/                    # Portable synthetic integration tests
├── .gitlab-ci.yml            # GitLab CPU validation pipeline
└── assets/                   # Documentation figures
```

## Input data and computing environment

The starting point is a collection of FastPUPPI performance ntuples (`perfNano_*.root`) with the requisite L1 particle-flow and generator-level branches. The upstream LHE-to-ROOT generation and CMSSW processing are maintained separately in the [submission production workflow (feature/ci-validation)](https://github.com/valecamagni/submission/tree/feature/ci-validation). Follow its setup, data production and validation guide to generate FPinputs and then FastPUPPI performance ntuples. The [FastPUPPI fork (ele_mu)](https://github.com/valecamagni/FastPUPPI/tree/ele_mu) provides the extended performance ntuple content. SoftTauID starts from those ntuples; its workflow does not submit the upstream CMSSW production.

The tested software environments are based on CERN CVMFS/LCG:

| Stage | Environment |
| --- | --- |
| Preprocessing | LCG_110, Python 3.13.11, CLUEstering 2.11.0 (CPU build) |
| Transformer | LCG_107_cuda, Python 3.11.9, PyTorch 2.5.1, CUDA build 12.5 |
| Physics analysis | Python with NumPy, pandas, matplotlib, mplhep and PyROOT |
| Statistical analysis | Python with NumPy, pandas and PyROOT; a compatible CMS Combine installation for limit calculation |

CVMFS access is required for the provided LCG activation scripts. CERN lxplus is the reference environment. A GPU is recommended for training and optional for inference; use CPU inference if a GPU is not available.

**Use separate shells for the preprocessing and Transformer environments.** The two LCG versions must not be mixed.

Large Monte Carlo samples, intermediate datasets, logs and results are not included in the repository. Keep them on EOS or in a user-defined working directory.

## Quick start

Clone the repository and run the commands from its root. Choose a production directory that contains your input files.

For example, the test sample `m50` can be organized as follows:

```bash
BASE_DIR="/path/to/production"
sample=m50

INPUT_DIR="$BASE_DIR/ntuples/$sample/FP/v151Xv0"
PARQUET_DIR="$BASE_DIR/stt_input/$sample"
```

The example below assumes a logically independent test sample. It uses the published model and therefore skips the separate training branch.

### 1. Preprocess the FastPUPPI ntuples

Install the preprocessing environment once:

```bash
bash environments/preprocessing/setup.sh "$HOME/softtau-venv"
```

Activate it in a clean shell before running the preprocessing:

```bash
source environments/preprocessing/activate.sh "$HOME/softtau-venv"
```

For a single signal ROOT file, the preprocessing entry point is:

```bash
mkdir -p "$PARQUET_DIR"

python preprocess/preprocess.py \
    -i "$INPUT_DIR/example.root" \
    -k L1PFCands \
    -s "$sample" \
    -b 0 \
    -o "$PARQUET_DIR/example.parquet"
```

Replace `example.root` with an actual ROOT filename and keep its basename in the output Parquet file. The default constituent count is 16. The `-b 0` option enables generator-level matching; use the background-specific setting for pure background samples.

For a sample containing many files, use the local sample runner or the HTCondor workflow documented in [preprocess/README.md](preprocess/README.md). Sample definitions can be configured in `preprocess/submission/samples.yaml`.

### 2. Create training or test datasets

The scripts in [create_dataset/](create_dataset/README.md) read the Parquet files and construct HDF5 datasets.

- `merge_train.py` creates signal and background training files independently, applying per-bin jet-count caps to balance the selected transverse-momentum distribution.
- `merge_test.py` retains the selected test candidates and preserves the file/event/cluster identifiers used during the physics analysis.

Run the test merge in the preprocessing environment:

```bash
python create_dataset/merge_test.py \
    --input-dir "$PARQUET_DIR" \
    --output "$BASE_DIR/hdf5/${sample}_test.h5"
```

The output for this example is:

```text
$BASE_DIR/hdf5/m50_test.h5
```

Training and test samples must be independent at event-production level.

### 3. Run inference with the provided model

Open a clean shell, go to the repository root, redefine `BASE_DIR` and `sample`, and activate the Transformer environment:

```bash
source environments/transformer/activate.sh
```

```bash
python transformer/inference.py \
    --input "$BASE_DIR/hdf5/${sample}_test.h5" \
    --weights transformer/pretrained/SoftTauID.pth \
    --config transformer/pretrained/config.json \
    --output "$BASE_DIR/inference/${sample}_nomuonele.csv" \
    --device auto
```

The output contains the identification and charge scores, regressed transverse momentum, reconstructed and generator-level kinematics, and event identifiers. The JSON sidecar records the model, settings and inference metadata.

The optional `--include-ele-mu` flag retains candidates with a leading electron or muon. Use a distinct output filename and consistent selection in the subsequent analysis.

### 4. Reconstruct the visible di-tau mass

Use the prediction CSV and the original ROOT and Parquet files from the same test production:

```bash
python analysis/mass_analysis.py \
    --sample "$sample" \
    --csv "$BASE_DIR/inference/${sample}_nomuonele.csv" \
    --root-dir "$BASE_DIR/ntuples/$sample/FP/v151Xv0" \
    --parquet-dir "$BASE_DIR/stt_input/$sample" \
    --output-dir "$BASE_DIR/analysis/$sample"
```

The analysis compares ScoutPFTaus and NNPuppiTaus in the same simulated events and saves selected-event CSVs and mass-distribution plots.

Preserve the exact Parquet-to-ROOT file correspondence: the file identifiers in the HDF5 and prediction CSV are based on the input file ordering, not global CMS event IDs. Use matching lepton-selection modes in inference and mass analysis.

See the [physics analysis guide](analysis/README.md) for selections and outputs.

### 5. Build statistical templates and run Combine (full sample set)

Once the selected-event mass CSVs for the required signal and background samples are available, configure the cross sections, generated event counts and event-score selection in `analysis/combine/combine_config.json`.

```bash
python analysis/combine/create_datacards.py \
    --input-dir "$BASE_DIR/masses" \
    --output-dir "$BASE_DIR/combine_results"
```

The complete sample set, including the original Minimum Bias selection, is needed for this step. With a working Combine runtime, the generated datacards can be used to calculate expected exclusion limits.

See the [Combine guide](analysis/combine/README.md) for the precise input schema, normalization, shape systematic and limit calculation.

## Automation and tests

The [workflow guide](workflow/README.md) provides a reproducible command-line driver for the existing entry points. Copy the example configuration, fill in your input/output paths and run a dry run from a clean CERN lxplus shell:

```bash
cp workflow/config.example.json workflow/config.local.json
python3 workflow/run.py --config workflow/config.local.json --sample m50 --dry-run
```

The sample workflow runs preprocessing, test dataset creation, pretrained inference and visible-mass analysis in order. Separate stages support training, statistical templates and Combine; they require the appropriate independent or complete sample sets.

The [GitLab CI configuration](.gitlab-ci.yml) runs syntax checks and CPU-only synthetic integration tests, including actual HDF5 creation, loading the distributed model and inference, one short training epoch and export, mass selection and numerical statistical template checks. CI does not need EOS, CVMFS or a GPU and does not reproduce the physics results. The validation and CPU smoke-test jobs passed during the refactoring. See the [CERN GitLab pipeline history](https://gitlab.cern.ch/vcamagni/softtauid/-/pipelines) (project access may be required).

See [workflow/README.md](workflow/README.md) for running the tests locally and for the distinction between software validation and scientific reproduction.

## Pretrained model

The Soft Tau Transformer is a multi-task model operating on a maximum of 16 PF constituents per reconstructed candidate, with 10 input features per constituent.

| Model property | Value |
| --- | --- |
| Input shape | 16 × 10 per candidate |
| Embedding dimensions | 128 → 512 → 128 |
| Encoder layers | 1 |
| Attention heads | 8 |
| Pooling | Attention |
| Outputs | Tau ID score, binary charge score, regressed pT |

| Artifact | Description |
| --- | --- |
| [SoftTauID.pth](transformer/pretrained/SoftTauID.pth) | Exported pretrained model state dictionary |
| [config.json](transformer/pretrained/config.json) | Matching architecture and hyperparameters |

The exported weights are sufficient to run inference with the model implementation in this repository. To retrain the model, produce independent signal/background training HDF5 datasets and follow the [training and export documentation](transformer/README.md). The full training and test samples are not distributed with the weights.

## Reproducibility

The project preserves the original reconstruction, dataset construction, model architecture and statistical analysis logic, while providing configurable input/output paths and recorded software environments.

| Component | Validation performed during refactoring |
| --- | --- |
| Preprocessing environment and ROOT → Parquet | Rebuilt and tested on lxplus; the new environment reproduced the reference Parquet DataFrame |
| HTCondor preprocessing | Tested with an actual ROOT input and EOS output |
| Training dataset construction | Documented; complete dataset generation not repeated |
| Test dataset creation | Executed with newly produced m50 files |
| Inference and export | Inference with the existing trained checkpoint; standalone weights exported |
| Physics analysis and sample workflow | End-to-end ROOT → Parquet → HDF5 → pretrained inference → visible-mass analysis executed on a newly produced m50 sample on lxplus; the full original physics analysis was not rerun |
| Continuous integration | GitLab syntax validation and portable CPU smoke tests passed |
| Statistical templates and Combine | Template arrays compared with the original code on synthetic inputs; actual ROOT serialization and full limit calculation not rerun |

The end-to-end reproduction of the published research results requires the original or equivalently generated Monte Carlo samples, consistent normalization and selections, and a compatible software/runtime configuration. The complete statistical workflow has not been re-executed during the refactoring.
