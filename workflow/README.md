# Reproducible workflow

The Python driver orchestrates the existing SoftTauID scripts without changing the physics algorithms. It is intentionally separate from GitLab CI, which validates the software on small synthetic data.

## 1. Configure a run

On CERN lxplus, from the repository root in a clean shell:

```bash
cp workflow/config.example.json workflow/config.local.json
```

Edit the local JSON file:

| Setting | Meaning |
| --- | --- |
| `output_dir` | New run directory, preferably on EOS. |
| `preprocessing_venv` | Path to the existing CLUEstering environment created by the preprocessing setup script. |
| `sample_config` | Existing YAML containing sample types and preprocessing settings. |
| `samples.m50.root_dir` | Directory with the test ROOT files. The key must also exist in the sample YAML. |
| `samples.m50.max_files` | 1 for a small test; null to process all the ROOT files. |
| `samples.m50.include_ele_mu` | false for the default lepton-rejection analysis; true for inclusive analysis. |
| `samples.m50.parquet_dir` (optional) | Use an existing Parquet directory (e.g. from HTCondor) when resuming at merge. |
| `model.weights`, `model.config`, `model.device` | Pretrained or custom checkpoint, matching model config, and inference device. |
| `analysis.environment_setup` | Optional path to a sourceable script providing Python, PyROOT and plotting dependencies. Null uses the Transformer LCG view. |
| `training` | Independent signal and background Parquet directories, balancing and training configuration. |
| `statistics` | Complete selected-event CSV collection, normalization config, selected masses and optional PyROOT/Combine environment setup scripts. |

Relative paths resolve from the repository root; absolute EOS/AFS paths and `~` are supported. The example contains placeholders and is not meant to execute on real data until edited. The local configuration is ignored by Git.

The preprocessing and Transformer activation scripts load different LCG views. Start the driver from a **clean shell without either LCG environment or another virtual environment active**. The driver starts a separate Bash subprocess for each computation and sources the appropriate environment there. The analysis and datacard stages require a working PyROOT environment; set the corresponding setup script if necessary.

If not already installed, create the preprocessing environment once:

```bash
bash environments/preprocessing/setup.sh "$HOME/softtau-venv"
```

## 2. Run one independent test sample

Always inspect the exact commands first:

```bash
python3 workflow/run.py --config workflow/config.local.json \
    --sample m50 --dry-run
```

The dry run does not activate environments, read EOS input, or create outputs.

To run the test sample through inference:

```bash
python3 workflow/run.py --config workflow/config.local.json \
    --sample m50 --stop-after inference
```

Once PyROOT is verified and the preceding output exists, continue:

```bash
python3 workflow/run.py --config workflow/config.local.json \
    --sample m50 --from-step analysis
```

Omit `--from-step` and `--stop-after` to execute the four sample stages in order:

1. ROOT → Parquet, using `run_sample.py` and the existing sample YAML.
2. Parquet → independent test HDF5.
3. HDF5 + model → inference CSV and JSON metadata.
4. ROOT + CSV + exact Parquet file list → visible-mass selected events and plots.

To process more samples, add their keys to the JSON, ensuring each also exists in the sample YAML.

The driver runs preprocessing locally and sequentially. For a large production, use the existing HTCondor workflow first, set the sample's `parquet_dir` to the completed directory, ensure the ROOT and Parquet file sets match (and use `max_files: null` for the whole sample), then start with `--from-step merge`. It does not submit HTCondor jobs or monitor a batch queue.

The driver rejects existing output files/directories for the steps it executes, and compares the Parquet basenames to the sorted ROOT input list. Resume by selecting the next stage, or choose a new output directory. Do not add, delete or reorder input files between stages. The HDF5 identifiers are not globally unique CMS event IDs.

## 3. Train a new model (optional)

In the configuration, list independent signal/background training Parquet directories in `training.signal_dirs` and `training.background_dirs`. The two entries in the example are illustrative; supply all intended training samples, including all mass hypotheses for a reproduction of the original training. Do not reuse the independent test events.

```bash
python3 workflow/run.py --config workflow/config.local.json --stage training --dry-run

python3 workflow/run.py --config workflow/config.local.json --stage training
```

This runs the training merge separately for signal and background, then executes the training CLI. The supplied architecture config is a starting point for hyperparameters; this is a fresh training run, not fine-tuning the published checkpoint. No GPU is necessary for the workflow dry run, but a GPU is recommended for the real training.

Checkpoints and plots are written under `output_dir/training/`. Select an appropriate saved checkpoint and change the `model.weights` / `model.config` entries for subsequent inference in a new run directory. The provided model remains the default in the example. There is no automatic checkpoint selection or replacement of the published weights.

Training and validation in the current training script are split at jet level. Exact class equality across pT bins is not guaranteed if there are insufficient events.

## 4. Statistical analysis (requires the complete samples)

Collect the mass CSVs from the intended signal/background sample analyses in a common directory as specified in the [Combine guide](../analysis/combine/README.md). This is an explicit step because the original Minimum Bias input uses a particular charge selection; a generic sample CSV cannot be substituted without verifying the selection.

Set `statistics.input_dir` and the appropriate normalization JSON. Then:

```bash
python3 workflow/run.py --config workflow/config.local.json --stage datacards --dry-run
python3 workflow/run.py --config workflow/config.local.json --stage datacards
```

With a compatible Combine runtime, set `statistics.combine_setup` to an absolute path of a shell script that can be sourced to activate it (including any necessary CMSSW setup), and run:

```bash
python3 workflow/run.py --config workflow/config.local.json --stage limits --dry-run
python3 workflow/run.py --config workflow/config.local.json --stage limits
```

The limits stage uses the blind asymptotic example in the Combine README; it does not claim to reproduce an unrecorded original Combine command. The full statistical stage is not required for software CI or a single-sample test.

## Output layout

```text
softtau_run/
├── stt_input/<sample>/      # Parquet from local preprocessing
├── hdf5/<sample>_test.h5
├── inference/               # CSV and inference metadata
├── analysis/<sample>/<mode>/
├── training_datasets/       # Only for --stage training
├── training/                # Checkpoints and training history
├── combine/                 # Only for statistical stages
├── logs/                    # Command output, including failed steps
└── provenance/              # Config, commit, inputs and commands for completed runs
```

Input file path, size and modification time are recorded for the sample and training inputs. The existing inference sidecar records the weights hash and runtime versions. These are provenance aids; use immutable input productions and record the clean Git commit and exact environment for scientific reproduction.

## GitLab CI

`.gitlab-ci.yml` at the repository root defines two stages on a standard container runner:

- **validate:** compile Python, check JSON and shell script syntax, print a sample dry-run plan.
- **cpu_smoke_tests:** install a small pinned set of primary Python dependencies and PyTorch CPU, then exercise the real entry points on synthetic data.

The tests cover the preprocessing command plan, HDF5 schema and bin caps, loading the provided model and running both lepton-selection modes, a one-epoch training/export smoke test, mass/pair selection, numerical Combine template construction the workflow dry runs, and execution of the merge/inference steps through the driver with a test-only activation script.

The portable test environment is not the LCG scientific environment. Neither CLUE clustering on real ROOT inputs, full PyROOT event matching/serialization, nor Combine limit execution is required by CI. The automatic tests do not validate the physics result or replace the lxplus/EOS production.

### Run locally (without LCG)

Use a fresh Python 3.11 virtual environment:

```bash
python3.11 -m venv ~/softtau-ci-venv
source ~/softtau-ci-venv/bin/activate
python -m pip install -r tests/requirements-ci.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
python -m pip check
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg python -m unittest discover -s tests -v
```

The tests generate all temporary input/output files themselves and remove them after execution. They use the actual included pretrained weights and require no private files.
