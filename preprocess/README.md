# SoftTauID Preprocessing

This step processes performance ntuples (`perfNano.root`) to
reconstruct ScoutPFTaus using CLUEstering and produce
constituent-level Parquet files for the SoftTauID Transformer.

## Environment setup

From the repository root, create the preprocessing environment:

```bash
bash environments/preprocessing/setup.sh ~/softtau-venv
```

Activate the environment before running the preprocessing:

```bash
source environments/preprocessing/activate.sh ~/softtau-venv
```

See [Preprocessing Environment](../environments/preprocessing/README.md)
for software versions and installation details.

## Sample configuration

All samples and preprocessing parameters are defined in
[`submission/samples.yaml`](submission/samples.yaml).

For each sample, specify:

- `input_dir`: directory containing the ROOT files.
- `output_dir`: destination directory for the Parquet files.
- `background`: skip generator-level matching if `true`.

The common preprocessing parameters are defined under `defaults`.

## Direct execution

From the repository root:

```bash
python preprocess/submission/run_sample.py --sample m50
```

To inspect the commands without executing them:

```bash
python preprocess/submission/run_sample.py \
    --sample m50 \
    --max-files 1 \
    --dry-run
```

Input and output directories can be overridden:

```bash
python preprocess/submission/run_sample.py \
    --sample m50 \
    --input-dir /path/to/root/files \
    --output-dir /path/to/parquet/files
```

Existing outputs are protected against accidental overwriting.
Use `--overwrite` to explicitly allow replacement.

## HTCondor execution

Create the output directory specified in `samples.yaml`.

Generate the job list:

```bash
python preprocess/submission/generate_jobs.py \
    --sample m50 \
    --venv ~/softtau-venv
```

The virtual environment must be accessible from the worker nodes.

Submit the jobs:

```bash
cd preprocess/submission
mkdir -p logs
chmod +x run.sh

condor_submit submit.sub
```

Monitor the jobs:

```bash
condor_q
```

Each job processes one ROOT file and transfers the resulting
Parquet file to EOS using XRootD.

Job logs are stored in `preprocess/submission/logs/`.

## Validation

Direct execution and HTCondor execution were validated using
the same 30-event m50 signal sample.

| Metric | Value |
|---|---:|
| Events | 30 |
| Reconstructed jets | 2371 |
| Parquet rows | 9110 |
| Parquet columns | 29 |
| Maximum constituents per jet | 16 |

The two output DataFrames were identical, as verified using
`pandas.testing.assert_frame_equal(check_exact=True)`.