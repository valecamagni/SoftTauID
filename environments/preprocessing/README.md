# Preprocessing Environment

The SoftTauID preprocessing environment is based on
CERN LCG 110 with a custom CPU build of CLUEstering.

## Software versions

| Component | Version |
|---|---|
| LCG | 110, x86_64-el9-gcc13-opt |
| Python | 3.13.11 |
| NumPy | 2.4.4 |
| Pandas | 2.2.3 |
| Awkward | 2.9.0 |
| Uproot | 5.7.1 |
| PyArrow | 24.0.0 |
| tqdm | 4.67.1 |
| CLUEstering | 2.11.0 |

## CLUEstering

Repository:
https://github.com/cms-patatrack/CLUEstering

Commit:
35c60967e44d2fe474b0dff37a69b22a9d42039e

The `cluestering-cpu.patch` file disables CUDA and HIP
backend compilation.

## Environment setup

```bash
bash environments/preprocessing/setup.sh /path/to/venv
```

## Activation

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_110/x86_64-el9-gcc13-opt/setup.sh
source /path/to/venv/bin/activate
```

## Reproducibility validation

Validation performed on December 27, 2026 using a
30-event m50 signal sample produced by the submission
repository.

| Metric | Expected value |
|---|---:|
| Events | 30 |
| Reconstructed jets | 2371 |
| Parquet rows | 9110 |
| Parquet columns | 29 |
| Maximum constituents per jet | 16 |
| Signal jets | 26 |
| Background jets | 2345 |

The outputs generated with the original and the
recreated environments were compared with
`pandas.testing.assert_frame_equal(check_exact=True)`.

Result: PASSED.

The validation demonstrates exact output reproducibility
for the tested sample and software configuration.