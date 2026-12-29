# Visible mass analysis

`mass_analysis.py` compares the selected ScoutPFTau (STT) and NNPuppiTau pairs. It combines the STT inference CSV with the FastPUPPI ROOT files from the same production. The output is the massless visible invariant mass of the selected pairs, including the original detailed generator-level truth categories.

## Environment

Run from the root of the SoftTauID repository:

```bash
source environments/transformer/activate.sh
python -c "import ROOT, numpy, pandas, matplotlib, mplhep, tqdm; print('Analysis environment OK')"
```

The analysis requires PyROOT in addition to the Python plotting and analysis libraries.

## Inputs

- `--csv`: the CSV from `transformer/inference.py`.
- `--root-dir`: directory with the corresponding FastPUPPI ROOT files.
- `--parquet-dir`: original Parquet directory that was used by `merge_test.py` (strongly recommended).
- `--sample`: label for the sample.
- `--output-dir`: directory for the mass distributions, selected-event CSVs and metadata.

The inference CSV has local `file` and `event` indices, not globally unique CMS event identifiers. The Parquet files used by `merge_test.py` are sorted by filename and each file is assigned a zero-based ID. Providing the original Parquet directory lets the analysis reconstruct the corresponding sorted ROOT file list from their basenames. Use the same unchanged Parquet list as the HDF5 creation. If `--parquet-dir` is omitted, the analysis assumes the sorted ROOT list corresponds exactly to the HDF5 input list. Matching indices alone cannot prove that the file order and content match.

## Lepton selection

There are two analysis modes:

| Mode | ScoutPFTaus | NNPuppiTaus |
| --- | --- | --- |
| Default | The inference CSV must have been produced with the leading electron/muon candidate rejection enabled. | Reject any candidate containing an electron or muon among its 16 indexed PUPPI constituents. |
| `--include-ele-mu` | Use an inference CSV produced with `--include-ele-mu`. | Do not apply the constituent electron/muon veto. |

The default reference veto is the originally commented constituent-based NNPuppiTau selection. It uses `L1nnPuppiTaus_pfIdx0` through `L1nnPuppiTaus_pfIdx15` and `L1PuppiCands_pdgId`. It is not the alternative geometric electron/muon veto. The two algorithms have different candidate-level veto definitions, as in the original analysis.

The analysis cannot restore candidates removed during inference. It checks the inference CSV JSON sidecar when available and stops if the modes disagree. If the sidecar is absent (e.g. an older DY CSV), the user must select the correct CSV.

### Example: default lepton-rejection mode

```bash
BASE_DIR="/path/to/production"
sample=m50

python analysis/mass_analysis.py \
    --sample "$sample" \
    --csv "$BASE_DIR/inference/${sample}_nomuonele.csv" \
    --root-dir "$BASE_DIR/ntuples/$sample/FP/v151Xv0" \
    --parquet-dir "$BASE_DIR/stt_input/$sample" \
    --output-dir "$BASE_DIR/analysis/$sample"
```

### Example: inclusive DY analysis

Use the appropriate DY inference CSV produced with `transformer/inference.py --include-ele-mu` and the corresponding ROOT and Parquet directories.

```bash
sample=DYToLL_M50_PU200

python analysis/mass_analysis.py \
    --sample "$sample" \
    --csv "/path/to/${sample}_test_plusmuonele.csv" \
    --root-dir "/path/to/dy/root_files" \
    --parquet-dir "/path/to/dy/preprocessed_parquet_files" \
    --output-dir "/path/to/results/$sample" \
    --include-ele-mu
```

If only a historical ROOT/CSV pair is available, omit `--parquet-dir` only after confirming the original input order and subset.

## Selection and default working points

STT applies the ID cut, selects the highest-ID-score candidate and chooses an opposite-sign partner satisfying the vertex compatibility requirement. The partner maximizes the original pair score, the product of the two identification scores times the sum of their predicted pT. The final pair is ordered by predicted pT.

NNPuppiTaus retain candidates passing `passLooseNN > 0` (and apply the optional constituent veto). Retained candidates are greedily and uniquely matched to GenVisTaus in GEN order with deltaR < 0.3. The two highest-`chargedIso` candidates are selected and ordered by reconstructed pT.

| Argument | Default | Description |
| --- | --- | --- |
| `--thr-wp` | 0.5 | STT ID score must be greater than this value. |
| `--thr-charge-pos` | 0.7 | Positive charge score threshold. |
| `--thr-charge-neg` | 0.3 | Negative charge score threshold. |
| `--thr-vz` | 1.0 | Maximum absolute vertex difference. |
| `--thr-pair` | 18.0 | Pair score must be greater than this value. |
| `--thr-pt-scout` | 19.0 GeV | Final STT predicted subleading pT threshold. |
| `--thr-pt-nn` | 28.0 GeV | Final NNPuppiTau reconstructed subleading pT threshold. |
| `--chunk-size` | 500000 | Number of CSV rows per read chunk. |
| `--bins-mass` | 25 | Number of visible mass bins. |
| `--mass-min`, `--mass-max` | 0, 200 GeV | Visible mass plot range. |

The visible mass is computed with massless kinematics, using predicted pT for ScoutPFTaus and reconstructed pT for NNPuppiTaus.

## Outputs

For each sample and lepton-selection mode, the analysis produces:

- `mass3_<sample>_<mode>.pdf`: selected-pair composition (0, 1 or 2 truth-matched candidates).
- `mass6_<sample>_<mode>.pdf`: detailed GEN-origin categories (2/2, 1/2, 0/2, 1/1, 0/1, 0/0 and other/forward).
- `Mass_ScoutPFTaus_<mode>_<sample>.csv` and `Mass_NNPuppi_<mode>_<sample>.csv`: selected event-level mass and truth data.
- `truth_counts_<sample>_<mode>.csv`: selected event counts by truth category.
- `root_files_<sample>_<mode>.csv`: ROOT file-to-index mapping.
- `analysis_config_<sample>_<mode>.json`: analysis parameters.

The mass CSVs retain all selected events, including masses outside the plotted range. The default mass bins and truth category definitions follow the supplied original analysis.

This script focuses on the visible mass analysis. The original notebook export also contains efficiency, purity, fake-rate scans and additional diagnostic tables; these are not included in this standalone mass script.