# Statistical analysis with CMS Combine

This step constructs binned visible di-tau mass templates and datacards for an expected upper-limit calculation using the selected ScoutPFTau (Soft Tau Transformer, STT) events.

## Environment

The template-generation script requires Python, NumPy, pandas and PyROOT. Use an environment in which all three packages can be imported, and a working CMS Combine installation for the limit calculation.

From the SoftTauID repository root, an example starting environment is:

```bash
source environments/transformer/activate.sh
python -c "import ROOT, numpy, pandas; print('Template environment OK')"
```

If PyROOT is not available there, use a ROOT-enabled environment compatible with the Python version. For the statistical calculation, activate your own Combine runtime and check that `combine` is available. The exact Combine version used for the original result has not been recorded here; record it when rerunning the analysis.

Official documentation: [CMS Combine](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/).

## Input files

The input directory contains the selected-event mass CSV files, not the jet-level inference CSVs or the FastPUPPI ROOT files. The signal and background samples must contain one row per selected event, with the original pairing, charge, vertex, lepton and transverse-momentum selections applied, but **without the final event-score cut**.

Expected input layout for the original configuration:

```text
masses/
├── Mass_ScoutPFTaus_noelemu_m20.csv
├── Mass_ScoutPFTaus_noelemu_m30.csv
├── ...
├── Mass_ScoutPFTaus_noelemu_m90.csv
├── Mass_ScoutPFTaus_noelemu_MinBias_charge.csv
├── Mass_ScoutPFTaus_noelemu_DYToTauTau_M-10To50_TuneCP5_14TeV-pythia8.csv
├── Mass_ScoutPFTaus_noelemu_DYToTauTau_M-50_TuneCP5_14TeV-pythia8.csv
└── Mass_ScoutPFTaus_noelemu_TT_PU200.csv
```

Required columns:

- `mass` or `m_vis`: reconstructed visible invariant mass in GeV.
- `class_prob1` and `class_prob2`, or `class_prob_lead` and `class_prob_sub`: STT identification probabilities for the selected pair.

The outputs from `analysis/mass_analysis.py` provide the latter column naming convention. Use the no-electron/muon analysis selection for the original statistical configuration. Collect the selected-event CSVs in one directory or adjust their paths in the configuration.

**Minimum Bias:** the original script uses the specific `MinBias_charge.csv` input listed above. Its complete upstream production and selection have not been independently reconstructed here. Do not substitute a generic Minimum Bias CSV or simply rename it without checking that it uses the intended original selection and retains the events before the final score cut. This is necessary for the N−1 shape estimation.

## Configuration

`combine_config.json` contains the parameters and original Monte Carlo normalization constants:

| Parameter | Default |
| --- | --- |
| Integrated luminosity | 400 fb⁻¹ |
| Event score threshold | 0.949749 |
| Visible mass bin width | 5 GeV |
| Global Minimum Bias shape range | 0–180 GeV |
| Minimum Bias smoothing window | 5 bins |
| Nominal signal cross section | 100 pb |
| Signal mass hypotheses | 20, 30, ..., 90 GeV |
| Mass window for hypothesis m | [0, 2m) GeV |

The original event counts and cross sections are retained in the JSON file. When replacing samples, update their filenames, cross sections and numbers of generated events consistently with the sample definitions. The generated event count is the normalization denominator before the event selections used to produce the mass CSV; it is **not** the number of CSV rows.

The script uses the original constant per-event normalization:

```
event_weight = sigma_pb * luminosity_fb * 1000 / N_gen
```

Samples with nonuniform or negative generator weights would require a different normalization prescription.

## Template construction

For each signal mass hypothesis:

1. Compute the event score as the minimum of the two identification probabilities.
2. Select the corresponding visible mass window and apply the event-score working point to the signal, Drell–Yan and ttbar samples.
3. Build the expected signal and background histograms with the configured event weights. Merge the two DY contributions and combine their statistical errors in quadrature.
4. For Minimum Bias, estimate the nominal shape using the smoothed global N−1 distribution (all other selections applied, final event-score requirement removed). Restrict it to the mass window and normalize it to the expected yield passing the complete N selection.
5. Construct the Minimum Bias shape systematic from the ratio of the smoothed, normalized N and N−1 global distributions. Symmetrize the variations around the nominal shape, protect against negative bins, and normalize the variations to the nominal integral.
6. Write the background-only Asimov histogram as the sum of Minimum Bias, DY and ttbar.

The datacard includes a single signal region, one signal process, three background processes and the original `mbShape` nuisance parameter. No new rate uncertainties or MC-statistical nuisance parameters have been introduced; the presence of ROOT bin errors alone does not activate statistical nuisance parameters in this datacard.

## Generate templates and datacards

From the repository root:

```bash
INPUT_DIR="/path/to/masses"
OUTPUT_DIR="/path/to/combine_results"

python analysis/combine/create_datacards.py \
    --input-dir "$INPUT_DIR" \
    --output-dir "$OUTPUT_DIR"
```

By default, the script reads `combine_config.json` located next to it and processes every configured mass point. To use a different JSON configuration or process only selected hypotheses:

```bash
python analysis/combine/create_datacards.py \
    --input-dir "$INPUT_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --config analysis/combine/combine_config.json \
    --masses 30 40 50 60
```

Restricting the masses reduces the required signal files, but all four background samples are still required. The script checks required files and rejects undefined Minimum Bias shape estimates, invalid input values and zero signal yield.

## Outputs

```text
combine_results/
├── templates/
│   ├── templates_m20.root
│   └── ...
├── datacards/
│   ├── datacard_m20.txt
│   └── ...
└── combine_config_used.json
```

Each ROOT file contains `signal`, `minbias`, `dy`, `ttbar`, `data_obs`, `minbias_mbShapeUp` and `minbias_mbShapeDown`.

The datacards reference the corresponding ROOT files via relative paths. Keep the two directories together. The configuration snapshot records the selected mass points and resolved input paths; use a new output directory for each distinct configuration. Re-running a mass point overwrites its corresponding template and datacard.

## Run CMS Combine

After activating a compatible, working CMS Combine environment, run from the generated datacards directory. For example, to calculate the blind expected asymptotic upper limit for the 50 GeV hypothesis:

```bash
cd "$OUTPUT_DIR/datacards"
combine -M AsymptoticLimits datacard_m50.txt --run blind -m 50
```

To process the generated datacards in the current directory:

```bash
for card in datacard_m*.txt; do
    mass=${card#datacard_m}
    mass=${mass%.txt}
    combine -M AsymptoticLimits "$card" --run blind -m "$mass" || break
done
```

The example command returns expected limits on the signal strength relative to the nominal signal template. With the default signal normalization, multiply the signal-strength limit by 100 pb to obtain the corresponding limit on the cross section under the original signal definition. The command illustrates a blind expected-limit workflow; the exact original Combine command and runtime should be recorded when available.

See the [Combine statistical methods documentation](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/v10.4.1/part3/commonstatsmethods/) for the asymptotic method and blind limits.

## Reproducibility status

This code preserves the original statistical modeling procedure. Syntax and input checking have been tested. On synthetic inputs, the bin edges, bin contents and explicitly assigned bin errors of all 56 histograms (eight mass hypotheses) match the original script. The comparison used an in-memory stand-in for ROOT because PyROOT was not available in the test environment. Actual ROOT serialization and the statistical inference with Combine remain unvalidated in this refactoring.

Reproducing the final expected exclusion limits requires the complete signal and background sample sets, the original event selections (especially for Minimum Bias), consistent normalization constants and a compatible Combine runtime. The complete statistical workflow has not been re-executed because these inputs are currently unavailable.

Keep large input CSVs, ROOT templates and generated Combine outputs outside version control.