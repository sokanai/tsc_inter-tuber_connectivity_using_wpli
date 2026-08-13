# TSC inter-tuber wPLI analysis

Clean, parameterised Python implementation of the weighted phase-lag index (wPLI) workflow used for the accompanying study of inter-tuber functional connectivity in tuberous sclerosis complex (TSC).

## Scope

This repository contains the **wPLI-related analysis code only**:

1. computation of band-limited wPLI from bipolar SEEG;
2. Euclidean-distance adjustment and within-subject z-standardisation;
3. the prespecified primary wPLI comparisons for surgical outcome, epileptic-spasm history, and exploratory centromedian (CM)-to-tuber connectivity;
4. pooled channel-pair and patient-level median statistics.

Reviewer-only plotting scripts, cohort-specific sensitivity scripts, raw SEEG, MRI-derived coordinates, participant metadata, and patient-specific channel annotations are intentionally **not** distributed. HFO and modulation-index analyses are also not duplicated here because those analyses used separate external/open-source pipelines described in the manuscript.

## Privacy

**No patient data are included in this repository.** The study-specific manifest, channel annotation files, EDF files, coordinate files, and derived patient-level workbooks must remain outside the public repository.

The original research notebooks contained local paths, study identifiers, and notebook outputs. They should **not** be uploaded to a public repository. This cleaned implementation replaces all cohort-specific mappings with a generic manifest-based interface.

Before publishing changes, run:

```bash
python tools/privacy_scan.py
```

The repository `.gitignore` also excludes common clinical-data and derived-output locations.

## Analysis implemented here

### wPLI computation

The default settings reproduce the study workflow:

- bipolar SEEG input;
- 20 min of interictal slow-wave sleep selected by the investigator;
- 10-s windows with 50% overlap (239 windows for a complete 20-min segment);
- multitaper spectral connectivity with frequency averaging;
- primary bands:
  - Slow: 0.5–13.9 Hz
  - Beta: 14.0–29.9 Hz
  - Gamma: 30.0–79.9 Hz
  - HFA: 80.0–299.9 Hz
- conventional Delta, Theta, Alpha, and combined Fast bands are also written to the per-study workbook because they were used for sensitivity analyses;
- 60-Hz line-noise harmonics are removed and signals are band-pass filtered from 0.5 Hz to the supported upper frequency.

For each bipolar-channel pair and frequency band, wPLI is adjusted for Euclidean separation using

```text
wPLI_ij = beta_0 + beta_1 * log(distance_ij) + epsilon_ij
```

for valid pairs with distance > 0. The residual is stored as `wPLI_adj` and is z-standardised within study and band across valid pairs to obtain `wPLI_adj_z`.

The coordinate file must contain **bipolar-channel midpoint coordinates** with columns `name`, `x`, `y`, and `z`.

### Primary group analyses

The analysis script implements the manuscript's primary edge definitions:

- **Surgical outcome**
  - resected–all preserved tuber
  - resected–contralateral preserved tuber
  - resected–ipsilateral preserved tuber
  - within resected
  - preserved–preserved
- **Epileptic-spasm history: cortical inter-tuber**
  - cross-hemispheric
  - intrahemispheric
  - both endpoints must be non-bad tuber channels and must arise from different electrode stems
- **Epileptic-spasm history: CM-to-tuber**
  - CM to ipsilateral cortical tuber channels

Pooled channel-pair distributions are compared using two-sided Mann–Whitney U tests with rank-biserial correlation. Patient-level median values are analysed separately. Benjamini–Hochberg FDR correction is applied separately within the three prespecified primary families and separately for pooled-pair and patient-level analyses.

The pooled channel-pair analyses are exploratory because multiple pairs are contributed by each patient.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -e .
```

## Step 1: compute wPLI for one SEEG study

The EDF should already contain bipolar channel names (for example `A1-A2`) and should correspond to the investigator-selected interictal segment, or the desired segment can be selected with `--start-sec` and `--duration-sec`.

```bash
tsc-compute-wpli \
  --edf /path/to/private_data/sub-001_bipolar.edf \
  --coordinates /path/to/private_data/sub-001_coordinates.tsv \
  --subject-id sub-001 \
  --output /path/to/private_derived/sub-001_wPLI.xlsx
```

Useful options:

```bash
tsc-compute-wpli --help
```

If a band is not supported by the sampling frequency (for example HFA in a 200-Hz recording), that band is skipped rather than silently redefined.

## Step 2: run the primary manuscript analyses

Create a **private** study manifest following `examples/studies.example.csv`. Each row represents one SEEG study. This permits different recordings from the same subject to be assigned to different analyses without hard-coding any subject-specific exception.

Each `channel_file` is a private CSV following `examples/channels.example.csv`.

```bash
tsc-analyse-primary \
  --manifest /path/to/private_data/studies.csv \
  --output-dir /path/to/private_outputs/primary_wpli
```

Outputs:

- `primary_pair_statistics.csv`
- `primary_patient_statistics.csv`
- `patient_medians.csv`
- `primary_wpli_statistics.xlsx`
- optional `pair_data.csv.gz` when `--write-pair-data` is specified

## Manifest schema

`studies.csv` requires:

- `subject_id`: deidentified subject identifier used only in the private analysis environment
- `study_id`: deidentified study identifier
- `wpli_file`: path to the workbook produced by `tsc-compute-wpli`
- `channel_file`: path to a channel annotation CSV
- `outcome_group`: `Good` or `Poor` when used for surgical outcome analysis
- `es_history`: `ES+` or `ES-` when used for ES analyses
- `use_surgical`: 0/1
- `use_es_intertuber`: 0/1
- `use_cm`: 0/1

Paths may be absolute or relative to the manifest file.

A subject may have more than one study row, but the script validates that no subject contributes more than one study to the same analysis.

## Channel annotation schema

Each private `channel_file` requires one row per bipolar channel and the following columns:

- `channel`
- `side` (`L` or `R`)
- `bad` (0/1)
- `lesion` (0/1; cortical tuber/perituber channel)
- `resected` (0/1)
- `samehemi_res` (0/1; preserved tuber ipsilateral to the resection)
- `contrahemi` (0/1; preserved tuber contralateral to the resection)
- `cm` (0/1; centromedian thalamic bipolar channel)
- `electrode` (optional; electrode stem used to exclude within-electrode pairs from the cortical inter-tuber analysis)

If `electrode` is omitted, the stem is inferred from the first contact in the bipolar channel label.

## Reproducibility note

This repository is a cleaned and parameterised implementation of the final wPLI workflow. It preserves the analysis definitions used in the study while deliberately removing hard-coded participant identifiers, local computer paths, reviewer-specific file names, and all clinical data.

## Licence

MIT. See `LICENSE`.
