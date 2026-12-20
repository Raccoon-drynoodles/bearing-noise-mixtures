# Bearing fault diagnosis under noise spectral shifts

Research code for *Bearing fault diagnosis under noise spectral shifts: a comparison of fixed mixtures and window-specific weighting*.

The experiments separate two questions. Does exposure to more noise spectra improve diagnosis? Does matching the mixture weights to individual vibration windows add anything when the loss and the number of forward passes are fixed?

Version 1.0.0. This release corresponds to the full-fold gate and HUST sensitivity revision. Run all commands in the source directory.

## What you can reproduce

| Question | Entry point | Evidence |
|---|---|---|
| Main gains on four rigs, unseen disturbances and architecture comparisons | `python report.py` | Archived paired accuracies in comparisons.csv, Tables 5 and 6, S3 and S14 |
| Window versus mean or shuffled weights | `python report.py` | Earlier reduced-window differences in matched.csv, Table 4 |
| Fixed-classifier worst mixture | `python report.py` | Family losses and probe averages in risk.csv, Figure 5 |
| Reconstructed CWRU fixed mixtures and gate checkpoints | `python report.py` or train below | paired.csv, gate.csv and classes.csv, Table 3 and Tables S17-S22 |
| Full-fold gate comparison and gaps across spectra | `python compare.py` | full_gate.csv, paired.csv, classes.csv, Figure 4 and Table S12 |
| Eight HUST preprocessing choices | `python compare.py` | hust_grid.csv, Figure 7 and Table S13 |
| Classification-only experiments beyond CWRU | `python external.py` | Requires user-prepared arrays. See below. |

The small CSV files contain run-level observations. No sensor waveforms or trained weights are distributed. The summary check works offline once NumPy is installed. The training path regenerates CWRU window predictions. These are different levels of reproducibility. The original CWRU snapshot and the reconstruction use different random streams. Do not pool them or expect the same gains.

## Quick check without raw data

Use a fresh Python environment. Open a terminal in the directory containing this file. The reference setup was Windows, Python 3.13.9, NumPy 2.3.5, SciPy 1.16.3 and PyTorch 2.13.0 CPU. On Windows, the Python launcher may be named `py`.

```text
python -m venv .venv
```

Activate with `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` in a POSIX shell. In PowerShell you can invoke `.\.venv\Scripts\python.exe` in place of python without activation.

```text
python -m pip install numpy==2.3.5
python report.py
python compare.py
```

Expected paired gains in percentage points (mean, standard error, positive pairs):

| Series | Test | Mean | SE | Positive |
|---|---|---:|---:|---:|
| CWRU | AR(0.8) | 29.2749 | 1.0663 | 12/12 |
| HUST | AR(0.8) | 18.0578 | 2.6556 | 9/9 |
| IDES | White | 36.3336 | 2.9320 | 12/12 |
| XJTU-SY | White | 17.9735 | 4.9870 | 9/9 |

CWRU and HUST compare Mixed with white-only training. IDES and XJTU-SY compare Mixed with training without noise augmentation. A larger gain can coexist with poor absolute performance. In particular the XJTU-SY model fell below a constant outer-race rule. Seeds share test records. The standard errors describe these runs only.

The reconstructed CWRU comparison of Mixed against AR(0.6) alone should give about -1.34, +10.43 and +12.82 points on AR(0.8), white and healthy-spectrum tests, respectively. At epoch 8 the window-minus-mean differences should be +0.07 and -0.23 points on white and AR(0.8). The mean worst-case risk gap is about 0.276 in cross-entropy units.

## Training from CWRU records

1. Install the pinned packages with `python -m pip install -r requirements.txt`. Use a compatible CPU build of PyTorch. Each training process runs on one CPU thread. No GPU or network connection is required for training.
2. Obtain the [CWRU Bearing Data Center files](https://engineering.case.edu/bearingdatacenter/download-data-file). Use the normal baseline at 48 kHz and the 12 kHz drive-end fault data. The exact 56 IDs, class labels, diameters, clock positions and loads are listed in `recording_index()` in data.py. Store the files as numeric IDs such as `97.mat` and `105.mat` under a common folder. Nested directories are allowed. Keep one copy per ID. Use the original MAT variables such as `X097_DE_time`.
3. Replace the example path below. The preparation step writes raw56.npz and records.csv beside the scripts, replacing previously prepared inputs there. Work in a fresh copy. Keep generated files and the virtual environment out of the public repository.

```text
python prepare.py "path/to/CWRU"
python reproduce.py train --workers 1 --out rerun
python reproduce.py check --out rerun
```

The loader downsamples normal signals by four, discards incomplete tails and standardises non-overlapping 1024-sample windows individually. It expects 6582 windows across 56 records. Held-out loads 0, 1, 2 and 3 hp contribute 1600, 1660, 1659 and 1663 windows. No recording is shared across train and test in a fold. This split evaluates a change of load, not a guarantee of new bearing identities.

For a shorter pipeline test use `python batch.py --workers 1 --task all --pairs 0 --out trial`. This runs one fold and seed through teacher, fixed and frozen-gate fits. It does not produce a complete report. Full training runs 12 joint fits, 48 static fits and 108 frozen-gate fits. Increase workers only if memory permits. The scripts skip completed jobs on resume. Always choose a new output folder after a change to data or settings. Do not run Python with -O. Validation uses assertions. Load only your own locally generated checkpoints.

### Files and protocols

- models.py constructs the two-branch classifier (64,648 parameters) and training-only gate (99 parameters). Intermediate layer construction preserves seeded initialisation. training.py contains the objectives and noise generators.
- experiment.py defines folds, seeds 2026-2028 and the joint fit. batch.py schedules jobs. trials.py compares white, AR(0.6) and Mixed, and uses gates frozen after epochs 1, 8 and 16. Each reduced split has 336 training and 224 test windows. The gate itself was fitted on the full training fold.
- foldmix.py estimates a fixed mixture from training loads across 16 epochs and three seeds. spectrum.py randomises phases using average healthy spectra from training loads only. The synthetic spectrum is not an independent field-noise recording.
- Training selects one SNR per batch from -10, -6 and +6 dB. Testing adds -2 dB and uses three realisations per level. Mixed samples white, AR(0.3) and AR(0.6) with probabilities 0.50, 0.25 and 0.25. The gate starts at equal weights. Training uses AdamW, learning rate 0.001, weight decay 0.0001, gradient clipping at 1 and batches of 128 for 16 epochs.
- analyze.py checks split integrity, randomisation, predictions and weights. class_metrics.py computes class recalls and balanced accuracy. A complete check covers 12 pairs, 4320 conditions and 3,424,032 predictions.
- Each output subdirectory fF_sS contains checkpoints, JSON run metadata, NumPy predictions and probe weights. In prediction archives, idx indexes the prepared arrays, rid identifies the source recording and truth gives the class. Prediction rows follow the JSON metrics order. The summary folder includes paired.csv, statistics.csv, cells.csv, gate.csv, classes.csv and JSON summaries. Compare against the small reference CSVs in the repository root. CPU libraries and versions can change floating-point results.
- In the tables, w, ar and ref denote white noise, AR(0.8) and the synthetic healthy-spectrum test. The suffix ar09 denotes AR(0.9). Accuracy and recall are percentages, paired differences are percentage points, gate weights are fractions and dispersion is in percentage points. The risk comparison uses the KL divergence of the final mean weights from the nominal mixture as its budget. The report solves for the exponential tilt or the limiting distribution on the maximum-loss families.

## Full-fold comparison and HUST grid

The following commands create the two additional result files in a new directory. The full-fold experiment requires raw56.npz and records.csv from prepare.py and all twelve teachers. If reproduce.py train has already populated rerun, skip the batch.py step. Otherwise, batch.py with the teacher task alone is sufficient for full_gate.py.

```text
python batch.py --task teacher --workers 1 --out rerun
python full_gate.py rerun full --workers 1
python collect.py --full full --out fresh
python hust_grid.py "path/to/HUST_bearing_dataset.zip" grid --workers 1
python collect.py --grid grid --out fresh
python compare.py --new fresh
```

Use an empty output directory for each new protocol. HUST and CWRU can also be collected separately. For a new full comparison, compare.py --new needs both CSVs. It reads the four static schemes from the paired.csv and classes.csv in the code directory. Only replace those two files with matching outputs from the same complete CWRU reconstruction. Increase the worker count for faster runs if memory permits. For HUST, use --prepared only to resume after all eight input arrays have been prepared. Training uses CPU processes and can take hours. Temporary results include local model files and must not be committed.

- Full folds. Frozen gates from epoch 8, chosen for the highest between-window variation among the three earlier probes. Each head is paired with its original fold and seed. Fold means use all training windows and eight probes per training SNR. One model per arm, load and seed gives 36 fits. collect.py checks 1,421,712 predictions, the training and test indices, identical initialisations and test disturbances, and the within-batch permutation of weights. full_gate.csv has 72 rows. Window minus fold mean is +0.0391 points on white noise and +0.8534 on AR(0.8). Six of twelve AR pairs are positive.
- HUST. Use the original zip from the project listed below with 262144 samples per record and a Raw_data directory. The script reads the X and Y vibration channels following the speed column, selecting 42 single-fault and healthy recordings. It expects H, I, O and B files and the 0.5X severity prefix for medium faults. Each configuration has 120 windows per record. Cross X and Y, 25600 and 12000 Hz, and window or whole-record standardisation. Two arms and three seeds give 48 fits. The same network is evaluated at 60, 70 and 80 Hz. Each original record belongs to one speed. The table has 288 rows covering 2,903,040 classified windows including repeated disturbances. For the AR test, accuracy gains range from -1.06 to +0.16 points on X and from +7.93 to +17.12 on Y. A high gain can reflect a low baseline. All four X configurations had zero healthy-class recall with Mixed under the AR test.
- Summary columns. acc, balanced, normal, inner, outer and ball are percentages. hp is held-out load. q_ar06 is the fold mean probability assigned to AR(0.6). speed and rate are in Hz. The arm "mean" uses the training-fold average and "shuffle" permutes the same weights within a batch. The "ar" test always means AR(0.8). Results pool twelve equal-size test conditions per spectrum.
- Descriptive comparison. For each of the three test spectra, subtract a scheme's mean score from the highest mean among the four schemes. Report the largest of those three differences. This is a post hoc description of these spectra. It does not guarantee performance for an unseen spectrum or constitute an equivalence test.
- The released summaries can be checked without raw data. A separate archival edition includes the same source files plus confusion counts and a verifier. Its version identifier is 1.0.0. No weights or waveforms are needed for that check.



## Historical external protocols

Obtain the source records under the terms of each provider. See [HUST](https://github.com/CHAOZHAO-1/HUSTbearing-dataset), [IDES](https://ides.nuaa.edu.cn/2021/0505/c12801a245135/page.htm) and [XJTU-SY](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets). The supplement describes the channel, resampling and selection differences between archived and reconstructed experiments.

For the new HUST experiment use hust_grid.py above. The older external.py entry point begins **after** window selection. Supply an NPZ with float array x of shape (N, 1024), integer class vector y and group vector group, each of length N. Use 0 for normal, 1 for inner race, 2 for outer race and 3 for rolling element. Use finite, preprocessed samples and no object arrays.

| Argument | Group encoding |
|---|---|
| hust | Speeds 20, 30 and 40 Hz for training and 60, 70 and 80 Hz for testing. Exclude compound faults. |
| ides | Fold IDs 0-3 for the four speed bins 1500, 1800, 2000 and 2400 r/min. |
| xjtu | Fold IDs 0-2, classes 1 and 2 only. Add a length-N bearing vector of integer or fixed-width string IDs. All windows of each of the 11 bearings must belong to a single fold. |

```text
python external.py hust hust.npz hust_results.csv
python external.py ides ides.npz ides_results.csv
python external.py xjtu xjtu.npz xjtu_results.csv
```

Choose unused output filenames. Results from these scripts depend on the supplied arrays. Exact historical inputs are not bundled. The architecture comparison, earlier matched controls and extended disturbances are supported at the paired-statistics level. Historical ablations and incomplete logs cannot be reconstructed in full from this package. The script does not claim to recover those runs.

## Attribution and reuse

Cite the article and the exact repository release or commit used. Cite each dataset separately following its provider's instructions. Code preparation and checks involved AI assistance as described in the article. No third-party data rights are granted. Reuse of this code is governed by any licence supplied by its rights holders in the repository. If no licence is present, obtain permission before redistribution or adaptation.
