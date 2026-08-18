# SomnoPy Actigraphy

[![CI](https://github.com/KaWinczewska/SomnoPy/actions/workflows/ci.yml/badge.svg)](https://github.com/KaWinczewska/SomnoPy/actions/workflows/ci.yml)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

SomnoPy Actigraphy is a Python package for sleep/wake classification from aligned,
epoched actigraphy and reference labels. It includes simple baselines, IIR filtering,
threshold selection, participant-grouped experiments and result export. Experiments
use classical signal-processing methods and save their main parameters and results.

## Installation

Python 3.10, 3.11 and 3.12 are supported.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[dev]"
```

To check the complete workflow without preparing data, run the synthetic example:

```bash
somnopy-actigraphy demo --output results/demo --samples 960
```

The command creates synthetic CSV files and writes a report, metrics and a plot.

## Input data

One CSV file represents one recording. Each row contains an activity value and its
binary reference label:

```csv
activity,label
0.182,0
0.237,0
1.408,1
```

`0` means sleep and `1` means wake. Activity values must be finite, labels must be
binary, and a recording must contain at least 100 epochs. MCC-based fitting and
evaluation require both classes in each recording.

A simple holdout can use the recording files directly:

```bash
somnopy-actigraphy run \
  --train-input data/train-01.csv \
  --train-input data/train-02.csv \
  --test-input data/test.csv \
  --output results/holdout
```

Experiments with several recordings use a manifest:

```csv
path,dataset_id,participant_id,recording_id,split,epoch_seconds
records/p01-night1.csv,cohort-a,p01,p01-night1,train,30
records/p02-night1.csv,cohort-a,p02,p02-night1,train,30
records/p03-night1.csv,cohort-a,p03,p03-night1,train,30
records/p04-night1.csv,cohort-a,p04,p04-night1,train,30
records/p05-night1.csv,cohort-a,p05,p05-night1,test,30
records/x14-night1.csv,cohort-b,x14,x14-night1,test,30
```

Recording identifiers must be unique within each dataset, and a participant cannot
occur in more than one manifest split. The referenced files can be validated before
an experiment:

```bash
somnopy-actigraphy validate-manifest --manifest data/manifest.csv
```

## Commands

### Compare classifiers

The `benchmark` command fits three classifiers on the training recordings: a
majority baseline, a threshold on raw activity and a threshold after IIR filtering.
It then evaluates them on the test recordings.

```bash
somnopy-actigraphy benchmark \
  --manifest data/manifest.csv \
  --family ellip \
  --jobs 4 \
  --output results/benchmark
```

Predictions calculated by another program can be added with
`--precomputed NAME=CSV`. The file uses one row per epoch:

```csv
dataset_id,recording_id,epoch,prediction
cohort-a,p03-night1,0,0
cohort-a,p03-night1,1,1
```

Epoch numbers must be unique and contiguous within each recording.

### Optimize an IIR filter

Optimization is repeated on participant-grouped subsets. A small run is useful for
checking the data and chosen settings:

```bash
somnopy-actigraphy optimize \
  --manifest data/manifest.csv \
  --database results/filter-study.sqlite \
  --output results/filter-study \
  --subsets 4 \
  --restarts 3 \
  --max-iterations 20 \
  --jobs 2
```

The planned number of runs can be checked with `--dry-run`. Plans above 1,000
optimizer starts require `--confirm-large-study`. Results are stored in SQLite, and
completed subsets are skipped when the same study is resumed.

Tables and plots can be exported again without repeating the optimization:

```bash
somnopy-actigraphy analyze-study \
  --database results/filter-study.sqlite \
  --output results/filter-study/export
```

The response of a selected filter can also be plotted, for example:

```bash
somnopy-actigraphy inspect-filter \
  --family ellip \
  --output results/filter-diagnostics
```

## Methods

Butterworth, Chebyshev II and elliptic filters are represented as second-order
sections. Filtering is applied to each recording separately, so state is never
carried from one recording to another.

For a fixed signal, the decision threshold is found by sorting the values and
checking every distinct classification boundary. This gives the best MCC threshold
for the supplied samples in `O(n log n)` time and `O(n)` additional memory.

Filter optimization uses Latin hypercube points followed by bounded Powell search.
The optimized parameters are passband frequency, transition width, passband loss and
the attenuation gap. The threshold is fitted exactly for every filter candidate, and
the objective is the mean recording-level MCC.

Repeated subsets are formed from complete `(dataset_id, participant_id)` groups.
This keeps all recordings from one participant on the same side of a split. The split
plan, initial points, fitted parameters, scores and run times are saved in the study
database.

Evaluation reports MCC, accuracy, balanced accuracy and Cohen's kappa for each
recording. Before statistical comparison, MCC values from repeated recordings are
averaged within each participant, using only recordings with valid results from both
classifiers in a pair. Classifier pairs are compared with a two-sided Wilcoxon
signed-rank test, a percentile bootstrap interval for the mean participant MCC
difference and Holm correction.

## Result files

A holdout run writes:

```text
report.json
metrics.csv
prediction.png
```

A benchmark writes:

```text
benchmark.json
recording_metrics.csv
scorer_summary.csv
paired_comparisons.csv
mcc_by_scorer.png
paired_mcc_differences.png
```

An optimization study uses SQLite and exports CSV, JSON and PNG files containing its
split plan, restart results, selected models, test metrics and parameter plots.

## Threshold benchmark

`benchmarks/benchmark_threshold.py` compares the exact threshold search with a grid
of 200 thresholds. The table below is the median of five runs after a warm-up on an
Intel Core i7-1260P with Python 3.13.7 and NumPy 2.2.4.

| Samples | Exact search | Grid 200 | Speedup |
|---:|---:|---:|---:|
| 10,000 | 0.0011 s | 0.2187 s | 193.2x |
| 100,000 | 0.0152 s | 1.3737 s | 90.3x |

These times describe one computer and are not a general performance guarantee. The
benchmark can be repeated in the current environment:

```bash
python3 benchmarks/benchmark_threshold.py \
  --repeats 5 \
  --json-output benchmarks/results/threshold_local.json \
  --machine-label "your CPU model"
```

Add `--include-million` to include one million samples. The measurements used in the
table are available in
[`benchmarks/results/threshold_reference.json`](benchmarks/results/threshold_reference.json).

## Limitations

- The package is intended for experiments and is not a medical device.
- Input epochs must already be aligned; synchronization and mapping of sleep stages
  are outside the package.
- Offline filtering uses `sosfiltfilt`, so a prediction may depend on later epochs
  from the same recording. The causal filter function is not a complete streaming
  classifier.
- Forward-backward filtering changes the effective magnitude response compared with
  a single causal pass.
- Selected recordings are loaded into memory. Parallel work is performed locally,
  not on a distributed system.
- A study checkpoint is written after a complete subset. Two processes should not
  write to the same study database at the same time.
- A fixed train/test manifest is suitable for comparison, but a final scientific
  estimate requires a separate validation design for hyperparameter selection.

## Development

```bash
ruff check .
ruff format --check .
coverage run -m pytest
coverage report
python3 -m build
```

The automated checks cover supported Python versions, linting, branch coverage,
package builds and a command-line smoke test.

## License

The code is available under the MIT License. Datasets are not included and may have
separate licenses or usage conditions.
