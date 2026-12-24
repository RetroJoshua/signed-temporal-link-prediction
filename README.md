# Temporal Tie Formation in Signed Web-of-Trust Networks

**Recency, memory and candidate selection in Bitcoin OTC and Bitcoin Alpha**

This repository accompanies the manuscript *Temporal Tie Formation in Signed Web-of-Trust Networks: Recency, Memory and Candidate Selection*. It contains the training code, run logs and analysis for the 49 TGN experiments. The task is to distinguish an observed recipient from a sampled alternative. A negative rating is an observed event. Ratings supply context for later predictions.

[Model summaries](results/models.csv) · [Paired tests](results/otc_paired.csv) · [All protocol scores](results/all_protocols.csv) · [Data sources](data/README.md) · [Kaggle notebook](notebooks/Temporal_Tie_Formation.ipynb)

## Reproduce the results without training

Use Python 3.11–3.13 in a fresh environment. Run these commands from the repository root. The analysis works offline after the dependencies are installed.

```bash
python -m pip install -r requirements-analysis.txt
python study.py verify
```

The command reads the 49 saved JSON records, validates script hashes, split sizes, training settings and checkpoint selection, and checks the 101 protocol rows against the archived CSV. It recomputes the six paired comparisons and their Holm adjustments, then regenerates the report and plot under `outputs/reference/`. This checks the recorded metrics. The release excludes model weights and individual event predictions.

## What the study found

| Network | Configuration | Seeds | Mean AUC | Mean AP |
|---|---|---:|---:|---:|
| Bitcoin OTC | Full | 10 | 0.89193 | 0.88289 |
| Bitcoin OTC | No graph time | 10 | 0.87820 | 0.86363 |
| Bitcoin OTC | No sign flags | 10 | 0.89147 | 0.88261 |
| Bitcoin OTC | Vanilla TGN | 10 | 0.89133 | 0.88266 |
| Bitcoin Alpha | Full | 3 | 0.87806 | 0.86994 |
| Bitcoin Alpha | No graph time | 3 | 0.86047 | 0.83757 |
| Bitcoin Alpha | Vanilla TGN | 3 | 0.87751 | 0.87066 |

![Paired changes in AUC and AP when graph time is included, by training seed](results/recency.png)

Each point represents the full model minus the graph-time ablation for a matched seed. A positive value favors the full model. On OTC, the AP gain was positive for all ten seeds and survived adjustment across six tests (Holm p = 0.01172). The AUC gain was positive for nine seeds (Holm p = 0.06836). The three Alpha runs are exploratory. The full and vanilla results do not establish a reliable ranking.

## Train the models

The reported runs used Linux, a Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130 and PyTorch Geometric 2.8.1. Install a PyTorch 2.11.0 build appropriate to the system. The requirements specify the recorded framework versions and compatible ranges for other dependencies. Exact versions of every transitive dependency were not logged.

```bash
python -m pip install -r requirements.txt
python study.py plan
python study.py data
python study.py train --max-runs 1
python study.py train
python study.py report
```

- **Plan** lists the 40 OTC and nine Alpha jobs without importing PyTorch.
- **Data** downloads missing files from Stanford SNAP, verifies the decompressed CSVs and audits event counts, directed recurrence, timestamp ties and splits. For previously downloaded inputs, use `python study.py data --offline`.
- **Train** skips completed jobs in `outputs/runs/`. The first limited run is a real ten-epoch experiment. Run the command again without a limit to finish the remaining jobs. Use `--phase otc`, `--phase alpha`, `--cpu` or `--offline` as needed. Start with an empty output folder when changing environments. A stopped job restarts at epoch one.
- **Weights** are optional. Add `--save-weights` at the start of training to keep local checkpoints. They contain serialized Python objects and should only be loaded from a trusted source. The supplied analysis uses JSON records exclusively.
- **Report** processes new results in `outputs/new/`. It prints descriptive summaries for partial runs and computes the paired tests and plot when the full matrix is present. The archive under `results/` stays unchanged.

For a Kaggle run, import [the notebook](notebooks/Temporal_Tie_Formation.ipynb) and attach the extracted repository as a Kaggle input. The notebook locates the project automatically. Its default mode verifies the archive without training. Enable the GPU and set `TRAIN = True` to train.

## Experiment design

The OTC seeds are 42, 123, 2026, 7, 17, 29, 43, 71, 101 and 313. Alpha uses the first three. The four configurations retain a signed scalar, TGN memory time and TransformerConv. The no-graph-time variant removes temporal input from aggregation. The no-sign-flags variant removes only the two polarity indicators. Vanilla TGN uses the signed scalar alone and shares its time encoder with memory.

Each run trains for ten epochs with batch size 200, ten neighbors, dimensions of 100 and Adam at 0.0005. Sampling seeds are 777001 for validation and 777002 for testing. The earliest epoch attaining maximum validation AUC is selected. Fixed seeds support paired analysis, but GPU executions can differ numerically. The archived metrics refer to the recorded runs.

| Output | Interpretation |
|---|---|
| [Dataset audit](results/dataset_audit.json) | Counts, directed pairs, timestamp ties, event partitions and hashes |
| [Models](results/models.csv) | Mean, sample standard deviation and mean training time by network and model |
| [Paired tests](results/otc_paired.csv) | Exact two-sided sign-flip tests, Holm correction and unadjusted paired t intervals |
| [Diagnostics](results/diagnostics.csv) | Five conditions using the same selected weights within each full-model run |
| [History rule](results/history_rule.csv) | Analytical check of the historical sampler under zero directed recurrence |
| [Runtime](results/runtime.csv) | One row per run, including training time, measured wall time and memory |
| [Run records](results/runs.jsonl) | Original JSON fields grouped into one file, one record per line |

The primary protocol starts after validation and samples uniform destinations. The two state variants skip validation or clear history before testing. The two alternative samplers use active nodes or previous recipients with active fallback. Each test condition updates history after scoring each batch. Training and wall times repeat across protocol rows in the long table. Use the runtime table when summing times.

Both streams have one event per ordered pair. Under historical sampling, a rule giving unseen pairs a score of one and seen pairs zero has AUC = (1 + q) / 2 and AP = 1 / (2 − q), where q is the fraction of negatives taken from the source's previous recipients. This analytical check is specific to these files and this sampler. In Alpha, both split boundaries divide equal timestamps. The runs use time-sorted event counts, so within-timestamp order has no established causal interpretation.

## Implementation scope

The files under `src/` retain the original experiment filenames and bytes so their hashes match the logs. Use `study.py` as the entry point. The two older model modules are imported by the unified runner. Their standalone command paths implement earlier protocols and should not be used for the reported study. The report covers the 49 TGN runs. The separate TGAT, DyGFormer and EdgeBank comparisons cited as context in the manuscript are outside this matrix.

## Attribution

The study authors are Leela Krishna Sanaboina, Swathi K, Jhashuva Udayagiri and Asha GR, Rakesh Kumar Godi, Tapas Guha. See [CITATION.cff](CITATION.cff) for manuscript metadata. Please acknowledge the [original data sources](data/README.md) when using these networks.
