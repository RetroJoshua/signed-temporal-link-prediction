# Data access and provenance

The experiment inputs are the Stanford SNAP Bitcoin trust networks. Use the official source pages for attribution and the rating files below for reproducibility.

| Network | Accounts | Events | Train / validation / test | Original files |
|---|---:|---:|---|---|
| [Bitcoin OTC](https://snap.stanford.edu/data/soc-sign-bitcoinotc.html) | 5,881 | 35,592 | 24,914 / 5,339 / 5,339 | [soc-sign-bitcoinotc.csv.gz](https://snap.stanford.edu/data/soc-sign-bitcoinotc.csv.gz) |
| [Bitcoin Alpha](https://snap.stanford.edu/data/soc-sign-bitcoinalpha.html) | 3,783 | 24,186 | 16,930 / 3,628 / 3,628 | [soc-sign-bitcoinalpha.csv.gz](https://snap.stanford.edu/data/soc-sign-bitcoinalpha.csv.gz) |

Run `python study.py data` from the repository root to retrieve both files. To work offline, place the compressed files in this directory with exactly those names and run `python study.py data --offline`. Leave the CSV files inside their gzip containers. The [manifest](manifest.json) gives SHA-256 values for both the CSV bytes and the experiment gzip containers. Different gzip timestamps or compression settings can change a container digest while preserving the CSV. The verifier checks the decompressed contents.

Each headerless record contains source ID, destination ID, signed rating and Unix time in seconds. The runner maps IDs across the complete file, converts timestamps to integer seconds and sorts them before cutting at floor(0.70N) and floor(0.85N). Each observed ordered pair is unique within its dataset. This property describes the archived files.

## Dataset citation

Srijan Kumar, Francesca Spezzano, V. S. Subrahmanian and Christos Faloutsos. *Edge Weight Prediction in Weighted Signed Networks*. IEEE International Conference on Data Mining, 2016, pp. 221–230.

The raw archives are obtained directly from Stanford SNAP. The repository makes no change to the terms governing third-party data.
