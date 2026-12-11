# FB-NSLA: Fixed-Budget Null-Space Low-Rank Adaptation for Continual Network Intrusion Detection

**Author:** Safal Kumar Shrestsha

Official manuscript and reproducible benchmark suite for **FB-NSLA v3** (*Fixed-Budget Null-Space Low-Rank Adapter*), a continual Network Intrusion Detection System (NIDS) architecture operating under strict parameter ($|\Theta| \le 8{,}000$, $<88\text{ KB}$ total footprint) and replay-buffer ($B_{\text{mem}} \le 200$) budgets.

---

## Key Benchmark Results ($|\Theta| \le 8{,}000$, $B_{\text{mem}} \le 200$)

| Dataset | Method | Params | Acc (%) | Macro-F1 (%) | Attack TPR (%) | Mean CF (pp) | Max CF (pp) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NSL-KDD** | DER++ ($B=200$) | 3,457 | 79.61 | 71.11 | 48.81 | 6.56 | 11.43 |
| **NSL-KDD** | **FB-NSLA v3** | 6,436 | **84.57** | **78.29** | **64.65** | **-0.23** | **0.39** |
| **UNSW-NB15** | DER++ ($B=200$) | 2,625 | 90.90 | 89.99 | 89.80 | 7.83 | 19.32 |
| **UNSW-NB15** | **FB-NSLA v3** | 5,292 | **91.67** | **90.75** | **91.26** | **0.46** | **1.22** |
| **CIC-IDS2017 (4-Day)** | DER++ ($B=200$) | 6,401 | 97.46 | 75.23 | 52.46 | 2.91 | 3.95 |
| **CIC-IDS2017 (4-Day)** | **FB-NSLA v3** | 7,872 | **98.30** | **87.29** | **97.52** | **1.43** | **2.73** |

---

## Repository Structure

```text
fb_nsla_q1_package/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── paper/
│   ├── fb_nsla_paper.pdf                 # Compiled 6-page manuscript
│   ├── fb_nsla_paper.tex                 # LaTeX source
│   ├── references.bib                    # 18 verified BibTeX citations
│   └── fb_nsla_benchmark_report.html     # Interactive HTML benchmark summary
└── code/
    ├── fb_nsla_v3_real.py                # Core FB-NSLA v3 + NSL-KDD & UNSW-NB15 loaders
    ├── fb_nsla_pytorch.py                # PyTorch nn.Module reference implementation
    ├── test_fb_nsla_cicids2017.py        # 4-day CIC-IDS2017 loader & benchmark
    ├── run_paper_experiments.py          # LwF, GPM, DER++, SOC metrics, threshold & 8-task stress test
    ├── run_multiseed_stability.py        # Multi-seed stability (5 seeds NSL/UNSW, 3 seeds CIC)
    ├── run_q1_significance_and_soul.py   # SOUL-Base benchmark & 5-seed paired t-tests
    └── run_q1_reviewer_fixes.py          # Parameter-matched baselines, precision & reversed task order
```

---

## Quick Start

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

### 2. Datasets

Download the three public NIDS benchmarks and update the file paths at the top of `code/fb_nsla_v3_real.py` and `code/test_fb_nsla_cicids2017.py`:

- **NSL-KDD** (`KDDTrain+.txt`, `KDDTest+.txt`): [UNB CIC NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html)
- **UNSW-NB15** (`UNSW_NB15_training-set.csv`): [UNSW Research](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
- **CIC-IDS2017** (Tuesday, Thursday-Morning-WebAttacks, Friday-Morning, Friday-Afternoon-DDos CSVs): [UNB CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)

### 3. Reproduce Paper Experiments

```bash
# Core FB-NSLA v3 evaluation (NSL-KDD & UNSW-NB15)
python3 code/fb_nsla_v3_real.py

# 4-day CIC-IDS2017 evaluation
python3 code/test_fb_nsla_cicids2017.py

# Full baseline suite (LwF, GPM, DER++), SOC metrics, threshold ablation & 8-task stress test
python3 code/run_paper_experiments.py

# Multi-seed stability
python3 code/run_multiseed_stability.py

# SOUL-Base comparison & 5-seed paired t-tests
python3 code/run_q1_significance_and_soul.py

# Parameter-matched baselines, precision & reversed task-order check
python3 code/run_q1_reviewer_fixes.py
```

### 4. Compile the Manuscript

```bash
cd paper
lualatex fb_nsla_paper.tex
lualatex fb_nsla_paper.tex
```

For IEEE journal submission, swap `\documentclass[10pt,twocolumn]{article}` in `paper/fb_nsla_paper.tex` to `\documentclass[journal]{IEEEtran}`.
