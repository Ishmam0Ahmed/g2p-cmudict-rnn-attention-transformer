# Grapheme-to-Phoneme (G2P) Sequence-to-Sequence Experiments on CMUdict

Sequence-to-sequence **grapheme-to-phoneme (G2P)** modeling on **CMUdict**, comparing recurrent architectures (**LSTM** and **GRU**), **attention-augmented RNNs**, and **Transformers** across training sizes, decoding strategies, error and stress analyses, and compute efficiency.

**Video Walkthrough:** [https://youtu.be/H3jEYB1GF8o](https://youtu.be/H3jEYB1GF8o)

---

## Project Overview

This repository covers sequence-to-sequence experiments translating English character (grapheme) sequences into phoneme sequences on CMUdict. It explores:

* **Architectures:** LSTM, GRU, LSTM with attention, GRU with attention, and Transformer models
* **Data & Splits:** CMUdict datasets (including stress-aware and stress-insensitive variants, generated reproducibly with `split_seed=2026`)
* **Evaluation Metrics:** Word Error Rate (WER), Phoneme Error Rate (PER), stress-insensitive WER, mean edit distance, and statistical significance tests
* **Diagnostic & Efficiency Analyses:** Attention gains, decoding strategies and beam search sweeps, word-length breakdowns, novelty and stress breakdowns, phoneme confusion patterns, and runtime/efficiency benchmarks
* **Artifacts:** Experiment notebooks, generated CSV/LaTeX result tables, diagnostic figures, and run metadata

---

## Repository Structure

```text
├── notebooks/                  # G2P experiment notebooks (LSTM, GRU, Attention, Transformer)
├── g2p_outputs/                # Selected outputs from g2p_outputs (2).zip
│   ├── environment.json        # Runtime & environment metadata
│   ├── tables/                 # Summary metrics, significance, decoding, error & length tables (.csv, .tex)
│   ├── figures/                # Learning curves, training dynamics, attention & length plots (.png)
│   └── runs/                   # Optional per-run metrics.json and history.csv logs
├── README.md
├── requirements.txt
└── .gitignore

```

---

## Setup & Usage

1. **Install dependencies:**
```bash
pip install -r requirements.txt

```


*(Typical packages: `torch`, `numpy`, `pandas`, `matplotlib`, `scipy`.)*
2. **Run the notebooks:**
Open the experiment notebooks in Jupyter or your preferred notebook environment to reproduce dataset splits, train/evaluate the sequence-to-sequence models, or inspect saved summary tables and figures.

---

## Notes on Large Artifacts

* Large prediction dumps (`test_predictions.tsv`), model checkpoints (`.pt`), temporary archives, and raw split files are excluded via `.gitignore` to keep the repository lightweight.
* Check out the [video walkthrough](https://youtu.be/H3jEYB1GF8o) for a guided overview of the experiments and findings.
