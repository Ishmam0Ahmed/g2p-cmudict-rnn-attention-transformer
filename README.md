# Grapheme-to-Phoneme Conversion on CMUdict: RNNs, Attention and Transformers

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![GPU](https://img.shields.io/badge/GPU-Kaggle%20Tesla%20T4-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Video walkthrough](https://img.shields.io/badge/Video-walkthrough-FF0000?logo=youtube&logoColor=white)](https://youtu.be/H3jEYB1GF8o)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ishmam0Ahmed/g2p-cmudict-rnn-attention-transformer/blob/main/notebooks/01_g2p_experiments_session1.ipynb)

How should a computer pronounce a word it has never seen? This project trains five sequence-to-sequence models to turn English spellings into ARPAbet pronunciations (`cat → K AE1 T`). It then measures how each model copes as the training data shrinks from the full CMU Pronouncing Dictionary (106k words) down to 1,000 words.

### ▶️ [Try it live: see how each model pronounces any test word](https://ishmam0ahmed.github.io/g2p-cmudict-rnn-attention-transformer/)

Type one of the 12,493 held-out words and slide the training size from 1k to 106k words to watch all five models learn to pronounce it, with every wrong phoneme marked.

Mini project for **CSE475 Machine Learning** at East West University, Dhaka. 🎥 [Watch the video walkthrough](https://youtu.be/H3jEYB1GF8o).

<p align="center">
  <img src="g2p_outputs/figures/fig_learning_curves_cmudict.png" width="100%" alt="Learning curves: test WER and PER against training-set size for LSTM, GRU, LSTM + attention, GRU + attention and Transformer"/>
  <br><sub>Test word error rate (left) and phoneme error rate (right) against training-set size. Solid lines use attention; dashed lines do not.</sub>
</p>

## Highlights

- **70 training runs:** 5 architectures × 7 training sizes (1k to 106k words) × 2 seeds, all with the same training budget. Training took about 12.7 GPU-hours in total on a Kaggle Tesla T4.
- **Best model:** LSTM + attention reaches **28.09% WER and 7.28% PER** on 12,493 test words that never appear in training.
- **Attention matters most when data is scarce.** With 1k training words it cuts the word error rate by about 21 points, for the LSTM (85.3% → 64.0%) and the GRU (84.3% → 62.9%) alike. With the full dictionary the gain shrinks to 1.0 point for the LSTM and 0.4 points for the GRU, and the GRU gain is no longer significant.
- **The Transformer never beats the attention RNNs.** It trails them by 7.7 to 8.8 points at 1k words and by 1.7 to 2.3 points on the full data, and the gap is significant at every training size. On the full data, though, its 5-best list contains a correct pronunciation more often than any other model's (oracle WER 9.8% vs 10.8%). It often finds the right answer and then ranks a wrong one above it.
- **LSTM vs GRU is close to a tie.** The GRU is 1 to 2 points better up to 20k training words. From 50k words up, the difference is not significant.
- **Most mistakes are about vowels.** Half of all phoneme edits replace one vowel with another, led by schwa confusions (AH0 ↔ IH0). On the full data, 14 to 16% of wrong words are wrong only in their stress marks.

## Results

All numbers are on the same 12,493-word test set, as mean ± standard deviation over 2 seeds. A word counts as correct if the prediction matches *any* of its dictionary pronunciations. Bold marks the best model in each row.

**Word error rate (%)**, lower is better:

| Training words | LSTM | GRU | LSTM + attention | GRU + attention | Transformer |
|---|---:|---:|---:|---:|---:|
| 1k | 85.27 ± 0.32 | 84.25 ± 0.33 | 63.96 ± 0.53 | **62.88 ± 1.18** | 71.66 ± 0.90 |
| 2k | 75.71 ± 0.85 | 73.60 ± 0.03 | 56.36 ± 0.20 | **55.80 ± 0.05** | 62.21 ± 0.50 |
| 5k | 60.96 ± 0.46 | 59.28 ± 0.40 | **48.26 ± 0.32** | 48.82 ± 0.43 | 52.08 ± 0.35 |
| 10k | 51.19 ± 0.34 | 50.10 ± 0.29 | **43.49 ± 0.06** | 43.67 ± 0.20 | 45.07 ± 0.20 |
| 20k | 43.92 ± 0.24 | 42.95 ± 0.39 | 38.81 ± 0.93 | **38.73 ± 0.19** | 39.64 ± 0.61 |
| 50k | 35.11 ± 0.24 | 35.42 ± 0.10 | **32.98 ± 0.15** | 33.34 ± 0.20 | 34.57 ± 0.31 |
| full (106k) | 29.07 ± 0.06 | 29.08 ± 0.12 | **28.09 ± 0.08** | 28.64 ± 0.20 | 30.37 ± 0.31 |

<details>
<summary><b>Phoneme error rate (%)</b></summary>

| Training words | LSTM | GRU | LSTM + attention | GRU + attention | Transformer |
|---|---:|---:|---:|---:|---:|
| 1k | 39.52 ± 0.51 | 37.65 ± 0.01 | 20.24 ± 0.07 | **20.08 ± 0.22** | 26.69 ± 0.49 |
| 2k | 30.90 ± 0.55 | 29.42 ± 0.16 | **16.91 ± 0.05** | 16.98 ± 0.07 | 20.94 ± 0.23 |
| 5k | 21.62 ± 0.01 | 20.77 ± 0.13 | **13.83 ± 0.04** | 14.11 ± 0.28 | 16.16 ± 0.01 |
| 10k | 16.38 ± 0.02 | 15.93 ± 0.17 | **12.04 ± 0.08** | 12.17 ± 0.01 | 13.19 ± 0.15 |
| 20k | 12.82 ± 0.12 | 12.71 ± 0.17 | 10.43 ± 0.40 | **10.42 ± 0.11** | 11.11 ± 0.05 |
| 50k | 9.61 ± 0.05 | 9.74 ± 0.01 | **8.71 ± 0.01** | **8.71 ± 0.05** | 9.40 ± 0.20 |
| full (106k) | 7.76 ± 0.03 | 7.71 ± 0.03 | **7.28 ± 0.01** | 7.41 ± 0.01 | 8.08 ± 0.11 |

</details>

<details>
<summary><b>Stress-insensitive word error rate (%)</b>, ignoring the 0/1/2 stress digits</summary>

| Training words | LSTM | GRU | LSTM + attention | GRU + attention | Transformer |
|---|---:|---:|---:|---:|---:|
| 1k | 84.73 ± 0.40 | 83.61 ± 0.23 | 60.02 ± 0.52 | **58.87 ± 0.80** | 69.24 ± 0.91 |
| 2k | 74.71 ± 1.08 | 72.55 ± 0.11 | 51.70 ± 0.23 | **51.07 ± 0.39** | 58.72 ± 0.37 |
| 5k | 58.69 ± 0.63 | 57.02 ± 0.58 | **43.42 ± 0.28** | 43.97 ± 0.55 | 47.72 ± 0.20 |
| 10k | 47.90 ± 0.24 | 46.77 ± 0.15 | **38.27 ± 0.37** | 38.51 ± 0.46 | 40.07 ± 0.54 |
| 20k | 39.64 ± 0.32 | 38.73 ± 0.48 | 33.57 ± 1.01 | **33.42 ± 0.05** | 34.54 ± 0.62 |
| 50k | 30.60 ± 0.24 | 31.03 ± 0.16 | **27.95 ± 0.08** | 28.35 ± 0.15 | 29.53 ± 0.48 |
| full (106k) | 25.01 ± 0.08 | 25.05 ± 0.15 | **23.51 ± 0.16** | 24.00 ± 0.17 | 25.46 ± 0.27 |

</details>

Every comparison is backed by a paired bootstrap test on per-word errors, an exact McNemar test per seed and a Holm correction across all comparisons. The full results are in [`significance_cmudict.csv`](g2p_outputs/tables/significance_cmudict.csv).

### How much does attention help?

<p align="center">
  <img src="g2p_outputs/figures/fig_attention_gain_cmudict.png" width="85%" alt="WER reduction from attention for LSTM and GRU, and Transformer vs attention RNNs, by training size"/>
</p>

The gain from attention (solid lines) is largest with little data and fades as the dictionary grows. The dotted lines stay below zero at every size: the Transformer is worse than both attention RNNs everywhere, by the widest margin at 1k words.

### What the attention learns

<p align="center">
  <img src="g2p_outputs/figures/fig_attention_cmudict.png" width="85%" alt="Cross-attention heat-maps for the words anaphora, argenbright and oughtn't"/>
</p>

Cross-attention for three test words (rows are predicted phonemes, columns are input letters; full training set, seed 1). The RNNs learn a sharp, almost one-to-one alignment and skip silent letters such as the *gh* in *argenbright*. The Transformer spreads its attention over neighbouring letters.

### More analyses

| Question | Finding (full training set unless stated) | Data |
|---|---|---|
| Does beam search help? | Beam search (K = 5) beats greedy decoding by about 0.2 to 0.3 points on the full data and by up to 1.9 points at 1k words. Beams of 3, 5 and 10 give the same result to within 0.02 points. | [`decoding`](g2p_outputs/tables/decoding_cmudict.csv), [`beam_sweep`](g2p_outputs/tables/beam_sweep_cmudict.csv) |
| Are long words harder? | Yes, for every model. The Transformer is the best model on 1 to 4 letter words (18.1% WER) and the worst on words of 13 or more letters (44.0%, vs 35.5% for both attention RNNs). | [`length`](g2p_outputs/tables/length_cmudict_106187.csv), [figure](g2p_outputs/figures/fig_wer_by_length_cmudict.png) |
| Unseen vs related words | Test words with a relative in the training set (the same word plus or minus a common suffix such as *-s* or *-ing*) have 13 to 20% WER. Words with no such relative have 36 to 39% WER. | [`novelty`](g2p_outputs/tables/novelty_cmudict.csv) |
| What kind of errors? | About 49% of phoneme edits are vowel-for-vowel substitutions and 20 to 23% only change a stress digit. The most common confusions are AH0 ↔ IH0, R → ER0 and Z ↔ S. | [`error_types`](g2p_outputs/tables/error_types_cmudict.csv), [`confusions`](g2p_outputs/tables/confusions_cmudict.csv) |
| What does each model cost? | The Transformer trains for 47.5 minutes and decodes at 1.05 ms per word with beam search. The RNNs take 18 to 27 minutes and about 0.3 ms per word. | [`efficiency`](g2p_outputs/tables/efficiency_cmudict.csv), [`params`](g2p_outputs/tables/params_cmudict.csv) |

All tables also come as LaTeX (`.tex`) and all figures as vector PDFs, ready for a paper.

## Method

**Data.** [CMUdict](https://github.com/cmusphinx/cmudict), filtered to words made of letters and apostrophes: 124,926 words with 133,971 pronunciations, 27 graphemes and 69 phonemes (ARPAbet with stress digits). The split is made over *words* (85/5/10, seed 2026), so no pronunciation of a test word is ever seen in training:

| Split | Words | Pronunciations | Words with 2+ pronunciations | Mean word length |
|---|---:|---:|---:|---:|
| Train | 106,187 | 113,855 | 6.7% | 7.47 letters |
| Dev | 6,246 | 6,709 | 6.9% | 7.47 letters |
| Test | 12,493 | 13,407 | 6.7% | 7.46 letters |

The smaller training sets (1k to 50k words) are random subsets drawn from the training split, nested within each seed.

**Models.** Every model has roughly 3 to 5 million parameters and shares one interface, so a single training loop and a single beam search serve all five. The RNN models with and without attention are otherwise identical, so any difference between them comes from attention alone.

| Model | Architecture | Parameters |
|---|---|---:|
| LSTM | 2-layer bidirectional LSTM encoder → bridge → 2-layer LSTM decoder with input feeding (embeddings 128, hidden 256, dropout 0.3). The context is the encoder's final state. | 4.04 M |
| GRU | Same as LSTM with GRU cells | 3.02 M |
| LSTM + attention | Same as LSTM, but the context is recomputed at every step with additive (Bahdanau) attention | 4.24 M |
| GRU + attention | Same as GRU, with additive (Bahdanau) attention | 3.22 M |
| Transformer | 3 + 3 layers, d_model 256, 4 heads, feed-forward 768, pre-LayerNorm, sinusoidal positions, tied embeddings | 4.77 M |

**Training.** All models get the same budget: AdamW (weight decay 0.01), batch size 256, at most 40,000 steps, label smoothing 0.1 and gradient clipping at 1.0. Training stops early after 8 dev evaluations without improvement, and the learning rate halves after 3. The learning rate is 1e-3 for the RNNs and 5e-4 with 1,000 warm-up steps for the Transformer. Dev WER (greedy decoding) selects the checkpoint, and the test set is decoded with beam search (K = 5).

**Evaluation.** WER is the share of words whose prediction matches none of the references. PER is the edit distance to the closest reference divided by its length. Stress-insensitive versions of both are also reported, along with mean edit distance, oracle WER over the 5-best list, and 95% bootstrap confidence intervals. The metric code has its own unit tests in the notebook (section 5.3).

## Repository structure

```text
g2p-cmudict-rnn-attention-transformer/
├── notebooks/
│   ├── 01_g2p_experiments_session1.ipynb         # data, models, training grid, analysis
│   └── 02_g2p_experiments_session2_resume.ipynb  # resumes session 1, finishes the grid
├── g2p_outputs/                                  # everything the notebooks produced
│   ├── environment.json                          # versions, GPU, full configuration
│   ├── figures/                                  # PNG + PDF figures
│   ├── tables/                                   # CSV + LaTeX tables
│   ├── splits/                                   # exact train/dev/test word lists
│   ├── runs/<run_id>/                            # metrics, training history, predictions
│   └── README.md                                 # guide to every output file
├── index.html                                    # live demo page (GitHub Pages)
├── site/                                         # demo code; data/predictions.json packs seed 1's test predictions
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

Run folders are named `cmudict__<model>__n<training words>__s<seed>`, for example `cmudict__lstm_attn__nfull__s1`. [`all_runs_cmudict.csv`](g2p_outputs/tables/all_runs_cmudict.csv) collects every run's metrics in one table.

## Reproducing the experiments

The notebook was written for **Kaggle with a T4 GPU**. It also searches `/content`, so it runs on Google Colab, and it runs locally if you have a GPU.

1. **Get the code.** Import `notebooks/01_g2p_experiments_session1.ipynb` into Kaggle or Colab, or clone this repository and install the requirements:
   ```bash
   git clone https://github.com/Ishmam0Ahmed/g2p-cmudict-rnn-attention-transformer.git
   cd g2p-cmudict-rnn-attention-transformer
   pip install -r requirements.txt
   ```
2. **Data.** Nothing to download by hand. The notebook looks for `cmudict.dict` in attached inputs and otherwise downloads it from the official CMUdict repository.
3. **Smoke test first.** Set `QUICK_RUN = True` in section 1.3 and run everything. This takes minutes and checks the whole pipeline, but its numbers mean nothing.
4. **Full experiments.** Set `QUICK_RUN = False`. The full grid takes many GPU-hours, so it is resumable: each finished run is saved immediately and skipped next time. To continue in a new Kaggle session, attach the previous `g2p_outputs` folder and list it in `RESUME_DIRS` (section 1.4), as notebook 02 does.

**Rebuilding the tables and figures without retraining.** Use notebook 02. Copy `g2p_outputs/` into its working directory, unzip the predictions, set `RUN_GRID = False` (section 8) and run the notebook:

```bash
gunzip -k g2p_outputs/runs/*/test_predictions.tsv.gz
```

Model checkpoints (`best.pt`) are not included because of their size. Notebook 02 skips the cells that need a trained model (the attention heat-maps, the beam-size sweep and the "pronouncing new words" demo) when no checkpoint is found.

## Notes on this version

- The configuration lists three seeds, but two (seeds 1 and 2) were completed. That gives 70 of the 105 planned runs, so every result is a mean over two seeds.
- Session 1 trained all of seed 1 and 32 of the 35 seed-2 runs, and produced the beam-size sweep and the attention heat-maps. Session 2 resumed from those outputs, trained the three missing full-data seed-2 runs and rebuilt every table and figure.
- The notebook also contains code for ablations, a dev-set hyper-parameter sweep and multilingual G2P on 8 WikiPron languages, including Bengali (sections 10 and 11). These were switched off for this version, so no results are reported for them.

## Citation

If this work is useful to you, please cite it (GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{ahmed2026g2p,
  author       = {Ahmed, Ishmam},
  title        = {Grapheme-to-Phoneme Conversion on {CMUdict}: {RNNs}, Attention and Transformers},
  year         = {2026},
  howpublished = {\url{https://github.com/Ishmam0Ahmed/g2p-cmudict-rnn-attention-transformer}}
}
```

## Acknowledgements

- [The CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict) by Carnegie Mellon University.
- Free GPU time from [Kaggle](https://www.kaggle.com/).

## License

Code released under the [MIT License](LICENSE). CMUdict is distributed under its own BSD-style license.
