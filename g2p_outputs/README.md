# Experiment outputs

Everything in this folder was produced by the notebooks in [`../notebooks`](../notebooks) on a Kaggle Tesla T4. Unless a file says otherwise, results are on the 12,493-word CMUdict test set, given as mean ± standard deviation over seeds 1 and 2.

## `environment.json`

Python, PyTorch, NumPy and pandas versions, the GPU, the full experiment configuration (`cfg`) and every model's hyper-parameters (`model_hp`).

## `tables/`

| File | Contents |
|---|---|
| `all_runs_cmudict.csv` | One row per run (70 rows): WER and PER with bootstrap 95% CIs, stress-insensitive scores, greedy and oracle WER, training time and decoding speed |
| `main_wer_cmudict.csv` / `.tex` | Test WER by model and training size |
| `main_per_cmudict.csv` / `.tex` | Test PER by model and training size |
| `main_wer_nostress_cmudict.csv` / `.tex` | Test WER ignoring stress digits |
| `main_mean_ed_cmudict.csv` / `.tex` | Mean edit distance (phonemes per word) |
| `significance_cmudict.csv` | ΔWER and ΔPER for model pairs at each size, with 95% CIs, paired-bootstrap p-values, Holm-adjusted p-values and per-seed McNemar results |
| `attention_gain_cmudict.csv` | WER gain from attention (LSTM, GRU) and Transformer vs attention RNNs, per training size |
| `decoding_cmudict.csv` | Greedy vs beam-5 WER, oracle WER@5, coverage of alternative pronunciations, WER on single- vs multi-pronunciation words |
| `beam_sweep_cmudict.csv` | WER with beam sizes 1, 3, 5 and 10 (full training set, seed 1) |
| `stress_cmudict.csv` | WER and PER with and without stress, and the share of word errors that are stress-only |
| `length_cmudict_1000.csv`, `length_cmudict_106187.csv` | WER and PER by word-length bin at the smallest (1k) and largest (106k) training size |
| `novelty_cmudict.csv` | WER on test words with a morphological relative in training (`related`) vs without (`novel`) |
| `error_types_cmudict.csv` | Share of edit operations by type: stress-only, vowel→vowel, consonant→consonant, vowel↔consonant, insertion, deletion (full training set, seed 1) |
| `confusions_cmudict.csv` | Most frequent phoneme substitutions per model (full training set, seed 1) |
| `efficiency_cmudict.csv` | Parameters, training minutes, steps to the best checkpoint, decoding milliseconds per word (full training set) |
| `params_cmudict.csv` | Parameter count of each model |
| `data_stats_cmudict.csv` | Words, pronunciations, multi-pronunciation share and lengths per split |

## `figures/`

Every figure comes as PNG and as vector PDF.

| File | Shows |
|---|---|
| `fig_learning_curves_cmudict` | WER and PER against training-set size for all five models |
| `fig_attention_gain_cmudict` | How much attention helps at each size, and Transformer vs attention RNNs |
| `fig_attention_cmudict` | Cross-attention heat-maps for three test words (full training set, seed 1) |
| `fig_wer_by_length_cmudict` | WER by word length at 1k and 106k training words |
| `fig_training_dynamics_cmudict` | Dev WER during training at the smallest and largest size |
| `fig_data_stats_cmudict` | Word-length and pronunciation-length histograms and the 25 most frequent phonemes |
| `fig_demo_training_cmudict__lstm_attn__n5000__s1` | Training curve of the single-run demo (LSTM + attention, 5k words) |

## `splits/`

The exact word-level split (seed 2026): `train.tsv`, `dev.tsv` and `test.tsv`, one `word<TAB>pronunciation` per line, with one line per pronunciation. `cmudict/` keeps the stress digits and `cmudict_nostress/` removes them.

## `runs/<run_id>/`

Run IDs follow `cmudict__<model>__n<training words>__s<seed>`, where `<model>` is one of `lstm`, `gru`, `lstm_attn`, `gru_attn` or `transformer`, and `nfull` means the full 106,187-word training set.

| File | Contents |
|---|---|
| `metrics.json` | All test metrics, hyper-parameters, best step, training time and decoding speed for the run |
| `history.csv` | Per evaluation: step, epoch, training loss, dev WER, dev PER, learning rate, elapsed seconds |
| `test_predictions.tsv.gz` | Every test word with its beam-5 prediction, references, 5-best list, greedy prediction, edit distances and novelty tag |

The predictions are gzip-compressed to keep the repository small. Restore them with `gunzip -k runs/*/test_predictions.tsv.gz` before rerunning the analysis cells. Model checkpoints (`best.pt`) are not included.
