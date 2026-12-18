// Mean test error over two seeds, from g2p_outputs/tables/main_wer_cmudict.csv and main_per_cmudict.csv.
export const SIZES = [1000, 2000, 5000, 10000, 20000, 50000, 106187];
export const SIZE_LABELS = ["1k", "2k", "5k", "10k", "20k", "50k", "106k"];

export const MODELS = [
  { key: "lstm", label: "LSTM", hue: "#257de0", attn: false },
  { key: "gru", label: "GRU", hue: "#f47230", attn: false },
  { key: "lstm_attn", label: "LSTM + attention", hue: "#257de0", attn: true },
  { key: "gru_attn", label: "GRU + attention", hue: "#f47230", attn: true },
  { key: "transformer", label: "Transformer", hue: "#00b894", attn: true },
];

export const WER = {
  lstm:        [85.27, 75.71, 60.96, 51.19, 43.92, 35.11, 29.07],
  gru:         [84.25, 73.60, 59.28, 50.10, 42.95, 35.42, 29.08],
  lstm_attn:   [63.96, 56.36, 48.26, 43.49, 38.81, 32.98, 28.09],
  gru_attn:    [62.88, 55.80, 48.82, 43.67, 38.73, 33.34, 28.64],
  transformer: [71.66, 62.21, 52.08, 45.07, 39.64, 34.57, 30.37],
};

export const PER = {
  lstm:        [39.52, 30.90, 21.62, 16.38, 12.82, 9.61, 7.76],
  gru:         [37.65, 29.42, 20.77, 15.93, 12.71, 9.74, 7.71],
  lstm_attn:   [20.24, 16.91, 13.83, 12.04, 10.43, 8.71, 7.28],
  gru_attn:    [20.08, 16.98, 14.11, 12.17, 10.42, 8.71, 7.41],
  transformer: [26.69, 20.94, 16.16, 13.19, 11.11, 9.40, 8.08],
};

// Example words for each ARPAbet phoneme (from the CMUdict documentation).
export const PHONE_EXAMPLES = {
  AA: "odd", AE: "at", AH: "hut", AO: "ought", AW: "cow", AY: "hide", B: "be", CH: "cheese",
  D: "dee", DH: "thee", EH: "Ed", ER: "hurt", EY: "ate", F: "fee", G: "green", HH: "he",
  IH: "it", IY: "eat", JH: "gee", K: "key", L: "lee", M: "me", N: "knee", NG: "ping",
  OW: "oat", OY: "toy", P: "pee", R: "read", S: "sea", SH: "she", T: "tea", TH: "theta",
  UH: "hood", UW: "two", V: "vee", W: "we", Y: "yield", Z: "zee", ZH: "seizure",
};
