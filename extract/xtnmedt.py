"""
xtnmedt.py, NMED-T extraction pipeline (patched to match xtnmede.py)

Role: full length song listening, tempo and beat processing, healthy adults, 20 subjects, 10 songs (triggers 21 to 30).
Goal: pull everything usable for future research out of the raw files so they can be archived or deleted.

Outputs (../processed/nmed/t), floats at 5 significant digits (4 in the windowed file)
  nmed_t_feature_matrix.csv    one row per song x subject. Naive, channel mean and leave one out spatial filter ISC for
                               the clean (imputed) and raw pathways (raw_ prefix), RCA ISC on the clean pathway, band
                               power, ratings (behavioralRatings.mat plus the key presses read from DIN_1), trial timing
                               and DIN log (raw_din_events, "code:seconds" pairs), raw pathway QC, tapping summaries with
                               the raw tap times (tap_times_sec), the median instantaneous tapping tempo over 15 to 32 s
                               (tap_median_tempo_hz) and its ratio to the song tempo (tap_tempo_ratio, 1 on the beat, 0.5
                               half time, 2 double time), the play position, tempo_hz and tempo_snr_x0p25 to x8.
  nmed_t_channel_isc.csv       per channel ISC, band power, spatial filter weights and electrode coordinates, plus the RCA
                               group filters and forward models (pathway "rca").
  nmed_t_windowed_isc.csv      sliding window ISC (5 s window, 1 s hop), long format: pathway, song, subject, time from
                               audio onset, ISC. Pathways: imputed, raw, rca.
  nmed_t_participant_info.csv  one row per subject.
  nmed_t_song_info.csv         one row per song: title, artist, duration, tempo (Hz and BPM).
  nmed_t_group_spectra.csv     the authors' Figure 2 data: magnitude spectrum, 0 to 20 Hz, of the across participant mean
                               EEG per song, for the channel mean and for PC1 (one spatial filter from all songs). The PC1
                               weights (topography) sit in nmed_t_channel_isc.csv under pathway group_pc1.

Methods
  Clean pathway  song{ID}_Imputed.mat, epoch 15 s to 255 s like the authors' demo, median centered. ISC through a leave
                 one out spatial filter (the filter never sees the subject it scores, channel variance equalized,
                 outlier channels dropped), plus channel mean and naive ISC. Naive ISC sits near noise (dipolar
                 cancellation), use the spatial filter and channel mean versions. RCA trained per song (dmochow/rca
                 defaults), ISC is the mean pairwise correlation.
  Raw pathway    Per subject: both sessions, every song cut at the README audio onset (first 128 click after the trigger
                 minus 1 s, trigger as fallback), median centering, decimation to 125 Hz, 1 to 40 Hz bandpass, 2 s
                 trimmed per side, bad channels interpolated from the 4 nearest electrodes, one blink ICA per subject
                 fit on all songs together. ISC pooled across subjects per song.
  Tempo          Amplitude spectrum SNR of each subject's spatially filtered trace at 1/4, 1/2, 1, 2, 4 and 8 times
                 the song tempo, the same multiples the authors mark in NMEDT_SDR_1_EEG.m (peak of the 3 bins
                 around the multiple over the mean of 10 bins each side, skipping 2 bins next to the peak). White
                 noise sits near 1.5, a beat locked response sits well above it.
  Group spectra  Same recipe as NMEDT_SDR_1_EEG.m: median centered epoch, mean across participants, median centered,
                 magnitude of the FFT of the channel mean and of PC1 (top left singular vector of all songs
                 concatenated, from the summed covariance). PC1 sign is fixed so its largest weight is positive.
  Taps           Taps for the two participants without EEG (raw 18 and 22) are kept under subject ids noeeg_p018 and
                 noeeg_p022. TapIt.mat holds the same taps and play orders as the txt files (checked 200 of 200 trials
                 and every play position), so it is not read here. Play order files are normalized to 1 to 10 (a 0 to 9 file is shifted up by one).
  Ratings        DIN_1 key presses (codes 1 to 9 after each song, familiarity then enjoyment) are logged against
                 behavioralRatings.mat, which checks its song axis ordering.

Memory: the raw pathway keeps every subject's cleaned songs at 125 Hz float32 (about 4 GB). The clean pathway holds one
song at a time.

Surrogate nulls (nulls mode, clean pathway only)
  Per song, N_SURR draws (default 500). Each draw rolls every subject by its own lag, refits the leave one out spatial filter and
  RCA RC1 on the rolled data, and scores the same four ISC metrics as the feature matrix. A roll keeps each subject's own
  covariance and spectrum and destroys the alignment between subjects. Writes nmed_t_isc_null.csv (group mean per draw) and
  nmed_t_isc_null_summary.csv (null mean, sd, group and subject p95 and p99). Steady beat music can keep some alignment at lags
  near a beat multiple, which raises the null a little, so the test stays conservative.
  nmed_t_windowed_null_summary.csv holds the null of the 5 s windowed ISC values (pathways imputed and rca), subject level and
  group mean quantiles pooled over draws, subjects and windows, which are exchangeable under a roll.

Robustness pass (robust mode, raw pathway, one run, no nulls)
  Reruns the raw pathway once (cleaned arrays cached in robust_cache, about 4 GB, delete when done), flags 1 s windows of each
  subject above ROBUST_AMP_UV peak amplitude or ROBUST_Z robust z of window log std, masks only that subject's own flagged
  windows, and recomputes the leave one out ISC on the valid samples (the group mean at a sample uses the subjects valid there).
  Writes nmed_t_robust_isc.csv and logs the raw vs rejected comparison. This rule catches large artifacts, not small shared noise
  that sits below the thresholds. Check the own flagged percentages in the log, a subject losing over about 25% means the
  thresholds are too tight.

Usage: python3 xtnmedt.py          full run
       python3 xtnmedt.py nulls    surrogate nulls only, optional draw count, for example `nulls 200`
       python3 xtnmedt.py robust   robustness pass only
       python3 xtnmedt.py check    spot check of 3 subjects against the raw and clean files, separate code, needs the feature matrix
                                   (the raw pathway part also needs robust_cache from the robust mode, keep it until check passes)
       needs scikit-learn (blink ICA), plus hdf5storage only if a .mat is v7.3
"""

import bisect
import csv
import logging
import re
import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, resample_poly, sosfiltfilt, welch


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


class ManifestWriter:
    def __init__(self, out_path: Path):
        self.out_path = out_path
        self.rows = []

    def add(self, row: dict):
        self.rows.append(row)

    def write(self, logger: Optional[logging.Logger] = None):
        if not self.rows:
            if logger:
                logger.warning(f"No rows to write for {self.out_path}, skipping.")
            return
        fieldnames = list(dict.fromkeys(k for row in self.rows for k in row))
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()} for r in self.rows)
        if logger:
            logger.info(f"Wrote {len(self.rows)} rows -> {self.out_path}")


def load_mat_any_version(path: Path, variables=None):
    """scipy.io for v5/v6/v7 .mat, hdf5storage fallback for v7.3. `variables` limits what gets read."""
    try:
        import scipy.io as sio
        return sio.loadmat(str(path), variable_names=variables)
    except NotImplementedError:
        pass
    import hdf5storage
    return hdf5storage.loadmat(str(path), variable_names=variables)


log = get_logger("xtnmed_t")

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
NMED_T_ROOT = Path("../data/nmed/t")
TAPIT_ROOT = NMED_T_ROOT / "TapIt"
PARTICIPANT_INFO_PATH = NMED_T_ROOT / "participantInfo.mat"
BEHAVIORAL_RATINGS_PATH = NMED_T_ROOT / "behavioralRatings.mat"
TEMPO_PATH = NMED_T_ROOT / "Code" / "Misc" / "tempoHz.mat"
OUT_DIR = Path("../processed/nmed/t")
EXPECTED_SUBJECTS = 20
SONG_IDS = list(range(21, 31))
INSPECT_ONLY = False   # True: only parse DIN_1 and report songs and clicks per raw file

# From NMED-T_README.pdf, min:sec in seconds.
SONG_DURATIONS_SEC = {21: 278, 22: 271, 23: 276, 24: 294, 25: 289, 26: 276, 27: 292, 28: 292, 29: 294, 30: 298}
# README raw to clean participant mapping (raw numbering skips 1, 18, 22).
RAW_TO_CLEAN = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9, 11: 10,
                12: 11, 13: 12, 14: 13, 15: 14, 16: 15, 17: 16, 19: 17, 20: 18, 21: 19, 23: 20}
# Title and artist per trigger, from NMED-T_README.pdf.
SONGS = {21: ("First Fires", "Bonobo"), 22: ("Oino", "LA Priest"), 23: ("Tiptoes", "Daedelus"),
         24: ("Careless Love", "Croquet Club"), 25: ("Lebanese Blonde", "Thievery Corporation"),
         26: ("Canopée", "Polo & Pan"), 27: ("Doing Yoga", "Kazy Lambist"),
         28: ("Until the Sun Needs to Rise", "Rüfüs du Sol"), 29: ("Silent Shout", "The Knife"),
         30: ("The Last Thing You Should Do", "David Bowie")}
TEMPO_HZ = {}   # {song: tempo in Hz}, filled from tempoHz.mat in main()
TEMPO_MULTS = (0.25, 0.5, 1, 2, 4, 8)   # multiples of the tempo marked in NMEDT_SDR_1_EEG.m
GROUP_MAX_HZ = 20                    # covers 8x the fastest tempo (2.5 Hz)
CZ = (0.0, 0.0, 10.1588)             # vertex reference, from Hydrocel_GSN_128_1_0.sfp (getLocs125.m appends it as channel 125)
RAW_FS, CLEAN_FS = 1000, 125
DECIM = RAW_FS // CLEAN_FS
N_EEG_CH = 128
EPOCH_START_SEC, EPOCH_LEN_SEC = 15, 240   # clean pathway window, same as the authors' NMEDT_SDR_1_EEG.m

BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
ICA_COMPONENTS, ICA_MAX_ITER, ICA_TOL = 40, 500, 1e-4
BAD_CH_MAD_K = 3.5                  # per subject bad channel threshold (robust z of log std)
SCREEN_K = 3.0                      # group level channel screen before the spatial filter
N_INTERP_NEIGHBORS = 4
EDGE_SEC = 2                        # trimmed from each end of every raw segment after filtering
ISC_SANITY_MAX = 0.1                # mean channel ISC above this means a shared artifact, not neural signal
WIN_SEC, HOP_SEC = 5, 1             # sliding window ISC
CLICK_MIN_SEC, CLICK_MAX_SEC = 0.5, 5
RCA_POWER, RCA_N_COMP = 0.6, 3      # dmochow/rca defaults

N_SURR = int(next((a for a in sys.argv[1:] if a.isdigit()), 500))   # surrogate draws per song
NULL_METRICS = ("isc_r_spatial_filter", "isc_r_channel_mean", "isc_r_naive_mean", "rca_rc1_isc")
ROBUST_AMP_UV, ROBUST_Z = 100.0, 3.5   # robust mode window rule, peak amplitude in uV and robust z of the window log std

# Electrode coordinates from this dataset's own Hydrocel_GSN_128_1_0.sfp (checked identical, 0 of 128 differ).
_EGI_COORDS_TEXT = """
E1 6.60688 6.30230 -2.94229
E2 6.04082 7.65872 0.350950
E3 4.41106 8.71481 3.50199
E4 3.27490 8.15713 5.69580
E5 1.68873 6.49152 7.77719
E6 0.00000 4.34559 9.00826
E7 -1.39702 1.77951 9.63512
E8 4.81948 9.13099 -1.54655
E9 3.07692 10.1424 1.24235
E10 2.09003 9.94151 3.63820
E11 0.00000 9.08970 5.75876
E12 -1.68873 6.49152 7.77719
E13 -2.78065 3.71493 8.68573
E14 1.45027 10.8207 -1.08125
E15 0.00000 10.3737 1.52207
E16 0.00000 10.3612 3.54499
E17 0.00000 10.5834 -2.52454
E18 -2.09003 9.94151 3.63820
E19 -3.27490 8.15713 5.69580
E20 -4.36731 5.84658 6.78401
E21 -1.45027 10.8207 -1.08125
E22 -3.07692 10.1424 1.24235
E23 -4.41106 8.71481 3.50199
E24 -5.09058 6.87341 4.98320
E25 -4.81948 9.13099 -1.54655
E26 -6.04082 7.65872 0.350950
E27 -6.48687 6.22527 3.23806
E28 -6.33176 4.74636 5.28262
E29 -5.43625 3.07969 7.18905
E30 -4.21856 1.09635 8.70749
E31 -2.23193 -0.781251 9.77715
E32 -6.60688 6.30230 -2.94229
E33 -7.30483 4.71143 -0.407362
E34 -7.78984 3.38858 2.77404
E35 -7.32239 1.70093 5.41296
E36 -6.25466 0.325281 7.28684
E37 -4.46332 -1.73406 8.86309
E38 -7.47794 4.12273 -3.82777
E39 -8.20954 0.970421 -1.00791
E40 -8.43819 0.0367024 2.44705
E41 -7.88241 -0.914323 5.25116
E42 -6.79909 -2.67005 6.85338
E43 -7.44171 2.75945 -5.99725
E44 -7.80897 1.45945 -4.05862
E45 -8.33854 -2.13039 -0.718238
E46 -8.34755 -2.62392 2.72292
E47 -7.69093 -3.43812 4.76981
E48 -6.77458 2.54219 -9.05741
E49 -7.18958 0.475606 -6.92820
E50 -7.74249 -4.59301 -0.265056
E51 -7.48627 -5.32762 3.13923
E52 -6.65661 -5.13103 5.65674
E53 -4.78708 -4.60843 7.97130
E54 -2.59216 -3.89818 9.36585
E55 0.00000 -2.44101 10.0363
E56 -7.04899 -2.80607 -6.43531
E57 -7.51185 -4.26886 -3.41445
E58 -6.88892 -6.57047 0.0591810
E59 -5.94116 -7.34906 3.40687
E60 -4.69965 -6.91953 6.12524
E61 -2.67682 -6.25686 8.05672
E62 0.00000 -4.98271 9.28085
E63 -6.08815 -4.91119 -6.40806
E64 -6.16900 -6.70120 -3.30093
E65 -5.30281 -8.31106 0.148560
E66 -4.11902 -8.75048 3.57295
E67 -2.10574 -8.39538 5.96342
E68 -4.32072 -7.30703 -6.00456
E69 -4.02833 -8.67916 -3.21691
E70 -3.12650 -9.82636 0.273249
E71 -1.60383 -9.63175 3.74116
E72 0.00000 -8.93816 5.35112
E73 -2.20278 -8.55837 -5.86385
E74 -1.28507 -9.65198 -3.00549
E75 0.00000 -10.2701 0.557018
E76 1.60383 -9.63175 3.74116
E77 2.10574 -8.39538 5.96342
E78 2.67682 -6.25686 8.05672
E79 2.59216 -3.89818 9.36585
E80 2.23193 -0.781251 9.77715
E81 0.00000 -8.97129 -5.64537
E82 1.28507 -9.65198 -3.00549
E83 3.12650 -9.82636 0.273249
E84 4.11902 -8.75048 3.57295
E85 4.69965 -6.91953 6.12524
E86 4.78708 -4.60843 7.97130
E87 4.46332 -1.73406 8.86309
E88 2.20278 -8.55837 -5.86385
E89 4.02833 -8.67916 -3.21691
E90 5.30281 -8.31106 0.148560
E91 5.94116 -7.34906 3.40687
E92 6.65661 -5.13103 5.65674
E93 6.79909 -2.67005 6.85338
E94 4.32072 -7.30703 -6.00456
E95 6.16900 -6.70120 -3.30093
E96 6.88892 -6.57047 0.0591810
E97 7.48627 -5.32762 3.13923
E98 7.69093 -3.43812 4.76981
E99 6.08815 -4.91119 -6.40806
E100 7.51185 -4.26886 -3.41445
E101 7.74249 -4.59301 -0.265056
E102 8.34755 -2.62392 2.72292
E103 7.88241 -0.914323 5.25116
E104 6.25466 0.325281 7.28684
E105 4.21856 1.09635 8.70749
E106 1.39702 1.77951 9.63512
E107 7.04899 -2.80607 -6.43531
E108 8.33854 -2.13039 -0.718238
E109 8.43819 0.0367024 2.44705
E110 7.32239 1.70093 5.41296
E111 5.43625 3.07969 7.18905
E112 2.78065 3.71493 8.68573
E113 7.18958 0.475606 -6.92820
E114 7.80897 1.45945 -4.05862
E115 8.20954 0.970421 -1.00791
E116 7.78984 3.38858 2.77404
E117 6.33176 4.74636 5.28262
E118 4.36731 5.84658 6.78401
E119 6.77458 2.54219 -9.05741
E120 7.44171 2.75945 -5.99725
E121 7.47794 4.12273 -3.82777
E122 7.30483 4.71143 -0.407362
E123 6.48687 6.22527 3.23806
E124 5.09058 6.87341 4.98320
E125 6.98448 5.16419 -5.03326
E126 4.27337 7.59035 -7.45455
E127 -4.27337 7.59035 -7.45455
E128 -6.98448 5.16419 -5.03326
"""
COORDS = np.array([l.split()[1:] for l in _EGI_COORDS_TEXT.strip().split("\n")], dtype=float)   # E1 to E128
FRONTALNESS = (COORDS[:, 1] - COORDS[:, 1].min()) / np.ptp(COORDS[:, 1])                       # 0 posterior, 1 frontal
NEIGHBOR_ORDER = np.argsort(np.linalg.norm(COORDS[:, None] - COORDS[None], axis=2), axis=1)


# ---------------------------------------------------------------------------
# STATS HELPERS
# ---------------------------------------------------------------------------
def rowcorr(a, b):
    """Pearson r along the last axis. NaN where either input has zero variance."""
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    den = np.sqrt((a * a).sum(-1, dtype=np.float64) * (b * b).sum(-1, dtype=np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(-1, dtype=np.float64) / den


def win_times(n: int, t0: float):
    return t0 + np.arange(n) * HOP_SEC + WIN_SEC / 2


def win_r(y, z):
    """Sliding window Pearson r between two 1D traces at CLEAN_FS."""
    w, h = WIN_SEC * CLEAN_FS, HOP_SEC * CLEAN_FS
    return rowcorr(sliding_window_view(y, w)[::h], sliding_window_view(z, w)[::h])


def pair_isc(Y, windowed: bool = False):
    """Y (N subjects, T). Mean pairwise Pearson r of each subject against all others over the whole trace (N, 1) or
    per sliding window (N, n_windows). Unit norm traces make the sum over the others one dot product with the group
    sum minus the subject's own unit self term."""
    w, h = WIN_SEC * CLEAN_FS, HOP_SEC * CLEAN_FS
    V = sliding_window_view(Y, w, axis=1)[:, ::h] if windowed else Y[:, None, :]
    Z = (V - V.mean(-1, keepdims=True)).astype("float32")
    Z /= np.maximum(np.linalg.norm(Z, axis=-1, keepdims=True), 1e-12)
    return (np.einsum("nkt,kt->nk", Z, Z.sum(0)) - 1) / (len(Y) - 1)


def robust_bad(sd, k):
    """Zero variance channels and channels whose log std is a robust outlier (and at least 3x off the median std)."""
    ok = sd > 0
    ls = np.log(np.where(ok, sd, 1.0))
    med = np.median(ls[ok])
    mad = 1.4826 * np.median(np.abs(ls[ok] - med))
    return ~ok | (np.abs(ls - med) > max(k * mad, np.log(3.0)))


def finite_or_none(v):
    return float(v) if np.isfinite(v) else None


def tempo_snr(y, f0: float) -> dict:
    """Amplitude spectrum SNR of trace `y` at TEMPO_MULTS times the tempo `f0` (Hz). Peak is the max of the 3 bins around
    the frequency, noise is the mean of 10 bins on each side after skipping 2 bins next to the peak."""
    a = np.abs(np.fft.rfft((y - y.mean()) * np.hanning(len(y))))
    df = CLEAN_FS / len(y)
    out = {}
    for m in TEMPO_MULTS:
        k = int(round(m * f0 / df))
        out[f"tempo_snr_x{m:g}".replace(".", "p")] = float(a[k - 1:k + 2].max() / np.r_[a[k - 12:k - 2], a[k + 3:k + 13]].mean())
    return out


def band_power_by_channel(eeg) -> dict:
    f, p = welch(eeg, fs=CLEAN_FS, nperseg=min(256, eeg.shape[1]), axis=-1)
    return {name: p[:, (f >= lo) & (f <= hi)].mean(1) for name, (lo, hi) in BANDS.items()}


def electrode_cols(pathway: str, ch: int) -> dict:
    """Clean channels 0 to 123 are E1 to E124, channel 124 is Cz (getLocs125.m). Raw channels are E1 to E128."""
    name, (x, y, z) = ("Cz", CZ) if pathway != "raw" and ch == 124 else (f"E{ch + 1}", COORDS[ch])
    return {"electrode": name, "x": float(x), "y": float(y), "z": float(z)}


def isc_block(subject_eeg: dict, prefix: str, sink: list, pathway: str, song: int, t0: float = 0.0):
    """Returns (results {subject: {field: value}}, channel_rows). Spatial filter for subject i: PC1 of the mean of the
    OTHER subjects after dropping outlier channels and equalizing channel variance. Subject i and the others' mean go
    through that same filter, so nothing about subject i shaped it. Windowed ISC (same filter) goes to `sink`, with
    window centers in seconds from audio onset (`t0` is the onset offset of the array)."""
    ids, n = list(subject_eeg), len(subject_eeg)
    if n < 3:
        log.warning(f"song {song} {pathway}: ISC block needs at least 3 subjects, got {n}, skipping.")
        return {}, []
    arrs = [subject_eeg[s] for s in ids]
    total = np.zeros(arrs[0].shape, dtype=np.float64)
    for a in arrs:
        total += a
    sd = np.median([a.std(1) for a in arrs], axis=0)
    drop = robust_bad(sd, SCREEN_K)
    keep = ~drop
    wk = 1.0 / sd[keep]
    if drop.any():
        log.info(f"song {song} {pathway}: spatial filter dropped {int(drop.sum())} outlier channel(s): "
                 f"{np.flatnonzero(drop).tolist()}")

    results, channel_rows = {}, []
    for i, s in enumerate(ids):
        m = ((total - arrs[i]) / (n - 1)).astype(np.float32)
        mk = m[keep] * wk[:, None]
        g = np.linalg.eigh((mk @ mk.T).astype(np.float64))[1][:, -1] * wk
        pc = rowcorr(arrs[i], m)
        y, z = g @ arrs[i][keep], g @ m[keep]
        w = win_r(y, z)
        sink.append((pathway, song, s, win_times(len(w), t0), w.astype("float32")))
        bp = band_power_by_channel(arrs[i])
        row = {f"{prefix}isc_r_naive_mean": finite_or_none(rowcorr(arrs[i].mean(0), m.mean(0))),
               f"{prefix}isc_r_spatial_filter": finite_or_none(rowcorr(y, z)),
               f"{prefix}isc_r_channel_mean": finite_or_none(np.nanmean(pc))}
        if song in TEMPO_HZ:
            row.update({f"{prefix}{k}": v for k, v in tempo_snr(y, TEMPO_HZ[song]).items()})
        for name, v in bp.items():
            row[f"{prefix}{name}_power_mean"] = float(np.nanmean(v))
            row[f"{prefix}{name}_power_median"] = float(np.nanmedian(v))
        results[s] = row
        wt = np.zeros(len(keep))
        wt[keep] = g   # eigenvector sign is arbitrary, only the pattern means something
        channel_rows.extend({"channel_index": ch, "subject_id": s, "isc_r": finite_or_none(r),
                             "spatial_filter_weight": float(wt[ch]),
                             **{f"{b}_power": float(v[ch]) for b, v in bp.items()}} for ch, r in enumerate(pc))
    vals = [r[f"{prefix}isc_r_channel_mean"] for r in results.values() if r[f"{prefix}isc_r_channel_mean"] is not None]
    if vals and np.mean(vals) > ISC_SANITY_MAX:
        log.warning(f"song {song} {pathway}: mean channel ISC {np.mean(vals):.3f} is implausibly high for EEG "
                    f"(typical 0.01 to 0.05). Suspect a shared non neural artifact, do not trust this block.")
    return results, channel_rows


def rca_block(subject_eeg: dict, song: int, sink: list, t0: float = 0.0):
    """Reliable components analysis (Dmochowski et al. 2014, corrca form) trained on one song. Within subject
    covariance Rw = (N-1) * sum_i R_ii, between subject covariance Rb = sum_{i!=j} R_ij, both from one group sum.
    Rw keeps only the PCA dims holding RCA_POWER of the power (at least RCA_N_COMP). The generalized eigenvalue is the
    mean pairwise correlation of the component. Returns (results {subject: {...}}, group rows for the channel CSV)."""
    ids, N = list(subject_eeg), len(subject_eeg)
    S = np.zeros(subject_eeg[ids[0]].shape, dtype="float64")
    Rs = 0
    for sid in ids:
        x = subject_eeg[sid].astype("float64")
        x -= x.mean(1, keepdims=True)
        S += x
        Rs = Rs + x @ x.T
    Rb, Rw = S @ S.T - Rs, (N - 1) * Rs
    keep = np.diag(Rw) > 0
    Rw_k, Rb_k = Rw[np.ix_(keep, keep)], Rb[np.ix_(keep, keep)]
    d, V = np.linalg.eigh(Rw_k)
    d, V = d[::-1], V[:, ::-1]
    K = int(min(max(RCA_N_COMP, np.searchsorted(np.cumsum(d) / d.sum(), RCA_POWER) + 1), (d > 1e-10 * d[0]).sum()))
    Wp = V[:, :K] / np.sqrt(d[:K])
    ev, U = np.linalg.eigh(Wp.T @ Rb_k @ Wp)
    order = np.argsort(ev)[::-1][:RCA_N_COMP]
    W = Wp @ U[:, order]
    A = Rw_k @ W @ np.linalg.inv(W.T @ Rw_k @ W)   # forward models
    sign = np.sign(A[np.abs(A).argmax(0), np.arange(A.shape[1])])
    W, A = W * sign, A * sign
    Wf, Af = (np.zeros((len(keep), RCA_N_COMP)) for _ in range(2))
    Wf[keep], Af[keep] = W, A

    Y = np.stack([np.stack([Wf[:, c] @ subject_eeg[sid] for sid in ids]) for c in range(RCA_N_COMP)])   # (C, N, T)
    isc = [pair_isc(Y[c])[:, 0] for c in range(RCA_N_COMP)]
    win = pair_isc(Y[0], windowed=True)
    times = win_times(win.shape[1], t0)
    results = {}
    for i, sid in enumerate(ids):
        results[sid] = {"rca_k": K, **{f"rca_rc{c + 1}_isc": float(isc[c][i]) for c in range(RCA_N_COMP)},
                        **{f"rca_rc{c + 1}_coeff": float(ev[order][c]) for c in range(RCA_N_COMP)}}
        sink.append(("rca", song, sid, times, win[i].astype("float32")))
    log.info(f"song {song}: RCA kept {K} PCA dims, coefficients {np.round(ev[order], 4).tolist()}, "
             f"RC1 mean pairwise ISC {np.mean(isc[0]):.4f}")
    group = [{"song_id": song, "pathway": "rca", "subject_id": "group", "channel_index": ch,
              **{f"rc{c + 1}_{n}": float(M[ch, c]) for c in range(RCA_N_COMP) for n, M in (("w", Wf), ("a", Af))}}
             for ch in range(len(keep))]
    return results, group


# ---------------------------------------------------------------------------
# RAW PATHWAY CLEANING
# ---------------------------------------------------------------------------
_BANDPASS = butter(4, [1.0, 40.0], btype="band", fs=CLEAN_FS, output="sos")


def prep_raw_segment(seg):
    """Median centering (raw EGI data carries large DC offsets and resample_poly zero pads its edges, so an offset
    becomes a step transient that is identical in every subject and fakes ISC), 1000 to 125 Hz, 1 to 40 Hz bandpass,
    then EDGE_SEC of filter ringing trimmed per side."""
    seg = seg.astype("float32")
    seg -= np.median(seg, axis=1, keepdims=True)
    e = EDGE_SEC * CLEAN_FS
    return sosfiltfilt(_BANDPASS, resample_poly(seg, 1, DECIM, axis=1), axis=1)[:, e:-e].astype("float32")


def interpolate_bad(arr, bad):
    """Replace each bad channel with the mean of its nearest good electrodes."""
    good = ~bad
    for b in np.flatnonzero(bad):
        arr[b] = arr[NEIGHBOR_ORDER[b][good[NEIGHBOR_ORDER[b]]][:N_INTERP_NEIGHBORS]].mean(0)
    return arr


def blink_ica_clean(arr, fs: int):
    """One FastICA on `arr` (chan, T). A component counts as a blink only if its loading correlates with frontal
    electrode position (> 0.5) AND its kurtosis or low frequency (< 4 Hz) power is a robust outlier among the
    components. Subtracts only the flagged components, so everything else stays untouched.
    Returns (cleaned float32, n_removed, converged)."""
    from scipy.stats import kurtosis
    from sklearn.decomposition import FastICA

    ica = FastICA(n_components=min(ICA_COMPONENTS, arr.shape[0]), random_state=0,
                  max_iter=ICA_MAX_ITER, tol=ICA_TOL, whiten="unit-variance")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        S = ica.fit_transform(arr.T)   # (T, comp)
    A = ica.mixing_                    # (chan, comp)
    f, p = welch(S.T, fs=fs, nperseg=min(1024, S.shape[0]), axis=-1)
    low = p[:, f < 4].sum(1) / p.sum(1)
    kurt = kurtosis(S, axis=0)

    L = np.abs(A)
    sd = L.std(0)
    Lz = (L - L.mean(0)) / np.where(sd > 0, sd, np.inf)
    fw = FRONTALNESS[:arr.shape[0]]
    frontal = (Lz * ((fw - fw.mean()) / fw.std())[:, None]).mean(0)

    def outlier(x, k=2.5):
        med = np.median(x)
        mad = 1.4826 * np.median(np.abs(x - med))
        return (x - med) / mad > k if mad > 0 else np.zeros(len(x), bool)

    mask = (frontal > 0.5) & (outlier(kurt) | outlier(low))
    if mask.any():
        arr = arr - (S[:, mask] @ A[:, mask].T).T
    return arr.astype("float32"), int(mask.sum()), bool(ica.n_iter_ < ICA_MAX_ITER)


# ---------------------------------------------------------------------------
# DIN_1 PARSING
# ---------------------------------------------------------------------------
def parse_din1(din1_raw):
    """Row 0 is a 4 character label ("DIN" left truncated as the code grows: DIN1, DI10, D128), the trigger code is
    its trailing digits. Row 1 is the sample index. Returns [(code, sample)] sorted by time."""
    events = []
    for col in range(din1_raw.shape[1]):
        label, t = (x.item() if hasattr(x, "item") else x for x in (din1_raw[0, col], din1_raw[1, col]))
        m = re.search(r"(\d+)$", str(label))
        if m:
            events.append((int(m.group(1)), int(t)))
    return sorted(events, key=lambda e: e[1])


def get_fs(mat: dict) -> int:
    return int(np.squeeze(mat.get("fs", RAW_FS)))


def trial_table(mat: dict) -> dict:
    """{song: {trigger, onset, click, ev}}, times in samples at the raw rate. Onset follows the README: first 128 click
    CLICK_MIN_SEC to CLICK_MAX_SEC after the song trigger, minus 1 s (clicks sit 1 s into the audio), else the trigger.
    `ev` holds every (code, sample) from that trigger up to the next song trigger (earlier events join the first)."""
    fs = get_fs(mat)
    ev = parse_din1(mat["DIN_1"])
    starts = sorted((t, c) for c, t in ev if c in SONG_DURATIONS_SEC)
    if not starts:
        return {}
    times, table = [t for t, _ in starts], {}
    for t, c in starts:
        click = next((u for k, u in ev if k == 128 and CLICK_MIN_SEC * fs < u - t <= CLICK_MAX_SEC * fs), None)
        if click is None:
            log.warning(f"song {c}: no 128 click after the trigger, using the trigger as onset.")
        table[c] = {"trigger": t, "onset": t if click is None else click - fs, "click": click is not None, "ev": []}
    for c, t in ev:
        table[starts[max(bisect.bisect_right(times, t) - 1, 0)][1]]["ev"].append((c, t))
    return table


def process_raw_subject(sessions: dict, subj: str):
    """Both session files -> per song segments (125 Hz, bandpassed) -> one bad channel pass and one blink ICA over all
    songs together -> per segment median centering. Returns ({song: (128, T) float32}, qc dict, {song: meta dict})."""
    segs, meta = {}, {}
    for sess, path in sessions.items():
        mat = load_mat_any_version(path)
        fs, tt, X = get_fs(mat), trial_table(mat), mat["X"][:N_EEG_CH]
        for c, d in tt.items():
            o, n = d["onset"], SONG_DURATIONS_SEC[c] * fs
            rates = [k for k, t in d["ev"] if 1 <= k <= 9 and t > d["trigger"] + n][:2] + [None, None]
            meta[c] = {"raw_session": sess, "raw_trigger_sec": d["trigger"] / fs, "raw_onset_sec": d["onset"] / fs,
                       "raw_click_lag_sec": (d["onset"] - d["trigger"]) / fs if d["click"] else None,
                       "raw_din_events": " ".join(f"{k}:{t / fs:.3f}" for k, t in d["ev"]),
                       "din_rating_familiarity": rates[0], "din_rating_enjoyment": rates[1]}
            if o < 0 or o + n > X.shape[1]:
                log.warning(f"subj {subj} song {c}: segment runs past the recording, skipping.")
                continue
            segs[c] = prep_raw_segment(X[:, o:o + n])
        del mat, X
    if not segs:
        raise ValueError("no usable song segments")
    codes = sorted(segs)
    lens = [segs[c].shape[1] for c in codes]
    arr = np.concatenate([segs.pop(c) for c in codes], axis=1)
    bad = robust_bad(arr.std(1), BAD_CH_MAD_K)
    if bad.sum() > 0.2 * arr.shape[0]:
        log.warning(f"subj {subj}: {int(bad.sum())} of {arr.shape[0]} channels flagged bad, check this recording.")
    arr, n_removed, converged = blink_ica_clean(interpolate_bad(arr, bad), CLEAN_FS)
    log.info(f"subj {subj}: {len(codes)} songs, {int(bad.sum())} bad channel(s) interpolated, {n_removed} blink "
             f"component(s) removed, ICA {'converged' if converged else 'DID NOT converge'}")
    out, start = {}, 0
    for c, n in zip(codes, lens):
        seg = arr[:, start:start + n]
        out[c] = seg - np.median(seg, axis=1, keepdims=True)
        start += n
    return out, {"raw_n_bad_channels": int(bad.sum()), "raw_n_ica_removed": n_removed,
                 "raw_ica_converged": converged}, meta


def discover_recordings() -> dict:
    """{subject_num: {session_num: path}} from {subj:02d}_{sess}_raw.mat."""
    recordings = {}
    for p in sorted(NMED_T_ROOT.glob("*_raw.mat")):
        m = re.fullmatch(r"(\d{2})_(\d)_raw\.mat", p.name)
        if m:
            recordings.setdefault(m.group(1), {})[int(m.group(2))] = p
    log.info(f"Found {len(recordings)} subjects with raw recordings (expected {EXPECTED_SUBJECTS}).")
    incomplete = [s for s, sess in recordings.items() if len(sess) < 2]
    if incomplete:
        log.warning(f"Subjects missing one of the two sessions: {incomplete}")
    return recordings


def run_isc_raw(recordings: dict, sink: list) -> tuple:
    """Returns (results {(song, subject): {...}}, channel_rows, meta {(song, subject): {...}}). Subjects are mapped to
    the clean 1 to 20 numbering, so every source merges on (song, subject)."""
    per_song = {c: {} for c in SONG_IDS}
    qcs, meta = {}, {}
    for subj, sessions in recordings.items():
        clean = RAW_TO_CLEAN.get(int(subj))
        if clean is None:
            log.warning(f"subj {subj}: not in RAW_TO_CLEAN, skipping raw pathway.")
            continue
        sid = f"clean_p{clean:02d}"
        try:
            out, qcs[sid], m = process_raw_subject(sessions, subj)
        except Exception as e:
            log.warning(f"subj {subj}: FAILED -- {type(e).__name__}: {e}")
            continue
        meta.update({(c, sid): v for c, v in m.items()})
        for c, a in out.items():
            per_song[c][sid] = a
    results, rows = {}, []
    for c in SONG_IDS:
        res, r = isc_block(per_song.pop(c), "raw_", sink, "raw", c, EDGE_SEC)
        results.update({(c, s): {**v, **qcs[s]} for s, v in res.items()})
        rows.extend({"song_id": c, "pathway": "raw", **d} for d in r)
    return results, rows, meta


# ---------------------------------------------------------------------------
# CLEAN PATHWAY (song{ID}_Imputed.mat, chan x T x participant, variable data{ID})
# ---------------------------------------------------------------------------
def group_spectra(gm: dict) -> tuple:
    """gm {song: (125, T) across participant mean EEG}. Returns (spectra DataFrame, PC1 channel rows). Spectra are the
    unnormalized FFT magnitudes the authors plot. PC1 is the top eigenvector of the summed covariance of all songs,
    the same vector svds returns on the concatenated data."""
    val, vec = np.linalg.eigh(sum(m.astype("float64") @ m.T for m in gm.values()))
    u = vec[:, -1] * np.sign(vec[np.abs(vec[:, -1]).argmax(), -1])
    frames = []
    for sid, m in gm.items():
        k = int(GROUP_MAX_HZ * m.shape[1] / CLEAN_FS) + 1
        frames.append(pd.DataFrame({"song_id": sid, "freq_hz": np.arange(k) * CLEAN_FS / m.shape[1],
                                    "mag_channel_mean": np.abs(np.fft.rfft(m.mean(0)))[:k],
                                    "mag_pc1": np.abs(np.fft.rfft(u @ m))[:k]}))
    rows = [{"pathway": "group_pc1", "subject_id": "group", "channel_index": ch, "pc1_weight": float(u[ch]),
             "pc1_var_frac": float(val[-1] / val.sum())} for ch in range(len(u))]
    return pd.concat(frames, ignore_index=True), rows


def run_isc_imputed(sink: list) -> tuple:
    """Returns (results, channel_rows, gm) where gm is {song: across participant mean EEG} for group_spectra()."""
    results, rows, gm = {}, [], {}
    a = EPOCH_START_SEC * CLEAN_FS
    b = a + EPOCH_LEN_SEC * CLEAN_FS
    for sid in SONG_IDS:
        path = NMED_T_ROOT / f"song{sid}_Imputed.mat"
        if not path.exists():
            log.warning(f"song {sid}: {path.name} not found, skipping.")
            continue
        try:
            raw = load_mat_any_version(path)[f"data{sid}"]
        except Exception as e:
            log.warning(f"song {sid}: FAILED to load -- {type(e).__name__}: {e}")
            continue
        eeg = raw[:, a:b, :].astype("float32")
        del raw
        eeg -= np.median(eeg, axis=1, keepdims=True)
        log.info(f"song {sid}: epoch shape {eeg.shape} (chan x T x participant)")
        m = eeg.mean(axis=2)
        gm[sid] = (m - np.median(m, axis=1, keepdims=True)).astype("float32")
        # Participant order is the clean 1 to N numbering (README), assumed to match the array order.
        se = {f"clean_p{i + 1:02d}": np.ascontiguousarray(eeg[:, :, i]) for i in range(eeg.shape[2])}
        del eeg
        res, r = isc_block(se, "", sink, "imputed", sid, EPOCH_START_SEC)
        rca_res, rca_rows = rca_block(se, sid, sink, EPOCH_START_SEC)
        for s, v in res.items():
            results[(sid, s)] = {**v, **rca_res.get(s, {})}
        rows.extend({"song_id": sid, "pathway": "imputed", **d} for d in r)
        rows.extend(rca_rows)
    return results, rows, gm


# ---------------------------------------------------------------------------
# TAPPING, RATINGS, PARTICIPANT INFO
# ---------------------------------------------------------------------------
def tap_median_tempo(v):
    """Median instantaneous tapping tempo (Hz) over 15 to 32 s of the excerpt, as in NMEDT_SDR_3_tapping.m: 1 / inter
    tap interval placed at the interval midpoints, linearly interpolated every 0.5 s, NaN outside the tapped span."""
    inst = np.interp(np.arange(30, 65) * 0.5, (v[1:] + v[:-1]) / 2, 1 / np.diff(v), left=np.nan, right=np.nan)
    return float(np.nanmedian(inst)) if len(v) > 2 and np.isfinite(inst).any() else None


def extract_tapit() -> dict:
    """TapIt/ holds {raw participant}_{song offset 1 to 10}.txt (tap times in seconds, offset k is song 20 + k) and
    {raw participant}_play_order.txt (song offsets in the order they were played). Play order files that use 0 to 9
    are shifted up to 1 to 10 (checked against allSongOrders in TapIt.mat, 0 mismatches). Returns {(song_id, subject): {tap features, raw tap times, play position}}."""
    taps, orders = {}, {}
    for p in sorted(TAPIT_ROOT.glob("*.txt")):
        m = re.fullmatch(r"(\d+)_(\d+|play_order)", p.stem)
        if not m:
            log.warning(f"TapIt {p.name}: unrecognized name, skipping.")
            continue
        clean = RAW_TO_CLEAN.get(int(m.group(1)))
        s = f"clean_p{clean:02d}" if clean else f"noeeg_p{int(m.group(1)):03d}"   # no EEG for this participant, taps only
        if m.group(2) == "play_order":
            o = [int(x) for x in p.read_text().split()]
            o = [x + 1 for x in o] if o and min(o) == 0 else o
            if sorted(o) != list(range(1, 11)):
                log.warning(f"TapIt {p.name}: play order {o} is not a permutation of 1 to 10, positions may be wrong.")
            orders[s] = o
        elif 1 <= int(m.group(2)) <= 10:
            taps[(s, int(m.group(2)))] = p
        else:
            log.warning(f"TapIt {p.name}: song offset outside 1 to 10, skipping.")
    results = {}
    for (s, off), p in taps.items():
        v = np.array(p.read_text().split(), dtype=float)
        row = {"tap_n_taps": len(v), "tap_times_sec": " ".join(f"{t:.3f}" for t in v)}
        if len(v) >= 2:
            iti = np.diff(v)
            row.update(tap_mean_iti_sec=float(iti.mean()), tap_std_iti_sec=float(iti.std()),
                       tap_cv_iti=float(iti.std() / iti.mean()) if iti.mean() > 0 else None,
                       tap_span_sec=float(v[-1] - v[0]))
        med = tap_median_tempo(v)
        row["tap_median_tempo_hz"] = med
        row["tap_tempo_ratio"] = med / TEMPO_HZ[20 + off] if med and 20 + off in TEMPO_HZ else None
        if off in orders.get(s, []):
            row["tap_play_position"] = orders[s].index(off) + 1
        results[(20 + off, s)] = row
    return results


def extract_behavioral_ratings() -> dict:
    """behavioralRatings.mat (participant, song, [familiarity, enjoyment]). Song axis assumed ordered 21 to 30, which
    check_din_ratings() verifies against the key presses in DIN_1."""
    arr = load_mat_any_version(BEHAVIORAL_RATINGS_PATH)["behavioralRatings"]
    return {(21 + j, f"clean_p{i + 1:02d}"): {"rating_familiarity": float(arr[i, j, 0]),
                                              "rating_enjoyment": float(arr[i, j, 1])}
            for i in range(arr.shape[0]) for j in range(arr.shape[1])}


def check_din_ratings(meta: dict, ratings: dict):
    """Log how often the DIN_1 key presses equal behavioralRatings.mat. Low agreement means the song axis guess is wrong."""
    for din, rat in (("din_rating_familiarity", "rating_familiarity"), ("din_rating_enjoyment", "rating_enjoyment")):
        ok = [float(m[din]) == ratings[k][rat] for k, m in meta.items() if m.get(din) is not None and k in ratings]
        if ok:
            log.info(f"RATING CHECK {rat}: DIN_1 key press equals behavioralRatings.mat in {sum(ok)}/{len(ok)} trials")


def extract_participant_info() -> dict:
    """participantInfo.mat (1, N) struct array. Scalar fields are pulled at runtime, field names are logged."""
    arr = load_mat_any_version(PARTICIPANT_INFO_PATH)["participantInfo"]
    results = {}
    for i in range(arr.shape[1]):
        entry = arr[0, i]
        names = entry.dtype.names
        if i == 0:
            log.info(f"participantInfo fields found: {names}")
        row = {}
        for f in names:
            val = entry[f]
            while hasattr(val, "item") and getattr(val, "size", None) == 1:
                val = val.item()
            if isinstance(val, (int, float, str, np.integer, np.floating)):
                row[f"participant_{f}"] = val
        results[f"clean_p{i + 1:02d}"] = row
    return results


def load_tempo() -> dict:
    """tempoHz.mat holds the 10 song tempos in Hz in song order (median tapping tempo over tempo is about 1 for songs 23 to 30)."""
    try:
        v = np.ravel(load_mat_any_version(TEMPO_PATH)["tempoHz"])
        if len(v) != len(SONG_IDS):
            raise ValueError(f"expected {len(SONG_IDS)} tempos, found {len(v)}")
    except Exception as e:
        log.warning(f"tempoHz.mat: FAILED -- {type(e).__name__}: {e}. Tempo features skipped.")
        return {}
    return {c: float(t) for c, t in zip(SONG_IDS, v)}


# ---------------------------------------------------------------------------
# SURROGATE NULLS (clean pathway, nulls mode) AND ROBUSTNESS PASS (raw pathway, robust mode)
# ---------------------------------------------------------------------------
def null_block(eeg, n_draw, seed=0):
    """Circular shift null for one block. eeg is (chan, T, subject) float32, median centered. Each draw rolls every subject by its
    own lag (a roll keeps the subject's own covariance and destroys the alignment between subjects), then refits the leave one
    out spatial filter and RCA RC1 the way isc_block and rca_block do. The channel screen, the within subject RCA covariance and
    the channel means do not change under a roll, so they are computed once. Returns ({metric: (n_draw, subject)}, {pathway: (n_draw, subject, window)}), the second for the 5 s windowed ISC."""
    C, T, n = eeg.shape
    rng = np.random.default_rng(seed)
    sd = np.median(eeg.std(1), axis=1)
    keep = ~robust_bad(sd, SCREEN_K)
    wk = 1.0 / sd[keep]
    Rs, mu = np.zeros((C, C)), eeg.mean(1, dtype="float64").sum(1)
    for i in range(n):
        x = eeg[:, :, i].astype("float64")
        x -= x.mean(1, keepdims=True)
        Rs += x @ x.T
    kr = np.diag(Rs) > 0
    d, V = np.linalg.eigh(((n - 1) * Rs)[np.ix_(kr, kr)])
    d, V = d[::-1], V[:, ::-1]
    K = int(min(max(RCA_N_COMP, np.searchsorted(np.cumsum(d) / d.sum(), RCA_POWER) + 1), (d > 1e-10 * d[0]).sum()))
    Wp = V[:, :K] / np.sqrt(d[:K])
    buf = np.empty((n, C, T), "float32")
    out = {k: np.empty((n_draw, n)) for k in NULL_METRICS}
    nw = len(range(0, T - WIN_SEC * CLEAN_FS + 1, HOP_SEC * CLEAN_FS))
    win = {"imputed": np.empty((n_draw, n, nw), "float32"), "rca": np.empty((n_draw, n, nw), "float32")}
    for r in range(n_draw):
        lag = rng.permutation(n) * (T // n) + rng.integers(0, max(T // (2 * n), 1), n)   # lags at least T / 2n apart
        for i, l in enumerate(lag):
            buf[i, :, :T - l], buf[i, :, T - l:] = eeg[:, l:, i], eeg[:, :l, i]
        total = buf.sum(0, dtype="float64")
        for i in range(n):
            m = ((total - buf[i]) / (n - 1)).astype("float32")
            mk = m[keep] * wk[:, None]
            g = np.linalg.eigh((mk @ mk.T).astype("float64"))[1][:, -1] * wk
            y, z = g @ buf[i][keep], g @ m[keep]
            out["isc_r_spatial_filter"][r, i] = rowcorr(y, z)
            win["imputed"][r, i] = win_r(y, z)
            out["isc_r_channel_mean"][r, i] = np.nanmean(rowcorr(buf[i], m))
            out["isc_r_naive_mean"][r, i] = rowcorr(buf[i].mean(0), m.mean(0))
        S = total - mu[:, None]
        U = np.linalg.eigh(Wp.T @ (S @ S.T - Rs)[np.ix_(kr, kr)] @ Wp)[1]
        w = np.zeros(C, "float32")
        w[kr] = Wp @ U[:, -1]
        Y = np.stack([w @ buf[i] for i in range(n)])
        out["rca_rc1_isc"][r] = pair_isc(Y)[:, 0]
        win["rca"][r] = pair_isc(Y, windowed=True)
    return out, win


def null_tables(key, res):
    """Long draw rows (group mean per draw) and summary rows (group and subject level quantiles) of one block."""
    draws, summ = [], []
    for k, v in res.items():
        g = np.nanmean(v, axis=1)
        draws.append(pd.DataFrame({**key, "metric": k, "draw": np.arange(len(g)), "group_mean": g}))
        summ.append({**key, "metric": k, "n_draw": len(g), "n_subject": v.shape[1], "null_mean": float(np.nanmean(g)),
                     "null_sd": float(np.nanstd(g, ddof=1)), "group_p95": float(np.nanpercentile(g, 95)),
                     "group_p99": float(np.nanpercentile(g, 99)), "subject_p95": float(np.nanpercentile(v, 95)),
                     "subject_p99": float(np.nanpercentile(v, 99))})
    return draws, summ


def window_null_row(key, win):
    """Null of the 5 s windowed ISC values. Windows are exchangeable under a roll, so draws, subjects and windows pool into one
    null per pathway. Subject quantiles bound a single subject window value, group quantiles bound the mean over subjects."""
    rows = []
    for p, v in win.items():
        g = v.mean(1)
        rows.append({**key, "pathway": p, "n_draw": v.shape[0], "n_window": v.shape[2], "subject_mean": float(v.mean()),
                     "subject_sd": float(v.std()), "subject_p95": float(np.percentile(v, 95)), "subject_p99": float(np.percentile(v, 99)),
                     "group_sd": float(g.std()), "group_p95": float(np.percentile(g, 95)), "group_p99": float(np.percentile(g, 99))})
    return rows


def write_nulls(draws, summ, wsumm, keys, stem):
    """Writes the draw and summary CSVs, then logs how many observed group means clear the null p99 (a sanity check)."""
    if not summ:
        return log.warning("no null blocks computed, nothing written.")
    pd.concat(draws, ignore_index=True).to_csv(OUT_DIR / f"{stem}_isc_null.csv", index=False, float_format="%.5g")
    s = pd.DataFrame(summ)
    s.to_csv(OUT_DIR / f"{stem}_isc_null_summary.csv", index=False, float_format="%.5g")
    pd.DataFrame(wsumm).to_csv(OUT_DIR / f"{stem}_windowed_null_summary.csv", index=False, float_format="%.5g")
    log.info(f"Wrote {len(s)} null summary rows ({len(draws)} metric blocks, {N_SURR} draws each) -> {OUT_DIR}")
    fmp = OUT_DIR / f"{stem}_feature_matrix.csv"
    if fmp.exists():
        o = pd.read_csv(fmp).groupby(keys)[list(NULL_METRICS)].mean().reset_index().melt(id_vars=keys, var_name="metric", value_name="obs")
        for k, g in s.merge(o, on=keys + ["metric"]).groupby("metric"):
            log.info(f"NULL CHECK {k}: observed group mean above null p99 in {int((g.obs > g.group_p99).sum())}/{len(g)} blocks, "
                     f"median observed {g.obs.median():.4f} vs median null p99 {g.group_p99.median():.4f}")


def run_nulls():
    a = EPOCH_START_SEC * CLEAN_FS
    b = a + EPOCH_LEN_SEC * CLEAN_FS
    draws, summ, wsumm = [], [], []
    for sid in SONG_IDS:
        path = NMED_T_ROOT / f"song{sid}_Imputed.mat"
        if not path.exists():
            log.warning(f"song {sid}: {path.name} not found, skipping.")
            continue
        eeg = load_mat_any_version(path, [f"data{sid}"])[f"data{sid}"][:, a:b, :].astype("float32")
        eeg -= np.median(eeg, axis=1, keepdims=True)
        res, win = null_block(eeg, N_SURR, sid)
        dd, ss = null_tables({"song_id": sid}, res)
        draws += dd
        summ += ss
        wsumm += window_null_row({"song_id": sid}, win)
        log.info(f"song {sid}: {N_SURR} surrogate draws done")
    write_nulls(draws, summ, wsumm, ["song_id"], "nmed_t")
    wp = OUT_DIR / "nmed_t_windowed_isc.csv"
    if wp.exists() and wsumm:
        w = pd.read_csv(wp)
        g = w[w.pathway.isin(["imputed", "rca"])].groupby(["pathway", "song_id", "time_sec"]).isc.mean().reset_index()
        for p, x in g.merge(pd.DataFrame(wsumm), on=["pathway", "song_id"]).groupby("pathway"):
            log.info(f"WINDOW NULL CHECK {p}: {(x.isc > x.group_p99).mean():.1%} of group mean windows sit above the null p99 "
                     f"(1% expected under the null)")


def flag_windows(x):
    """1 s windows of one subject (chan, T) above the peak amplitude or the robust log std rule."""
    v = x[:, :x.shape[1] // CLEAN_FS * CLEAN_FS].reshape(x.shape[0], -1, CLEAN_FS)
    ls = np.log(v.std(2).mean(0) + 1e-12)
    mad = 1.4826 * np.median(np.abs(ls - np.median(ls)))
    z = (ls - np.median(ls)) / mad if mad > 0 else np.zeros_like(ls)
    return (np.abs(v).max(axis=(0, 2)) > ROBUST_AMP_UV) | (z > ROBUST_Z)


def run_check():
    """Spot check of three subjects (first, middle, last) against the raw and clean files with separate code, next to the feature
    matrix. Covers the raw DIN onsets and key presses, behavioralRatings, the tap files, participantInfo and, for song 24, the channel
    mean and spatial filter ISC plus the four band powers (mean and median over channels) of the clean pathway and, when robust_cache
    exists, of the raw pathway, recomputed with plain loops, per channel Welch and an SVD. Mismatches are logged as warnings."""
    fm = pd.read_csv(OUT_DIR / "nmed_t_feature_matrix.csv")
    info = pd.read_csv(OUT_DIR / "nmed_t_participant_info.csv").set_index("subject_id")
    rat = load_mat_any_version(BEHAVIORAL_RATINGS_PATH)["behavioralRatings"]
    pinfo = load_mat_any_version(PARTICIPANT_INFO_PATH)["participantInfo"]
    taps = {(int(m[1]), int(m[2])): p for p in TAPIT_ROOT.glob("*.txt") if (m := re.fullmatch(r"(\d+)_(\d+)", p.stem))}
    rec, to_raw, res = discover_recordings(), {v: k for k, v in RAW_TO_CLEAN.items()}, []

    def cmp(what, a, b, tol):
        res.append((what, a, b, bool(a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol)))

    for i in (0, 9, 19):
        s, raw = f"clean_p{i + 1:02d}", to_raw[i + 1]
        for k in ("age", "nYearsTraining"):
            cmp(f"{s} participantInfo {k}", float(np.squeeze(pinfo[0, i][k])), float(info.loc[s, f"participant_{k}"]), 1e-3)
        for path in rec[f"{raw:02d}"].values():
            mat = load_mat_any_version(path, ["DIN_1", "fs"])
            fs, ev = get_fs(mat), parse_din1(mat["DIN_1"])
            starts = sorted((t, c) for c, t in ev if c in SONG_DURATIONS_SEC)
            for (t, c), nxt in zip(starts, [x[0] for x in starts[1:]] + [10 ** 12]):
                r = fm[(fm.song_id == c) & (fm.subject_id == s)].iloc[0]
                click = next((u for k, u in ev if k == 128 and CLICK_MIN_SEC * fs < u - t <= CLICK_MAX_SEC * fs), None)
                cmp(f"{s} song {c} onset sec", (t if click is None else click - fs) / fs, r.raw_onset_sec, 0.06)
                keys = [k for k, u in ev if 1 <= k <= 9 and t + SONG_DURATIONS_SEC[c] * fs < u < nxt][:2]
                for q, name in enumerate(("familiarity", "enjoyment")):
                    cmp(f"{s} song {c} DIN {name} vs behavioralRatings", keys[q] if q < len(keys) else None, rat[i, c - 21, q], 0)
                    cmp(f"{s} song {c} matrix {name} vs behavioralRatings", r[f"rating_{name}"], rat[i, c - 21, q], 0)
                p = taps.get((raw, c - 20))
                if p is not None:
                    v = np.array(p.read_text().split(), dtype=float)
                    cmp(f"{s} song {c} tap count", len(v), r.tap_n_taps, 0)
                    if len(v):
                        w_ = r.tap_times_sec.split()
                        cmp(f"{s} song {c} first plus last tap sec", v[0] + v[-1], float(w_[0]) + float(w_[-1]), 2e-3)
    def ref_isc(x, i, sd, keep):
        m, xi = np.delete(x, i, axis=2).mean(2), x[:, :, i]
        u = np.linalg.svd(m[keep] / sd[keep, None], full_matrices=False)[0][:, 0] / sd[keep]
        return np.mean([np.corrcoef(xi[c], m[c])[0, 1] for c in range(len(xi))]), np.corrcoef(u @ xi[keep], u @ m[keep])[0, 1]

    def ref_bands(xi):
        pw = [welch(c, fs=CLEAN_FS, nperseg=256) for c in xi]
        return {n: [p[(f >= lo) & (f <= hi)].mean() for f, p in pw] for n, (lo, hi) in BANDS.items()}

    def check_pathway(x, ids, picks, prefix):
        sd = np.median(x.std(1), axis=1)
        keep = ~robust_bad(sd, SCREEN_K)
        for i in picks:
            s = f"clean_p{i + 1:02d}"
            j = ids.index(s)
            r = fm[(fm.song_id == 24) & (fm.subject_id == s)].iloc[0]
            ch, sf = ref_isc(x, j, sd, keep)
            cmp(f"{s} song 24 {prefix}channel mean ISC", ch, r[f"{prefix}isc_r_channel_mean"], 1e-4)
            cmp(f"{s} song 24 {prefix}spatial filter ISC", sf, r[f"{prefix}isc_r_spatial_filter"], 1e-4)
            for n, v in ref_bands(x[:, :, j]).items():
                cmp(f"{s} song 24 {prefix}{n} power mean", np.mean(v), r[f"{prefix}{n}_power_mean"], 1e-3)
                cmp(f"{s} song 24 {prefix}{n} power median", np.median(v), r[f"{prefix}{n}_power_median"], 1e-3)

    a = EPOCH_START_SEC * CLEAN_FS
    x = load_mat_any_version(NMED_T_ROOT / "song24_Imputed.mat", ["data24"])["data24"][:, a:a + EPOCH_LEN_SEC * CLEAN_FS, :].astype("float64")
    x -= np.median(x, axis=1, keepdims=True)
    check_pathway(x, [f"clean_p{i + 1:02d}" for i in range(x.shape[2])], (0, 9, 19), "")
    del x
    files = sorted((OUT_DIR / "robust_cache").glob("24_clean_p*.npy"))
    if len(files) < len(RAW_TO_CLEAN):
        log.warning("robust_cache is missing or incomplete, the raw pathway checks are skipped. `robust` rebuilds it, then rerun check.")
    else:
        x = np.stack([np.load(f).astype("float64") for f in files], axis=2)
        check_pathway(x, [f.stem.split("_", 1)[1] for f in files], (0, 9, 19), "raw_")
    for what, a_, b_, ok in res:
        if "ISC" in what or "power mean" in what:
            log.info(f"CHECK {what}: recomputed {a_:.5f} vs matrix {b_:.5f}")
        if not ok:
            log.warning(f"CHECK MISMATCH {what}: raw side {a_} vs matrix {b_}")
    log.info(f"CHECK SUMMARY {sum(r_[3] for r_ in res)}/{len(res)} comparisons agree for clean_p01, clean_p10 and clean_p20")


def masked_isc(ids, X, V):
    """Leave one out ISC with per subject sample masks, same channel screen and filter recipe as isc_block. X is (subject, chan, T)
    float32 and V (subject, T) marks valid samples. The mean of the others at a sample uses only the subjects valid there, and
    a subject is scored on its own valid samples that have at least one valid other. Returns one dict per scored subject."""
    n = len(ids)
    sd = np.median([X[i][:, V[i]].std(1) for i in range(n)], axis=0)
    keep = ~robust_bad(sd, SCREEN_K)
    wk = 1.0 / sd[keep]
    X = X * V[:, None, :]
    cnt = V.sum(0)
    tot = X.sum(0, dtype="float64")
    rows = []
    for i, s in enumerate(ids):
        ok = V[i] & (cnt > 1)
        if ok.sum() < WIN_SEC * CLEAN_FS:
            log.warning(f"{s}: fewer than {WIN_SEC} s of valid samples, not scored.")
            continue
        a = X[i][:, ok]
        m = (tot[:, ok] - a) / (cnt[ok] - 1)
        mk = m[keep] * wk[:, None]
        g = np.linalg.eigh(mk @ mk.T)[1][:, -1] * wk
        rows.append({"subject_id": s, "robust_isc_r_spatial_filter": float(rowcorr(g @ a[keep], g @ m[keep])),
                     "robust_isc_r_channel_mean": float(np.nanmean(rowcorr(a, m))),
                     "robust_isc_r_naive_mean": float(rowcorr(a.mean(0), m.mean(0))),
                     "robust_frac_own_flagged": float(1 - V[i].mean()), "robust_frac_scored": float(ok.mean())})
    return rows


def run_robust():
    """The cleaned raw arrays (about 4 GB) are cached in robust_cache after the first run, so changing ROBUST_AMP_UV or ROBUST_Z
    and rerunning takes minutes. Delete the folder when the check is done."""
    cache = OUT_DIR / "robust_cache"
    cache.mkdir(exist_ok=True)
    for subj, sessions in discover_recordings().items():
        clean = RAW_TO_CLEAN.get(int(subj))
        if clean is None or all((cache / f"{c}_clean_p{clean:02d}.npy").exists() for c in SONG_IDS):
            continue
        try:
            out = process_raw_subject(sessions, subj)[0]
        except Exception as e:
            log.warning(f"subj {subj}: FAILED -- {type(e).__name__}: {e}")
            continue
        for c, x in out.items():
            np.save(cache / f"{c}_clean_p{clean:02d}.npy", x)
    rows = []
    for c in SONG_IDS:
        files = sorted(cache.glob(f"{c}_clean_p*.npy"))
        if len(files) < 3:
            continue
        ids, se = [f.stem.split("_", 1)[1] for f in files], [np.load(f) for f in files]
        n = min(x.shape[1] for x in se) // CLEAN_FS * CLEAN_FS
        X = np.stack([x[:, :n] for x in se])
        V = np.stack([np.repeat(~flag_windows(x[:, :n]), CLEAN_FS) for x in se])
        rows += [{"song_id": c, **r} for r in masked_isc(ids, X, V)]
        log.info(f"song {c}: own flagged windows mean {1 - V.mean():.1%}, max {1 - V.mean(1).min():.1%} per subject")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "nmed_t_robust_isc.csv", index=False, float_format="%.5g")
    fmp = OUT_DIR / "nmed_t_feature_matrix.csv"
    if fmp.exists() and len(df):
        j = df.merge(pd.read_csv(fmp), on=["song_id", "subject_id"])
        for k in ("isc_r_spatial_filter", "isc_r_channel_mean"):
            log.info(f"ROBUSTNESS CHECK {k}: mean raw {j['raw_' + k].mean():.4f} vs after window rejection {j['robust_' + k].mean():.4f}, "
                     f"subject level r={j['raw_' + k].corr(j['robust_' + k]):.3f}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    import importlib.util
    if importlib.util.find_spec("sklearn") is None:
        log.warning("scikit-learn not importable, `pip install scikit-learn` (needed for blink_ica_clean).")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "nulls" in sys.argv[1:]:
        return run_nulls()
    if "robust" in sys.argv[1:]:
        return run_robust()
    if "check" in sys.argv[1:]:
        return run_check()
    TEMPO_HZ.update(load_tempo())
    sw = ManifestWriter(OUT_DIR / "nmed_t_song_info.csv")
    for c, (title, artist) in SONGS.items():
        t = TEMPO_HZ.get(c)
        sw.add({"song_id": c, "song_number": c - 20, "title": title, "artist": artist,
                "duration_sec": SONG_DURATIONS_SEC[c], "tempo_hz": t, "tempo_bpm": t * 60 if t else None})
    sw.write(log)
    recordings = discover_recordings()

    if INSPECT_ONLY:
        for subj, sessions in recordings.items():
            for sess, path in sessions.items():
                tt = trial_table(load_mat_any_version(path, ["DIN_1", "fs"]))
                log.info(f"subj {subj} sess {sess}: songs {sorted(tt)}, clicks {sum(d['click'] for d in tt.values())}/{len(tt)}")
        log.info("INSPECT_ONLY=True, nothing computed or written.")
        return

    sink = []
    imputed, imputed_rows, gm = run_isc_imputed(sink)
    raw, raw_rows, meta = run_isc_raw(recordings, sink)
    taps = extract_tapit()
    try:
        ratings = extract_behavioral_ratings()
    except Exception as e:
        log.warning(f"behavioralRatings.mat: FAILED -- {type(e).__name__}: {e}")
        ratings = {}
    check_din_ratings(meta, ratings)

    sources = (imputed, raw, meta, taps, ratings)
    mw = ManifestWriter(OUT_DIR / "nmed_t_feature_matrix.csv")
    for key in sorted(set().union(*sources)):
        mw.add({"song_id": key[0], "subject_id": key[1], "tempo_hz": TEMPO_HZ.get(key[0]), **{k: v for src in sources for k, v in src.get(key, {}).items()}})
    mw.write(log)

    spectra, pc1_rows = group_spectra(gm) if gm else (None, [])
    if spectra is not None:
        spectra.to_csv(OUT_DIR / "nmed_t_group_spectra.csv", index=False, float_format="%.5g")
        log.info(f"Wrote {len(spectra)} rows -> {OUT_DIR / 'nmed_t_group_spectra.csv'}")
    cw = ManifestWriter(OUT_DIR / "nmed_t_channel_isc.csv")
    for d in imputed_rows + raw_rows + pc1_rows:
        cw.add({**d, **electrode_cols(d["pathway"], d["channel_index"])})
    cw.write(log)

    if sink:
        df = pd.concat([pd.DataFrame({"pathway": p, "song_id": c, "subject_id": s, "time_sec": t, "isc": w})
                        for p, c, s, t, w in sink], ignore_index=True)
        df.to_csv(OUT_DIR / "nmed_t_windowed_isc.csv", index=False, float_format="%.4g")
        log.info(f"Wrote {len(df)} rows -> {OUT_DIR / 'nmed_t_windowed_isc.csv'}")
        log.info("WINDOWED ISC mean by pathway: " + ", ".join(f"{k} {v:.4f}" for k, v in df.groupby("pathway").isc.mean().items()))

    try:
        pw = ManifestWriter(OUT_DIR / "nmed_t_participant_info.csv")
        for s, row in extract_participant_info().items():
            pw.add({"subject_id": s, **row})
        pw.write(log)
    except Exception as e:
        log.warning(f"participantInfo.mat: FAILED -- {type(e).__name__}: {e}")

    fm = pd.DataFrame(mw.rows)
    for col in ("isc_r_spatial_filter", "isc_r_channel_mean", "rca_rc1_isc", "raw_isc_r_spatial_filter", "raw_isc_r_channel_mean", "tempo_snr_x1", "raw_tempo_snr_x1", "tap_tempo_ratio"):
        if col in fm:
            log.info(f"SUMMARY {col}: mean {fm[col].mean():.4f}, positive in {(fm[col] > 0).mean():.0%} of {fm[col].notna().sum()} rows")


if __name__ == "__main__":
    main()
