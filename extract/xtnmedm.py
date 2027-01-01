"""
xtnmedm.py, NMED-M (Naturalistic Music EEG Dataset, Minimalism) extraction pipeline

Role: five musical stimuli, healthy adults, n=30 (S08 stim 25 excluded by the authors). Goal: pull everything usable
for future research out of the raw files so they can be archived or deleted. Built from the NMED-M v1.0.0 README only.

Stimuli (trigger = clean file number)
  21 Original         Reich, Piano Phase (Tilles and Neimann 1987)
  22 Abrupt Change    manipulation of 21
  23 Segment Shuffle  manipulation of 21
  24 Remix            Matt Winn's Piano Phase (D*Note Phased and Konfused Mix), a different recording, NOT a manipulation
  25 Tremolo          manipulation of 21, synthesized from its pitch content
  Manipulations of the original are 22, 23 and 25. Stim 24 is a second original track. All stimuli are 5:05 long, EEG is
  epoched to 300 s (37501 samples at 125 Hz).

Outputs (../processed/nmed/m), floats at 5 significant digits (4 in the series file)
  nmed_m_feature_matrix.csv  one row per stimulus x subject (150). Naive, channel mean and leave one out spatial filter
                             ISC for the clean pathway and the raw pathway (raw_ prefix), RCA ISC (clean), band power,
                             ratings (CleanRatings_All.csv Q1 to Q5), the four in session key presses read from DIN_1,
                             continuous behavior summaries (clean and raw) with the post trial rating, raw pathway QC,
                             trial timing, play position and the DIN log (raw_din_events, "code:seconds" pairs).
  nmed_m_channel_isc.csv     per channel ISC, band power and spatial filter weights with electrode coordinates, plus the
                             RCA group filters and forward models (pathway "rca").
  nmed_m_series.csv          one 20 Hz stimulus time axis: every continuous behavior trace and every sliding window ISC
                             (5 s window, 1 s hop, columns wisc_clean_*, wisc_raw_*, wisc_rca_*, at the window center).
  nmed_m_alignment.csv       one row per trial (149): where the authors' clean epoch sits in the raw recording. offset_ms is the
                             clean epoch start minus the DIN based onset (0 = aligned, resolution one 125 Hz sample), r_best the
                             correlation at the peak, r_at_onset at the DIN based onset, r_other the best r more than 5 samples
                             from the peak (a flat plateau has r_best close to r_other).

Methods
  Clean pathway  CleanEEG_stim##.mat (data## is chan x T x subject), median centered, ISC through a leave one out spatial
                 filter (the filter never sees the subject it scores, channel variance equalized, outlier channels
                 dropped), plus channel mean and naive ISC. Naive ISC sits near noise (dipolar cancellation), use the
                 spatial filter and channel mean versions. RCA is trained per stimulus (dmochow/rca defaults), ISC is the
                 mean pairwise correlation. S08 stim 25 (excluded by the authors) and S11 stim 22 (clean epoch
                 starts one click late) are skipped.
  Raw pathway    Per subject, five trials cut at the audio onset (first 128 click 0.5 to 5 s after the trial trigger,
                 minus 1 s, the trigger is the fallback), median centering, decimation to 125 Hz, 1 to 40 Hz bandpass,
                 2 s trimmed per side, bad channels interpolated from the 4 nearest electrodes, one blink ICA per subject
                 over all trials. S08 stim 25 is left out of this pathway too (timing and DIN log are kept).
                 If a trial has no 128 click at 1 s, a later click (1 s + 60 s per click) sets the onset instead.
  Alignment      Per trial, 16 channels of the clean epoch (1 to 40 Hz, clean time 2 s to 298 s) are slid over the raw trial
                 region, 130 s either side of the DIN based onset (normalized cross correlation by FFT). Documents the clean
                 time axis once the raws are archived. Reference run: 147 of 149 trials within one sample, S11 stim 22 at
                 +59997 ms (why it is left out of the clean pathway), S02 stim 25 a flat plateau at -84 ms (left in).
  Key presses    Four ratings follow each trial in the EEG session (DIN_1 codes 1 to 9). They equal Q1 to Q4 of
                 CleanRatings_All.csv (checked on S01). Q5 (engaging) comes after the continuous behavior trial. The README's
                 "familiarity then enjoyment" line is carried over from other NMED sets and does not apply here.
  CB             CleanCB_All.mat holds 6000 samples (300 s, the EEG epoch), the raw traces run about 6100 (305 s). Clean
                 summaries cover the first 6000, raw summaries the full trial. The log prints the clean vs raw agreement.

Log checks. ALIGNMENT CHECK, RATING CHECK (key presses and post trial ratings vs the CSV), CB CHECK, WINDOWED ISC (clean vs raw courses),
and ORIGINAL VS lines (paired t test, two sided, Cohen's dz) for every other stimulus.

Surrogate nulls (nulls mode, clean pathway only)
  Per stimulus (5 blocks), N_SURR draws (default 500). Each draw rolls every subject by their own lag, refits the leave one out
  spatial filter and RCA RC1 on the rolled data, and scores the same four ISC metrics as the feature matrix. The same subjects as
  the clean pathway enter (EXCLUDE_CLEAN and NaN trials left out). Writes nmed_m_isc_null.csv (group mean per draw) and
  nmed_m_isc_null_summary.csv (null mean, sd, group and subject p95 and p99). Piano Phase is a steady, repetitive piece, so
  lags near a beat or bar multiple keep some alignment and raise the null a little. The test stays conservative.
  nmed_m_windowed_null_summary.csv holds the null of the 5 s windowed ISC values (pathways clean and rca), subject level and
  group mean quantiles pooled over draws, subjects and windows, which are exchangeable under a roll.

Usage: python3 xtnmedm.py          full run
       python3 xtnmedm.py nulls    surrogate nulls only, optional draw count, for example `nulls 200`
       python3 xtnmedm.py check    spot check of S01, S11 and S30 against the raw DIN logs, CleanRatings and CleanEEG_stim24, needs the feature matrix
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
from scipy.signal import butter, correlate, resample_poly, sosfiltfilt, welch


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


log = get_logger("xtnmed_m")

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
NMED_M_ROOT = Path("../data/nmed/m")
RAW_CB_ROOT = NMED_M_ROOT / "RawCB_All"
RATINGS_PATH = NMED_M_ROOT / "CleanRatings_All.csv"
CLEAN_CB_PATH = NMED_M_ROOT / "CleanCB_All.mat"
OUT_DIR = Path("../processed/nmed/m")
EXPECTED_SUBJECTS = 30
INSPECT_ONLY = False   # True: only parse DIN_1 and report trials, clicks and key presses per raw file

STIMS = {21: "original", 22: "abrupt_change", 23: "segment_shuffle", 24: "remix", 25: "tremolo"}   # README order
QNAMES = ["pleasant", "musical", "well_ordered", "interesting"]   # the four key presses after each EEG trial
# (stim, subject) trials left out of an EEG pathway. S08 stim 25: excluded by the authors (> 30 bad electrodes), the
# clean file still holds real data for it (the README says NaN). S11 stim 22: the DIN log has no first click, the
# authors' clean epoch starts one click late (alignment sweep: +59997 ms), so only the raw pathway keeps it, with the
# onset taken from the second click (1 s + 60 s into the audio).
EXCLUDE_RAW = {(25, "S08")}
EXCLUDE_CLEAN = {(25, "S08"), (22, "S11")}
RAW_FS, CLEAN_FS, CB_FS = 1000, 125, 20
DECIM = RAW_FS // CLEAN_FS       # 8
N_EEG_CH = 128                   # raw X carries a 129th all zero vertex row
EPOCH_SEC = 300                  # EEG epoch length per trial (stimuli are 305 s)

BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
ICA_COMPONENTS, ICA_MAX_ITER, ICA_TOL = 40, 500, 1e-4
BAD_CH_MAD_K = 3.5               # per subject bad channel threshold (robust z of log std)
SCREEN_K = 3.0                   # group level channel screen before the spatial filter
N_INTERP_NEIGHBORS = 4
EDGE_SEC = 2                     # trimmed from each end of every raw segment after filtering
ISC_SANITY_MAX = 0.1             # mean channel ISC above this means a shared artifact, not neural signal
WIN_SEC, HOP_SEC = 5, 1          # sliding window ISC
CLICK_MIN_SEC, CLICK_MAX_SEC = 0.5, 5
RCA_POWER, RCA_N_COMP = 0.6, 3   # dmochow/rca defaults
ALIGN_CH, ALIGN_W = list(range(0, 124, 8)), 130   # alignment check, 16 channels, search +-130 s around the DIN based onset
ALIGN_E = EDGE_SEC * CLEAN_FS
ALIGN_NT = EPOCH_SEC * CLEAN_FS - 2 * ALIGN_E     # template length, clean time 2 s to 298 s

N_SURR = int(next((a for a in sys.argv[1:] if a.isdigit()), 500))   # surrogate draws per stimulus
NULL_METRICS = ("isc_r_spatial_filter", "isc_r_channel_mean", "isc_r_naive_mean", "rca_rc1_isc")

# Electrode coordinates from the Hydrocel_GSN_128_1_0.sfp shipped with NMED-T (same 128 channel net), used for frontal
# blink scoring, nearest neighbor interpolation and the coordinate columns. Cz is the vertex reference.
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
CZ = (0.0, 0.0, 10.1588)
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


def win_r(y, z):
    """Sliding window Pearson r between two 1D traces at CLEAN_FS."""
    w, h = WIN_SEC * CLEAN_FS, HOP_SEC * CLEAN_FS
    return rowcorr(sliding_window_view(y, w)[::h], sliding_window_view(z, w)[::h])


def pair_isc(Y, windowed: bool = False):
    """Y (N subjects, T). Mean pairwise Pearson r of each subject against all others over the whole trace (N, 1) or per
    sliding window (N, n_windows). Unit norm traces make the sum over the others one dot product with the group sum
    minus the subject's own unit self term."""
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


def band_power_by_channel(eeg) -> dict:
    f, p = welch(eeg, fs=CLEAN_FS, nperseg=min(256, eeg.shape[1]), axis=-1)
    return {name: p[:, (f >= lo) & (f <= hi)].mean(1) for name, (lo, hi) in BANDS.items()}


def electrode_cols(pathway: str, ch: int) -> dict:
    """Clean channels 0 to 123 are E1 to E124, channel 124 is Cz. Raw channels are E1 to E128."""
    name, (x, y, z) = ("Cz", CZ) if pathway != "raw" and ch == 124 else (f"E{ch + 1}", COORDS[ch])
    return {"electrode": name, "x": float(x), "y": float(y), "z": float(z)}


def isc_block(subject_eeg: dict, prefix: str, sink: dict, tag: str, t0: float = 0.0):
    """Returns (results {subject: {field: value}}, channel_rows). Spatial filter for subject i: PC1 of the mean of the
    OTHER subjects after dropping outlier channels and equalizing channel variance. Subject i and the others' mean go
    through that same filter, so nothing about subject i shaped it. Windowed ISC (same filter) goes to
    sink["wisc_{tag}_{subject}"], indexed by the 20 Hz series row of the window center (`t0` is the onset offset)."""
    ids, n = list(subject_eeg), len(subject_eeg)
    if n < 3:
        log.warning(f"{tag}: ISC block needs at least 3 subjects, got {n}, skipping.")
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
        log.info(f"{tag}: spatial filter dropped {int(drop.sum())} outlier channel(s): {np.flatnonzero(drop).tolist()}")

    results, channel_rows = {}, []
    for i, s in enumerate(ids):
        m = ((total - arrs[i]) / (n - 1)).astype(np.float32)
        mk = m[keep] * wk[:, None]
        g = np.linalg.eigh((mk @ mk.T).astype(np.float64))[1][:, -1] * wk
        pc = rowcorr(arrs[i], m)
        y, z = g @ arrs[i][keep], g @ m[keep]
        w = win_r(y, z)
        rows = np.rint((t0 + np.arange(len(w)) * HOP_SEC + WIN_SEC / 2) * CB_FS).astype(int)
        sink[f"wisc_{tag}_{s}"] = pd.Series(w.astype("float32"), index=rows)
        bp = band_power_by_channel(arrs[i])
        row = {f"{prefix}isc_r_naive_mean": finite_or_none(rowcorr(arrs[i].mean(0), m.mean(0))),
               f"{prefix}isc_r_spatial_filter": finite_or_none(rowcorr(y, z)),
               f"{prefix}isc_r_channel_mean": finite_or_none(np.nanmean(pc))}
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
        log.warning(f"{tag}: mean channel ISC {np.mean(vals):.3f} is implausibly high for EEG "
                    f"(typical 0.01 to 0.05). Suspect a shared non neural artifact, do not trust this block.")
    return results, channel_rows


def rca_block(subject_eeg: dict, code: int, sink: dict):
    """Reliable components analysis (Dmochowski et al. 2014, corrca form) trained on one stimulus. Within subject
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
    rows = np.rint((np.arange(win.shape[1]) * HOP_SEC + WIN_SEC / 2) * CB_FS).astype(int)
    results = {}
    for i, sid in enumerate(ids):
        results[sid] = {"rca_k": K, **{f"rca_rc{c + 1}_isc": float(isc[c][i]) for c in range(RCA_N_COMP)},
                        **{f"rca_rc{c + 1}_coeff": float(ev[order][c]) for c in range(RCA_N_COMP)}}
        sink[f"wisc_rca_{code}_{sid}"] = pd.Series(win[i].astype("float32"), index=rows)
    log.info(f"stim {code}: RCA kept {K} PCA dims, coefficients {np.round(ev[order], 4).tolist()}, "
             f"RC1 mean pairwise ISC {np.mean(isc[0]):.4f}")
    group = [{"stim_id": code, "pathway": "rca", "subject_id": "group", "channel_index": ch,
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
# DIN_1 PARSING (4 x N cell array: row 0 label, row 1 sample, row 3 repeats row 1)
# ---------------------------------------------------------------------------
def parse_din1(din1_raw):
    """Row 0 is a 4 character label ("DIN" left truncated as the code grows: DIN1, DI10, D128), the trigger code is its
    trailing digits. Row 1 is the sample index. Returns [(code, sample)] sorted by time."""
    events = []
    for col in range(din1_raw.shape[1]):
        label, t = (x.item() if hasattr(x, "item") else x for x in (din1_raw[0, col], din1_raw[1, col]))
        m = re.search(r"(\d+)$", str(label))
        if m:
            events.append((int(m.group(1)), int(t)))
    return sorted(events, key=lambda e: e[1])


def get_fs(mat: dict) -> int:
    return int(np.squeeze(mat.get("fs", RAW_FS)))


def trial_table(mat: dict, subj: str = "") -> dict:
    """{stim: {trigger, onset, click, pos, events}}, times in samples at the raw rate. Onset follows the README: first
    128 click after the trial trigger minus 1 s (clicks sit 1 s into the audio, then every 60 s, so a missing first click
    falls back to the next one), else the trigger. `pos` is the play position (1 to 5). `events` holds every (code, sample) from that trigger up to the next
    trial trigger (earlier events join the first trial)."""
    fs = get_fs(mat)
    ev = parse_din1(mat["DIN_1"])
    starts = sorted((t, c) for c, t in ev if c in STIMS)
    if not starts:
        return {}
    times, conds, table = [t for t, _ in starts], [c for _, c in starts], {}
    for pos, (t, c) in enumerate(starts, 1):
        click, lead = None, fs
        u = next((u for k, u in ev if k == 128 and u - t > CLICK_MIN_SEC * fs), None)   # first click after the trigger
        if u is not None:
            k = round(((u - t) / fs - 1) / 60)   # clicks sit at 1 s + 60 s * k into the audio, k=0 is the usual case
            if 0 <= (u - t) / fs - 1 - 60 * k <= CLICK_MAX_SEC:
                click, lead = u, fs + 60 * k * fs
                if k:
                    log.warning(f"subj {subj} stim {c}: first {k} click(s) missing, onset taken from click {k + 1}.")
        if click is None:
            log.warning(f"subj {subj} stim {c}: no usable 128 click after the trigger, using the trigger as onset.")
        table[c] = {"trigger": t, "onset": t if click is None else click - lead, "click": click is not None,
                    "pos": pos, "events": []}
    if len(table) != len(starts) or len(starts) != len(STIMS):
        log.warning(f"subj {subj}: {len(starts)} trial triggers for {len(table)} distinct stimuli "
                    f"(expected {len(STIMS)}), check the DIN log.")
    for c, t in ev:
        table[conds[max(bisect.bisect_right(times, t) - 1, 0)]]["events"].append((c, t))
    return table


def trial_meta(d: dict, fs: int) -> dict:
    """Timing, play position, DIN log and the four key presses (codes 1 to 9, in order) of one trial."""
    rates = [k for k, _ in d["events"] if 1 <= k <= 9]
    if len(rates) != len(QNAMES):
        log.warning(f"trial at {d['trigger'] / fs:.1f}s has {len(rates)} key presses, expected {len(QNAMES)}.")
    rates = (rates + [None] * len(QNAMES))[:len(QNAMES)]
    return {"raw_trigger_sec": d["trigger"] / fs, "raw_onset_sec": d["onset"] / fs,
            "raw_click_lag_sec": (d["onset"] - d["trigger"]) / fs if d["click"] else None,
            "raw_play_position": d["pos"],
            "raw_din_events": " ".join(f"{k}:{t / fs:.3f}" for k, t in d["events"]),
            **{f"din_{q}": r for q, r in zip(QNAMES, rates)}}


def process_raw_subject(mat: dict, tt: dict, subj: str):
    """Trials -> 125 Hz, bandpassed segments -> one bad channel pass and one blink ICA over all trials together ->
    per segment median centering. Returns ({stim: (128, T) float32}, qc dict)."""
    fs, X, n = get_fs(mat), mat["X"][:N_EEG_CH], EPOCH_SEC * get_fs(mat)
    segs = {}
    for c, d in tt.items():
        o = d["onset"]
        if (c, subj) in EXCLUDE_RAW:
            log.info(f"subj {subj} stim {c}: excluded from the raw pathway (excluded by the authors).")
        elif o < 0 or o + n > X.shape[1]:
            log.warning(f"subj {subj} stim {c}: segment runs past the recording, skipping.")
        else:
            segs[c] = prep_raw_segment(X[:, o:o + n])
    if not segs:
        raise ValueError("no usable trial segments")
    codes = sorted(segs)
    lens = [segs[c].shape[1] for c in codes]
    arr = np.concatenate([segs.pop(c) for c in codes], axis=1)
    bad = robust_bad(arr.std(1), BAD_CH_MAD_K)
    if bad.sum() > 0.2 * arr.shape[0]:
        log.warning(f"subj {subj}: {int(bad.sum())} of {arr.shape[0]} channels flagged bad, check this recording.")
    arr, n_removed, converged = blink_ica_clean(interpolate_bad(arr, bad), CLEAN_FS)
    log.info(f"subj {subj}: {len(codes)} trials, {int(bad.sum())} bad channel(s) interpolated, {n_removed} blink "
             f"component(s) removed, ICA {'converged' if converged else 'DID NOT converge'}")
    out, start = {}, 0
    for c, ln in zip(codes, lens):
        seg = arr[:, start:start + ln]
        out[c] = seg - np.median(seg, axis=1, keepdims=True)
        start += ln
    return out, {"raw_n_bad_channels": int(bad.sum()), "raw_n_ica_removed": n_removed, "raw_ica_converged": converged}


def discover_raw_recordings() -> dict:
    recordings = {}
    for p in sorted(NMED_M_ROOT.glob("RawEEG_S*.mat")):
        m = re.fullmatch(r"RawEEG_(S\d{2})\.mat", p.name)
        if m:
            recordings[m.group(1)] = p
    log.info(f"Found {len(recordings)} raw recordings (expected {EXPECTED_SUBJECTS}).")
    return recordings


def ncc(R, T):
    """Normalized cross correlation of template T at every valid shift of R."""
    num = correlate(R, T, mode="valid", method="fft")
    c = np.r_[0, np.cumsum(R.astype("float64") ** 2)]
    return num / np.sqrt((c[len(T):] - c[:-len(T)]) * (T.astype("float64") ** 2).sum())


def align_trials(mat: dict, tt: dict, subj: str, tp: dict) -> list:
    """Where does the authors' clean epoch sit in the raw recording? Per trial, the clean template (16 channels, 1 to 40 Hz,
    clean time 2 s to 298 s) is slid over the raw region ALIGN_W s either side of the DIN based onset. offset_ms is the clean
    epoch start minus that onset (resolution one 125 Hz sample), r_other the best r more than 5 samples from the peak."""
    fs, X, rows = get_fs(mat), mat["X"], []
    for code, d in tt.items():
        if (code, subj) in EXCLUDE_RAW or (code, subj) not in tp:
            continue
        o = d["onset"]
        s0, s1 = max(o - ALIGN_W * fs, 0), min(o + (EPOCH_SEC + ALIGN_W) * fs, X.shape[1])
        R = prep_raw_segment(X[ALIGN_CH, s0:s1])
        c = np.mean([ncc(R[k], tp[code, subj][k]) for k in range(len(ALIGN_CH))], axis=0)
        j, rest = int(c.argmax()), np.ones(len(c), bool)
        rest[max(j - 5, 0):j + 6] = False
        rows.append({"subject_id": subj, "stim_id": code, "offset_ms": s0 + j * DECIM - o, "r_best": c[j],
                     "r_at_onset": c[int(round((o - s0) / DECIM))], "r_other": c[rest].max()})
    return rows


def run_isc_raw(recordings: dict, sink: dict, tp: dict) -> tuple:
    """Returns (results {(stim, subject): {...}}, channel_rows, meta {(stim, subject): trial meta}, alignment rows).
    Meta covers every trial, including excluded ones."""
    per_stim = {c: {} for c in STIMS}
    qcs, meta, align = {}, {}, []
    for subj, path in recordings.items():
        try:
            mat = load_mat_any_version(path)
            tt = trial_table(mat, subj)
            meta.update({(c, subj): trial_meta(d, get_fs(mat)) for c, d in tt.items()})
            out, qcs[subj] = process_raw_subject(mat, tt, subj)
        except Exception as e:
            log.warning(f"subj {subj}: FAILED -- {type(e).__name__}: {e}")
            continue
        try:
            align.extend(align_trials(mat, tt, subj, tp))
        except Exception as e:
            log.warning(f"subj {subj}: alignment check FAILED -- {type(e).__name__}: {e}")
        del mat
        for c, a in out.items():
            per_stim[c][subj] = a
    results, rows = {}, []
    for c in STIMS:
        res, r = isc_block(per_stim.pop(c), "raw_", sink, f"raw_{c}", EDGE_SEC)
        results.update({(c, s): {**v, **qcs[s]} for s, v in res.items()})
        rows.extend({"stim_id": c, "pathway": "raw", **d} for d in r)
    return results, rows, meta, align


# ---------------------------------------------------------------------------
# CLEAN PATHWAY (CleanEEG_stim##.mat, data## is chan x T x subject, subs## the ids)
# ---------------------------------------------------------------------------
def cell_strings(cell) -> list:
    return [str(s.item()) if hasattr(s, "item") else str(s) for s in np.squeeze(cell)]


def run_isc_imputed(sink: dict, tp: dict) -> tuple:
    """Returns (results {(stim, subject): {...}}, channel_rows). Subjects with NaN trials are skipped. Fills `tp` with the
    alignment templates of every trial that has data, including the ones left out of ISC."""
    results, rows = {}, []
    for code in STIMS:
        path = NMED_M_ROOT / f"CleanEEG_stim{code}.mat"
        if not path.exists():
            log.warning(f"stim {code}: {path.name} not found, skipping.")
            continue
        try:
            mat = load_mat_any_version(path)
            raw, subs = mat.pop(f"data{code}"), cell_strings(mat[f"subs{code}"])
        except Exception as e:
            log.warning(f"stim {code}: FAILED to load -- {type(e).__name__}: {e}")
            continue
        del mat
        log.info(f"stim {code} ({STIMS[code]}): shape {raw.shape} (chan x T x subject), {len(subs)} subjects")
        se = {}
        for i, s in enumerate(subs):
            x = raw[:, :, i]
            nan = np.isnan(x).any()
            if not nan:
                tp[code, s] = sosfiltfilt(_BANDPASS, x[ALIGN_CH].astype("float32"), axis=1)[:, ALIGN_E:ALIGN_E + ALIGN_NT]
            if (code, s) in EXCLUDE_CLEAN or nan:
                log.info(f"stim {code} {s}: excluded from the clean pathway (see EXCLUDE_CLEAN, or NaN).")
                continue
            x = x.astype("float32")
            x -= np.median(x, axis=1, keepdims=True)
            se[s] = x
        del raw
        res, r = isc_block(se, "", sink, f"clean_{code}")
        rca_res, rca_rows = rca_block(se, code, sink)
        results.update({(code, s): {**v, **rca_res.get(s, {})} for s, v in res.items()})
        rows.extend({"stim_id": code, "pathway": "imputed", **d} for d in r)
        rows.extend(rca_rows)
    return results, rows


# ---------------------------------------------------------------------------
# RATINGS AND CONTINUOUS BEHAVIOR (CB)
# ---------------------------------------------------------------------------
def extract_ratings() -> dict:
    """CleanRatings_All.csv: subID, stimNum, Q1_pleasant to Q5_engaging (1 to 9). Returns {(stim, subject): {...}}."""
    df = pd.read_csv(RATINGS_PATH)
    df.columns = [re.sub(r"^Q\d_", "rating_", c) for c in df.columns]
    return {(int(r.pop("stimNum")), r.pop("subID")): {k: float(v) for k, v in r.items()}
            for r in df.to_dict("records")}


def cb_summary(tr) -> dict:
    d = np.diff(tr)
    return {"mean": float(tr.mean()), "std": float(tr.std()), "max": float(tr.max()), "min": float(tr.min()),
            "mean_abs_change": float(np.abs(d).mean()) if len(d) else None}


def extract_cb_raw(sink: dict) -> tuple:
    """RawCB_S##.mat: positions is a (2 x 5) cell array. Row 1, per trial: a cell holding the trigger (21 to 25) then the
    0 to 100 response samples. Row 2, per trial: the rating that followed (Q5, engaging). Returns (results, traces)."""
    results, traces = {}, {}
    for p in sorted(RAW_CB_ROOT.glob("RawCB_S*.mat")):
        subj = re.fullmatch(r"RawCB_(S\d{2})\.mat", p.name)
        if not subj:
            continue
        subj = subj.group(1)
        try:
            pos = np.atleast_2d(load_mat_any_version(p)["positions"])
        except Exception as e:
            log.warning(f"subj {subj}: FAILED to load RawCB -- {type(e).__name__}: {e}")
            continue
        for j in range(pos.shape[1]):
            trial = np.atleast_1d(np.squeeze(pos[0, j]))
            code = int(np.squeeze(trial[0]))
            if code not in STIMS or len(trial) < 2:
                continue
            v = np.array([float(np.squeeze(x)) for x in trial[1:]], dtype="float32")
            traces[(code, subj)] = v
            sink[f"cb_raw_{code}_{subj}"] = pd.Series(v)
            results[(code, subj)] = {"raw_cb_n_samples": len(v), "raw_cb_post_rating": float(np.squeeze(pos[1, j])),
                                     **{f"raw_cb_{k}": x for k, x in cb_summary(v.astype(float)).items()}}
    log.info(f"Read {len(results)} raw CB trials (expected {EXPECTED_SUBJECTS * len(STIMS)}).")
    return results, traces


def extract_cb_clean(traces: dict, sink: dict) -> dict:
    """CleanCB_All.mat: ALLCB (time x subject x stimulus in 21 to 25 order, zero padded or trimmed to one length),
    ALLRATINGS (subject x stimulus), subIDs. Each trace is cut to its raw trial length first, so padding never reaches
    the summaries."""
    mat = load_mat_any_version(CLEAN_CB_PATH)
    cb, post, subs = mat["ALLCB"], mat["ALLRATINGS"], cell_strings(mat["subIDs"])
    results, rs = {}, []
    for k, code in enumerate(STIMS):
        for i, s in enumerate(subs):
            raw = traces.get((code, s))
            tr = cb[:len(raw) if raw is not None else None, i, k].astype(float)
            if raw is not None and len(tr) > 1 and tr.std() > 0 and raw[:len(tr)].std() > 0:
                rs.append(np.corrcoef(tr, raw[:len(tr)])[0, 1])
            results[(code, s)] = {"cb_n_samples": len(tr), "cb_post_rating": float(post[i, k]),
                                  **{f"cb_{n}": x for n, x in cb_summary(tr).items()}}
            sink[f"cb_clean_{code}_{s}"] = pd.Series(tr.astype("float32"))
    if rs:
        log.info(f"CB CHECK clean vs raw over the raw trial length: median r={np.median(rs):.4f}, "
                 f"min r={np.min(rs):.4f}, {int(np.sum(np.array(rs) < 0.99))}/{len(rs)} trials below 0.99")
    return results


# ---------------------------------------------------------------------------
# CHECKS AND COMPARISONS (informational, no pass or fail)
# ---------------------------------------------------------------------------
def group_mean(sink: dict, prefix: str):
    return pd.DataFrame({k: v for k, v in sink.items() if k.startswith(prefix)}).mean(axis=1)


def window_check(sink: dict):
    """Informational. Per stimulus: how closely the group mean windowed ISC courses of the clean and raw pathways follow
    each other. Agreement rises with ISC (low ISC courses are noise limited), so a low r alone is not a misalignment."""
    for code in STIMS:
        a, b = (group_mean(sink, f"wisc_{p}_{code}_").dropna() for p in ("clean", "raw"))
        j = a.index.intersection(b.index)
        if len(j) > 10:
            log.info(f"WINDOWED ISC stim {code}: mean clean={a.mean():.4f} raw={b.mean():.4f}, "
                     f"course r(clean, raw)={np.corrcoef(a[j], b[j])[0, 1]:.3f} over {len(j)} windows")


def check_ratings(fm: pd.DataFrame):
    pairs = [(f"din_{q}", f"rating_{q}") for q in QNAMES] + [(d, "rating_engaging") for d in ("cb_post_rating", "raw_cb_post_rating")]
    for a, b in pairs:
        if a in fm and b in fm and len(fm[[a, b]].dropna()):
            k = fm[[a, b]].dropna()
            log.info(f"RATING CHECK {a} vs {b}: equal in {int((k[a] == k[b]).sum())}/{len(k)} trials")


def compare_to_original(results: dict, field: str):
    """Paired t test (two sided) and Cohen's dz, original (21) against every other stimulus. Stim 24 is a different
    recording, not a manipulation."""
    from scipy import stats

    def by(code):
        return {s: r[field] for (c, s), r in results.items() if c == code and r.get(field) is not None}

    o = by(21)
    for code in STIMS:
        b = by(code)
        common = sorted(set(o) & set(b)) if code != 21 else []
        if len(common) < 3:
            continue
        x, y = np.array([o[s] for s in common]), np.array([b[s] for s in common])
        d = x - y
        t, p = stats.ttest_rel(x, y)
        log.info(f"ORIGINAL VS {STIMS[code]} (stim {code}) {field}: n={len(common)} original={x.mean():.4f} "
                 f"other={y.mean():.4f} t={t:.2f} p={p:.3g} dz={d.mean() / d.std(ddof=1):.2f}")


# ---------------------------------------------------------------------------
# SURROGATE NULLS (clean pathway, nulls mode)
# ---------------------------------------------------------------------------
def run_check():
    """Spot check of three subjects (S01, S11, S30) against the raw DIN logs, CleanRatings_All.csv and CleanEEG_stim24.mat with
    separate code, next to the feature matrix. S11 is in because stim 22 has no first click for it (onset from the second click).
    Covers per trial trigger, onset, play position, the four DIN key presses and all five ratings, the empty cells that
    EXCLUDE_CLEAN and EXCLUDE_RAW promise, and for stim 24 the channel mean and spatial filter ISC plus four band powers (mean and
    median over channels) of the clean pathway. The raw pathway ISC is not rechecked, that needs the blink ICA of every subject.
    Mismatches are logged as warnings."""
    fm = pd.read_csv(OUT_DIR / "nmed_m_feature_matrix.csv")
    rt = pd.read_csv(RATINGS_PATH)
    rt.columns = [re.sub(r"^Q\d_", "rating_", c) for c in rt.columns]
    rt = rt.set_index(["stimNum", "subID"])
    picks, res = ("S01", "S11", "S30"), []

    def cmp(what, a, b, tol):
        res.append((what, a, b, bool(a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol)))

    def row(c, s):
        return fm[(fm.stim_id == c) & (fm.subject_id == s)].iloc[0]

    for s in picks:
        mat = load_mat_any_version(NMED_M_ROOT / f"RawEEG_{s}.mat", ["DIN_1", "fs"])
        fs, ev = get_fs(mat), parse_din1(mat["DIN_1"])
        starts = sorted((t, c) for c, t in ev if c in STIMS)
        for pos, (t, c) in enumerate(starts, 1):
            nxt, r = (starts[pos][0] if pos < len(starts) else float("inf")), row(c, s)
            clicks = [u for k, u in ev if k == 128 and u - t > CLICK_MIN_SEC * fs]
            on = t
            if clicks:
                k = round(((clicks[0] - t) / fs - 1) / 60)
                if 0 <= (clicks[0] - t) / fs - 1 - 60 * k <= CLICK_MAX_SEC:
                    on = clicks[0] - (1 + 60 * k) * fs
            cmp(f"{s} stim {c} trigger sec", t / fs, r.raw_trigger_sec, 6e-5 * t / fs + 1e-6)   # the CSV keeps 5 significant digits
            cmp(f"{s} stim {c} onset sec", on / fs, r.raw_onset_sec, 6e-5 * abs(on) / fs + 1e-6)
            cmp(f"{s} stim {c} play position", pos, r.raw_play_position, 0)
            keys = [k for k, u in ev if t <= u < nxt and 1 <= k <= 9][:len(QNAMES)]
            for q, name in enumerate(QNAMES):
                key = keys[q] if q < len(keys) else None
                cmp(f"{s} stim {c} DIN {name} vs matrix", key, r[f"din_{name}"], 0)
                cmp(f"{s} stim {c} DIN {name} vs CleanRatings", key, rt.loc[(c, s), f"rating_{name}"], 0)
            for name in QNAMES + ["engaging"]:
                cmp(f"{s} stim {c} matrix {name} vs CleanRatings", r[f"rating_{name}"], rt.loc[(c, s), f"rating_{name}"], 0)
    for c, s, col, empty in ((22, "S11", "isc_r_spatial_filter", True), (25, "S08", "isc_r_spatial_filter", True),
                             (25, "S08", "raw_isc_r_spatial_filter", True), (22, "S11", "raw_isc_r_spatial_filter", False)):
        res.append((f"stim {c} {s} {col} {'empty' if empty else 'filled'}", None, None, bool(pd.isna(row(c, s)[col]) == empty)))

    code = 24
    mat = load_mat_any_version(NMED_M_ROOT / f"CleanEEG_stim{code}.mat", [f"data{code}", f"subs{code}"])
    raw, subs = mat.pop(f"data{code}"), cell_strings(mat[f"subs{code}"])
    ok = [i for i, s in enumerate(subs) if (code, s) not in EXCLUDE_CLEAN and not np.isnan(raw[:, :, i]).any()]
    ids, x = [subs[i] for i in ok], raw[:, :, ok].astype("float64")
    del raw
    x -= np.median(x, axis=1, keepdims=True)
    sd = np.median(x.std(1), axis=1)
    keep = ~robust_bad(sd, SCREEN_K)
    for s in picks:
        j = ids.index(s)
        m, xi = np.delete(x, j, axis=2).mean(2), x[:, :, j]
        u = np.linalg.svd(m[keep] / sd[keep, None], full_matrices=False)[0][:, 0] / sd[keep]
        r = row(code, s)
        cmp(f"{s} stim {code} channel mean ISC", np.mean([np.corrcoef(xi[c], m[c])[0, 1] for c in range(len(xi))]), r.isc_r_channel_mean, 1e-4)
        cmp(f"{s} stim {code} spatial filter ISC", np.corrcoef(u @ xi[keep], u @ m[keep])[0, 1], r.isc_r_spatial_filter, 1e-4)
        pw = [welch(c, fs=CLEAN_FS, nperseg=256) for c in xi]
        for n, (lo, hi) in BANDS.items():
            v = [p[(f >= lo) & (f <= hi)].mean() for f, p in pw]
            cmp(f"{s} stim {code} {n} power mean", np.mean(v), r[f"{n}_power_mean"], 1e-3)
            cmp(f"{s} stim {code} {n} power median", np.median(v), r[f"{n}_power_median"], 1e-3)
    for what, a_, b_, ok_ in res:
        if "ISC" in what or "power mean" in what:
            log.info(f"CHECK {what}: recomputed {a_:.5f} vs matrix {b_:.5f}")
        if not ok_:
            log.warning(f"CHECK MISMATCH {what}: file side {a_} vs matrix {b_}")
    log.info(f"CHECK SUMMARY {sum(r_[3] for r_ in res)}/{len(res)} comparisons agree for {', '.join(picks)}")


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
    win = {"clean": np.empty((n_draw, n, nw), "float32"), "rca": np.empty((n_draw, n, nw), "float32")}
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
            win["clean"][r, i] = win_r(y, z)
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
    draws, summ, wsumm = [], [], []
    for code in STIMS:
        path = NMED_M_ROOT / f"CleanEEG_stim{code}.mat"
        if not path.exists():
            log.warning(f"stim {code}: {path.name} not found, skipping.")
            continue
        mat = load_mat_any_version(path, [f"data{code}", f"subs{code}"])
        raw, subs = mat.pop(f"data{code}"), cell_strings(mat[f"subs{code}"])
        ok = [i for i, s in enumerate(subs) if (code, s) not in EXCLUDE_CLEAN and not np.isnan(raw[:, :, i]).any()]
        eeg = raw[:, :, ok].astype("float32")
        del raw
        eeg -= np.median(eeg, axis=1, keepdims=True)
        res, win = null_block(eeg, N_SURR, code)
        key = {"stim_id": code, "condition": STIMS[code]}
        dd, ss = null_tables(key, res)
        draws += dd
        summ += ss
        wsumm += window_null_row(key, win)
        log.info(f"stim {code} ({STIMS[code]}): {eeg.shape[2]} subjects, {N_SURR} surrogate draws done")
    write_nulls(draws, summ, wsumm, ["stim_id"], "nmed_m")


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
    if "check" in sys.argv[1:]:
        return run_check()
    recordings = discover_raw_recordings()

    if INSPECT_ONLY:
        for subj, path in recordings.items():
            mat = load_mat_any_version(path, ["DIN_1", "fs"])
            tt = trial_table(mat, subj)
            log.info(f"subj {subj}: play order {[c for c, _ in sorted(tt.items(), key=lambda kv: kv[1]['pos'])]}, "
                     f"clicks {sum(d['click'] for d in tt.values())}/{len(tt)}, key presses per trial "
                     f"{[sum(1 <= k <= 9 for k, _ in d['events']) for d in tt.values()]}")
        log.info("INSPECT_ONLY=True, nothing computed or written.")
        return

    series = {}
    tp = {}
    imputed, imputed_rows = run_isc_imputed(series, tp)
    ratings = extract_ratings()
    cb_raw, cb_traces = extract_cb_raw(series)
    cb_clean = extract_cb_clean(cb_traces, series)
    raw, raw_rows, meta, align_rows = run_isc_raw(recordings, series, tp)

    sources = (imputed, raw, meta, ratings, cb_clean, cb_raw)
    mw = ManifestWriter(OUT_DIR / "nmed_m_feature_matrix.csv")
    for code, subj in sorted(set().union(*sources)):
        row = {"stim_id": code, "condition": STIMS[code], "subject_id": subj}
        for src in sources:
            row.update(src.get((code, subj), {}))
        mw.add(row)
    mw.write(log)

    cw = ManifestWriter(OUT_DIR / "nmed_m_channel_isc.csv")
    for d in imputed_rows + raw_rows:
        cw.add({**d, **electrode_cols(d["pathway"], d["channel_index"])})
    cw.write(log)

    df = pd.DataFrame(series).sort_index()
    df.insert(0, "time_sec", [f"{i / CB_FS:.2f}" for i in df.index])
    df.to_csv(OUT_DIR / "nmed_m_series.csv", index=False, float_format="%.4g")
    log.info(f"Wrote {len(df)} rows x {df.shape[1] - 1} series -> {OUT_DIR / 'nmed_m_series.csv'}")

    aw = ManifestWriter(OUT_DIR / "nmed_m_alignment.csv")
    aw.rows = align_rows
    aw.write(log)
    if align_rows:
        al = pd.DataFrame(align_rows)
        far = al[al.offset_ms.abs() > 12]
        log.info(f"ALIGNMENT CHECK: {len(al) - len(far)}/{len(al)} trials within 12 ms of the DIN based onset, median offset "
                 f"{al.offset_ms.median():.0f} ms, median peak ratio {(al.r_best / al.r_other).median():.1f}")
        if len(far):
            log.info("ALIGNMENT CHECK trials beyond 12 ms (a sharp peak is a real offset, r_best near r_other a flat plateau):\n"
                     + far.round(3).to_string(index=False))

    window_check(series)
    check_ratings(pd.DataFrame(mw.rows))
    for res, prefix in ((imputed, ""), (raw, "raw_")):
        for field in ("isc_r_spatial_filter", "isc_r_channel_mean", "rca_rc1_isc"):
            if prefix + field in next(iter(res.values()), {}):
                compare_to_original(res, prefix + field)


if __name__ == "__main__":
    main()
