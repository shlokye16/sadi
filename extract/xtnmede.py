"""
xtnmede.py -- NMED-E (Naturalistic Music EEG Dataset, Elgar) extraction pipeline

Role: intact (stim 22) vs phase scrambled (stim 23) Elgar Cello Concerto excerpt, healthy adults, n=24 raw (23 in
the cleaned data, S14 excluded for noise per Kaneshiro et al. 2024). Conditions 122 and 123 are the 60 s pink noise
baselines before each stimulus, NOT manipulated versions. Built in manipulation check: ISC must be higher for
intact than scrambled. The script turns the dataset into four archivable CSVs so the raw files can be zipped away.

Outputs (../processed/nmed/e), floats at 5 significant digits (4 in the series file)
  nmed_e_feature_matrix.csv  one row per condition x subject. Spatial filter, channel mean, naive and RCA ISC, band
                             power, ratings, continuous behavior summaries, raw pathway QC, trial timing and DIN log
                             (raw_din_events, "code:seconds" pairs, S14 included), ECG/HRV and breathing summaries
                             with R peak and breath peak times (seconds from stimulus onset).
  nmed_e_channel_isc.csv     per channel ISC and band power with electrode coordinates, plus the RCA group filters
                             and forward models (pathway "rca").
  nmed_e_series.csv          one 20 Hz stimulus time axis: every continuous behavior trace and every sliding window
                             ISC (5 s window, 1 s hop, columns wisc_clean_*, wisc_raw_*, wisc_rca_*, placed at the
                             window center, blank elsewhere).
  nmed_e_physio.csv          2 Hz instantaneous HR and z scored breathing waveforms per condition and subject.

Methods
  Clean pathway   Median centered, ISC through a leave one out spatial filter (the filter never sees the subject it
                  scores, channels variance equalized, outlier channels dropped), plus channel mean and naive ISC.
                  Naive ISC is expected to sit near noise (dipolar cancellation) and can fail the check, the spatial
                  filter and channel mean versions are the ones to use.
  Raw pathway     Per segment median centering, decimation to 125 Hz, 1 to 40 Hz bandpass, 2 s trimmed per side,
                  bad channels interpolated from their 4 nearest electrodes, one blink ICA per subject fit on all
                  four segments. S14 is excluded to match the clean data. Trials start at the audio onset the README
                  recommends (first 128 click after the trigger minus 1 s, the trigger is the fallback).
  RCA             Reliable components analysis on the clean pathway, the spatial filter of the dataset paper,
                  trained per condition with the dmochow/rca defaults (PCA dims holding 60% of pooled power, at
                  least 3, 3 components). ISC is the mean pairwise correlation, as in the paper. Baseline RCA runs
                  higher than its length deserves (short data overfits more), compare intact against scrambled only.
  Physio          RawPhysio (ECG plus chest and abdomen breathing belts, undocumented in README v3, structure read
                  from the files) timed with its own DIN_1. neurokit2 finds R peaks (both polarities tried, the
                  steadier beat series wins) and breaths (belts low passed at 0.7 Hz first). Summaries per condition,
                  peak times as text so any HRV window can be recomputed without the raw signal.
                  physio_ecg_ibi_dev_frac flags erratic beat segments, physio_resp_belt_gap_bpm is the chest vs
                  abdomen rate difference (a gap above about 3 bpm means one belt miscounted, use the other).

Log checks. WINDOWED ISC and BENCHMARK lines compare the original vs control window courses with the published RCA
RC1 values (r=0.357 all windows, 0.050 first four dropped). Reference run on this dataset: RCA 0.293 and -0.015,
manipulation check p=7.8e-5 (clean) and 4.1e-5 (raw), physio QC clean for all 24 subjects.

Usage
  python3 xtnmede.py          full run, the raw pathway is the slow part
  python3 xtnmede.py physio   physio only, swapped into the existing feature matrix and physio CSV
  python3 xtnmede.py check    spot check of S01, S12 and S24 against the raw DIN logs, CleanRatings and the clean files, needs the feature matrix
  python3 xtnmede.py nulls    surrogate nulls only (clean pathway), optional draw count, for example `nulls 200`
                              Per condition (122, 22, 123, 23), N_SURR draws (default 500). Each draw rolls every subject by
                              their own lag, refits the leave one out spatial filter and RCA RC1 on the rolled data, and scores
                              the same four ISC metrics as the feature matrix. Writes nmed_e_isc_null.csv (group mean per
                              draw) and nmed_e_isc_null_summary.csv (null mean, sd, group and subject p95 and p99). For the
                              intact vs scrambled check, subtract two independent draws columns to get the null of the difference.
  nmed_e_windowed_null_summary.csv holds the null of the 5 s windowed ISC values (pathways clean and rca), subject level and
  group mean quantiles pooled over draws, subjects and windows, which are exchangeable under a roll.
  Needs scikit-learn (blink ICA) and neurokit2 (physio).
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
                logger.warning(f"No rows to write for {self.out_path} -- skipping.")
            return
        fieldnames = []
        for row in self.rows:
            for k in row.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()} for r in self.rows)
        if logger:
            logger.info(f"Wrote {len(self.rows)} rows -> {self.out_path}")


def load_mat_any_version(path: Path, variables=None):
    """Try scipy.io (v5/v6/v7 .mat) first, fall back to hdf5storage (v7.3).
    `variables` limits what gets read (skips the big EEG matrix when only DIN_1 is needed)."""
    try:
        import scipy.io as sio
        return sio.loadmat(str(path), variable_names=variables)
    except NotImplementedError:
        pass
    except Exception as e:
        log.debug(f"scipy.io.loadmat failed on {path} ({e}), trying hdf5storage")

    import hdf5storage
    return hdf5storage.loadmat(str(path), variable_names=variables)


log = get_logger("xtnmed_e")

# ---------------------------------------------------------------------------
# CONFIG -- edit before running
# ---------------------------------------------------------------------------
NMED_E_ROOT = Path("../data/nmed/e")
RAW_CB_ROOT = NMED_E_ROOT / "RawCB"
RATINGS_PATH = NMED_E_ROOT / "CleanRatings_All.mat"
CLEAN_CB_PATH = NMED_E_ROOT / "CleanCB_All.mat"
OUT_DIR = Path("../processed/nmed/e")
EXPECTED_SUBJECTS_RAW = 24
EXPECTED_SUBJECTS_CLEAN = 23
INSPECT_ONLY = False

RAW_FS, CLEAN_FS, CB_FS = 1000, 125, 20
DECIM = RAW_FS // CLEAN_FS          # 8
N_EEG_CH = 128                      # raw X may carry a 129th all-zero vertex row
EXCLUDE_RAW_EEG = {"S14"}           # excluded from all clean products, mirror it in raw

CONDITION_DURATIONS_SEC = {122: 60, 22: 480, 123: 60, 23: 480}
STIMULUS_CONDITIONS = (22, 23)
BASELINE_CONDITIONS = (122, 123)
ALL_CONDITIONS = (122, 22, 123, 23)
MANIPULATION_PAIR = (22, 23)        # (intact, scrambled)
BASELINE_PAIRS = {22: 122, 23: 123}

BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
ICA_COMPONENTS, ICA_MAX_ITER, ICA_TOL = 40, 500, 1e-4
BAD_CH_MAD_K = 3.5                  # per subject bad channel threshold (robust z of log std)
SCREEN_K = 3.0                      # group level channel screen before the spatial filter
N_INTERP_NEIGHBORS = 4
EDGE_SEC = 2                        # trimmed from each end of every raw segment after filtering
ISC_SANITY_MAX = 0.1               # mean channel ISC above this means a shared artifact, not neural signal
WIN_SEC, HOP_SEC = 5, 1             # sliding window ISC
CLICK_MIN_SEC, CLICK_MAX_SEC = 0.5, 5   # accepted lag from a trial trigger to its 128 click
PHYSIO_ROOT = NMED_E_ROOT / "RawPhysio"
PHYSIO_ONLY = "physio" in sys.argv[1:]   # `python3 xtnmede.py physio` reruns only the physio pathway (minutes)
PHYSIO_FS_OUT = 2                   # Hz of the stored HR and breathing waveforms
BELTS = {"resp_chest": "Respiratory_Effort_Chest", "resp_abdomen": "Respiratory_Effort_Abdomen"}
RCA_POWER, RCA_N_COMP = 0.6, 3      # dmochow/rca defaults: PCA dims holding 60% of pooled power, 3 components


def median_dc_correct(arr):
    import numpy as np
    return arr - np.median(arr, axis=1, keepdims=True)


N_SURR = int(next((a for a in sys.argv[1:] if a.isdigit()), 500))   # surrogate draws per condition
NULL_METRICS = ("isc_r_spatial_filter", "isc_r_channel_mean", "isc_r_naive_mean", "rca_rc1_isc")

# Electrode coordinates (Hydrocel GSN 128), used for frontal blink scoring and
# nearest neighbor interpolation of bad channels.
_EGI_COORDS_TEXT = """
E1 6.60688 6.30230 -2.94229
E2 6.04082 7.65872 0.350950
E3 4.41106 8.71481 3.50199
E4 3.22292 9.51192 5.62716
E5 1.66467 8.34617 7.44706
E6 0.00000 7.10634 8.99356
E7 -1.37619 4.46224 9.67998
E8 4.86432 8.98211 -0.712004
E9 3.06283 9.99414 1.14538
E10 1.99247 10.4356 3.39716
E11 0.00000 10.5354 5.56845
E12 -1.66467 8.34617 7.44706
E13 -2.75268 6.29307 8.75466
E14 1.45027 10.8207 -1.08125
E15 0.00000 10.7986 1.48566
E16 0.00000 10.7749 3.39875
E17 0.00000 10.7930 -2.52407
E18 -1.99247 10.4356 3.39716
E19 -3.22292 9.51192 5.62716
E20 -4.34118 6.67264 6.57487
E21 -1.45027 10.8207 -1.08125
E22 -3.06283 9.99414 1.14538
E23 -4.41106 8.71481 3.50199
E24 -5.05803 6.94271 4.87552
E25 -4.86432 8.98211 -0.712004
E26 -6.04082 7.65872 0.350950
E27 -6.49037 6.23078 3.15461
E28 -6.32774 4.71743 5.09538
E29 -5.41862 3.02622 7.05105
E30 -4.19578 1.06403 8.51330
E31 -2.20949 -0.792744 9.62407
E32 -6.60688 6.30230 -2.94229
E33 -7.29854 4.71054 -0.394967
E34 -7.79118 3.36688 2.72672
E35 -7.32605 1.68374 5.31730
E36 -6.24807 0.303734 7.14747
E37 -4.42869 -1.79004 8.68830
E38 -7.47445 4.11947 -3.72283
E39 -8.20531 0.949636 -0.977254
E40 -8.43277 0.0304861 2.40638
E41 -7.87825 -0.938762 5.15752
E42 -6.79005 -2.71237 6.72602
E43 -7.43794 2.74524 -5.85443
E44 -7.80362 1.44935 -3.95622
E45 -8.33257 -2.13544 -0.703436
E46 -8.34248 -2.63132 2.67232
E47 -7.68152 -3.44254 4.68183
E48 -6.76874 2.53534 -8.87004
E49 -7.18579 0.463951 -6.77166
E50 -7.73395 -4.60169 -0.263037
E51 -7.47966 -5.35222 3.08019
E52 -6.64856 -5.15325 5.54832
E53 -4.78037 -4.61434 7.83051
E54 -2.58965 -3.90298 9.17919
E55 0.00000 -2.44228 9.83904
E56 -7.03793 -2.82258 -6.44480
E57 -7.49881 -4.28843 -3.42417
E58 -6.88147 -6.59920 0.0575200
E59 -5.93198 -7.36445 3.35945
E60 -4.69378 -6.93887 6.03623
E61 -2.67434 -6.24688 8.02598
E62 0.00000 -7.62438 7.35970
E63 -6.08196 -4.90940 -6.42403
E64 -6.15992 -6.70490 -3.29528
E65 -5.29727 -8.30398 0.145886
E66 -4.11228 -8.72937 3.55437
E67 -2.10240 -8.36699 5.90738
E68 -4.31192 -7.29612 -5.99387
E69 -4.01911 -8.62744 -3.18923
E70 -3.10743 -9.79101 0.269421
E71 -1.59660 -9.60193 3.72175
E72 0.00000 -8.90596 5.30768
E73 -2.19477 -8.53378 -5.83533
E74 -1.27919 -9.61688 -2.99366
E75 0.00000 -10.2701 0.557018
E76 1.59660 -9.60193 3.72175
E77 2.10240 -8.36699 5.90738
E78 2.67434 -6.24688 8.02598
E79 2.58965 -3.90298 9.17919
E80 2.20949 -0.792744 9.62407
E81 0.00000 -9.02219 -5.65081
E82 1.27919 -9.61688 -2.99366
E83 3.10743 -9.79101 0.269421
E84 4.11228 -8.72937 3.55437
E85 4.69378 -6.93887 6.03623
E86 4.78037 -4.61434 7.83051
E87 4.42869 -1.79004 8.68830
E88 2.19477 -8.53378 -5.83533
E89 4.01911 -8.62744 -3.18923
E90 5.29727 -8.30398 0.145886
E91 5.93198 -7.36445 3.35945
E92 6.64856 -5.15325 5.54832
E93 6.79005 -2.71237 6.72602
E94 4.31192 -7.29612 -5.99387
E95 6.15992 -6.70490 -3.29528
E96 6.88147 -6.59920 0.0575200
E97 7.47966 -5.35222 3.08019
E98 7.68152 -3.44254 4.68183
E99 6.08196 -4.90940 -6.42403
E100 7.49881 -4.28843 -3.42417
E101 7.73395 -4.60169 -0.263037
E102 8.34248 -2.63132 2.67232
E103 7.87825 -0.938762 5.15752
E104 6.24807 0.303734 7.14747
E105 4.42869 1.06403 8.51330
E106 1.37619 4.46224 9.67998
E107 7.03793 -2.82258 -6.44480
E108 8.33257 -2.13544 -0.703436
E109 8.43277 0.0304861 2.40638
E110 7.32605 1.68374 5.31730
E111 5.41862 3.02622 7.05105
E112 2.75268 6.29307 8.75466
E113 7.18579 0.463951 -6.77166
E114 7.80362 1.44935 -3.95622
E115 8.20531 0.949636 -0.977254
E116 7.79118 3.36688 2.72672
E117 6.32774 4.71743 5.09538
E118 4.34118 6.67264 6.57487
E119 6.76874 2.53534 -8.87004
E120 7.43794 2.74524 -5.85443
E121 7.47445 4.11947 -3.72283
E122 7.29854 4.71054 -0.394967
E123 6.49037 6.23078 3.15461
E124 5.09058 6.87341 4.98320
E125 6.98448 5.16419 -5.03326
E126 4.27337 7.59035 -7.45455
E127 -4.27337 7.59035 -7.45455
E128 -6.98448 5.16419 -5.03326
"""


def _load_coords():
    rows = [l.split() for l in _EGI_COORDS_TEXT.strip().split("\n")]
    c = {r[0]: [float(v) for v in r[1:]] for r in rows}
    return np.array([c[f"E{i}"] for i in range(1, N_EEG_CH + 1)])


COORDS = _load_coords()
FRONTALNESS = (COORDS[:, 1] - COORDS[:, 1].min()) / np.ptp(COORDS[:, 1])   # 0=posterior, 1=frontal
NEIGHBOR_ORDER = np.argsort(np.linalg.norm(COORDS[:, None] - COORDS[None], axis=2), axis=1)


# ---------------------------------------------------------------------------
# SMALL STATS HELPERS
# ---------------------------------------------------------------------------
def rowcorr(a, b):
    """Pearson r along the last axis. NaN where either input has zero variance."""
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    den = np.sqrt((a * a).sum(-1, dtype=np.float64) * (b * b).sum(-1, dtype=np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(-1, dtype=np.float64) / den


def win_r(y, z):
    """Sliding window Pearson r between two 1D traces at CLEAN_FS (WIN_SEC windows, HOP_SEC hop)."""
    w, h = WIN_SEC * CLEAN_FS, HOP_SEC * CLEAN_FS
    return rowcorr(sliding_window_view(y, w)[::h], sliding_window_view(z, w)[::h])


def pair_isc(Y, windowed: bool = False):
    """Y (N subjects, T). Mean pairwise Pearson r of each subject against all others, over the whole trace
    (returns (N, 1)) or per sliding window (returns (N, n_windows)). Uses unit norm traces, so the sum over
    the others is one dot product with the group sum minus the subject's own unit self term."""
    w, h = WIN_SEC * CLEAN_FS, HOP_SEC * CLEAN_FS
    V = sliding_window_view(Y, w, axis=1)[:, ::h] if windowed else Y[:, None, :]
    Z = (V - V.mean(-1, keepdims=True)).astype("float32")
    Z /= np.maximum(np.linalg.norm(Z, axis=-1, keepdims=True), 1e-12)
    return (np.einsum("nkt,kt->nk", Z, Z.sum(0)) - 1) / (len(Y) - 1)


def rca_block(subject_eeg: dict, code: int, sink: dict):
    """Reliable components analysis (Dmochowski et al. 2014, corrca form) trained on one condition. Within subject
    covariance Rw = (N-1) * sum_i R_ii and between subject covariance Rb = sum_{i!=j} R_ij, both from one group sum
    (sum_{i!=j} X_i X_j' = S S' - sum_i X_i X_i'). Rw is regularized like rcaTrain: only the PCA dims holding
    RCA_POWER of the power are kept (at least RCA_N_COMP). The generalized eigenvalue is the mean pairwise
    correlation of the component. Returns (results {subject: {...}}, group rows for the channel CSV)."""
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
    W = Wp @ U[:, order]                              # (kept channels, components)
    A = Rw_k @ W @ np.linalg.inv(W.T @ Rw_k @ W)     # forward models
    A_sign = np.sign(A[np.abs(A).argmax(0), np.arange(A.shape[1])])
    W, A = W * A_sign, A * A_sign
    Wf, Af = (np.zeros((len(keep), RCA_N_COMP)) for _ in range(2))
    Wf[keep], Af[keep] = W, A

    Y = np.stack([np.stack([(Wf[:, c] @ subject_eeg[sid]) for sid in ids]) for c in range(RCA_N_COMP)])  # (C, N, T)
    isc = [pair_isc(Y[c])[:, 0] for c in range(RCA_N_COMP)]
    win = pair_isc(Y[0], windowed=True)
    rows = np.rint((np.arange(win.shape[1]) * HOP_SEC + WIN_SEC / 2) * CB_FS).astype(int)
    results = {}
    for i, sid in enumerate(ids):
        results[sid] = {"rca_k": K, **{f"rca_rc{c + 1}_isc": float(isc[c][i]) for c in range(RCA_N_COMP)},
                        **{f"rca_rc{c + 1}_coeff": float(ev[order][c]) for c in range(RCA_N_COMP)}}
        sink[f"wisc_rca_{code}_{sid}"] = pd.Series(win[i].astype("float32"), index=rows)
    log.info(f"condition {code}: RCA kept {K} PCA dims, coefficients {np.round(ev[order], 4).tolist()}, "
             f"RC1 mean pairwise ISC {np.mean(isc[0]):.4f}")
    group = [{"condition": code, "pathway": "rca", "subject_id": "group", "channel_index": ch,
              **{f"rc{c + 1}_{n}": float(M[ch, c]) for c in range(RCA_N_COMP) for n, M in (("w", Wf), ("a", Af))}}
             for ch in range(len(keep))]
    return results, group


def electrode_cols(pathway: str, ch: int) -> dict:
    """Clean channels 0 to 123 are E1 to E124 and channel 124 is the vertex reference (no coordinates in the
    source table). Raw channels are E1 to E128."""
    if pathway != "raw" and ch >= 124:
        return {"electrode": "Cz_ref"}
    x, y, z = COORDS[ch]
    return {"electrode": f"E{ch + 1}", "x": float(x), "y": float(y), "z": float(z)}


def robust_bad(sd, k):
    """Flags zero-variance channels and channels whose log std is a robust outlier
    (and at least 3x away from the median std, so blink heavy frontal channels stay)."""
    ok = sd > 0
    ls = np.log(np.where(ok, sd, 1.0))
    med = np.median(ls[ok])
    mad = 1.4826 * np.median(np.abs(ls[ok] - med))
    return ~ok | (np.abs(ls - med) > max(k * mad, np.log(3.0)))   # floor: at least 3x off the median std


def finite_or_none(v):
    return float(v) if np.isfinite(v) else None


def band_power_by_channel(eeg, fs: int) -> dict:
    """One Welch call for all channels. Returns {band: (chan,) mean PSD}."""
    from scipy.signal import welch
    f, p = welch(eeg, fs=fs, nperseg=min(256, eeg.shape[1]), axis=-1)
    return {name: p[:, (f >= lo) & (f <= hi)].mean(1) for name, (lo, hi) in BANDS.items()}


def band_power_features(bp: dict) -> dict:
    """Mean across channels (comparable with xtnmedt.py) plus median (robust to bad channels)."""
    feats = {}
    for name, v in bp.items():
        feats[f"{name}_power_mean"] = float(np.nanmean(v))
        feats[f"{name}_power_median"] = float(np.nanmedian(v))
    return feats


def isc_block(subject_eeg: dict, fs: int, prefix: str = "", sink: Optional[dict] = None, tag: str = "", t0: float = 0.0):
    """Returns (results {subject: {field: value}}, channel_rows [one dict per subject and channel]).

    Spatial filter: for subject i, PC1 of the mean of the OTHER subjects (top
    eigenvector of M M^T, same as the first left singular vector of M) after
    dropping outlier channels and equalizing channel variance. Subject i and
    the others' mean are both projected through that same filter, so nothing
    about subject i shaped the filter. If `sink` is given, each subject's sliding window ISC (same filter) is
    stored as sink["wisc_{tag}_{subject}"], indexed by the 20 Hz series row of the window center (stimulus
    time, `t0` seconds of trimmed samples added back)."""
    ids = list(subject_eeg)
    n = len(ids)
    if n < 3:
        log.warning(f"ISC block needs at least 3 subjects, got {n} -- skipping.")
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
        log.info(f"{prefix or 'clean '}spatial filter: dropped {int(drop.sum())} outlier channel(s): "
                 f"{np.flatnonzero(drop).tolist()}")

    results, channel_rows = {}, []
    for i, s in enumerate(ids):
        m = ((total - arrs[i]) / (n - 1)).astype(np.float32)
        mk = m[keep] * wk[:, None]
        g = np.linalg.eigh((mk @ mk.T).astype(np.float64))[1][:, -1] * wk
        pc = rowcorr(arrs[i], m)
        y, z = g @ arrs[i][keep], g @ m[keep]
        if sink is not None:
            w = win_r(y, z)
            rows = np.rint((t0 + np.arange(len(w)) * HOP_SEC + WIN_SEC / 2) * CB_FS).astype(int)
            sink[f"wisc_{tag}_{s}"] = pd.Series(w.astype("float32"), index=rows)
        row = {
            f"{prefix}isc_r_naive_mean": finite_or_none(rowcorr(arrs[i].mean(0), m.mean(0))),
            f"{prefix}isc_r_spatial_filter": finite_or_none(rowcorr(y, z)),
            f"{prefix}isc_r_channel_mean": finite_or_none(np.nanmean(pc)),
        }
        bp = band_power_by_channel(arrs[i], fs)
        row.update({f"{prefix}{k}": v for k, v in band_power_features(bp).items()})
        results[s] = row
        w = np.zeros(len(keep))
        w[keep] = g                     # sign of an eigenvector is arbitrary, only the pattern means something
        channel_rows.extend({"channel_index": ch, "subject_id": s, "isc_r": finite_or_none(r),
                             "spatial_filter_weight": float(w[ch]),
                             **{f"{b}_power": float(v[ch]) for b, v in bp.items()}} for ch, r in enumerate(pc))
    mean_isc = np.nanmean([r[f"{prefix}isc_r_channel_mean"] or np.nan for r in results.values()])
    if mean_isc > ISC_SANITY_MAX:
        log.warning(f"{prefix or 'clean '}mean channel ISC {mean_isc:.3f} is implausibly high for EEG "
                    f"(typical 0.01 to 0.05). Suspect a shared non neural artifact, do not trust this block.")
    return results, channel_rows


# ---------------------------------------------------------------------------
# RAW PATHWAY CLEANING
# ---------------------------------------------------------------------------
from scipy.signal import butter, resample_poly, sosfiltfilt   # noqa: E402

_BANDPASS = butter(4, [1.0, 40.0], btype="band", fs=CLEAN_FS, output="sos")


def prep_raw_segment(seg):
    """Remove each channel's median (raw EGI data carries large DC offsets and
    resample_poly zero pads its edges, so an offset becomes a huge step transient
    that is the same shape in every subject and fakes ISC of +-1), resample
    1000 -> 125 Hz, bandpass 1-40 Hz, then trim EDGE_SEC of filter ringing per side."""
    seg = seg - np.median(seg, axis=1, keepdims=True)
    seg = resample_poly(seg, 1, DECIM, axis=1)
    e = EDGE_SEC * CLEAN_FS
    return sosfiltfilt(_BANDPASS, seg, axis=1)[:, e:-e].astype("float32")


def interpolate_bad(arr, bad):
    """Replace each bad channel with the mean of its nearest good electrodes."""
    good = ~bad
    for b in np.flatnonzero(bad):
        arr[b] = arr[NEIGHBOR_ORDER[b][good[NEIGHBOR_ORDER[b]]][:N_INTERP_NEIGHBORS]].mean(0)
    return arr


def blink_ica_clean(arr, fs: int):
    """One FastICA on `arr` (chan, T). A component counts as a blink only if its
    loading correlates with frontal electrode position (> 0.5) AND its kurtosis
    or low frequency (<4 Hz) power is a robust outlier among the components.
    Subtracts just the flagged components' contribution, so everything else in
    the signal (including variance beyond the 40 components) is untouched.
    Returns (cleaned float32, n_removed, converged)."""
    from scipy.signal import welch
    from scipy.stats import kurtosis
    from sklearn.decomposition import FastICA

    ica = FastICA(n_components=min(ICA_COMPONENTS, arr.shape[0]), random_state=0,
                  max_iter=ICA_MAX_ITER, tol=ICA_TOL, whiten="unit-variance")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        S = ica.fit_transform(arr.T)                       # (T, comp)
    A = ica.mixing_                                        # (chan, comp)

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
# DIN_1 PARSING (same structure as NMED-T, confirmed against real files)
# ---------------------------------------------------------------------------
def parse_din1(din1_raw, subj: str = ""):
    """Same structure NMED-T's raw DIN_1 used: row 0 = 4-character label
    ('DIN'-prefixed, left-truncated as the code grows), row 1 = sample
    index. Trigger code is the trailing digits of the label."""
    events = []
    n_cols = din1_raw.shape[1]
    for col in range(n_cols):
        label_cell = din1_raw[0, col]
        time_cell = din1_raw[1, col]
        label = str(label_cell.item()) if hasattr(label_cell, "item") else str(label_cell)
        time_val = time_cell.item() if hasattr(time_cell, "item") else time_cell
        m = re.search(r"(\d+)$", label)
        if not m:
            continue
        events.append((int(m.group(1)), int(time_val)))

    events.sort(key=lambda e: e[1])
    if subj:
        log.info(f"subj {subj}: parsed {len(events)} DIN_1 events "
                 f"(codes seen: {sorted(set(c for c, _ in events))})")
    return events


def label_baseline_and_stim_events(events: list) -> list:
    """Raw trigger 21 marks BOTH baseline periods (per the README's
    Raw#/Clean# table) -- which one it means is purely a matter of sequence
    order, not the code itself: the first 21 in time precedes stimulus 22
    (so it becomes clean code 122), the second precedes stimulus 23 (clean
    code 123). Every other trigger passes through unchanged. Returns a new
    list of (clean_code_or_original_code, onset) in the same time order."""
    labeled = []
    baseline_seen = 0
    for code, onset in events:
        if code == 21:
            baseline_seen += 1
            clean_code = 122 if baseline_seen == 1 else 123
            if baseline_seen > 2:
                log.warning(f"More than 2 baseline (raw trigger 21) events seen -- "
                            f"got a 3rd at onset {onset}, labeling scheme assumes exactly 2.")
            labeled.append((clean_code, onset))
        else:
            labeled.append((code, onset))
    return labeled


def get_fs(mat: dict) -> int:
    return int(np.squeeze(mat.get("fs", RAW_FS)))


def trial_table(mat: dict, subj: str = "") -> dict:
    """{condition: {trigger, onset, click, events}}, times in samples at the raw rate. Onset follows the README:
    first 128 click CLICK_MIN_SEC to CLICK_MAX_SEC after the trial trigger, minus 1 s (clicks sit 1 s into the
    audio). No click means the trigger itself is the onset. `events` is the DIN log of that trial as
    "code:seconds" pairs (from its trigger up to the next trial trigger, anything earlier joins the first trial).
    Raw code 21 appears as 122/123."""
    fs = get_fs(mat)
    ev = label_baseline_and_stim_events(parse_din1(mat["DIN_1"], subj))
    starts = sorted((t, c) for c, t in ev if c in CONDITION_DURATIONS_SEC)
    if not starts:
        return {}
    times, conds = [t for t, _ in starts], [c for _, c in starts]
    table = {}
    for t, c in starts:
        click = next((u for k, u in ev if k == 128 and CLICK_MIN_SEC * fs < u - t <= CLICK_MAX_SEC * fs), None)
        if click is None:
            log.warning(f"subj {subj} condition {c}: no 128 click after the trigger, using the trigger as onset.")
        table[c] = {"trigger": t, "onset": t if click is None else click - fs, "click": click is not None, "events": []}
    for c, t in ev:
        table[conds[max(bisect.bisect_right(times, t) - 1, 0)]]["events"].append(f"{c}:{t / fs:.3f}")
    for d in table.values():
        d["events"] = " ".join(d["events"])
    return table


def extract_raw_condition_segments(mat: dict, tt: dict, subj: str) -> dict:
    """Slices X (128 real channels, drops the all zero vertex row) per condition from the onsets in `tt` using the
    README durations. Returns {condition: (128, n_samples) float32 at the raw rate}."""
    fs = get_fs(mat)
    X = mat["X"][:N_EEG_CH]
    segments = {}
    for c, d in tt.items():
        o, n = d["onset"], CONDITION_DURATIONS_SEC[c] * fs
        if o < 0 or o + n > X.shape[1]:
            log.warning(f"subj {subj} condition {c}: segment runs past the recording, skipping.")
            continue
        segments[c] = X[:, o:o + n].astype("float32")
    missing = set(ALL_CONDITIONS) - set(segments)
    if missing:
        log.warning(f"subj {subj}: missing conditions {sorted(missing)} after DIN parsing.")
    return segments


# ---------------------------------------------------------------------------
# STEP 1 -- RAW PATHWAY
# ---------------------------------------------------------------------------
def discover_raw_recordings() -> dict:
    """Returns {subj_id: path}, subj_id in 'S01'..'S24' form to match the
    clean pathway's own subs## naming directly -- no translation table
    needed here, unlike NMED-T's raw-to-clean gap-numbering."""
    recordings = {}
    for p in sorted(NMED_E_ROOT.glob("RawEEG_S*.mat")):
        m = re.match(r"^RawEEG_(S\d{2})\.mat$", p.name)
        if m:
            recordings[m.group(1)] = p
    log.info(f"Found {len(recordings)} raw recordings (expected {EXPECTED_SUBJECTS_RAW}).")
    return recordings


def load_recording(path: Path):
    return load_mat_any_version(path)


def inspect_raw(recordings: dict):
    for subj, path in list(recordings.items())[:3]:  # a few is enough to confirm structure
        log.info(f"subj {subj}: loading {path.name}...")
        mat = load_recording(path)
        keys = [k for k in mat.keys() if not k.startswith("__")]
        log.info(f"subj {subj}: keys={keys} X.shape={getattr(mat.get('X'), 'shape', None)}")
        events = parse_din1(mat["DIN_1"], subj)
        labeled = label_baseline_and_stim_events(events)
        log.info(f"subj {subj}: labeled condition codes seen: "
                 f"{sorted(set(c for c, _ in labeled) & set(ALL_CONDITIONS))}")


def process_raw_subject(mat: dict, tt: dict, subj: str):
    """Segments -> 125 Hz + bandpass -> one bad channel pass and one ICA over
    all segments together (same cleaning for every condition) -> per segment DC
    correction. Returns ({condition: (chan, T) float32}, qc dict)."""
    segments = extract_raw_condition_segments(mat, tt, subj)
    codes = [c for c in ALL_CONDITIONS if c in segments]
    segs = [prep_raw_segment(segments.pop(c)) for c in codes]
    lens = [s.shape[1] for s in segs]
    arr = np.concatenate(segs, axis=1)
    del segs

    bad = robust_bad(arr.std(1), BAD_CH_MAD_K)
    if bad.sum() > 0.2 * arr.shape[0]:
        log.warning(f"subj {subj}: {int(bad.sum())} of {arr.shape[0]} channels flagged bad, check this recording.")
    arr = interpolate_bad(arr, bad)
    arr, n_removed, converged = blink_ica_clean(arr, CLEAN_FS)
    log.info(f"subj {subj}: {int(bad.sum())} bad channel(s) interpolated, {n_removed} blink component(s) "
             f"removed, ICA {'converged' if converged else 'DID NOT converge'}")

    out, start = {}, 0
    for c, n in zip(codes, lens):
        out[c] = median_dc_correct(arr[:, start:start + n])
        start += n
    return out, {"raw_n_bad_channels": int(bad.sum()), "raw_n_ica_removed": n_removed,
                 "raw_ica_converged": converged}


def run_isc_raw(recordings: dict, sink: dict) -> tuple:
    """Returns (results {(condition, subject): {...}}, channel_rows [dicts], meta {(condition, subject): trial
    timing and DIN log}). Windowed ISC goes into `sink`. Excluded subjects (S14) get meta only."""
    per_cond = {c: {} for c in ALL_CONDITIONS}
    qcs, meta = {}, {}
    for subj, path in recordings.items():
        skip = subj in EXCLUDE_RAW_EEG
        try:
            mat = load_mat_any_version(path, ["DIN_1", "fs"] if skip else None)
            tt = trial_table(mat, subj)
            meta.update({(c, subj): {"raw_trigger_sec": d["trigger"] / RAW_FS, "raw_onset_sec": d["onset"] / RAW_FS,
                                     "raw_click_lag_sec": (d["onset"] - d["trigger"]) / RAW_FS if d["click"] else None,
                                     "raw_din_events": d["events"]} for c, d in tt.items()})
            if skip:
                log.info(f"subj {subj}: EEG excluded (excluded from clean products too), DIN log kept.")
                continue
            out, qcs[subj] = process_raw_subject(mat, tt, subj)
        except Exception as e:
            log.warning(f"subj {subj}: FAILED -- {type(e).__name__}: {e}")
            continue
        del mat
        for c, a in out.items():
            per_cond[c][subj] = a

    results, channel_rows = {}, []
    for c, se in per_cond.items():
        res, rows = isc_block(se, CLEAN_FS, "raw_", sink, f"raw_{c}", EDGE_SEC)
        results.update({(c, s): {**r, **qcs[s]} for s, r in res.items()})
        channel_rows.extend({"condition": c, "pathway": "raw", **d} for d in rows)
    return results, channel_rows, meta


# ---------------------------------------------------------------------------
# STEP 2 -- CLEAN PATHWAY (4 condition files, already trial-epoched)
# ---------------------------------------------------------------------------
def discover_clean_files() -> dict:
    files = {}
    for code in ALL_CONDITIONS:
        p = NMED_E_ROOT / f"CleanEEG_stim{code}.mat"
        if p.exists():
            files[code] = p
        else:
            log.warning(f"Expected clean file not found: {p}")
    log.info(f"Found {len(files)}/{len(ALL_CONDITIONS)} expected clean condition files.")
    return files


def load_condition_data(path: Path, code: int):
    """Variable names are condition-specific per the README (eeg22, subs22,
    eeg122, subs122, ...), not a fixed generic name."""
    mat = load_mat_any_version(path)
    eeg_var, subs_var = f"eeg{code}", f"subs{code}"
    if eeg_var not in mat or subs_var not in mat:
        raise KeyError(f"Expected '{eeg_var}'/'{subs_var}' in {path.name}, found {list(mat.keys())}.")
    eeg = mat[eeg_var]  # chan x T x trial
    subs_raw = mat[subs_var].squeeze()
    subs = [str(s.item()) if hasattr(s, "item") else str(s) for s in subs_raw]
    return eeg, subs


def run_isc_imputed(files: dict, sink: dict) -> tuple:
    """Same return shape as run_isc_raw."""
    results, channel_rows = {}, []
    for code, path in files.items():
        log.info(f"condition {code}: loading {path.name}...")
        try:
            eeg, subs = load_condition_data(path, code)
        except Exception as e:
            log.warning(f"condition {code}: FAILED to load -- {type(e).__name__}: {e}")
            continue
        log.info(f"condition {code}: shape {eeg.shape} (chan x T x participant), {len(subs)} participants")
        eeg = eeg.astype("float32")
        eeg -= np.median(eeg, axis=1, keepdims=True)
        se = {subs[i]: np.ascontiguousarray(eeg[:, :, i]) for i in range(len(subs))}
        del eeg
        res, rows = isc_block(se, CLEAN_FS, "", sink, f"clean_{code}")
        results.update({(code, s): r for s, r in res.items()})
        channel_rows.extend({"condition": code, "pathway": "imputed", **d} for d in rows)
        rca_res, rca_rows = rca_block(se, code, sink)
        for s, r in rca_res.items():
            results.setdefault((code, s), {}).update(r)
        channel_rows.extend(rca_rows)
    return results, channel_rows


# ---------------------------------------------------------------------------
# STEP 3 -- RATINGS
# ---------------------------------------------------------------------------
QUESTIONS_22 = ["rating_pleasant", "rating_arousing", "rating_interesting",
                "rating_predictable", "rating_familiar", "rating_genre_frequency"]


QUESTIONS_23 = ["rating_pleasant", "rating_arousing", "rating_interesting",
                "rating_predictable", "rating_familiar"]


def discover_physio() -> dict:
    files = {m.group(1): p for p in sorted(PHYSIO_ROOT.rglob("RawPhysio_S*.mat"))
             if (m := re.match(r"^RawPhysio_(S\d{2})\.mat$", p.name))}
    log.info(f"Found {len(files)} RawPhysio files (expected {EXPECTED_SUBJECTS_RAW}).")
    return files


def ecg_r_peaks(ecg, fs: int):
    """R peak sample indices via neurokit2 (cleaning, QRS detection, Kubios style artifact correction) on the full
    recording. Both polarities are tried and the one with the steadier beat series wins (fewest IBIs more than 30%
    off the recording median), which is safer than reading polarity off the largest deflection. Returns (peaks,
    erratic fraction)."""
    import neurokit2 as nk
    c = nk.ecg_clean(ecg, sampling_rate=fs, method="neurokit")
    best = None
    for sign in (1, -1):
        p = nk.ecg_peaks(c * sign, sampling_rate=fs, method="neurokit", correct_artifacts=True)[1]["ECG_R_Peaks"]
        dev = float(np.mean(np.abs(np.diff(p) / np.median(np.diff(p)) - 1) > 0.3))
        if best is None or dev < best[1]:
            best = (p, dev)
    return best


def breath_events(x, fs: int):
    """Breath peak indices, peak to trough amplitude relative to the recording median, and the cleaned belt as a
    z scored PHYSIO_FS_OUT Hz waveform."""
    import neurokit2 as nk
    from scipy.signal import resample_poly
    from scipy.signal import butter, sosfiltfilt
    c = nk.rsp_clean(x, sampling_rate=fs, method="khodadad2018")
    c = sosfiltfilt(butter(4, 0.7, fs=fs, output="sos"), c)   # cardiac pickup on a belt sits above about 0.8 Hz
    info = nk.rsp_peaks(c, sampling_rate=fs, method="khodadad2018")[1]
    P, T = info["RSP_Peaks"], info["RSP_Troughs"]
    i = np.searchsorted(T, P) - 1
    amp = np.full(len(P), np.nan)
    amp[i >= 0] = c[P[i >= 0]] - c[T[i[i >= 0]]]
    z = resample_poly((c - c.mean()) / c.std(), 1, fs // PHYSIO_FS_OUT).astype("float32")
    return P, amp / np.nanmedian(amp), z


def hrv_summary(beats):
    """beats: R peak times (s) inside one segment. IBIs outside 0.3 to 2 s count as bad and are skipped."""
    ibi = np.diff(beats) * 1000
    ok = (ibi > 300) & (ibi < 2000)
    d, good = np.diff(ibi)[ok[1:] & ok[:-1]], ibi[ok]
    dev = float(np.mean(np.abs(ibi / np.median(ibi) - 1) > 0.3)) if len(ibi) > 1 else None
    return {"physio_ecg_n_beats": len(beats), "physio_ecg_bad_ibi_frac": float(1 - ok.mean()) if len(ibi) else None,
            "physio_ecg_ibi_dev_frac": dev,
            "physio_hr_mean": float(60000 / good.mean()) if len(good) else None,
            "physio_sdnn_ms": float(good.std(ddof=1)) if len(good) > 1 else None,
            "physio_rmssd_ms": float(np.sqrt(np.mean(d ** 2))) if len(d) else None,
            "physio_pnn50": float(np.mean(np.abs(d) > 50)) if len(d) else None}


def rewrite_physio(results: dict, rows: list):
    """PHYSIO_ONLY rerun. Swaps fresh physio_* columns into the existing feature matrix and rewrites the physio CSV."""
    path = OUT_DIR / "nmed_e_feature_matrix.csv"
    fm = pd.read_csv(path)
    fm = fm.drop(columns=[c for c in fm if c.startswith("physio_")])
    new = pd.DataFrame([{"condition": c, "subject_id": s, **r} for (c, s), r in results.items()])
    fm.merge(new, on=["condition", "subject_id"], how="left").to_csv(path, index=False)
    pw = ManifestWriter(OUT_DIR / "nmed_e_physio.csv")
    pw.rows = rows
    pw.write(log)
    log.info(f"PHYSIO_ONLY: physio columns replaced in {path}")


def run_physio(files: dict) -> tuple:
    """Per subject, on the full recording (no segment edge effects): ECG R peaks and both breathing belts, timed with
    the physio file's own DIN_1 and the same click aligned onsets as the EEG. Returns (results {(condition,
    subject): summaries plus R and breath peak times in seconds from stimulus onset}, long rows at PHYSIO_FS_OUT Hz
    with instantaneous HR and z scored breathing waveforms)."""
    results, rows = {}, []
    for subj, path in files.items():
        try:
            mat = load_mat_any_version(path)
            fs, tt = get_fs(mat), trial_table(mat, subj)
            beats, dev = ecg_r_peaks(np.squeeze(mat["ECG"]).astype("float64"), fs)
            beats = beats / fs
            belts = {n: breath_events(np.squeeze(mat[k]).astype("float64"), fs) for n, k in BELTS.items()}
        except Exception as e:
            log.warning(f"subj {subj}: physio FAILED -- {type(e).__name__}: {e}")
            continue
        ibi = np.diff(beats)
        ok = (ibi > 0.3) & (ibi < 2)
        mid, hr = ((beats[1:] + beats[:-1]) / 2)[ok], 60 / ibi[ok]
        rates = {n: len(v[0]) / (len(mat[BELTS[n]].squeeze()) / fs) * 60 for n, v in belts.items()}
        log.info(f"subj {subj}: {len(beats)} R peaks, median HR {60 / np.median(ibi):.0f} bpm, {1 - ok.mean():.1%} bad IBIs, "
                 f"{dev:.1%} erratic IBIs, breaths/min " + ", ".join(f"{n} {r:.1f}" for n, r in rates.items()))
        if dev > 0.1 or any(not 6 <= r <= 30 for r in rates.values()):
            log.warning(f"subj {subj}: physio QC FAIL (erratic IBIs {dev:.1%} or breathing rate outside 6 to 30 per minute)")
        for c, d in tt.items():
            t0, dur = d["onset"] / fs, CONDITION_DURATIONS_SEC[c]
            rel = lambda t: t[(t >= t0) & (t < t0 + dur)] - t0
            row = hrv_summary(rel(beats))
            row["physio_r_peaks_sec"] = " ".join(f"{t:.3f}" for t in rel(beats))
            grid = np.arange(0, dur, 1 / PHYSIO_FS_OUT)
            cols = {"time_sec": grid, "hr_bpm": np.interp(t0 + grid, mid, hr, left=np.nan, right=np.nan)}
            for n, (P, amp, z) in belts.items():
                m = (P / fs >= t0) & (P / fs < t0 + dur)
                pk, ibr = P[m] / fs - t0, np.diff(P[m] / fs)
                row.update({f"physio_{n}_rate_bpm": float(m.sum() / dur * 60),
                            f"physio_{n}_ibi_cv": float(ibr.std() / ibr.mean()) if len(ibr) > 1 else None,
                            f"physio_{n}_amp_rel": float(np.nanmean(amp[m])) if m.any() else None,
                            f"physio_{n}_peaks_sec": " ".join(f"{t:.3f}" for t in pk)})
                cols[f"{n}_z"] = np.interp(t0 + grid, np.arange(len(z)) / PHYSIO_FS_OUT, z)
            row["physio_resp_belt_gap_bpm"] = abs(row["physio_resp_chest_rate_bpm"] - row["physio_resp_abdomen_rate_bpm"])
            results[(c, subj)] = row
            rows.extend({"condition": c, "subject_id": subj, **dict(zip(cols, v))} for v in zip(*cols.values()))
    return results, rows


def extract_ratings(path: Path = None) -> dict:
    """CleanRatings_All.mat: allRatings22 (23x6), allRatings23 (23x5),
    subIDs (1x23). Returns {(condition, subject_id): {question: value}}."""
    mat = load_mat_any_version(path if path is not None else RATINGS_PATH)
    subs_raw = mat["subIDs"].squeeze()
    subs = [str(s.item()) if hasattr(s, "item") else str(s) for s in subs_raw]
    results = {}
    for code, qnames in ((22, QUESTIONS_22), (23, QUESTIONS_23)):
        arr = mat[f"allRatings{code}"]
        for i, subj in enumerate(subs):
            results[(code, subj)] = {q: float(arr[i, j]) for j, q in enumerate(qnames)}
    return results


# ---------------------------------------------------------------------------
# STEP 4 -- CONTINUOUS BEHAVIORAL (CB) DATA
# ---------------------------------------------------------------------------
def extract_cb_clean(path: Path = None) -> dict:
    """CleanCB_All.mat: allCB (9583 x 23 x 2), fs=20, subIDs (1x23), xax.
    Per the README, the stimulus axis is (:, :, 1) = original/intact (22),
    (:, :, 2) = control/scrambled (23) -- explicit, not assumed. Returns
    {(condition, subject_id): {cb features}}."""
    import numpy as np
    mat = load_mat_any_version(path if path is not None else CLEAN_CB_PATH)
    all_cb = mat["allCB"]  # time x participant x stimulus
    subs_raw = mat["subIDs"].squeeze()
    subs = [str(s.item()) if hasattr(s, "item") else str(s) for s in subs_raw]
    stim_to_code = {0: 22, 1: 23}

    results = {}
    for stim_idx, code in stim_to_code.items():
        for i, subj in enumerate(subs):
            trace = all_cb[:, i, stim_idx].astype(float)
            diffs = np.diff(trace)
            results[(code, subj)] = {
                "cb_mean": float(np.mean(trace)),
                "cb_std": float(np.std(trace)),
                "cb_max": float(np.max(trace)),
                "cb_min": float(np.min(trace)),
                "cb_mean_abs_change": float(np.mean(np.abs(diffs))) if len(diffs) else None,
            }
    return results


def discover_raw_cb_files() -> dict:
    files = {}
    for p in sorted(RAW_CB_ROOT.glob("RawCB_S*.mat")):
        m = re.match(r"^RawCB_(S\d{2})\.mat$", p.name)
        if m:
            files[m.group(1)] = p
    log.info(f"Found {len(files)} raw CB files (expected {EXPECTED_SUBJECTS_RAW}; "
             f"S12 is flagged unreliable per the README but still processed here, not dropped).")
    return files


def extract_cb_raw(files: dict, traces: Optional[dict] = None) -> dict:
    """RawCB_S##.mat: positions is a (1x2) cell array, one element per
    trial; each element is itself a cell array whose first entry is the
    stimulus trigger and remaining entries are the 0-100 response values.
    Returns {(condition, subject_id): {raw cb features}}."""
    import numpy as np
    results = {}
    for subj, path in files.items():
        try:
            mat = load_mat_any_version(path)
            positions = np.atleast_1d(mat["positions"].squeeze())
        except Exception as e:
            log.warning(f"subj {subj}: FAILED to load RawCB -- {type(e).__name__}: {e}")
            continue
        for trial in positions:
            trial = trial.squeeze()
            if len(trial) < 2:
                continue
            trigger = int(trial[0].item() if hasattr(trial[0], "item") else trial[0])
            if trigger not in STIMULUS_CONDITIONS:
                continue
            values = np.array([float(v.item() if hasattr(v, "item") else v) for v in trial[1:]])
            if len(values) == 0:
                continue
            if traces is not None:
                traces[f"{trigger}_{subj}"] = values.astype("float32")
            results[(trigger, subj)] = {
                "raw_cb_n_samples": len(values),
                "raw_cb_mean": float(np.mean(values)),
                "raw_cb_std": float(np.std(values)),
            }
    return results


# ---------------------------------------------------------------------------
# STEP 5 -- THE MANIPULATION CHECK
# ---------------------------------------------------------------------------
def add_cb_series(sink: dict, cb_raw_traces: dict):
    """Full continuous behavior traces (20 Hz, 0 to 100) as series columns: cb_clean_{cond}_{subj} from
    CleanCB_All.mat and cb_raw_{cond}_{subj} from the RawCB files. Row i is stimulus time i / CB_FS."""
    mat = load_mat_any_version(CLEAN_CB_PATH)
    subs = [str(x.item()) if hasattr(x, "item") else str(x) for x in mat["subIDs"].squeeze()]
    x0 = float(np.squeeze(mat["xax"])[0])
    if abs(x0) > 1e-6:
        log.warning(f"CleanCB xax starts at {x0:.3f} s, not 0. Series rows assume stimulus time starts at 0.")
    for k, code in enumerate(STIMULUS_CONDITIONS):
        for i, s in enumerate(subs):
            sink[f"cb_clean_{code}_{s}"] = pd.Series(mat["allCB"][:, i, k].astype("float32"))
    for key, v in cb_raw_traces.items():
        sink[f"cb_raw_{key}"] = pd.Series(v)


def write_series_csv(sink: dict):
    """One file, one stimulus time axis (0.05 s rows). CB traces fill every row, wisc_* columns fill one row per
    window center, everything else is blank."""
    df = pd.DataFrame(sink).sort_index()
    df.insert(0, "time_sec", [f"{i / CB_FS:.2f}" for i in df.index])
    out = OUT_DIR / "nmed_e_series.csv"
    df.to_csv(out, index=False, float_format="%.4g")
    log.info(f"Wrote {len(df)} rows x {df.shape[1] - 1} series -> {out}")


def group_mean(sink: dict, prefix: str):
    return pd.DataFrame({k: v for k, v in sink.items() if k.startswith(prefix)}).mean(axis=1)


def window_check(sink: dict, paths=("rca", "clean", "raw")):
    """Informational only, no pass or fail. Per pathway and stimulus: mean windowed ISC and how closely the group mean
    follows group mean engagement (CB, 5 s centered mean). Then the published benchmark (Kaneshiro et al., bioRxiv
    2021, RCA RC1 on this dataset): original vs control windowed ISC courses correlate r=0.357 over all 476 windows
    and r=0.050 with the first four dropped, and the original sits above the control (Wilcoxon)."""
    from scipy.stats import pearsonr, wilcoxon
    for path in paths:
        for code in STIMULUS_CONDITIONS:
            isc = group_mean(sink, f"wisc_{path}_{code}_").dropna()
            cb = group_mean(sink, f"cb_clean_{code}_").rolling(WIN_SEC * CB_FS, center=True).mean().reindex(isc.index)
            if len(isc) > 2:
                log.info(f"WINDOWED ISC {path} stim {code}: {len(isc)} windows, mean ISC={isc.mean():.4f}, "
                         f"r(group ISC, group engagement)={isc.corr(cb):.3f}")
        a, b = (group_mean(sink, f"wisc_{path}_{c}_").dropna() for c in STIMULUS_CONDITIONS)
        j = a.index.intersection(b.index)
        if len(j) > 10:
            log.info(f"BENCHMARK {path}: original vs control window courses r={pearsonr(a[j], b[j])[0]:.3f} "
                     f"(all {len(j)}), r={pearsonr(a[j].iloc[4:], b[j].iloc[4:])[0]:.3f} (first four dropped), Wilcoxon "
                     f"original>control p={wilcoxon(a[j], b[j], alternative='greater').pvalue:.2g}   "
                     f"[published RCA RC1: 0.357 / 0.050]")


def manipulation_check(results: dict, isc_field: str):
    """Paired one-sided t test, intact (22) > scrambled (23), with Cohen's dz and
    a sign count. PASS requires p < .05, not just a positive mean difference.
    Baseline comparisons are printed for context only."""
    from scipy import stats

    def by_subject(code):
        return {s: r[isc_field] for (c, s), r in results.items() if c == code and r.get(isc_field) is not None}

    a, b = by_subject(MANIPULATION_PAIR[0]), by_subject(MANIPULATION_PAIR[1])
    common = sorted(set(a) & set(b))
    if len(common) < 3:
        log.warning(f"{isc_field}: fewer than 3 paired subjects for {MANIPULATION_PAIR}, skipping check.")
        return
    x, y = np.array([a[s] for s in common]), np.array([b[s] for s in common])
    d = x - y
    t, p = stats.ttest_rel(x, y, alternative="greater")
    verdict = "PASS" if p < 0.05 else "FAIL"
    log.info(f"MANIPULATION CHECK {isc_field}: n={len(common)} intact={x.mean():.4f} scrambled={y.mean():.4f} "
             f"t={t:.2f} p={p:.4g} dz={d.mean() / d.std(ddof=1):.2f} intact>scrambled in {(d > 0).sum()}/{len(d)} -- {verdict}")
    for stim, base in BASELINE_PAIRS.items():
        sv, bv = by_subject(stim), by_subject(base)
        if sv and bv:
            log.info(f"  (context) stim {stim} {isc_field}={np.mean(list(sv.values())):.4f} "
                     f"vs baseline {base}={np.mean(list(bv.values())):.4f}")


# ---------------------------------------------------------------------------
# SURROGATE NULLS (clean pathway, nulls mode)
# ---------------------------------------------------------------------------
def run_check():
    """Spot check of three subjects (S01, S12, S24) against the raw DIN logs, CleanRatings_All.mat and the clean condition files with
    separate code, next to the feature matrix. Covers per trial trigger and onset (the two raw code 21 baselines relabeled by their
    order), the DIN key presses against the ratings, every rating, the empty cells of the excluded S14 and, for conditions 22
    (intact) and 122 (baseline), the channel mean and spatial filter ISC plus four band powers (mean and median over channels) of
    the clean pathway. The raw pathway ISC is not rechecked, that needs the blink ICA of every subject. Mismatches are logged as
    warnings."""
    from scipy.signal import welch
    fm = pd.read_csv(OUT_DIR / "nmed_e_feature_matrix.csv")
    rm = load_mat_any_version(RATINGS_PATH)
    rsubs = [str(s.item()) if hasattr(s, "item") else str(s) for s in rm["subIDs"].squeeze()]
    picks, res = ("S01", "S12", "S24"), []

    def cmp(what, a, b, tol):
        res.append((what, a, b, bool(a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol)))

    def row(c, s):
        return fm[(fm.condition == c) & (fm.subject_id == s)].iloc[0]

    for s in picks:
        mat = load_mat_any_version(NMED_E_ROOT / f"RawEEG_{s}.mat", ["DIN_1", "fs"])
        fs, ev, seen = get_fs(mat), [], 0
        for k, u in parse_din1(mat["DIN_1"], s):
            if k == 21:
                seen += 1
                k = 121 + seen   # first baseline is 122, second is 123
            ev.append((k, u))
        starts = sorted((t, c) for c, t in ev if c in CONDITION_DURATIONS_SEC)
        for pos, (t, c) in enumerate(starts, 1):
            nxt, r = (starts[pos][0] if pos < len(starts) else float("inf")), row(c, s)
            click = next((u for k, u in ev if k == 128 and CLICK_MIN_SEC * fs < u - t <= CLICK_MAX_SEC * fs), None)
            on = t if click is None else click - fs
            cmp(f"{s} condition {c} trigger sec", t / fs, r.raw_trigger_sec, 6e-5 * t / fs + 1e-6)   # the CSV keeps 5 significant digits
            cmp(f"{s} condition {c} onset sec", on / fs, r.raw_onset_sec, 6e-5 * abs(on) / fs + 1e-6)
            if click is not None:
                cmp(f"{s} condition {c} click lag sec", (on - t) / fs, r.raw_click_lag_sec, 1e-3)
            if c in (22, 23):
                names = QUESTIONS_22 if c == 22 else QUESTIONS_23
                arr = rm[f"allRatings{c}"][rsubs.index(s)]
                keys = [k for k, u in ev if t <= u < nxt and 1 <= k <= 9][:len(names)]
                for j, q in enumerate(names):
                    cmp(f"{s} condition {c} matrix {q} vs CleanRatings", r[q], float(arr[j]), 0)
                    cmp(f"{s} condition {c} DIN key {j + 1} vs CleanRatings {q}", keys[j] if j < len(keys) else None, float(arr[j]), 0)
    for c in ALL_CONDITIONS:
        for col in ("isc_r_spatial_filter", "raw_isc_r_spatial_filter"):
            res.append((f"S14 condition {c} {col} empty", None, None, bool(pd.isna(row(c, "S14")[col]))))

    for code in (22, 122):
        eeg, subs = load_condition_data(NMED_E_ROOT / f"CleanEEG_stim{code}.mat", code)
        x = eeg.astype("float64")
        del eeg
        x -= np.median(x, axis=1, keepdims=True)
        sd = np.median(x.std(1), axis=1)
        keep = ~robust_bad(sd, SCREEN_K)
        for s in picks:
            if s not in subs:
                log.warning(f"{s} is not in the clean file of condition {code}, skipped.")
                continue
            j = subs.index(s)
            m, xi = np.delete(x, j, axis=2).mean(2), x[:, :, j]
            u = np.linalg.svd(m[keep] / sd[keep, None], full_matrices=False)[0][:, 0] / sd[keep]
            r = row(code, s)
            cmp(f"{s} condition {code} channel mean ISC", np.mean([np.corrcoef(xi[c], m[c])[0, 1] for c in range(len(xi))]), r.isc_r_channel_mean, 1e-4)
            cmp(f"{s} condition {code} spatial filter ISC", np.corrcoef(u @ xi[keep], u @ m[keep])[0, 1], r.isc_r_spatial_filter, 1e-4)
            pw = [welch(c, fs=CLEAN_FS, nperseg=256) for c in xi]
            for n, (lo, hi) in BANDS.items():
                v = [p[(f >= lo) & (f <= hi)].mean() for f, p in pw]
                cmp(f"{s} condition {code} {n} power mean", np.mean(v), r[f"{n}_power_mean"], 1e-3)
                cmp(f"{s} condition {code} {n} power median", np.median(v), r[f"{n}_power_median"], 1e-3)
        del x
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
    for code, path in discover_clean_files().items():
        try:
            eeg = load_condition_data(path, code)[0].astype("float32")
        except Exception as e:
            log.warning(f"condition {code}: FAILED to load -- {type(e).__name__}: {e}")
            continue
        eeg -= np.median(eeg, axis=1, keepdims=True)
        res, win = null_block(eeg, N_SURR, code)
        dd, ss = null_tables({"condition": code}, res)
        draws += dd
        summ += ss
        wsumm += window_null_row({"condition": code}, win)
        log.info(f"condition {code}: {eeg.shape[2]} subjects, {N_SURR} surrogate draws done")
    write_nulls(draws, summ, wsumm, ["condition"], "nmed_e")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    import importlib.util
    if importlib.util.find_spec("sklearn") is None:
        log.warning("scikit-learn not importable -- `pip install scikit-learn`, needed for blink_ica_clean().")

    if importlib.util.find_spec("neurokit2") is None:
        log.warning("neurokit2 not importable -- `pip install neurokit2`, needed for the physio pathway.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "nulls" in sys.argv[1:]:
        return run_nulls()
    if "check" in sys.argv[1:]:
        return run_check()
    if PHYSIO_ONLY:
        rewrite_physio(*run_physio(discover_physio()))
        return

    recordings = discover_raw_recordings()
    clean_files = discover_clean_files()

    if INSPECT_ONLY:
        inspect_raw(recordings)
        for code, path in clean_files.items():
            mat = load_mat_any_version(path)
            log.info(f"condition {code}: keys={[k for k in mat if not k.startswith('__')]}")
        log.info("INSPECT_ONLY=True -- confirm DIN_1 labeling and clean-file variable names, then flip it.")
        return

    series = {}
    physio_results, physio_rows = run_physio(discover_physio())
    imputed_results, imputed_channel_rows = run_isc_imputed(clean_files, series)

    def safe(fn, label):
        try:
            return fn()
        except Exception as e:
            log.warning(f"{label}: FAILED to extract -- {type(e).__name__}: {e}")
            return {}

    rating_results = safe(extract_ratings, "CleanRatings_All.mat")
    cb_clean_results = safe(extract_cb_clean, "CleanCB_All.mat")
    cb_raw_traces = {}
    cb_raw_results = extract_cb_raw(discover_raw_cb_files(), cb_raw_traces)
    safe(lambda: add_cb_series(series, cb_raw_traces), "continuous behavior series")

    window_check(series, ("rca", "clean"))   # benchmark prints now, before the long raw pathway

    raw_results, raw_channel_rows, raw_meta = run_isc_raw(recordings, series)

    sources = (imputed_results, raw_results, raw_meta, rating_results, cb_clean_results, cb_raw_results, physio_results)
    mw = ManifestWriter(OUT_DIR / "nmed_e_feature_matrix.csv")
    for code, subj in sorted(set().union(*sources), key=lambda k: (k[0], k[1])):
        row = {"condition": code, "subject_id": subj}
        for src in sources:
            row.update(src.get((code, subj), {}))
        mw.add(row)
    mw.write(log)

    cw = ManifestWriter(OUT_DIR / "nmed_e_channel_isc.csv")
    for d in imputed_channel_rows + raw_channel_rows:
        cw.add({**d, **electrode_cols(d["pathway"], d["channel_index"])})
    cw.write(log)

    pw = ManifestWriter(OUT_DIR / "nmed_e_physio.csv")
    pw.rows = physio_rows
    pw.write(log)

    write_series_csv(series)
    window_check(series, ("raw",))

    for res, prefix in ((imputed_results, ""), (raw_results, "raw_")):
        for field in ("isc_r_spatial_filter", "isc_r_channel_mean", "isc_r_naive_mean"):
            manipulation_check(res, prefix + field)


if __name__ == "__main__":
    main()
