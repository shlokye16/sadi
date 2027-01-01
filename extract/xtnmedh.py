"""
xtnmedh.py, NMED-H (Naturalistic Music EEG Dataset, Hindi) extraction pipeline

Role: 16 stimuli (4 Hindi songs x 4 conditions), 48 participants, 12 participants per stimulus, each heard their
stimuli twice (listen a and b). Built from the NMED-H v2.3.0 README only. Goal: pull everything usable for future
research out of the files so they can be archived.

Layout (README)
  Stimulus 21 + 4k + (song - 1) belongs to condition k in (orig, rev, phase, meas), song 1 to 4.
  CleanEEG_aggregatedByStimulus_{cond}/song{stim}_{a,b}_Imputed.mat   data{stim}_{l} (125 x T x 12), subs{stim}_{l}
  RawEEG_individualRecordings_{1..4}/S{#}_{1,2}_raw.mat   X (129 x T, 125 Hz, row 129 zeros), DIN_1 (times in ms)
  RCA_output/rcaOut_{cond}.mat   dataOut{j} (T x 5 x 24, listens pooled, first 12 trials listen a), W, A, dGen
  behaveStruct_{a,b}.mat (16 x 1 cell of 12 x 4 ratings), stimAssignment.mat (16 x 12 participants)
  Recording 1 is listen a, recording 2 is listen b. S15 recording 2 is split in 2a (trial 1 plus a cut off trial 2)
  and 2b (trials 2 to 4).

Outputs (../processed/nmed/h), floats at 5 significant digits (4 in the windowed file)
  nmed_h_feature_matrix.csv  one row per stimulus x listen x participant (384). Naive, channel mean and leave one out
                             spatial filter ISC for the clean pathway and the raw pathway (raw_ prefix), own RCA ISC,
                             the dataset's own RCA ISC (nmedh_rca_*, 24 pooled trials, as in the paper), band power,
                             behaveStruct ratings, the four DIN_1 key presses, raw QC, trial timing, play position
                             and the DIN log (raw_din_events, "code:seconds" pairs).
  nmed_h_channel_isc.csv     per channel ISC, band power and filter weights with electrode coordinates (cm, from the
                             NMED-T release's sfp, same EGI net), plus own RCA group filters (pathway "rca") and the
                             dataset RCA W and A (pathway "dataset_rca").
  nmed_h_alignment.csv       one row per raw trial (up to 384): where the authors' clean epoch sits in the raw recording.
                             offset_ms is the clean epoch start minus the DIN based onset (0 = aligned, one sample = 8 ms),
                             r_best the correlation at the peak, r_at_onset at the DIN based onset, r_other the best r more
                             than 5 samples from the peak (a flat plateau has r_best close to r_other).
  nmed_h_dataset_rca.csv     rcaOut Rxx, Rxy, Ryy, the full dGen, nReg, nComp, fs and rcaFilenames, long format.
  nmed_h_windowed_isc.csv    sliding window ISC (5 s window, 1 s hop), long format, pathways imputed, raw, rca (own) and
                             dataset_rca (the dataset's RC1, 24 pooled trials, the paper's windowed ISC).
  nmed_h_dataset_rca_components.npz  the dataset's spatially filtered EEG (rcaOut dataOut, RC1 to RC5), float32, one array
                             stim{21..36} of shape (24 trials, 5 components, T) at 125 Hz, trials 0 to 11 listen a and 12 to 23
                             listen b, with subj{stim} (participant id per trial), listen and fs. Time zero is the audio onset
                             (clean epochs sit within one sample of the DIN based onset, see nmed_h_alignment.csv).
  nmed_h_coherence.csv       inter-subject magnitude squared coherence and cross spectrum phase of the dataset's RC1, one
                             against all, per trial (384), 0 to 62.5 Hz (the paper's frequency domain analysis, Kaneshiro
                             et al. 2020: 5 s Hamming window, 50% overlap, DFT 1024). Phase stimuli (29 to 32) are included
                             although the paper excluded them (no steady beat).

Methods
  Clean pathway  Median centered, ISC per stimulus and listen (12 participants) through a leave one out spatial filter
                 (the filter never sees the participant it scores, channel variance equalized, outlier channels
                 dropped), plus channel mean and naive ISC. Naive ISC sits near noise, use the spatial filter and
                 channel mean versions. Own RCA is trained per stimulus and listen (dmochow/rca defaults), ISC is the
                 mean pairwise correlation. The dataset RCA ISC pools both listens (24 trials) and includes the
                 pairs of one participant's two listens.
  Raw pathway    Trial onset is the first 128 click after the trial trigger minus 1 s (trigger as fallback). Segment
                 length is the clean file length of that stimulus. Median centering, 1 to 40 Hz bandpass (the data is
                 already 125 Hz, filtered 0.3 to 50 Hz), 2 s trimmed per side, bad channels interpolated from the
                 4 nearest electrodes, one blink ICA per participant over all trials. Cleaned segments go to a
                 scratch folder (about 6 GB) so only one stimulus block sits in memory,
                 plus the clean alignment templates (about 1 GB).
Not extractable from this dataset alone: stimulus response correlation and coherence (SRC) need the stimulus envelope,
the audio is not shipped and the random measure order of the Measure stimuli is not published in the README.
Log checks. COHERENCE CHECK, RCA OUT CHECK (our projection vs the dataset's dataOut, confirms the trial order), ASSIGNMENT CHECK,
RATING CHECK (DIN_1 key presses vs behaveStruct), ALIGNMENT CHECK, WINDOWED ISC (clean vs raw courses), SUMMARY (mean by condition).

Surrogate nulls (nulls mode, clean pathway only)
  Per stimulus and listen (32 blocks of 12 participants), N_SURR draws (default 500). Each draw rolls every participant by their
  own lag, refits the leave one out spatial filter and the own RCA RC1 on the rolled data, and scores the same four ISC metrics as
  the feature matrix (isc_r_spatial_filter, isc_r_channel_mean, isc_r_naive_mean, rca_rc1_isc). Writes nmed_h_isc_null.csv (group mean
  per draw) and nmed_h_isc_null_summary.csv (null mean, sd, group and participant p95 and p99). The dataset's own RCA ISC
  (nmedh_rca_*) has no null here, because its filter was trained on these same trials and cannot be refit per draw. Use the
  own RCA columns for inference.
  nmed_h_windowed_null_summary.csv holds the null of the 5 s windowed ISC values (pathways imputed and rca), subject level and
  group mean quantiles pooled over draws, subjects and windows, which are exchangeable under a roll.

Usage: python3 xtnmedh.py          full run
       python3 xtnmedh.py nulls    surrogate nulls only, optional draw count, for example `nulls 200`
       python3 xtnmedh.py check    spot check against the raw DIN logs, behaveStruct, rcaOut and the clean files, needs the feature matrix
       needs scikit-learn (blink ICA)
"""

import logging
import re
import sys
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, correlate, sosfiltfilt, welch

logging.basicConfig(level=logging.INFO, format="[xtnmed_h] %(levelname)s: %(message)s")
log = logging.getLogger("xtnmed_h")

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
ROOT = Path("../data/nmed/h")
OUT = Path("../processed/nmed/h")
CONDS = ("orig", "rev", "phase", "meas")
Q = ("pleasant", "musical", "well_ordered", "interesting")   # the four key presses after each trial
FS, DECIM, N_CH = 125, 8, 128                                # DIN_1 times are ms (DECIM x 125 Hz samples)
BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
ICA_COMPONENTS, ICA_MAX_ITER, ICA_TOL = 40, 500, 1e-4
BAD_CH_MAD_K, SCREEN_K, N_NEIGHBORS, EDGE_SEC = 3.5, 3.0, 4, 2
ISC_SANITY_MAX = 0.1
WIN_SEC, HOP_SEC = 5, 1
CLICK_MIN_SEC, CLICK_MAX_SEC = 0.5, 5
RCA_POWER, RCA_N_COMP = 0.6, 3
COH_NFFT, COH_STEP = 1024, WIN_SEC * FS - WIN_SEC * FS // 2   # coherence, 5 s Hamming window, 50% overlap, DFT 1024
EDGE = EDGE_SEC * FS
ALIGN_CH, ALIGN_W = list(range(0, 124, 8)), 70   # alignment check, 16 channels, search +-70 s around the DIN based onset
BANDPASS = butter(4, [1.0, 40.0], btype="band", fs=FS, output="sos")

N_SURR = int(next((a for a in sys.argv[1:] if a.isdigit()), 500))   # surrogate draws per stimulus and listen
NULL_METRICS = ("isc_r_spatial_filter", "isc_r_channel_mean", "isc_r_naive_mean", "rca_rc1_isc")

# Electrode coordinates from the Hydrocel_GSN_128_1_0.sfp shipped with NMED-T (same EGI 128 net, the NMED-H README says
# the clean montage is shared), not from an NMED-H file. Used for blink scoring, interpolation and the coordinate columns.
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
COORDS = np.array([l.split()[1:] for l in _EGI_COORDS_TEXT.strip().split("\n")], dtype=float)
FRONTALNESS = (COORDS[:, 1] - COORDS[:, 1].min()) / np.ptp(COORDS[:, 1])
NEIGHBOR_ORDER = np.argsort(np.linalg.norm(COORDS[:, None] - COORDS[None], axis=2), axis=1)


def electrode_cols(pathway: str, ch: int) -> dict:
    """Clean channels 0 to 123 are E1 to E124, channel 124 is the vertex Cz. Raw channels are E1 to E128."""
    name, (x, y, z) = ("Cz", CZ) if pathway != "raw" and ch == 124 else (f"E{ch + 1}", COORDS[ch])
    return {"electrode": name, "x": float(x), "y": float(y), "z": float(z)}


def sid(x) -> str:
    """Participant id from a MAT cell entry ('S12', 12, array(['S12'])) to 'S12'."""
    v = np.squeeze(x).item() if isinstance(x, np.ndarray) else x
    return "S" + str(int(str(int(v)) if isinstance(v, (int, float, np.number)) else re.sub(r"\D", "", str(v))))


def row(R: dict, stim: int, listen: str, subj: str) -> dict:
    return R.setdefault((stim, listen, subj), {"stim_id": stim, "song_id": (stim - 21) % 4 + 1,
                                               "condition": CONDS[(stim - 21) // 4], "listen": listen,
                                               "subject_id": subj})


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
    w, h = WIN_SEC * FS, HOP_SEC * FS
    return rowcorr(sliding_window_view(y, w)[::h], sliding_window_view(z, w)[::h])


def pair_isc(Y, windowed: bool = False):
    """Y (N, T). Mean pairwise Pearson r of each trace against all others, whole trace (N, 1) or per window (N, W).
    Unit norm traces make the sum over the others one dot product with the group sum minus the own unit term."""
    w, h = WIN_SEC * FS, HOP_SEC * FS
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
    f, p = welch(eeg, fs=FS, nperseg=min(256, eeg.shape[1]), axis=-1)
    return {n: p[:, (f >= lo) & (f <= hi)].mean(1) for n, (lo, hi) in BANDS.items()}


def isc_block(subject_eeg: dict, prefix: str, sink: list, pw: str, key: tuple, t0: float = 0.0):
    """Returns (results {subject: {field: value}}, channel rows). Spatial filter for subject i: PC1 of the mean of the
    OTHER subjects after dropping outlier channels and equalizing channel variance. Subject i and the others' mean go
    through that same filter, so nothing about subject i shaped it. Windowed ISC (same filter) goes to `sink`, window
    centers in seconds from audio onset (`t0` is the onset offset of the array)."""
    ids, n = list(subject_eeg), len(subject_eeg)
    if n < 3:
        log.warning(f"{pw} {key}: ISC block needs at least 3 subjects, got {n}, skipping.")
        return {}, []
    arrs = [subject_eeg[s] for s in ids]
    total = np.zeros(arrs[0].shape, dtype=np.float64)
    for a in arrs:
        total += a
    sd = np.median([a.std(1) for a in arrs], axis=0)
    keep = ~robust_bad(sd, SCREEN_K)
    wk = 1.0 / sd[keep]
    if not keep.all():
        log.info(f"{pw} {key}: spatial filter dropped channel(s) {np.flatnonzero(~keep).tolist()}")

    results, rows = {}, []
    for i, s in enumerate(ids):
        m = ((total - arrs[i]) / (n - 1)).astype(np.float32)
        mk = m[keep] * wk[:, None]
        g = np.linalg.eigh((mk @ mk.T).astype(np.float64))[1][:, -1] * wk
        pc = rowcorr(arrs[i], m)
        y, z = g @ arrs[i][keep], g @ m[keep]
        w = win_r(y, z)
        sink.append((pw, key[0], key[1], s, win_times(len(w), t0), w.astype("float32")))
        bp = band_power_by_channel(arrs[i])
        r = {f"{prefix}isc_r_naive_mean": finite_or_none(rowcorr(arrs[i].mean(0), m.mean(0))),
             f"{prefix}isc_r_spatial_filter": finite_or_none(rowcorr(y, z)),
             f"{prefix}isc_r_channel_mean": finite_or_none(np.nanmean(pc))}
        for b, v in bp.items():
            r[f"{prefix}{b}_power_mean"], r[f"{prefix}{b}_power_median"] = float(np.nanmean(v)), float(np.nanmedian(v))
        results[s] = r
        wt = np.zeros(len(keep))
        wt[keep] = g   # eigenvector sign is arbitrary, only the pattern means something
        rows.extend({"subject_id": s, "channel_index": ch, "isc_r": finite_or_none(x), "spatial_filter_weight": float(wt[ch]),
                     **{f"{b}_power": float(v[ch]) for b, v in bp.items()}} for ch, x in enumerate(pc))
    vals = [r[f"{prefix}isc_r_channel_mean"] for r in results.values() if r[f"{prefix}isc_r_channel_mean"] is not None]
    if vals and np.mean(vals) > ISC_SANITY_MAX:
        log.warning(f"{pw} {key}: mean channel ISC {np.mean(vals):.3f} is implausibly high for EEG "
                    f"(typical 0.01 to 0.05). Suspect a shared non neural artifact, do not trust this block.")
    return results, rows


def rca_block(subject_eeg: dict, sink: list, key: tuple):
    """Reliable components analysis (Dmochowski et al. 2014, corrca form) on one stimulus and listen. Within subject
    covariance Rw = (N-1) * sum_i R_ii, between subject covariance Rb = sum_{i!=j} R_ij, both from one group sum. Rw
    keeps only the PCA dims holding RCA_POWER of the power (at least RCA_N_COMP). The generalized eigenvalue is the
    mean pairwise correlation of the component. Returns (results {subject: {...}}, group rows for the channel CSV)."""
    ids, N = list(subject_eeg), len(subject_eeg)
    S = np.zeros(subject_eeg[ids[0]].shape, dtype="float64")
    Rs = 0
    for s in ids:
        x = subject_eeg[s].astype("float64")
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

    Y = np.stack([np.stack([Wf[:, c] @ subject_eeg[s] for s in ids]) for c in range(RCA_N_COMP)])   # (C, N, T)
    isc = [pair_isc(Y[c])[:, 0] for c in range(RCA_N_COMP)]
    win = pair_isc(Y[0], windowed=True)
    times = win_times(win.shape[1], 0.0)
    results = {}
    for i, s in enumerate(ids):
        results[s] = {"rca_k": K, **{f"rca_rc{c + 1}_isc": float(isc[c][i]) for c in range(RCA_N_COMP)},
                      **{f"rca_rc{c + 1}_coeff": float(ev[order][c]) for c in range(RCA_N_COMP)}}
        sink.append(("rca", key[0], key[1], s, times, win[i].astype("float32")))
    log.info(f"stim {key[0]}{key[1]}: own RCA kept {K} PCA dims, RC1 mean pairwise ISC {np.mean(isc[0]):.4f}")
    group = [{"stim_id": key[0], "listen": key[1], "pathway": "rca", "subject_id": "group", "channel_index": ch,
              **{f"rc{c + 1}_{n}": float(M[ch, c]) for c in range(RCA_N_COMP) for n, M in (("w", Wf), ("a", Af))}}
             for ch in range(len(keep))]
    return results, group


# ---------------------------------------------------------------------------
# RAW PATHWAY CLEANING
# ---------------------------------------------------------------------------
def prep_raw_segment(seg):
    """Median centering (large DC offsets survive the EGI filter), 1 to 40 Hz bandpass, EDGE_SEC trimmed per side."""
    seg = seg.astype("float32")
    seg -= np.median(seg, axis=1, keepdims=True)
    return sosfiltfilt(BANDPASS, seg, axis=1)[:, EDGE:-EDGE].astype("float32")


def ncc(R, T):
    """Normalized cross correlation of template T at every valid shift of R."""
    num = correlate(R, T, mode="valid", method="fft")
    c = np.r_[0, np.cumsum(R.astype("float64") ** 2)]
    return num / np.sqrt((c[len(T):] - c[:-len(T)]) * (T.astype("float64") ** 2).sum())


def align_trial(X, o: int, n: int, tp_path: Path) -> dict:
    """Where does the authors' clean epoch sit in the raw recording? The clean template (16 channels, 1 to 40 Hz, edges
    trimmed) is slid over the raw region ALIGN_W s either side of the DIN based onset `o`. offset_ms is the clean epoch start
    minus `o` (0 = aligned, resolution one 125 Hz sample = 8 ms), r_other the best r more than 5 samples from the peak."""
    T = np.load(tp_path)
    s0, s1 = max(o - ALIGN_W * FS, 0), min(o + n + ALIGN_W * FS, X.shape[1])
    c = np.mean([ncc(r, t) for r, t in zip(prep_raw_segment(X[ALIGN_CH, s0:s1]), T)], axis=0)
    j, rest = int(c.argmax()), np.ones(len(c), bool)
    rest[max(j - 5, 0):j + 6] = False
    return {"offset_ms": (s0 + j - o) * DECIM, "r_best": float(c[j]), "r_at_onset": float(c[o - s0]), "r_other": float(c[rest].max())}


def interpolate_bad(arr, bad):
    good = ~bad
    for b in np.flatnonzero(bad):
        arr[b] = arr[NEIGHBOR_ORDER[b][good[NEIGHBOR_ORDER[b]]][:N_NEIGHBORS]].mean(0)
    return arr


def blink_ica_clean(arr, fs: int):
    """One FastICA on `arr` (chan, T). A component counts as a blink only if its loading correlates with frontal
    electrode position (> 0.5) AND its kurtosis or low frequency (< 4 Hz) power is a robust outlier among the
    components. Subtracts only the flagged components. Returns (cleaned float32, n_removed, converged)."""
    from scipy.stats import kurtosis
    from sklearn.decomposition import FastICA

    ica = FastICA(n_components=min(ICA_COMPONENTS, arr.shape[0]), random_state=0, max_iter=ICA_MAX_ITER,
                  tol=ICA_TOL, whiten="unit-variance")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        S = ica.fit_transform(arr.T)
    A = ica.mixing_
    f, p = welch(S.T, fs=fs, nperseg=min(1024, S.shape[0]), axis=-1)
    low, kurt = p[:, f < 4].sum(1) / p.sum(1), kurtosis(S, axis=0)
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
# DIN_1 PARSING (4 x N cell array, row 0 label, row 1 time in ms)
# ---------------------------------------------------------------------------
def parse_din(d):
    """Row 0 is a 4 character label ("DIN" left truncated as the code grows: DIN1, DI10, D128), the trigger code is its
    trailing digits. Row 1 is the onset in ms, converted to 125 Hz samples (README: round(onset / 8)).
    Returns [(code, sample)] sorted by time."""
    ev = []
    for c in range(d.shape[1]):
        lab, t = (np.squeeze(d[i, c]).item() for i in (0, 1))
        m = re.search(r"(\d+)$", str(lab))
        if m:
            ev.append((int(m.group(1)), int(round(float(t) / DECIM))))
    return sorted(ev, key=lambda e: e[1])


def trial_table(ev: list, subj: str = "") -> dict:
    """{stim: {trigger, onset, click, ev}}, times in 125 Hz samples. Onset follows the README: the first 128 click after
    the trial trigger (21 to 36) minus 1 s. Clicks sit at 1 s + 60 s * k into the audio, so a missing first click falls
    back to the next one. No usable click means the trigger is the onset. `ev` holds the events from the trigger up to
    the next trial trigger."""
    starts = [(t, c) for c, t in ev if 21 <= c <= 36]
    table = {}
    for i, (t, c) in enumerate(starts):
        nxt = starts[i + 1][0] if i + 1 < len(starts) else float("inf")
        u = next((u for k, u in ev if k == 128 and t + CLICK_MIN_SEC * FS < u < nxt), None)
        click, lead = None, FS
        if u is not None:
            k = round(((u - t) / FS - 1) / 60)
            if 0 <= (u - t) / FS - 1 - 60 * k <= CLICK_MAX_SEC:
                click, lead = u, FS + 60 * k * FS
                if k:
                    log.warning(f"subj {subj} stim {c}: first {k} click(s) missing, onset taken from click {k + 1}.")
        if click is None:
            log.warning(f"subj {subj} stim {c}: no usable 128 click after the trigger, using the trigger as onset.")
        table[c] = {"trigger": t, "onset": t if click is None else click - lead, "click": click is not None,
                    "ev": [(k, u) for k, u in ev if t <= u < nxt]}
    return table


def trial_meta(d: dict, pos: int) -> dict:
    rates = [k for k, _ in d["ev"] if 1 <= k <= 9]
    if len(rates) != len(Q):
        log.warning(f"trial at {d['trigger'] / FS:.1f}s has {len(rates)} key presses, expected {len(Q)}.")
    rates = (rates + [None] * len(Q))[:len(Q)]
    return {"raw_trigger_sec": d["trigger"] / FS, "raw_onset_sec": d["onset"] / FS,
            "raw_click_lag_sec": (d["onset"] - d["trigger"]) / FS if d["click"] else None,
            "raw_play_position": pos, "raw_din_events": " ".join(f"{k}:{u / FS:.3f}" for k, u in d["ev"]),
            **{f"din_{q}": r for q, r in zip(Q, rates)}}


def process_raw_subject(files: list, subj: str, lens: dict, tmp: Path):
    """Both recordings -> trial segments -> one bad channel pass and one blink ICA over all trials together -> per
    segment median centering. Returns ({(stim, listen): (128, T) float32}, qc dict, {(stim, listen): meta}, alignment rows)."""
    segs, meta, order, align = {}, {}, defaultdict(list), []
    for p, l in files:
        mat = sio.loadmat(str(p), variable_names=["X", "DIN_1"])
        X, ev = mat["X"][:N_CH], parse_din(mat["DIN_1"])
        if ev and ev[-1][1] > X.shape[1]:
            log.warning(f"subj {subj} {p.name}: last DIN event is past the recording, DIN time unit may be wrong.")
        for c, d in trial_table(ev, subj).items():
            key, n, o = (c, l), lens.get(c), d["onset"]
            if c not in order[l]:
                order[l].append(c)
            m = trial_meta(d, order[l].index(c) + 1)
            if n and 0 <= o and o + n <= X.shape[1]:
                segs[key], meta[key] = prep_raw_segment(X[:, o:o + n]), m
                tp = tmp / f"tp_{c}_{l}_{subj}.npy"
                if tp.exists():
                    align.append({"stim_id": c, "listen": l, "subject_id": subj, **align_trial(X, o, n, tp)})
            else:
                log.warning(f"subj {subj} {p.name} stim {c}: segment missing or cut off, skipped here.")
                meta.setdefault(key, m)
        del mat, X
    if not segs:
        raise ValueError("no usable trial segments")
    keys = sorted(segs)
    sizes = [segs[k].shape[1] for k in keys]
    arr = np.concatenate([segs.pop(k) for k in keys], axis=1)
    bad = robust_bad(arr.std(1), BAD_CH_MAD_K)
    if bad.sum() > 0.2 * arr.shape[0]:
        log.warning(f"subj {subj}: {int(bad.sum())} of {arr.shape[0]} channels flagged bad, check this recording.")
    arr, n_removed, converged = blink_ica_clean(interpolate_bad(arr, bad), FS)
    log.info(f"subj {subj}: {len(keys)} trials, {int(bad.sum())} bad channel(s) interpolated, {n_removed} blink "
             f"component(s) removed, ICA {'converged' if converged else 'DID NOT converge'}")
    out, st = {}, 0
    for k, n in zip(keys, sizes):
        seg = arr[:, st:st + n]
        out[k], st = seg - np.median(seg, axis=1, keepdims=True), st + n
    return out, {"raw_n_bad_channels": int(bad.sum()), "raw_n_ica_removed": n_removed,
                 "raw_ica_converged": converged}, meta, align


# ---------------------------------------------------------------------------
# STEPS
# ---------------------------------------------------------------------------
def load_assignment() -> dict:
    mat = sio.loadmat(str(ROOT / "stimAssignment.mat"))
    a = next(v for k, v in mat.items() if not k.startswith("__"))   # README says songAssignment, the file says stimAssignment
    return {21 + k: [sid(a[k, i]) for i in range(a.shape[1])] for k in range(a.shape[0])}


def run_behavior(R: dict, A: dict):
    """behaveStruct{k}: 12 x 4 participant by question, rows follow stimAssignment row k."""
    for l in "ab":
        bs = sio.loadmat(str(ROOT / f"behaveStruct_{l}.mat"))["behaveStruct"]
        for k in range(len(bs)):
            for i, s in enumerate(A[21 + k]):
                row(R, 21 + k, l, s).update({f"rating_{q}": float(bs[k, 0][i, j]) for j, q in enumerate(Q)})


def coherence_frame(Y, stim: int, subs: list) -> pd.DataFrame:
    """Inter-subject magnitude squared coherence and cross spectrum phase of the dataset's RC1 trials (Y is (24, T), first 12
    trials listen a), one against all as in Kaneshiro et al. 2020: 5 s Hamming window, 50% overlap, DFT 1024 (0.122 Hz bins,
    0 to 62.5 Hz). Coherence of a trial is the mean over the 23 pairwise coherences with the other trials. Phase is the
    circular mean of the 23 pairwise cross spectrum angles (angle of X_i conj(X_j))."""
    n, w = len(Y), WIN_SEC * FS
    X = np.fft.rfft(sliding_window_view(Y, w, axis=1)[:, ::COH_STEP] * np.hamming(w), n=COH_NFFT, axis=-1)   # (n, seg, freq)
    P = np.einsum("isf,jsf->ijf", X, X.conj()) / X.shape[1]
    d = np.einsum("iif->if", P).real
    coh = np.abs(P) ** 2 / (d[:, None] * d[None])
    off = ~np.eye(n, dtype=bool)
    mc = np.stack([coh[i][off[i]].mean(0) for i in range(n)])
    ph = np.stack([np.angle(np.exp(1j * np.angle(P[i][off[i]])).mean(0)) for i in range(n)])
    f = np.fft.rfftfreq(COH_NFFT, 1 / FS)
    return pd.DataFrame({"stim_id": stim, "listen": np.repeat(["a"] * 12 + ["b"] * 12, len(f)), "subject_id": np.repeat(subs * 2, len(f)),
                         "freq_hz": np.tile(f, n), "coherence": mc.ravel(), "cpsd_phase_rad": ph.ravel()})


def dataset_rca_rows(cond: str, rca: dict) -> list:
    """Everything in rcaOut_{cond}.mat except W and A (those go to the channel CSV) and dataOut, long format."""
    r = [{"condition": cond, "item": k, "row": i, "col": j, "value": float(rca[k][i, j])}
         for k in ("Rxx", "Rxy", "Ryy") for i, j in np.ndindex(rca[k].shape)]
    r += [{"condition": cond, "item": "dGen", "row": i, "col": 0, "value": float(v)} for i, v in enumerate(rca["dGen"].ravel())]
    r += [{"condition": cond, "item": k, "row": 0, "col": 0, "value": float(np.squeeze(rca[k]))} for k in ("nReg", "nComp", "fs")]
    r += [{"condition": cond, "item": "rcaFilenames", "row": i, "col": 0, "value": str(np.squeeze(v))}
          for i, v in enumerate(np.ravel(rca["rcaFilenames"]))]
    return r


def run_clean(R: dict, sink: list, chrows: list, lens: dict, A: dict, dsrca: list, coh: list, rcs: dict, tmp: Path):
    for k, cond in enumerate(CONDS):
        rca = sio.loadmat(str(ROOT / "RCA_output" / f"rcaOut_{cond}.mat"))
        W, dgen = rca["W"], rca["dGen"].ravel()
        dsrca.extend(dataset_rca_rows(cond, rca))
        chrows.extend({"condition": cond, "pathway": "dataset_rca", "channel_index": ch,
                       **{f"rc{c + 1}_{n}": float(M[ch, c]) for c in range(W.shape[1]) for n, M in (("w", W), ("a", rca["A"]))}}
                      for ch in range(W.shape[0]))
        for j in range(4):
            stim = 21 + 4 * k + j
            Yd = rca["dataOut"][j, 0]   # (T, 5, 24), listens pooled, first 12 trials are listen a
            dsc = [pair_isc(Yd[:, c, :].T)[:, 0] for c in range(Yd.shape[1])]
            dwin = pair_isc(Yd[:, 0, :].T, windowed=True)   # the paper's 5 s ISC courses, RC1, 24 pooled trials
            dtimes = win_times(dwin.shape[1], 0.0)
            coh.append(coherence_frame(Yd[:, 0, :].T, stim, A[stim]))
            rcs[f"stim{stim}"], rcs[f"subj{stim}"] = Yd.transpose(2, 1, 0).astype("float32"), np.array(A[stim] * 2)   # (24, 5, T)
            for li, l in enumerate("ab"):
                path = ROOT / f"CleanEEG_aggregatedByStimulus_{cond}" / f"song{stim}_{l}_Imputed.mat"
                try:
                    mat = sio.loadmat(str(path))
                    eeg, subs = mat[f"data{stim}_{l}"], [sid(v) for v in np.squeeze(mat[f"subs{stim}_{l}"])]
                except Exception as e:
                    log.warning(f"{path.name}: FAILED to load -- {type(e).__name__}: {e}")
                    continue
                lens[stim] = eeg.shape[1]
                if subs != A[stim]:
                    log.warning(f"ASSIGNMENT CHECK {path.name}: subs differ from stimAssignment row ({subs} vs {A[stim]}).")
                if Yd.shape[0] == eeg.shape[1]:
                    r = [np.corrcoef(W[:, 0] @ eeg[:, :, i], Yd[:, 0, 12 * li + i])[0, 1] for i in range(eeg.shape[2])]
                    log.info(f"RCA OUT CHECK stim {stim}{l}: our projection vs dataOut RC1, min r={np.min(r):.4f}")
                else:
                    log.warning(f"RCA OUT CHECK stim {stim}{l}: dataOut length {Yd.shape[0]} != clean length {eeg.shape[1]}.")
                eeg = eeg.astype("float32")
                eeg -= np.median(eeg, axis=1, keepdims=True)
                se = {s: np.ascontiguousarray(eeg[:, :, i]) for i, s in enumerate(subs)}
                del eeg
                for s in subs:   # templates for the alignment check in the raw pass
                    np.save(tmp / f"tp_{stim}_{l}_{s}.npy", sosfiltfilt(BANDPASS, se[s][ALIGN_CH], axis=1)[:, EDGE:-EDGE].astype("float32"))
                res, rows = isc_block(se, "", sink, "imputed", (stim, l))
                rres, rrows = rca_block(se, sink, (stim, l))
                chrows.extend({"stim_id": stim, "listen": l, "pathway": "imputed", **d} for d in rows)
                chrows.extend(rrows)
                for i, s in enumerate(subs):
                    sink.append(("dataset_rca", stim, l, s, dtimes, dwin[12 * li + i].astype("float32")))
                    r_ = row(R, stim, l, s)
                    r_.update(res.get(s, {}))
                    r_.update(rres.get(s, {}))
                    r_.update({f"nmedh_rca_rc{c + 1}_isc": float(dsc[c][12 * li + i]) for c in range(len(dsc))})
                    r_.update({f"nmedh_rca_coeff{c + 1}": float(dgen[c]) for c in range(len(dsc))})


def run_raw(R: dict, sink: list, chrows: list, lens: dict, tmp: Path) -> list:
    rec = defaultdict(list)
    for p in sorted(ROOT.glob("RawEEG_individualRecordings_*/S*_raw.mat")):
        m = re.fullmatch(r"S(\d+)_(\d)([ab]?)_raw\.mat", p.name)
        if m:
            rec[f"S{int(m[1])}"].append((p, "a" if m[2] == "1" else "b"))   # recording 1 is listen a, 2, 2a, 2b are listen b
    log.info(f"Found {len(rec)} raw participants, {sum(map(len, rec.values()))} recordings (README: 48, 97).")
    per, align = defaultdict(dict), []
    for s, files in rec.items():
        try:
            out, qc, meta, al = process_raw_subject(files, s, lens, tmp)
        except Exception as e:
            log.warning(f"subj {s}: FAILED -- {type(e).__name__}: {e}")
            continue
        align.extend(al)
        for key, m in meta.items():
            row(R, key[0], key[1], s).update(m)
        for key, a in out.items():
            np.save(tmp / f"{key[0]}_{key[1]}_{s}.npy", a)
            per[key][s] = tmp / f"{key[0]}_{key[1]}_{s}.npy"
            row(R, key[0], key[1], s).update(qc)
    for key, d in sorted(per.items()):
        res, rows = isc_block({s: np.load(p) for s, p in d.items()}, "raw_", sink, "raw", key, EDGE_SEC)
        for s, r in res.items():
            row(R, key[0], key[1], s).update(r)
        chrows.extend({"stim_id": key[0], "listen": key[1], "pathway": "raw", **x} for x in rows)
    return align


# ---------------------------------------------------------------------------
# SURROGATE NULLS (clean pathway, nulls mode)
# ---------------------------------------------------------------------------
def run_check():
    """Spot check against the raw DIN logs, behaveStruct, rcaOut and the clean files with separate code, next to the feature matrix.
    Raw side, for three participants (first of stim 21, S15 whose recording 2 is split in 2a and 2b, last of stim 36), every trial
    they have: trigger, onset, play position, the four DIN key presses, and the ratings in behaveStruct against the matrix. Clean
    side, for stim 21 listen a and stim 36 listen b and the first, middle and last participant of each file: channel mean and spatial
    filter ISC, four band powers (mean and median over channels), and the dataset's own RCA RC1 ISC and coefficient recomputed from
    rcaOut dataOut and dGen. The raw pathway ISC is not rechecked, that needs the blink ICA of every participant. Mismatches are
    logged as warnings."""
    fm = pd.read_csv(OUT / "nmed_h_feature_matrix.csv")
    A, res = load_assignment(), []
    bs = {l: sio.loadmat(str(ROOT / f"behaveStruct_{l}.mat"))["behaveStruct"] for l in "ab"}

    def cmp(what, a, b, tol):
        res.append((what, a, b, bool(a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol)))

    def mrow(c, l, s):
        r = fm[(fm.stim_id == c) & (fm.listen == l) & (fm.subject_id == s)]
        return r.iloc[0] if len(r) else None

    cmp("matrix row count", len(fm), 384, 0)
    picks = list(dict.fromkeys(s for s in (A[21][0], "S15", A[36][-1]) if s in set(fm.subject_id)))
    for s in picks:
        exp, order = {}, {"a": [], "b": []}
        for p in sorted(ROOT.glob(f"RawEEG_individualRecordings_*/{s}_*_raw.mat")):
            m = re.fullmatch(r"S(\d+)_(\d)([ab]?)_raw\.mat", p.name)
            if not m:
                continue
            l = "a" if m[2] == "1" else "b"
            ev = parse_din(sio.loadmat(str(p), variable_names=["DIN_1"])["DIN_1"])
            starts = [(t, c) for c, t in ev if 21 <= c <= 36]
            for i, (t, c) in enumerate(starts):
                nxt = starts[i + 1][0] if i + 1 < len(starts) else float("inf")
                if c not in order[l]:
                    order[l].append(c)
                u = next((u for k, u in ev if k == 128 and t + CLICK_MIN_SEC * FS < u < nxt), None)
                on = t
                if u is not None:
                    k = round(((u - t) / FS - 1) / 60)
                    if 0 <= (u - t) / FS - 1 - 60 * k <= CLICK_MAX_SEC:
                        on = u - (1 + 60 * k) * FS
                exp[c, l] = (t, on, order[l].index(c) + 1, [k for k, v in ev if t <= v < nxt and 1 <= k <= 9][:len(Q)])
        if not exp:
            log.warning(f"{s}: no raw recordings found, skipped.")
        for (c, l), (t, on, pos, keys) in exp.items():
            r = mrow(c, l, s)
            if r is None:
                log.warning(f"{s} stim {c}{l}: raw trial has no matrix row.")
                continue
            cmp(f"{s} stim {c}{l} trigger sec", t / FS, r.raw_trigger_sec, 6e-5 * t / FS + 1e-6)
            cmp(f"{s} stim {c}{l} onset sec", on / FS, r.raw_onset_sec, 6e-5 * abs(on) / FS + 1e-6)
            cmp(f"{s} stim {c}{l} play position", pos, r.raw_play_position, 0)
            i = A[c].index(s)
            for j, q in enumerate(Q):
                rating = float(bs[l][c - 21, 0][i, j])
                cmp(f"{s} stim {c}{l} DIN {q} vs matrix", keys[j] if j < len(keys) else None, r[f"din_{q}"], 0)
                cmp(f"{s} stim {c}{l} DIN {q} vs behaveStruct", keys[j] if j < len(keys) else None, rating, 0)
                cmp(f"{s} stim {c}{l} matrix {q} vs behaveStruct", r[f"rating_{q}"], rating, 0)

    for stim, l in ((21, "a"), (36, "b")):
        k, j = (stim - 21) // 4, (stim - 21) % 4
        path = ROOT / f"CleanEEG_aggregatedByStimulus_{CONDS[k]}" / f"song{stim}_{l}_Imputed.mat"
        mat = sio.loadmat(str(path), variable_names=[f"data{stim}_{l}", f"subs{stim}_{l}"])
        subs = [sid(v) for v in np.squeeze(mat[f"subs{stim}_{l}"])]
        x = mat[f"data{stim}_{l}"].astype("float64")
        del mat
        x -= np.median(x, axis=1, keepdims=True)
        sd = np.median(x.std(1), axis=1)
        keep = ~robust_bad(sd, SCREEN_K)
        rca = sio.loadmat(str(ROOT / "RCA_output" / f"rcaOut_{CONDS[k]}.mat"))
        Y = rca["dataOut"][j, 0][:, 0, :]   # RC1, (T, 24), first 12 trials are listen a
        C = np.corrcoef(Y.T)
        for i in (0, len(subs) // 2, len(subs) - 1):
            s, r = subs[i], mrow(stim, l, subs[i])
            m, xi = np.delete(x, i, axis=2).mean(2), x[:, :, i]
            u = np.linalg.svd(m[keep] / sd[keep, None], full_matrices=False)[0][:, 0] / sd[keep]
            cmp(f"{s} stim {stim}{l} channel mean ISC", np.mean([np.corrcoef(xi[c], m[c])[0, 1] for c in range(len(xi))]), r.isc_r_channel_mean, 1e-4)
            cmp(f"{s} stim {stim}{l} spatial filter ISC", np.corrcoef(u @ xi[keep], u @ m[keep])[0, 1], r.isc_r_spatial_filter, 1e-4)
            pw = [welch(c, fs=FS, nperseg=256) for c in xi]
            for n, (lo, hi) in BANDS.items():
                v = [p[(f >= lo) & (f <= hi)].mean() for f, p in pw]
                cmp(f"{s} stim {stim}{l} {n} power mean", np.mean(v), r[f"{n}_power_mean"], 1e-3)
                cmp(f"{s} stim {stim}{l} {n} power median", np.median(v), r[f"{n}_power_median"], 1e-3)
            t = (0 if l == "a" else 12) + i
            cmp(f"{s} stim {stim}{l} dataset RCA RC1 ISC", (C[t].sum() - 1) / (len(C) - 1), r.nmedh_rca_rc1_isc, 1e-4)
            cmp(f"{s} stim {stim}{l} dataset RCA coeff 1", float(rca["dGen"].ravel()[0]), r.nmedh_rca_coeff1, 1e-4)
        del x
    for what, a_, b_, ok_ in res:
        if "ISC" in what or "power mean" in what:
            log.info(f"CHECK {what}: recomputed {a_:.5f} vs matrix {b_:.5f}")
        if not ok_:
            log.warning(f"CHECK MISMATCH {what}: file side {a_} vs matrix {b_}")
    log.info(f"CHECK SUMMARY {sum(r_[3] for r_ in res)}/{len(res)} comparisons agree for {', '.join(picks)} (raw) and stim 21a, 36b (clean)")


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
    nw = len(range(0, T - WIN_SEC * FS + 1, HOP_SEC * FS))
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
    pd.concat(draws, ignore_index=True).to_csv(OUT / f"{stem}_isc_null.csv", index=False, float_format="%.5g")
    s = pd.DataFrame(summ)
    s.to_csv(OUT / f"{stem}_isc_null_summary.csv", index=False, float_format="%.5g")
    pd.DataFrame(wsumm).to_csv(OUT / f"{stem}_windowed_null_summary.csv", index=False, float_format="%.5g")
    log.info(f"Wrote {len(s)} null summary rows ({len(draws)} metric blocks, {N_SURR} draws each) -> {OUT}")
    fmp = OUT / f"{stem}_feature_matrix.csv"
    if fmp.exists():
        o = pd.read_csv(fmp).groupby(keys)[list(NULL_METRICS)].mean().reset_index().melt(id_vars=keys, var_name="metric", value_name="obs")
        for k, g in s.merge(o, on=keys + ["metric"]).groupby("metric"):
            log.info(f"NULL CHECK {k}: observed group mean above null p99 in {int((g.obs > g.group_p99).sum())}/{len(g)} blocks, "
                     f"median observed {g.obs.median():.4f} vs median null p99 {g.group_p99.median():.4f}")


def run_nulls():
    draws, summ, wsumm = [], [], []
    for k, cond in enumerate(CONDS):
        for j in range(4):
            stim = 21 + 4 * k + j
            for l in "ab":
                path = ROOT / f"CleanEEG_aggregatedByStimulus_{cond}" / f"song{stim}_{l}_Imputed.mat"
                try:
                    eeg = sio.loadmat(str(path), variable_names=[f"data{stim}_{l}"])[f"data{stim}_{l}"].astype("float32")
                except Exception as e:
                    log.warning(f"{path.name}: FAILED to load -- {type(e).__name__}: {e}")
                    continue
                eeg -= np.median(eeg, axis=1, keepdims=True)
                res, win = null_block(eeg, N_SURR, 2 * stim + (l == "b"))
                key = {"stim_id": stim, "condition": cond, "listen": l}
                dd, ss = null_tables(key, res)
                draws += dd
                summ += ss
                wsumm += window_null_row(key, win)
                log.info(f"stim {stim}{l}: {N_SURR} surrogate draws done")
    write_nulls(draws, summ, wsumm, ["stim_id", "listen"], "nmed_h")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "nulls" in sys.argv[1:]:
        return run_nulls()
    if "check" in sys.argv[1:]:
        return run_check()
    A = load_assignment()
    R, sink, chrows, lens, dsrca, coh, rcs = {}, [], [], {}, [], [], {}
    run_behavior(R, A)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        run_clean(R, sink, chrows, lens, A, dsrca, coh, rcs, Path(tmp))
        align = run_raw(R, sink, chrows, lens, Path(tmp))

    fm = pd.DataFrame(list(R.values())).sort_values(["stim_id", "listen"], kind="stable")
    fm.to_csv(OUT / "nmed_h_feature_matrix.csv", index=False, float_format="%.5g")
    log.info(f"Wrote {len(fm)} rows x {fm.shape[1]} columns -> {OUT / 'nmed_h_feature_matrix.csv'}")
    ch = pd.DataFrame([{**d, **electrode_cols(d["pathway"], d["channel_index"])} for d in chrows])
    ch.to_csv(OUT / "nmed_h_channel_isc.csv", index=False, float_format="%.5g")
    w = pd.concat([pd.DataFrame({"pathway": p, "stim_id": c, "listen": l, "subject_id": s, "time_sec": t, "isc": v})
                   for p, c, l, s, t, v in sink], ignore_index=True)
    w.to_csv(OUT / "nmed_h_windowed_isc.csv", index=False, float_format="%.4g")
    al = pd.DataFrame(align).sort_values(["stim_id", "listen"], kind="stable")
    al.to_csv(OUT / "nmed_h_alignment.csv", index=False, float_format="%.5g")
    pd.DataFrame(dsrca).to_csv(OUT / "nmed_h_dataset_rca.csv", index=False, float_format="%.8g")
    np.savez_compressed(OUT / "nmed_h_dataset_rca_components.npz", fs=FS, listen=np.array(list("a" * 12 + "b" * 12)), **rcs)
    co = pd.concat(coh, ignore_index=True)
    co.to_csv(OUT / "nmed_h_coherence.csv", index=False, float_format="%.5g")
    m = co[co.freq_hz.between(1, 12) & ((co.stim_id - 21) // 4 != 2)].assign(song=lambda d: (d.stim_id - 21) % 4 + 1)
    for song, g in m.groupby(["song", "freq_hz"]).coherence.mean().groupby(level=0):
        f0 = g.idxmax()[1]
        log.info(f"COHERENCE CHECK song {song}: strongest inter-subject coherence peak in 1 to 12 Hz at {f0:.2f} Hz (mean {g.max():.3f}), "
                 "paper reports 5.2 Hz for song 1 and dominant peaks mostly at 5 to 7 Hz")
    log.info(f"Wrote {len(ch)} channel rows, {len(w)} windowed rows, {len(al)} alignment rows, {len(dsrca)} dataset RCA rows -> {OUT}")
    far = al[al.offset_ms.abs() > 12]
    log.info(f"ALIGNMENT CHECK: {len(al) - len(far)}/{len(al)} trials within 12 ms of the DIN based onset, median offset "
             f"{al.offset_ms.median():.0f} ms, median peak ratio {(al.r_best / al.r_other).median():.1f}")
    if len(far):
        log.info("ALIGNMENT CHECK trials beyond 12 ms (a sharp peak is a real offset, r_best near r_other a flat plateau):\n"
                 + far.round(3).to_string(index=False))

    g = w[w.pathway.isin(["imputed", "raw"])].groupby(["pathway", "stim_id", "listen", "time_sec"]).isc.mean().unstack(0).dropna()
    if {"imputed", "raw"} <= set(g.columns) and len(g):
        r = g.groupby(level=["stim_id", "listen"]).apply(lambda x: x["imputed"].corr(x["raw"]))
        log.info(f"WINDOWED ISC clean vs raw group courses over {len(r)} blocks: median r={r.median():.3f}, min r={r.min():.3f}, "
                 f"mean ISC clean={w[w.pathway == 'imputed'].isc.mean():.4f} raw={w[w.pathway == 'raw'].isc.mean():.4f}")
    for q in Q:
        if f"din_{q}" in fm and f"rating_{q}" in fm:
            k = fm[[f"din_{q}", f"rating_{q}"]].dropna()
            log.info(f"RATING CHECK {q}: DIN_1 key press equals behaveStruct in {int((k.iloc[:, 0] == k.iloc[:, 1]).sum())}/{len(k)} trials")
    for c in ("isc_r_spatial_filter", "isc_r_channel_mean", "raw_isc_r_spatial_filter", "rca_rc1_isc", "nmedh_rca_rc1_isc"):
        if c in fm:
            log.info(f"SUMMARY {c} by condition: " + ", ".join(f"{k} {v:.4f}" for k, v in fm.groupby("condition")[c].mean().reindex(CONDS).items()))


if __name__ == "__main__":
    main()
