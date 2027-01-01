"""Do healthy listeners' brain waves share a response to music? (NMED)

Fixed in audoc.txt: a dataset shows a shared response when it beats its surrogate null (p < .05).
The rules do not name the items below, so this script fixes them before any test is run:
  measure: leave one out spatial filter ISC (main measure of the extraction), the other three sit beside it.
  dataset test: intact music only, averaged over its blocks, against the same average of each surrogate draw.
  p = (1 + draws at or above the observed value) / (1 + draws).
Healthy listeners only. EEG supports the healthy brain claim only.
"""
import numpy as np
import pandas as pd
from scipy import stats

from common import ALPHA, ROOT, plt, save, write

METRICS = {"isc_r_spatial_filter": "spatial_filter", "isc_r_channel_mean": "channel_mean",
           "isc_r_naive_mean": "naive_mean", "rca_rc1_isc": "rca_rc1"}
MAIN = "isc_r_spatial_filter"
N_DRAW = 500
# dataset: block columns, rows holding intact music
DATASETS = {"t": (["song_id"], lambda f: f.song_id.notna()),
            "h": (["stim_id", "listen"], lambda f: f.condition == "orig"),
            "m": (["stim_id"], lambda f: f.stim_id == 21),
            "e": (["condition"], lambda f: f.condition == 22)}
E_NAMES = {122: "noise before intact", 22: "intact", 123: "noise before scrambled", 23: "scrambled"}
HEAD = ("# Healthy listeners, EEG, supporting evidence only. NMED T and NMED E were already seen (audoc.txt).\n"
        "# The extraction also printed a chance level pass count for all four sets, so none is a blind test.\n")


def load(ds, keys):
    """Listener by block values and surrogate draws, checked against each other."""
    path = ROOT / "processed" / "nmed" / ds / f"nmed_{ds}"
    want = {*keys, "condition", "subject_id", *METRICS}
    f = pd.read_csv(f"{path}_feature_matrix.csv", usecols=lambda c: c in want).dropna(subset=list(METRICS))
    null = pd.read_csv(f"{path}_isc_null.csv")
    n = f.groupby(keys).size().rename("n").reset_index()
    s = pd.read_csv(f"{path}_isc_null_summary.csv").merge(n, on=keys)
    assert len(s) == len(null) // N_DRAW and (s.n == s.n_subject).all(), f"nmed_{ds}: data and surrogates differ"
    return f, null


def test(f, null, keys, metric):
    """Group ISC averaged over the blocks in f, against the same average in each surrogate draw."""
    blocks = f.groupby(keys)[metric].mean()
    d = null[null.metric == metric].merge(blocks.reset_index()[keys], on=keys)
    assert len(d) == len(blocks) * N_DRAW, "surrogate draws missing"
    draws = d.groupby("draw").group_mean.mean().to_numpy()
    x = f.groupby("subject_id")[metric].mean()  # one value per listener
    obs = blocks.mean()
    assert np.isclose(x.mean(), obs), "unbalanced blocks"
    low, high = stats.t.interval(0.95, len(x) - 1, loc=obs, scale=x.sem())
    p = (1 + (draws >= obs).sum()) / (1 + len(draws))
    return {"n_listeners": len(x), "isc": obs, "ci_low": low, "ci_high": high, "null_mean": draws.mean(),
            "null_p95": np.quantile(draws, 0.95), "d": (obs - draws.mean()) / x.std(), "p": p,
            "beats_null": p < ALPHA}


def isc_table():
    rows = []
    for ds, (keys, intact) in DATASETS.items():
        f, null = load(ds, keys)
        music = f[intact(f)]
        for metric, name in METRICS.items():
            base = {"dataset": ds, "metric": name}
            rows.append({**base, "scope": "dataset", "block": "all intact", "condition": "intact",
                         **test(music, null, keys, metric)})
            for key, g in f.groupby(keys):
                cond = E_NAMES[key[0]] if ds == "e" else g.condition.iloc[0] if "condition" in g else "intact"
                rows.append({**base, "scope": "block", "block": f"{int(key[0])}{''.join(key[1:])}",
                             "condition": cond, **test(g, null, keys, metric)})
    return pd.DataFrame(rows)


def figure(res):
    rows = res[(res.scope == "block") & (res.metric == METRICS[MAIN])]
    panels = {"t": ("a  NMED T, 10 songs", range(10), [str(i) for i in range(1, 11)]),
              "h": ("b  NMED H, 4 songs, 4 versions, 2 listens", [3.5, 11.5, 19.5, 27.5],
                    ["intact", "reversed", "phase\nscrambled", "measures\nshuffled"]),
              "m": ("c  NMED M, Piano Phase", range(5),
                    ["original", "abrupt\nchange", "segment\nshuffle", "remix", "tremolo"]),
              "e": ("d  NMED E, cello excerpt", range(4), ["noise", "intact", "noise", "scrambled"])}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), layout="constrained")
    for ax, (ds, (title, ticks, labels)) in zip(axes.flat, panels.items()):
        b = rows[rows.dataset == ds]
        if ds == "e":
            b = b.set_index("block").loc[["122", "22", "123", "23"]]
        x = np.arange(len(b))
        ax.errorbar(x, b.isc, yerr=[b.isc - b.ci_low, b.ci_high - b.isc], fmt="o", ms=3, lw=0.8,
                    color="#1f4e79", label="listeners (95% interval)")
        ax.plot(x, b.null_p95, "_", ms=8, mew=1.8, color="#b35900", label="chance (95th percentile of surrogates)")
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_xticks(list(ticks), labels, fontsize=7)
        ax.set_title(title, loc="left", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("intersubject correlation (r)", fontsize=8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=7,
               frameon=False)
    save(fig, "eeg_isc.png")


def main():
    res = isc_table()
    write(res, "eeg_isc.csv",
          HEAD + f"# dataset rows test intact music. block rows are descriptive and not corrected. Smallest possible p "
          f"is {1 / (1 + N_DRAW):.3g}.\n# Intervals run across listeners and are approximate, because each "
          "listener is scored against the others.\n# Do not compare sizes across datasets (group size and "
          "stimulus length differ).\n", float_format="%.5g")
    figure(res)

    pd.set_option("display.width", 200)
    show = ["dataset", "n_listeners", "isc", "ci_low", "ci_high", "null_p95", "d", "p", "beats_null"]
    top = res[res.scope == "dataset"]
    print("\nMain test, intact music\n", top[top.metric == METRICS[MAIN]][show].to_string(index=False))
    print("\nOther measures\n", top[top.metric != METRICS[MAIN]][["metric", *show]].to_string(index=False))
    b = res[(res.scope == "block") & (res.metric == METRICS[MAIN])]
    print("\nBlocks beating chance (main measure)\n",
          b.groupby(["dataset", "condition"], sort=False).beats_null.agg(["sum", "size"]).to_string())


if __name__ == "__main__":
    main()
