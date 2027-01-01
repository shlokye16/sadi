"""Do healthy listeners' music areas respond to the music? (ds000113b)
Does depression change that response? (ds000171, collected by Lepping and colleagues, 2016, PLOS ONE)

Healthy listeners, rules fixed before the first run (audoc.txt):
  1. Main test, clips. One response per clip in each run (the 6 s clip, standard double gamma
     response shape), with the catch question and six head movement traces as nuisance. Runs are
     averaged. Each person's 25 clip profile is correlated with the mean profile of everyone else.
     The mean correlation is the size. Null: 1000 clip label shuffles, separate for each person.
     q < .05 reads "follows the clips", anything else "no detectable response tied to clips".
  2. Order check. The runs use 8 fixed orders, and 18 of 20 people heard each once, so for them each
     clip has the same mean place in the run and number of catch questions. Shuffled labels do not
     control that. We remove both from each profile and repeat. A system that passes rule 1 but fails
     this check is written up as possibly driven by clip order. It cannot rescue a failed test.
  3. Second test, time series. Head movement, drift and the catch question are removed from each
     run. Each run is correlated with the mean of the others who heard the same order. Null: 1000
     random time shifts of each run. q < .05 reads "listeners move together", anything else "no
     detectable shared signal". Sound switching on and off can produce this, so alone it does not
     show that a region tells clips apart.
  4. Both tests: three systems, Benjamini Hochberg within each test. Both are reported whatever they
     show. Regions are descriptive.
Already seen: the mean music response per region, made during extraction.
Choices the rules leave open: percent signal change, drift as cosines slower than 128 s, 4 s
question window, shifts of at least 20 s, 95% CI as a t interval across people (approximate, they
share a comparison group).

Depression, rules fixed before any group result (audoc.txt):
  1. Main test. Patients minus controls on music minus nonmusical sounds in each of the 14 frozen
     regions, adjusted for age, sex, head movement and run order. BH across the 14 regions.
  2. Added test. Music minus tones against zero in the three systems, patients and controls apart,
     BH across the three. Nonmusical minus tones and the group difference are descriptive.
Choices the rules leave open: head movement is a person's mean FD over the five runs, and group d is the
adjusted difference over the residual SD.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from common import ALPHA, FROZEN, ROOT, SEED, fdr, load_rois, plt, save, write

DATA = ROOT / "processed" / "ds000113"
MOTION = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
TR, CLIP, Q_ON, Q_DUR, CUTOFF, SHUFFLES, MIN_SHIFT = 2.0, 6.0, 10.0, 4.0, 128.0, 1000, 10
NOTE = ("# Healthy listeners only. Neither test shows that music differs from other sound, "
        "because the set has no other sound.\n")
DATA_5B = ROOT / "processed" / "ds000171"
GROUPS_5B = (("patients", 1), ("controls", 0))
NOTE_5B = ("# ds000171, collected by Lepping and colleagues (2016, PLOS ONE), analysed here on this project's areas.\n"
           "# Major depressive disorder only (current episode, unmedicated), 19 patients and 20 controls. Percent signal "
           "change against tones, music and nonmusical sounds in separate runs. Intervals are not corrected for the "
           "number of tests. Nonsignificant means no detectable difference or response, never sameness.\n")


def response(x):
    """Running total of the double gamma response shape."""
    return stats.gamma.cdf(x, 6) - stats.gamma.cdf(x, 16) / 6


def boxes(times, onsets, length):
    """Expected signal for events of one length, one column per onset."""
    lag = times[:, None] - np.asarray(onsets)
    return response(lag) - response(lag - length)


PEAK = boxes(np.arange(0, 30, 0.01), [0.0], CLIP).max()  # so beta = percent change at a clip's peak


def fit_run(path, events, clips, parcels):
    """Return clip betas, order terms, cleaned time series, run order and onsets of one run."""
    run = pd.read_csv(path)
    ev = events.loc[[path.name.removesuffix(".csv.gz")]].set_index("stim").loc[clips]
    assert len(ev) == len(clips), f"{path.name}: each clip must appear once"
    n = len(run)
    t = np.arange(n) * TR + TR / 2
    drift = [np.cos(np.pi * k * (np.arange(n) + 0.5) / n) for k in range(1, int(2 * n * TR / CUTOFF) + 1)]
    question = boxes(t, ev.loc[ev["catch"] == 1, "onset"] + Q_ON, Q_DUR).sum(1) / PEAK
    X = np.column_stack([boxes(t, ev["onset"], CLIP) / PEAK, question,
                         run[MOTION] - run[MOTION].mean(), *drift, np.ones(n)])
    Y = run[parcels].to_numpy()
    assert np.isfinite(Y).all() and np.linalg.matrix_rank(X) == X.shape[1], f"{path.name}: bad data"
    Y = 100 * (Y / Y.mean(0) - 1)
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]
    clean = Y - X[:, len(clips):] @ coef[len(clips):]  # clip responses stay, nuisance goes
    played = ev.sort_values("onset")
    key = tuple(zip(played.index, played["delay"]))
    return coef[:len(clips)], np.column_stack([ev["onset"].rank(), ev["catch"]]), clean, key, played["onset"].to_numpy()


def people(events, clips, W):
    """Average each person's runs and group the cleaned time series by run order.
    Returns betas (people, clips, parcels), order terms (people, clips, 2) and, for each of the
    8 orders, (who heard it, their series as people by volumes by units)."""
    files = sorted((DATA / "runs").glob("sub-*task-auditoryperception*.csv.gz"))
    subjects = sorted({f.name[:6] for f in files})
    beta, order, orders = [], [], {}
    for i, s in enumerate(subjects):
        fits = [fit_run(f, events, clips, list(W.index)) for f in files if f.name.startswith(s)]
        beta.append(np.mean([f[0] for f in fits], axis=0))
        order.append(np.mean([f[1] for f in fits], axis=0))
        for _, _, clean, key, onsets in fits:
            orders.setdefault(key, {}).setdefault(i, []).append((clean @ W.to_numpy(), onsets))
        print(s, len(fits), "runs", flush=True)
    assert len(orders) == 8 and all(
        len(v) > 1 and np.ptp([o for runs in v.values() for _, o in runs], axis=0).max() < 0.5
        for v in orders.values()), "run orders do not match in time"
    # a person who heard an order twice is averaged first, so nobody is compared with themself
    blocks = [(np.array(list(v)), np.array([np.mean([y for y, _ in runs], axis=0) for runs in v.values()]))
              for v in orders.values()]
    return np.array(beta), np.array(order), blocks


def following(P):
    """People by units: correlation of each profile with the mean profile of everyone else."""
    def z(a):
        return (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)
    return (z(P) * z((P.sum(0) - P) / (len(P) - 1))).mean(1)


def interval(x):
    """Mean and 95% t interval across people, per column."""
    mean, half = x.mean(0), stats.sem(x) * stats.t.ppf(0.975, len(x) - 1)
    return mean, mean - half, mean + half


def shuffle_test(P):
    rng = np.random.default_rng(SEED)
    obs = following(P)
    labels = np.tile(np.arange(P.shape[1]), (len(P), 1))
    null = np.array([following(np.take_along_axis(P, rng.permuted(labels, axis=1)[:, :, None], 1)).mean(0)
                     for _ in range(SHUFFLES)])
    p = (1 + (null >= obs.mean(0)).sum(0)) / (SHUFFLES + 1)
    return obs, p, np.quantile(null, 0.95, axis=0)


def shared(blocks, n):
    """People by units: each run against others with the same order, averaged over a person's runs."""
    total, runs = np.zeros((n, blocks[0][1].shape[2])), np.zeros(n)
    for who, data in blocks:
        total[who] += following(data)
        runs[who] += 1
    return total / runs[:, None]


def shift_test(blocks, n):
    rng = np.random.default_rng(SEED)
    obs = shared(blocks, n)

    def shifted(data):
        _, t, _ = data.shape
        lag = rng.integers(MIN_SHIFT, t - MIN_SHIFT, size=(len(data), 1))
        return np.take_along_axis(data, ((np.arange(t) - lag) % t)[:, :, None], 1)

    null = np.array([shared([(who, shifted(d)) for who, d in blocks], n).mean(0) for _ in range(SHUFFLES)])
    p = (1 + (null >= obs.mean(0)).sum(0)) / (SHUFFLES + 1)
    return obs, p, np.quantile(null, 0.95, axis=0)


def units():
    """Name, level and parcels of every unit: 3 systems, 14 frozen regions, other covered regions."""
    _, systems = load_rois()  # also checks that the frozen list is unchanged
    frozen = pd.read_csv(FROZEN)
    regions = {r: p.split("|") for r, p in zip(frozen["roi"], frozen["harvard_oxford_parcels"])}
    common = pd.read_csv(DATA / "ds000113_roi_common.csv")
    usable = common.loc[common["usable"] & common["roi"].str.match("ho[cs]_"), "roi"].tolist()
    listed = {p for ps in regions.values() for p in ps}
    assert listed <= set(usable), "a frozen parcel lacks coverage"
    table = [(name, "system", {p: 1 / len(members) / len(regions[r]) for r in members for p in regions[r]})
             for name, members in systems.items()]
    table += [(r, "frozen_region", {p: 1 / len(ps) for p in ps}) for r, ps in regions.items()]
    table += [(p, "other_region", {p: 1.0}) for p in usable if p not in listed]
    W = pd.DataFrame({name: weights for name, _, weights in table}).reindex(usable).fillna(0)
    return W, [level for _, level, _ in table]


def results_table(P, order, blocks, names, levels):
    design = np.dstack([np.ones(order.shape[:2]), order])
    adjusted = np.array([y - x @ np.linalg.lstsq(x, y, rcond=None)[0] for x, y in zip(design, P)])
    res = pd.DataFrame(dict(unit=names, level=levels, n=len(P)))
    for name, (obs, p, null95) in (("clip", shuffle_test(P)), ("isc", shift_test(blocks, len(P)))):
        mean, low, high = interval(obs)
        res = res.assign(**{f"{name}_r": mean, f"{name}_ci_low": low, f"{name}_ci_high": high,
                            f"{name}_null95": null95, f"{name}_p": p})
    obs, res["order_p"], _ = shuffle_test(adjusted)
    res["order_r"] = obs.mean(0)
    res["rank_by_clip_r"] = res.loc[res["level"] != "system", "clip_r"].rank(ascending=False)
    tests = res[res["level"] == "system"].assign(family="systems")
    for name in ("clip", "isc", "order"):
        res[f"{name}_q"] = fdr(tests.assign(p=tests[f"{name}_p"]), ["family"])["q_fdr"]
    for i in tests.index:
        res.loc[i, "clip_call"] = ("no detectable response tied to clips" if res.loc[i, "clip_q"] >= ALPHA else
                                   "follows the clips" if res.loc[i, "order_q"] < ALPHA else
                                   "follows the clips, but clip order may explain it")
        res.loc[i, "isc_call"] = ("listeners move together" if res.loc[i, "isc_q"] < ALPHA
                                  else "no detectable shared signal")
    return res


def figure(res):
    r = res[res["level"] != "other_region"].reset_index(drop=True)
    y = np.arange(len(r))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.6), sharey=True, layout="constrained")
    for ax, name, title in zip(axes, ("clip", "isc"), ("a  Clip profiles", "b  Time series")):
        for level, marker in (("system", "D"), ("frozen_region", "o")):
            k = r["level"] == level
            ax.errorbar(r.loc[k, f"{name}_r"], y[k], fmt=marker, color="#1f4e79", capsize=2,
                        label=f"{level.split('_')[-1]}, 95% CI",
                        xerr=[(r[f"{name}_r"] - r[f"{name}_ci_low"])[k], (r[f"{name}_ci_high"] - r[f"{name}_r"])[k]])
        ax.plot(r[f"{name}_null95"], y, "|", color="#b35900", ms=9, mew=1.5, label="95th percentile of null")
        ax.axvline(0, color="0.5", lw=0.8)
        ax.axhline(2.5, color="0.8", lw=0.8)
        ax.tick_params(labelsize=7)
        ax.set_xlabel("correlation with other listeners (r)", fontsize=8)
        ax.set_title(title, fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y, r["unit"].str.replace("_", " "))
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", fontsize=7, frameon=False, ncols=3)
    save(fig, "isc_map.png")


def depression_data(W):
    """Music and nonmusical responses against tones (people by units) and covariates."""
    con = pd.read_csv(DATA_5B / "ds000171_roi_contrasts.csv").set_index(["name", "subject_id"]).sort_index()
    raw = pd.read_csv(DATA_5B / "ds000171_glm_betas.csv")
    Y, parcels = {}, list(W.index)
    for k in ("music", "nonmusic"):
        v = con.loc[f"{k}_vs_tones", parcels]
        again = raw[raw["term"].isin([f"positive_{k}", f"negative_{k}"])].groupby("subject_id")[parcels].mean()
        assert again.index.equals(v.index) and np.allclose(again, v, atol=1e-3), f"{k}: contrasts differ from betas"
        Y[k] = v @ W
    fm = pd.read_csv(DATA_5B / "ds000171_feature_matrix.csv").set_index("subject_id")
    qc = pd.read_csv(DATA_5B / "ds000171_func_qc.csv")
    first = qc.assign(number=qc["run"].str.extract(r"run-(\d+)$", expand=False).astype(int)).sort_values("number")
    cov = pd.DataFrame({"patient": (fm["pt_group"] == "Major Depressive Disorder").astype(int),
                        "age": fm["pt_age"], "male": (fm["pt_sex"] == "M").astype(int),
                        "fd": qc.groupby("subject_id")["mean_fd"].mean(),
                        "music_first": (first.groupby("subject_id")["task"].first() == "music").astype(int)}).sort_index()
    assert (cov.index.equals(Y["music"].index) and cov.notna().all().all() and cov["fd"].max() <= 0.5
            and cov["patient"].value_counts().to_dict() == {0: 20, 1: 19}
            and cov.groupby("patient")["music_first"].sum().to_dict() == {0: 11, 1: 10}), "sample differs from the rules"
    return Y, cov


def fit_group(y, cov):
    """Patients minus controls, adjusted for age, sex, head movement and run order."""
    m = smf.ols("y ~ patient + age + male + fd + music_first", cov.assign(y=y)).fit()
    low, high = m.conf_int().loc["patient"]
    return dict(beta=m.params["patient"], ci_low=low, ci_high=high,
                cohen_d=m.params["patient"] / m.mse_resid ** 0.5, p=m.pvalues["patient"])


def interaction_table(Y, cov, rois):
    """Main test per region, with each group's response to each kind of sound."""
    diff, rows = Y["music"] - Y["nonmusic"], []
    for roi in rois:
        row = dict(unit=roi, **fit_group(diff[roi], cov))
        for group, flag in GROUPS_5B:
            for k in Y:
                mean, low, high = interval(Y[k].loc[cov["patient"] == flag, roi].to_numpy())
                row |= {f"{group}_{k}_pct": mean, f"{group}_{k}_ci_low": low, f"{group}_{k}_ci_high": high}
        rows.append(row)
    res = fdr(pd.DataFrame(rows).assign(family="regions"), ["family"]).drop(columns="family")
    res["call"] = np.where(res["q_fdr"] >= ALPHA, "no detectable difference",
                           np.where(res["beta"] > 0, "depression changes the music response, patients higher",
                                    "depression changes the music response, patients lower"))
    return res


def response_table(Y, cov, systems):
    """Added test: does music drive each system, in each group apart."""
    rows = []
    for unit in systems:
        for k in Y:
            for group, flag in GROUPS_5B:
                x = Y[k].loc[cov["patient"] == flag, unit].to_numpy()
                mean, low, high = interval(x)
                rows.append(dict(unit=unit, stimulus=k, group=group, n=len(x), beta=mean, ci_low=low, ci_high=high,
                                 cohen_d=mean / x.std(ddof=1),
                                 p=stats.ttest_1samp(x, 0).pvalue if k == "music" else np.nan))
        rows.append(dict(unit=unit, stimulus="music", group="patients minus controls", n=len(cov),
                         **{**fit_group(Y["music"][unit], cov), "p": np.nan}))
    res = pd.DataFrame(rows)
    tested = res["p"].notna()
    res.loc[tested, "q_fdr"] = fdr(res[tested].copy(), ["group"])["q_fdr"]
    res["call"] = np.where(~tested, "descriptive", np.where(
        res["q_fdr"] >= ALPHA, "no detectable response",
        np.where(res["beta"] > 0, "music drives this system", "drop in activity")))
    return res


def depression_figure(inter):
    y = np.arange(len(inter))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 5), sharey=True, layout="constrained")
    for i, (group, color, marker) in enumerate((("patients", "#b35900", "o"), ("controls", "#1f4e79", "s"))):
        for j, (k, label) in enumerate((("music", "music"), ("nonmusic", "nonmusical"))):
            m = inter[f"{group}_{k}_pct"]
            a.errorbar(m, y + 0.18 * (2 * i + j - 1.5), fmt=marker, ms=4, lw=0.8, color=color,
                       mfc=color if k == "music" else "white", label=f"{group}, {label}",
                       xerr=[m - inter[f"{group}_{k}_ci_low"], inter[f"{group}_{k}_ci_high"] - m])
    b.errorbar(inter["beta"], y, fmt="D", ms=4, color="0.2", capsize=2,
               xerr=[inter["beta"] - inter["ci_low"], inter["ci_high"] - inter["beta"]])
    for ax, title, label in ((a, "a  Response against tones", "percent signal change"),
                             (b, "b  Patients minus controls", "music minus nonmusical (% signal change)")):
        ax.axvline(0, color="0.5", lw=0.8)
        ax.axhline(7.5, color="0.8", lw=0.8)
        ax.tick_params(labelsize=7)
        ax.set_xlabel(label, fontsize=8)
        ax.set_title(title, fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    a.set_yticks(y, inter["unit"].str.replace("_", " "))
    a.invert_yaxis()
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", fontsize=7, frameon=False, ncols=4)
    save(fig, "mdd_music_roi.png")


def depression(W, levels):
    """Depressed against healthy: save both tables and the figure."""
    keep = [u for u, level in zip(W.columns, levels) if level != "other_region"]
    Y, cov = depression_data(W[keep][(W[keep] != 0).any(axis=1)])
    inter = interaction_table(Y, cov, [u for u, level in zip(W.columns, levels) if level == "frozen_region"])
    resp = response_table(Y, cov, [u for u, level in zip(W.columns, levels) if level == "system"])
    write(inter, "music_mdd_interaction.csv", NOTE_5B)
    write(resp, "music_mdd_response.csv", NOTE_5B)
    depression_figure(inter)
    return inter, resp


def main():
    events = pd.read_csv(DATA / "ds000113_events.csv")
    events.index = events["file"].str.removesuffix("_events.tsv")
    clips = sorted(events["stim"].unique())
    W, levels = units()
    beta, order, blocks = people(events, clips, W)
    P = beta @ W.to_numpy()
    names = list(W.columns)

    follow = results_table(P, order, blocks, names, levels)
    write(follow, "music_isc.csv", NOTE)
    inter, resp = depression(W, levels)
    figure(follow)

    rows = follow[follow["level"] == "system"]
    print("\nclip test\n", rows[["unit", "n", "clip_r", "clip_ci_low", "clip_ci_high", "clip_q",
                                 "order_r", "order_q", "clip_call"]].to_string(index=False))
    print("\ntime series test\n", rows[["unit", "isc_r", "isc_ci_low", "isc_ci_high", "isc_q",
                                        "isc_call"]].to_string(index=False))
    top = follow.sort_values("rank_by_clip_r").head(10)
    print("\ntop 10 regions\n", top[["unit", "level", "clip_r", "clip_null95", "isc_r", "isc_null95"]]
          .to_string(index=False))
    print("\nDepression main test (music minus nonmusical, patients minus controls)\n",
          inter[["unit", "beta", "ci_low", "ci_high", "cohen_d", "p", "q_fdr", "call"]].to_string(index=False))
    print("\nDepression added test (against tones)\n", resp[["group", "stimulus", "unit", "n", "beta", "ci_low",
                                                        "ci_high", "cohen_d", "q_fdr", "call"]].to_string(index=False))


if __name__ == "__main__":
    main()
