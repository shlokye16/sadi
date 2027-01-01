"""Do the group tests raise a false alarm about 5 times in 100? SYNTHETIC outcomes only.

Covers the tests of structural.py, psychiatric.py and the depression part of music_fmri.py. Group sizes and
covariates come from the real samples. Every brain value is random noise with no group difference.

Fixed before the first run:
  noise: normal, and heavy tailed (Student t, 3 df).
  test rate: share of draws with p < .05. "near 5%" means within 3 Monte Carlo standard errors of 5%.
  family rate: share of draws where Benjamini Hochberg passes any test in a family of correlated (r 0.5) outcomes.
  It is "ok" unless it exceeds 5% by more than 3 standard errors.
Writes results/null_check.csv and results/isc_surrogate_note.txt. No figure, and no value here describes a patient.
"""
import os
import time
import warnings

# One maths thread, set before numpy loads, to rule out a stall between threads.
os.environ.update(dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), "1"))

import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy import stats

import psychiatric
import structural
from common import ALPHA, OUT, ROOT, SEED, TIV, load_rois, write
from eeg_analysis import DATASETS, N_DRAW
from music_fmri import MIN_SHIFT, SHUFFLES, depression_data, fit_group, units

DRAWS, SLOW_DRAWS, R = 10_000, 1_000, 0.5
NOISE = {"normal": lambda rng, size: rng.standard_normal(size),
         "heavy tails": lambda rng, size: rng.standard_t(3, size)}


class Caught(Exception):
    pass


def capture(module, name, run):
    """The table an analysis function hands to its model, taken from that function itself."""
    def grab(data, *_):
        raise Caught(data)
    real = getattr(module, name)
    setattr(module, name, grab)
    try:
        run()
    except Caught as c:
        return c.args[0]
    finally:
        setattr(module, name, real)
    raise AssertionError(f"{name} was never called")


def outcomes(noise, rng, n, m):
    """People by (m correlated outcomes, DRAWS), with no group difference."""
    return np.sqrt(R) * NOISE[noise](rng, (n, 1, DRAWS)) + np.sqrt(1 - R) * NOISE[noise](rng, (n, m, DRAWS))


def ols_p(rhs, data, term, Y):
    """Two sided p of one design term for every outcome in Y at once. Each caller checks it against that analysis's own code."""
    X = dmatrix(rhs, data, return_type="dataframe")  # drops rows with a missing covariate, as the analysis models do
    j = X.columns.get_loc(term)
    y = Y.reshape(len(Y), -1)[data.index.get_indexer(X.index)]
    X = X.to_numpy()
    pinv = np.linalg.pinv(X)
    beta = pinv @ y
    dof = len(X) - X.shape[1]
    se = np.sqrt(pinv[j] @ pinv[j] * ((y - X @ beta) ** 2).sum(0) / dof)
    return 2 * stats.t.sf(np.abs(beta[j] / se), dof).reshape(Y.shape[1:])


def record(analysis, test, noise, p):
    """One row. p is (tests in a family, draws), or (draws,) for a single test."""
    p = np.atleast_2d(p)
    m, n = p.shape
    margin = 3 * np.sqrt(ALPHA * (1 - ALPHA) / n)
    rate = (p[0] < ALPHA).mean()
    word = "near 5%" if abs(rate - ALPHA) <= margin else "above" if rate > ALPHA else "below (cautious)"
    row = dict(data="SYNTHETIC", analysis=analysis, test=test, noise=noise, draws=n, false_positive_rate=rate,
               verdict=word)
    if m > 1:
        any_pass = (np.sort(p, axis=0) <= ALPHA * np.arange(1, m + 1)[:, None] / m).any(0).mean()
        row |= dict(family_size=m, family_rate=any_pass,
                    family_verdict="ok" if any_pass <= ALPHA + margin else "above")
    return row


def mixed_p(job):
    """One synthetic OASIS-2 study: own starting level and slope per person, no group difference."""
    d, noise, seed = job
    rng = np.random.default_rng((SEED, seed))
    who = pd.factorize(d["subject_id"])[0]
    level, slope = rng.standard_normal((2, who.max() + 1))
    y = level[who] + 0.1 * slope[who] * d["years"] + 0.3 * NOISE[noise](rng, len(d))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return structural.fit_mixed(d.assign(y=y))[0].pvalues["years:demented"]


def dementia_tests(rng):
    rois, systems = load_rois()
    df = structural.load(rois)
    columns = systems["music_all"]
    df[columns] = rng.standard_normal((len(df), len(columns)))  # real volumes are replaced before any model
    res, d = structural.cross_sectional(df, systems)
    rhs = "ad + age + male + educ + tiv"
    real = res.query("unit == 'auditory'")["p"].item()
    assert np.isclose(ols_p(rhs, d, "ad", d["auditory"].to_numpy()), real), "differs from the dementia model"
    rows = [record("dementia", "OASIS-1 AD against controls", noise, ols_p(rhs, d, "ad", outcomes(noise, rng, len(d), 3)))
            for noise in NOISE]
    d = capture(structural, "fit_mixed", lambda: structural.trajectory(df, systems))
    d = d[["subject_id", "years", "demented", "converted", "age0", "male", "educ", "tiv"]]
    for noise in NOISE:  # one fit at a time: a worker pool stalled on the first attempt
        p, start = [], time.time()
        for seed in range(SLOW_DRAWS):
            p.append(mixed_p((d, noise, seed)))
            if len(p) % 10 == 0:
                print(f"mixed model, {noise}: {len(p)} of {SLOW_DRAWS}, {time.time() - start:.0f} s", flush=True)
        p = np.array(p)
        rows.append(record("dementia", "OASIS-2 slope difference", noise, p[np.isfinite(p)]))
    return rows


def psychiatric_tests(rng):
    rois, systems = load_rois()
    df = pd.read_csv(OUT / "master_table.csv", low_memory=False,
                     usecols=["dataset", "subject_id", "diagnosis", "age", "sex", "site", TIV, *rois])
    df = df[df["dataset"] == "ds000030"].assign(male=lambda f: (f["sex"] == "M").astype(float))
    rows = []
    for kind, covariate, run, m in (("structure", "tiv", lambda: psychiatric.structural(df, rois, systems), 3),
                                    ("connectivity", "mean_fd", lambda: psychiatric.connectivity(df), 2)):
        d = capture(psychiatric, "compare", run)
        rhs = f"patient + age + male + C(site) + {covariate}"
        for group in psychiatric.GROUPS:
            s = d[d["diagnosis"].isin([group, "Control"])]
            s = s.assign(patient=(s["diagnosis"] == group).astype(float))
            y = pd.Series(rng.standard_normal(len(d)), d.index)
            assert np.isclose(ols_p(rhs, s, "patient", y.loc[s.index].to_numpy()),
                              psychiatric.compare(d, group, y, covariate)["p"]), "differs from the psychiatric model"
            rows += [record("psychiatric", f"{group} {kind}", noise,
                            ols_p(rhs, s, "patient", outcomes(noise, rng, len(s), m))) for noise in NOISE]
    return rows


def depression_tests(rng):
    W, levels = units()
    keep = [u for u, level in zip(W.columns, levels) if level != "other_region"]
    _, cov = depression_data(W[keep][(W[keep] != 0).any(axis=1)])
    rhs = "patient + age + male + fd + music_first"
    y = pd.Series(rng.standard_normal(len(cov)), cov.index)
    assert np.isclose(ols_p(rhs, cov, "patient", y.to_numpy()), fit_group(y, cov)["p"]), "differs from the depression model"

    regions = [u for u, level in zip(W.columns, levels) if level == "frozen_region"]

    rows = []
    for noise in NOISE:
        rows.append(record("depression", "group by stimulus, 14 regions", noise,
                           ols_p(rhs, cov, "patient", outcomes(noise, rng, len(cov), len(regions)))))
        for group, flag in (("patients", 1), ("controls", 0)):
            size = int((cov["patient"] == flag).sum())
            rows.append(record("depression", f"music against tones, {group}", noise,
                               stats.ttest_1samp(outcomes(noise, rng, size, 3), 0).pvalue))
    return rows


def note():
    """Where each ISC null comes from. Draw counts are read from the saved surrogate files."""
    found = {ds: pd.read_csv(ROOT / "processed" / "nmed" / ds / f"nmed_{ds}_isc_null.csv",
                             usecols=["draw"])["draw"].nunique() for ds in DATASETS}
    assert set(found.values()) == {N_DRAW}, f"unexpected draw counts {found}"
    (OUT / "isc_surrogate_note.txt").write_text(f"""ISC null tests

Healthy music fMRI (ds000113b, analyzing/music_fmri.py)
Clip test. {SHUFFLES} shuffles of the clip labels, separate for each person.
Time series test. {SHUFFLES} random circular time shifts of each run, at least {MIN_SHIFT} volumes either way.
p = (1 + draws at or above the observed value) / (1 + draws). Benjamini Hochberg across the three systems.
Sound switching on and off can produce a shared time series, so this test alone does not show that a region
tells clips apart.

EEG (NMED T, H, M and E, made by the nulls mode of each extract/xtnmed script)
Circular shift surrogates. Each draw rolls every listener by a separate lag, so that alignment between
listeners is lost and each recording keeps its own structure. The spatial filter is fitted again on every draw.
Draws found in the saved files: {', '.join(f'NMED {k.upper()} {v}' for k, v in found.items())}.
Clean pathway only. The raw pathway has no surrogates.
p = (1 + draws at or above the observed value) / (1 + draws), so the smallest possible p is {1 / (1 + N_DRAW):.3f}.

These ISC nulls are documented here and not simulated by analyzing/synthetic_check.py.
""")


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for step in (dementia_tests, psychiatric_tests, depression_tests):
        print(f"starting {step.__name__}", flush=True)
        rows += step(rng)
    res = pd.DataFrame(rows)
    write(res, "null_check.csv",
          "# SYNTHETIC DATA. False positive rates on random noise. No value here describes a patient.\n"
          "# Tests are the ones the group comparisons run.\n")
    note()
    print(res.drop(columns="data").to_string(index=False))


if __name__ == "__main__":
    main()
