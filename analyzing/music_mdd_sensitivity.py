"""Does the right hippocampus result in depression rest on one person or on the covariates? (ds000171)

Added after the depression results were seen. It is post hoc. It can only support or weaken that one
result, and the main test (music_fmri.py) stays as its rules define it.

Rules fixed before this script was first run:
  1. Leave one person out. Refit the main test in all 14 regions 39 times, BH across the 14 each time.
  2. No covariates. Patients minus controls on music minus nonmusical sounds, BH across the 14.
  R_HIP "holds" if q < .05 with the same sign in every fit of 1 and in 2. Anything else is "fragile",
  and the paper names what broke it. Only R_HIP is reported.
"""
import pandas as pd
import statsmodels.formula.api as smf

from common import ALPHA, fdr, write
from music_fmri import NOTE_5B, depression_data, units

ROI = "R_HIP"
ADJUSTED = "patient + age + male + fd + music_first"


def fit(diff, cov, terms):
    """Fit every region, correct across them, return the R_HIP row."""
    rows = []
    for roi in diff:
        m = smf.ols(f"y ~ {terms}", cov.assign(y=diff.loc[cov.index, roi])).fit()
        low, high = m.conf_int().loc["patient"]
        rows.append(dict(unit=roi, n=len(cov), beta=m.params["patient"], ci_low=low, ci_high=high,
                         cohen_d=m.params["patient"] / m.mse_resid ** 0.5, p=m.pvalues["patient"]))
    res = fdr(pd.DataFrame(rows).assign(family="regions"), ["family"])
    return res.set_index("unit").loc[ROI].drop("family").to_dict()


def main():
    W, levels = units()
    rois = [u for u, level in zip(W.columns, levels) if level == "frozen_region"]
    Y, cov = depression_data(W.loc[(W[rois] != 0).any(axis=1), rois])
    diff = Y["music"] - Y["nonmusic"]
    res = pd.DataFrame([dict(check="main test", **fit(diff, cov, ADJUSTED)),
                        dict(check="no covariates", **fit(diff, cov, "patient")),
                        *[dict(check=f"without {s}", **fit(diff, cov.drop(s), ADJUSTED)) for s in cov.index]])
    write(res, "music_mdd_sensitivity.csv",
          NOTE_5B + f"# Post hoc, added after the depression results. {ROI} only. q is across 14 regions.\n")
    loo = res.iloc[2:]
    holds = ((res["q_fdr"] < ALPHA) & (res["beta"] > 0)).all()
    print(res.iloc[:2].to_string(index=False))
    print("\nleave one out\n", loo[["beta", "cohen_d", "p", "q_fdr"]].agg(["min", "max"]).to_string())
    print(f"fits with q < {ALPHA}: {(loo['q_fdr'] < ALPHA).sum()} of {len(loo)}")
    print(loo.loc[loo["q_fdr"] >= ALPHA, ["check", "beta", "p", "q_fdr"]].to_string(index=False))
    print("\nverdict:", "holds" if holds else "fragile")


if __name__ == "__main__":
    main()
