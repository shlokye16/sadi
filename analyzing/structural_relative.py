"""Follow up to structural.py: do the areas lose more than total gray matter? (OASIS)

Same people, covariates and models as structural.py. Each value is an area group minus total gray matter on two
scales, z (healthy group SD units) and percent (of the healthy group mean, added after z as a check on scaling).
Negative means more loss than gray matter as a whole. q is Benjamini Hochberg across the three systems, within
one study and one scale.
"""
import pandas as pd
import statsmodels.formula.api as smf

from common import fdr, load_rois, write
from structural import MIN_AGE, fit_mixed, load

GM = "cat12_vol_abs_CGW_gm"  # total gray matter


def contrasts(d, reference, systems):
    """Yield (scale, unit, data), where data["y"] is the area group minus total gray matter."""
    cols = [*systems["music_all"], "gm"]
    mean, sd = reference[cols].mean(), reference[cols].std()
    tiv = (d["tiv"] - d["tiv"].mean()) / d["tiv"].std()
    for scale, v in (("z", (d[cols] - mean) / sd), ("percent", 100 * d[cols] / mean)):
        for unit, members in systems.items():
            yield scale, unit, d.assign(tiv=tiv, y=v[members].mean(axis=1) - v["gm"])


def main():
    rois, systems = load_rois()
    df = load({**rois, GM: "gm"})
    rows = []

    d = df[(df["dataset"] == "oasis1")
           & ((df["diagnosis"] == "AD") | ((df["diagnosis"] == "Control") & (df["age"] >= MIN_AGE)))].copy()
    d["ad"] = (d["diagnosis"] == "AD").astype(float)
    for scale, unit, x in contrasts(d, d[d["diagnosis"] == "Control"], systems):
        m = smf.ols("y ~ ad + age + male + educ + tiv", x).fit()
        rows.append(dict(study="OASIS 1", scale=scale, unit=unit, coef=m.params["ad"], se=m.bse["ad"],
                         p=m.pvalues["ad"], cohen_d=m.params["ad"] / m.mse_resid ** 0.5))

    d = df[df["dataset"] == "oasis2"].sort_values(["subject_id", "mr_delay_days"]).copy()
    g = d.groupby("subject_id")
    d["years"] = (d["mr_delay_days"] - g["mr_delay_days"].transform("first")) / 365.25
    d["age0"] = g["age"].transform("first")
    d["tiv"] = g["tiv"].transform("mean")  # head size is fixed within a person
    d["demented"] = (d["diagnosis"] == "Demented").astype(float)
    d["converted"] = (d["diagnosis"] == "Converted").astype(float)
    reference = d[(g.cumcount() == 0) & (d["diagnosis"] == "Nondemented")]
    for scale, unit, x in contrasts(d, reference, systems):
        m, _ = fit_mixed(x)
        term = "years:demented"
        rows.append(dict(study="OASIS 2", scale=scale, unit=unit, coef=m.params[term], se=m.bse[term],
                         p=m.pvalues[term], cohen_d=m.params[term] / m.scale ** 0.5))

    res = fdr(pd.DataFrame(rows), ["study", "scale"])
    write(res, "structural_relative.csv",
          "# area group minus total gray matter. OASIS 2 values are per year. percent coef is in percentage points.\n")
    print(res[["study", "scale", "unit", "coef", "cohen_d", "q_fdr"]].to_string(index=False))


if __name__ == "__main__":
    main()
