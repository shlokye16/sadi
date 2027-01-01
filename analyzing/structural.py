"""Healthy against dementia: are the music areas preserved? (OASIS)

One scan each (OASIS-1): mild to moderate Alzheimer's disease (CDR 1 or 2) against controls aged 60 and over.
Over time (OASIS-2): yearly volume change, demented against nondemented people.
Plain regional volume, adjusted for age, sex, education and head size. q is Benjamini Hochberg across the three
systems, and apart from them across the 14 regions. No detectable difference never means preserved.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import ALPHA, OUT, TIV, fdr, label, load_rois, outcomes, plt, save, standardise

MIN_AGE = 60


def load(rois):
    cols = ["dataset", "subject_id", "diagnosis", "age", "sex", "educ", "mr_delay_days", TIV, *rois]
    df = pd.read_csv(OUT / "master_table.csv", usecols=cols, low_memory=False)
    df = df[df["dataset"].isin(["oasis1", "oasis2"])].rename(columns={**rois, TIV: "tiv"})
    df["educ"] = pd.to_numeric(df["educ"])
    df["male"] = (df["sex"] == "M").astype(float)
    return df


def verdict(coef, q, lower, higher):
    return np.where(q >= ALPHA, "no detectable difference", np.where(coef < 0, lower, higher))


def cross_sectional(df, systems):
    d = df[(df["dataset"] == "oasis1")
           & ((df["diagnosis"] == "AD") | ((df["diagnosis"] == "Control") & (df["age"] >= MIN_AGE)))].copy()
    d = standardise(d, d[d["diagnosis"] == "Control"], systems)
    d["ad"] = (d["diagnosis"] == "AD").astype(float)
    rows = []
    for unit, level, y in outcomes(d, systems):
        m = smf.ols("y ~ ad + age + male + educ + tiv", d.assign(y=y)).fit()
        rows.append(dict(unit=unit, level=level, n_dementia=int(d["ad"].sum()), n_control=int((1 - d["ad"]).sum()),
                         coef=m.params["ad"], se=m.bse["ad"], t=m.tvalues["ad"], df=m.df_resid,
                         p=m.pvalues["ad"], cohen_d=m.params["ad"] / m.mse_resid ** 0.5))
    res = fdr(pd.DataFrame(rows), ["level"])
    res["call"] = verdict(res["coef"], res["q_fdr"], "smaller in dementia", "larger in dementia")
    return res, d


def fit_mixed(d):
    """Random intercept and slope, intercept only where that fails. Nelder Mead, because
    lbfgs stopped short of the best fit with scipy 1.15 and still reported success."""
    model = lambda slope: smf.mixedlm(
        "y ~ years * demented + years * converted + age0 + male + educ + tiv",
        d, groups="subject_id", re_formula="~years" if slope else "1")
    try:
        m = model(True).fit(method="nm", maxiter=500)
        if m.converged:
            return m, "intercept+slope"
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        pass
    return model(False).fit(method="nm", maxiter=500), "intercept only (slope model failed)"


def trajectory(df, systems):
    """Demented against nondemented. Converters stay in the model under their own term."""
    d = df[df["dataset"] == "oasis2"].sort_values(["subject_id", "mr_delay_days"]).copy()
    g = d.groupby("subject_id")
    d["years"] = (d["mr_delay_days"] - g["mr_delay_days"].transform("first")) / 365.25
    d["age0"] = g["age"].transform("first")
    d["tiv"] = g["tiv"].transform("mean")  # head size is fixed within a person
    d["demented"] = (d["diagnosis"] == "Demented").astype(float)
    d["converted"] = (d["diagnosis"] == "Converted").astype(float)
    base = g.head(1).index
    d = standardise(d, d.loc[base][d.loc[base, "diagnosis"] == "Nondemented"], systems)
    n = d.loc[base, "diagnosis"].value_counts()
    rows = []
    for unit, level, y in outcomes(d, systems):
        m, structure = fit_mixed(d.assign(y=y))
        term = "years:demented"
        rows.append(dict(unit=unit, level=level, n_dementia=n["Demented"], n_reference=n["Nondemented"],
                         n_scans=len(d), coef_sd_per_year=m.params[term], se=m.bse[term], z=m.tvalues[term],
                         p=m.pvalues[term], cohen_d_per_year=m.params[term] / m.scale ** 0.5,
                         random_effects=structure, converged=m.converged))
    res = fdr(pd.DataFrame(rows), ["level"])
    res["call"] = verdict(res["coef_sd_per_year"], res["q_fdr"],
                          "shrinks faster in dementia", "shrinks slower in dementia")
    return res


def figures(cs, lt, systems):
    order = [*systems["music_all"], *systems]
    ax = cs.set_index("unit").loc[order, "cohen_d"].plot.barh(figsize=(7, 7), color="#1f4e79")
    ax.axvline(0, color="k", lw=0.8)
    ax.invert_yaxis()
    ax.set_yticklabels([label(u) for u in order])
    ax.set(xlabel="Volume, dementia minus healthy (Cohen's d, adjusted)", ylabel="")
    ax.figure.tight_layout()
    save(ax.figure, "structural_rois.png", 300)

    t = lt.set_index("unit").loc[order]
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    ax.errorbar(t["coef_sd_per_year"], range(len(t)), xerr=1.96 * t["se"], fmt="o", color="#1f4e79")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(t)), [label(u) for u in t.index])
    ax.invert_yaxis()
    ax.set_xlabel("Yearly volume change, dementia minus healthy (SD per year)")
    save(fig, "trajectory_slopes.png", 300)


def main():
    rois, systems = load_rois()
    df = load(rois)
    cs, used = cross_sectional(df, systems)
    lt = trajectory(df, systems)
    cs.to_csv(OUT / "structural_crosssectional.csv", index=False)
    lt.to_csv(OUT / "structural_trajectory.csv", index=False)
    used.groupby("diagnosis")[["age", "male", "educ"]].agg(["count", "mean", "std"]).T.to_csv(
        OUT / "structural_groups.csv")
    figures(cs, lt, systems)
    print("One scan, dementia against healthy")
    print(cs[cs["level"] == "system"][["unit", "n_dementia", "n_control", "cohen_d", "q_fdr", "call"]]
          .to_string(index=False))
    print("\nOver time")
    print(lt[lt["level"] == "system"][["unit", "n_dementia", "n_reference", "coef_sd_per_year", "q_fdr", "call"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
