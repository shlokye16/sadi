"""Healthy against schizophrenia, bipolar disorder and ADHD, on the music areas (ds000030).

Volumes: patients against controls, plain regional volume (z scores), adjusted for age, sex, head size and scanner.
Links at rest: hippocampus and amygdala seeds (L and R averaged) to the auditory system, mean Fisher z,
adjusted for age, sex, scanner and mean FD; FD > 0.5 mm left out.
q is Benjamini Hochberg within each patient group: across 3 systems, across 14 regions, or across 2 seeds.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import ALPHA, FROZEN, OUT, ROOT, TIV, fdr, load_rois, outcomes, plt, save, standardise, write

DATA = ROOT / "processed" / "ds000030"
GROUPS = ("SCHZ", "BIPOLAR", "ADHD")
SEEDS = ("Hippocampus", "Amygdala")
MAX_FD = 0.5
NOTE = ("# Adults measured once, medication not adjusted for, so these data cannot show when or why a "
        "difference arose.\n")


def compare(d, group, y, covariate):
    """One patient group against controls; coef is patient minus control."""
    s = d[d["diagnosis"].isin([group, "Control"])]
    s = s.assign(y=y.loc[s.index], patient=(s["diagnosis"] == group).astype(float))
    m = smf.ols(f"y ~ patient + age + male + C(site) + {covariate}", s).fit()
    lo, hi = m.conf_int().loc["patient"]
    n = int(s["patient"].sum())
    return dict(group=group, n_patient=n, n_control=len(s) - n, coef=m.params["patient"],
                ci_low=lo, ci_high=hi, p=m.pvalues["patient"],
                cohen_d=m.params["patient"] / m.mse_resid ** 0.5)


def structural(df, rois, systems):
    d = df.dropna(subset=[TIV, *rois]).rename(columns={**rois, TIV: "tiv"})
    merged = pd.read_csv(OUT / "merge_summary.csv").query(
        "dataset == 'ds000030' and feature == @TIV").set_index("diagnosis")["n"]
    assert d["diagnosis"].value_counts().to_dict() == merged.to_dict(), "n differs from merge_summary"
    s = standardise(d.copy(), d[d["diagnosis"] == "Control"], systems)
    res = fdr(pd.DataFrame([dict(unit=unit, level=level, **compare(s, group, y, "tiv"))
                            for unit, level, y in outcomes(s, systems) for group in GROUPS]), ["group", "level"])
    res["call"] = np.where(res["q_fdr"] >= ALPHA, "no detectable difference",
                           np.where(res["coef"] > 0, "differs, larger", "differs, smaller"))
    return res


def seed_scores():
    """Mean Fisher z from each seed (L, R) to the auditory units; STG halves averaged first."""
    f = pd.read_csv(FROZEN)
    units = [p.split("|") for p in f.loc[f["system"] == "auditory", "harvard_oxford_parcels"]]
    cols = {seed: [[f"fc_{p}__hos_{side}_{seed}" for p in unit]
                   for unit in units for side in ("Left", "Right")] for seed in SEEDS}
    fc = pd.read_csv(DATA / "ds000030_rest_fc.csv", index_col="subject_id",
                     usecols=["subject_id", *[c for v in cols.values() for u in v for c in u]])
    return pd.DataFrame({seed: sum(fc[u].mean(axis=1, skipna=False) for u in pairs) / len(pairs)
                         for seed, pairs in cols.items()})


def connectivity(df):
    qc = pd.read_csv(DATA / "ds000030_func_qc.csv").query("task == 'rest'")
    d = df.set_index("subject_id").join(seed_scores()).join(qc.set_index("subject_id")["mean_fd"])
    d = d.dropna(subset=[*SEEDS, "mean_fd"])
    d = d[d["mean_fd"] <= MAX_FD]
    res = fdr(pd.DataFrame([dict(seed=seed, **compare(d, group, d[seed], "mean_fd"))
                            for seed in SEEDS for group in GROUPS]), ["group"])
    res["call"] = np.where(res["q_fdr"] >= ALPHA, "no detectable difference",
                           np.where(res["coef"] > 0, "differs, higher", "differs, lower"))
    print("connectivity n per group (merged vs used):")
    print(pd.concat({"merged": df["diagnosis"].value_counts(),
                     "used": d["diagnosis"].value_counts()}, axis=1).to_string(), "\n")
    return res


def figure(res):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharex=True, sharey=True)
    for ax, (seed, r) in zip(axes, res.groupby("seed", sort=False)):
        ax.errorbar(r["coef"], range(len(r)), fmt="o", capsize=3,
                    xerr=[r["coef"] - r["ci_low"], r["ci_high"] - r["coef"]])
        ax.axvline(0, color="k", lw=0.8)
        ax.set(title=f"{seed} to auditory", xlabel="patient minus control (Fisher z, 95% CI)")
    axes[0].set_yticks(range(len(GROUPS)), ("Schizophrenia", "Bipolar", "ADHD"))
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "psychiatric_seeds.png", 300)


def main():
    rois, systems = load_rois()
    df = pd.read_csv(OUT / "master_table.csv", low_memory=False,
                     usecols=["dataset", "subject_id", "diagnosis", "age", "sex", "site", TIV, *rois])
    df = df[df["dataset"] == "ds000030"].copy()
    df["male"] = (df["sex"] == "M").astype(float)
    sm, fc = structural(df, rois, systems), connectivity(df)
    write(sm, "psychiatric_structural.csv", NOTE)
    write(fc, "psychiatric_connectivity.csv", NOTE)
    figure(fc)
    cols = ["group", "coef", "ci_low", "ci_high", "cohen_d", "q_fdr"]
    print(sm[sm["level"] == "system"][["unit", *cols, "call"]]
          .sort_values(["group", "unit"]).to_string(index=False), "\n")
    print(fc[["seed", *cols, "call"]].to_string(index=False))


if __name__ == "__main__":
    main()
