"""Is the weaker hippocampus and amygdala link special to auditory cortex? (ds000030)

Added after the psychiatric results were seen. Not preregistered.
Reading rules, written before the first run:
  1. The calls in results/psychiatric_connectivity.csv are final. Nothing here changes them.
  2. Every patient group and both seeds are written out, whatever they show.
  3. auditory_minus_other: coef < 0 with q < .05 reads "larger drop for auditory";
     coef > 0 with q < .05 reads "smaller drop for auditory"; anything else reads
     "no evidence of auditory specificity".
  4. share_as_low is descriptive: the share of random 4 region sets from other cortex whose
     patient minus control difference is at least as low as the auditory one.
Other cortex: every Harvard Oxford cortical region except the auditory units and the
parahippocampal gyrus (on the area list and next to both seeds). Same people and model as
psychiatric.py. q is Benjamini Hochberg across the 2 seeds, within patient group and measure.
"""
import numpy as np
import pandas as pd

from common import ALPHA, OUT, SEED, fdr, write
from psychiatric import DATA, GROUPS, MAX_FD, NOTE, SEEDS, compare, seed_scores

AUDITORY_OR_PHG = "Heschl|Planum_Temporale|Planum_Polare|Superior_Temporal_Gyrus|Parahippocampal"
PATTERN = r"^fc_hoc_(?:Left|Right)_(.+)__hos_(?:Left|Right)_(Hippocampus|Amygdala)$"
DRAWS = 10_000
LABEL = "# Added after the psychiatric results were seen. Not preregistered.\n"


def people():
    """The sample used for the links, with the auditory scores."""
    d = pd.read_csv(OUT / "master_table.csv", low_memory=False,
                    usecols=["dataset", "subject_id", "diagnosis", "age", "sex", "site"])
    d = d[d["dataset"] == "ds000030"].set_index("subject_id")
    d["male"] = (d["sex"] == "M").astype(float)
    qc = pd.read_csv(DATA / "ds000030_func_qc.csv").query("task == 'rest'").set_index("subject_id")
    d = d.join(seed_scores()).join(qc["mean_fd"]).dropna(subset=[*SEEDS, "mean_fd"])
    return d[d["mean_fd"] <= MAX_FD]


def other_cortex():
    """Per seed, a subjects by regions table: mean Fisher z over both sides of region and seed."""
    fc = pd.read_csv(DATA / "ds000030_rest_fc.csv", index_col="subject_id",
                     usecols=lambda c: c == "subject_id" or (c.startswith("fc_hoc_") and "__hos_" in c))
    fc = fc.loc[:, fc.columns.str.match(PATTERN)]
    parts = fc.columns.str.extract(PATTERN)
    keep = ~parts[0].str.contains(AUDITORY_OR_PHG)
    out = {}
    for seed in SEEDS:
        use = (keep & (parts[1] == seed)).to_numpy()
        out[seed] = fc.loc[:, use].T.groupby(parts.loc[use, 0].to_numpy()).mean().T
    return out


def main():
    d, regions = people(), other_cortex()
    rng = np.random.default_rng(SEED)
    rows = []
    for seed in SEEDS:
        others = regions[seed].loc[d.index]
        picks = rng.random((DRAWS, others.shape[1])).argsort(axis=1)[:, :4]  # 4 auditory units
        mean_other = others.mean(axis=1)
        measures = {"auditory": d[seed], "other_cortex": mean_other,
                    "auditory_minus_other": d[seed] - mean_other}
        for group in GROUPS:
            # OLS is linear in y, so a set's coefficient is the mean of its regions' coefficients
            per_region = np.array([compare(d, group, others[r], "mean_fd")["coef"] for r in others])
            sets = per_region[picks].mean(axis=1)
            for measure, y in measures.items():
                res = compare(d, group, y, "mean_fd")
                share = (sets <= res["coef"]).mean() if measure == "auditory" else np.nan
                rows.append(dict(seed=seed, measure=measure, **res, share_as_low=share,
                                 n_other_regions=others.shape[1]))
    res = fdr(pd.DataFrame(rows), ["group", "measure"])
    diff = res[res["measure"] == "auditory_minus_other"]
    res.loc[diff.index, "call"] = np.where(
        diff["q_fdr"] >= ALPHA, "no evidence of auditory specificity",
        np.where(diff["coef"] < 0, "larger drop for auditory", "smaller drop for auditory"))

    first = pd.read_csv(OUT / "psychiatric_connectivity.csv", comment="#").set_index(["seed", "group"])
    mine = res[res["measure"] == "auditory"].set_index(["seed", "group"])
    assert np.allclose(mine["coef"], first.loc[mine.index, "coef"]) and \
        (mine["n_patient"] == first.loc[mine.index, "n_patient"]).all(), "does not reproduce psychiatric.py"

    write(res, "psychiatric_specificity.csv", NOTE + LABEL)
    print(res[["seed", "group", "measure", "coef", "ci_low", "ci_high", "q_fdr", "share_as_low"]]
          .to_string(index=False), "\n")
    print(res.dropna(subset=["call"])[["seed", "group", "call"]].to_string(index=False))


if __name__ == "__main__":
    main()
