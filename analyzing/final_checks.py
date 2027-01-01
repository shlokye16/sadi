"""Two checks added after all results were seen. They change no earlier file.

1. Depression, limbic response to music (the added test): drop one patient at a time, and a signed rank test.
2. Resting links: stricter head movement limits (mean FD up to 0.5, 0.3 and 0.2 mm).
q is Benjamini Hochberg as in the first test (3 systems, or 2 seeds within a patient group).
"""
import pandas as pd
from scipy import stats

import music_fmri as mf
from common import ALPHA, bh, write
from psychiatric import GROUPS, SEEDS, compare
from psychiatric_specificity import people

SYSTEMS = ["auditory", "limbic", "music_all"]
LIMBIC = SYSTEMS.index("limbic")
NOTE = "# Checks added after all results were seen. estimate is percent, median percent or Cohen d.\n"


def limbic():
    W, _ = mf.units()
    W = W[SYSTEMS]
    Y, cov = mf.depression_data(W[(W != 0).any(axis=1)])
    x = Y["music"].loc[cov["patient"] == 1]
    rows = []
    for left_out in (None, *x.index):
        s = x if left_out is None else x.drop(left_out)
        p = stats.ttest_1samp(s, 0).pvalue
        rows.append(dict(check="limbic, all patients" if left_out is None else f"limbic, without {left_out}",
                         n=len(s), estimate=s["limbic"].mean(), p=p[LIMBIC], q=bh(p)[LIMBIC]))
    rows.append(dict(check="limbic, signed rank", n=len(x), estimate=x["limbic"].median(),
                     p=stats.wilcoxon(x["limbic"]).pvalue))
    return rows


def links():
    d = people()  # the sample used for the links, mean FD up to 0.5 mm
    rows = []
    for limit in (0.5, 0.3, 0.2):
        s = d[d["mean_fd"] <= limit]
        for group in GROUPS:
            res = [compare(s, group, s[seed], "mean_fd") for seed in SEEDS]
            for seed, r, q in zip(SEEDS, res, bh([r["p"] for r in res])):
                rows.append(dict(check=f"{group} {seed} link, FD up to {limit}",
                                 n=r["n_patient"] + r["n_control"], estimate=r["cohen_d"], p=r["p"], q=q))
    return rows


def main():
    first, second = limbic(), links()
    res = pd.DataFrame(first + second)
    write(res, "final_checks.csv", NOTE)
    loo = res.iloc[1:len(first) - 1]
    print(res.iloc[[0, len(first) - 1]].to_string(index=False))
    print(f"\nleave one patient out: q < {ALPHA} in {(loo['q'] < ALPHA).sum()} of {len(loo)}, "
          f"q from {loo['q'].min():.3f} to {loo['q'].max():.3f}\n")
    print(res.iloc[len(first):].to_string(index=False))


if __name__ == "__main__":
    main()
