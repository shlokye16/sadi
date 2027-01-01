"""Paths, the frozen area list and the helpers every analysis shares.

The project follows one fixed set of hearing and emotion areas used in music listening across dementia,
schizophrenia, bipolar disorder, ADHD and depression, each group against healthy people, with the measures
its data allow.

The 14 frozen regions (auditory and limbic) handle hearing and emotion in general. The project calls them
music areas because music listening uses them, not because they serve music only.
"""
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = OUT / "figures"
FROZEN = OUT / "music_roi_list_frozen.csv"
SHA256 = "c1eae4e4872e8f6b99fc88747860ffa5511f5712ac99e91a43029af1047781da"
ALPHA = 0.05
SEED = 1605  # every shuffle and random draw in analyzing/
TIV = "cat12_vol_TIV"


def label(unit):
    """Readable name of an area or area group, for figure axes."""
    return {"auditory": "Auditory areas", "limbic": "Limbic areas",
            "music_all": "All 14 areas"}.get(unit, unit.replace("_", " "))


def load_rois():
    assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == SHA256, "frozen ROI list changed"
    f = pd.read_csv(FROZEN)
    cols = "cat12roi_neuromorphometrics_Vgm_" + f["cat12_neuromorphometrics"]
    systems = {"auditory": list(f.loc[f["system"] == "auditory", "roi"]),
               "limbic": list(f.loc[f["system"] == "limbic_memory", "roi"]),
               "music_all": list(f["roi"])}
    return dict(zip(cols, f["roi"])), systems


def standardise(df, reference, systems):
    """z score volumes against the reference rows, then build the systems."""
    units = systems["music_all"]
    df[units] = (df[units] - reference[units].mean()) / reference[units].std()
    for name, members in systems.items():
        df[name] = df[members].mean(axis=1)
    df["tiv"] = (df["tiv"] - df["tiv"].mean()) / df["tiv"].std()
    return df


def outcomes(df, systems):
    """Yield (unit, level, values)."""
    for level, names in (("roi", systems["music_all"]), ("system", systems)):
        for name in names:
            yield name, level, df[name]


def bh(p):
    """Benjamini Hochberg q values."""
    return multipletests(p, method="fdr_bh")[1]


def fdr(res, keys):
    """Add q_fdr, corrected within each group of keys."""
    res["q_fdr"] = res.groupby(keys)["p"].transform(bh)
    return res


def write(res, name, header="", **kwargs):
    """Save a table in results/ under its comment lines."""
    with open(OUT / name, "w") as f:
        f.write(header)
        res.to_csv(f, index=False, **kwargs)


def save(fig, name, dpi=400):
    """Save a figure in results/figures/ and close it."""
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=dpi)
    plt.close(fig)
