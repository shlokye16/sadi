"""Stack all feature matrices into one master table (one row per dataset, subject, session).
"""
import pandas as pd

from common import OUT, ROOT

MAX_MISSING = 0.20  # fixed before analysis, applied within each dataset. Do not tune.

SETS = {
    "oasis1": "oasis/oasis1/oasis1", "oasis2": "oasis/oasis2/oasis2",
    "ds000030": "ds000030/ds000030", "ds000113": "ds000113/ds000113",
    "ds000171": "ds000171/ds000171", "nmed_t": "nmed/t/nmed_t",
    "nmed_h": "nmed/h/nmed_h", "nmed_m": "nmed/m/nmed_m",
    "nmed_e": "nmed/e/nmed_e",
}
PER_TRIAL = {"nmed_t", "nmed_h", "nmed_m", "nmed_e"}
KEYS = ["dataset", "subject_id", "session"]
COVS = ["diagnosis", "age", "sex", "educ", "cdr", "mmse", "site"]
FLAGS = ["qc_no_rest", "qc_no_first"]
SOURCES = {  # covariate: possible source columns
    "age": ["age", "participant_age", "pt_age"],
    "sex": ["sex", "gender", "participant_gender", "pt_sex", "pt_gender"],
    "educ": ["educ", "participant_education"],  # scales differ across datasets
    "cdr": ["cdr"],
    "mmse": ["mmse"],
}
# Same measure, different names across extraction scripts
RENAME = {
    **{f"first_{s}_{long}_mm3": f"first_vol_{s}_{short}" for s in "LR" for long, short in
       [("Thalamus", "Thal"), ("Caudate", "Caud"), ("Hippocampus", "Hipp"), ("Amygdala", "Amyg")]},
    **{f"fast_{t}_volume_mm3": f"fast_vol_{t}" for t in ("csf", "gm", "wm")},
    **{f"cat12_{t}_volume_cm3": f"cat12_vol_abs_CGW_{t}" for t in ("csf", "gm", "wm")},
    "cat12_tiv_cm3": "cat12_vol_TIV",
    "cat12_mean_thickness_mm": "cat12_dist_thickness_mean",
    "cat12_thickness_sd_mm": "cat12_dist_thickness_sd",
}
# Stimulus and timing bookkeeping that means nothing once trials are averaged
NOT_FEATURES = (r"^(video_|trial|block$|stim_id|song_id|presentation_order|condition$|cond$|listen$)"
                r"|(trigger|onset|cue|music|click_lag)_sec|_position$|_peaks_sec|din_events")


def number(s):
    """Numeric value, using the midpoint for ranges such as 30-35."""
    parts = s.astype(str).str.split("-", expand=True)
    return parts.apply(pd.to_numeric, errors="coerce").mean(axis=1)


def load(name, stem):
    base = ROOT / "processed"
    df = pd.read_csv(base / f"{stem}_feature_matrix.csv", low_memory=False)
    key = next(c for c in ("mri_id", "participant_id", "subject_id") if c in df)
    roi = base / f"{stem}_cat12_roi.csv"
    if roi.exists():
        df = df.merge(pd.read_csv(roi), on=key, how="left", validate="one_to_one")
    if name == "oasis1":  # repeat scans are reliability checks, not new observations
        df = df[~df["is_reliability_repeat"]]
    if "participant_id" in df and "subject_id" not in df:
        df = df.rename(columns={"participant_id": "subject_id"})
    if name == "nmed_t":
        info = pd.read_csv(base / f"{stem}_participant_info.csv").drop(columns="participant_id")
        df = df.merge(info, on="subject_id", how="left", validate="many_to_one")
    df = df.rename(columns=RENAME)

    new = {"dataset": name, "session": df["mri_id"] if "mri_id" in df else "",
           "site": name}
    used = ["mri_id", "raw_path"]
    for cov, options in SOURCES.items():
        col = next((c for c in options if c in df), None)
        if col:
            used.append(col)
            new[cov] = (df[col].astype("string").str[0].str.upper() if cov == "sex"
                        else df[col] if cov == "educ" else number(df[col]))
    if name == "oasis1":
        new["diagnosis"] = df["label"]
        used.append("label")
    elif name == "oasis2":  # group is fixed per subject, label changes by session
        new["diagnosis"] = df["group"]
        new["cdr_label"] = df["label"]
        used += ["group", "label"]
    elif name == "ds000030":
        new["diagnosis"] = df["diagnosis"].replace("CONTROL", "Control")
        new["site"] = "ds000030:" + df["ScannerSerialNumber"].astype("Int64").astype("string")
        new["qc_no_rest"] = ~df["subject_id"].isin(
            pd.read_csv(base / f"{stem}_rest_fc.csv", usecols=["subject_id"])["subject_id"])
        used += ["diagnosis", "ScannerSerialNumber"]
    elif name == "ds000171":
        new["diagnosis"] = df["subject_id"].str.contains("mdd").map({True: "MDD", False: "Control"})
    if "first_vol_L_Hipp" in df:
        new["qc_no_first"] = df["first_vol_L_Hipp"].isna()
    df = pd.concat([df.drop(columns=used, errors="ignore"),
                    pd.DataFrame(new, index=df.index)], axis=1)

    if name in PER_TRIAL:  # one row per subject, numeric features averaged
        df = df.drop(columns=df.filter(regex=NOT_FEATURES).columns)
        ids = ["dataset", "session", "subject_id"]
        covs = [c for c in COVS if c in df]
        g = df.groupby(ids)
        df = pd.concat([g[covs].first(),
                        g[df.columns.difference(ids + covs)].mean(numeric_only=True)],
                       axis=1).reset_index()
    return df


def prune(name, df):
    """Drop features this dataset cannot support and log why."""
    log = []
    if name == "ds000030":  # FIRST thalamus fails the OASIS band, use CAT12
        bad = [c for c in ("first_vol_L_Thal", "first_vol_R_Thal") if c in df]
        log += [(name, c, None, "excluded: fails volume band") for c in bad]
        df = df.drop(columns=bad)
    feats = df.columns.difference(KEYS + COVS + FLAGS + ["cdr_label"])
    miss = df[feats].isna().mean()
    miss = miss[miss > MAX_MISSING]
    log += [(name, c, round(m, 3), "missing above threshold") for c, m in miss.items()]
    return df.drop(columns=miss.index), log


def count(df):
    """Subjects with at least one usable value, per group and feature."""
    df = df.assign(diagnosis=df.get("diagnosis", pd.Series(index=df.index)).fillna("unlabeled"))
    feats = df.columns.difference(KEYS + FLAGS + ["diagnosis"])  # flags are not features
    has = df.groupby(["diagnosis", "subject_id"])[feats].count().gt(0)
    n = has.groupby(level="diagnosis").sum()
    n.columns.name = "feature"
    return n.stack().rename("n").reset_index().assign(dataset=df["dataset"].iat[0])


def main():
    frames, counts, log = [], [], []
    for name, stem in SETS.items():
        df, dropped = prune(name, load(name, stem))
        frames.append(df)
        counts.append(count(df))
        log += dropped

    master = pd.concat(frames, ignore_index=True)
    master["diagnosis"] = master["diagnosis"].fillna("unlabeled")
    first = KEYS + COVS + FLAGS + ["cdr_label"]
    master = master[first + [c for c in master.columns if c not in first]]
    master[FLAGS] = master[FLAGS].astype("boolean")

    assert not master.duplicated(KEYS).any(), "duplicate dataset/subject/session row"
    groups = master.groupby(["dataset", "subject_id"])["diagnosis"].nunique()
    assert groups.max() == 1, f"subjects in two groups: {list(groups[groups > 1].index)}"

    OUT.mkdir(exist_ok=True)
    master.to_csv(OUT / "master_table.csv", index=False)
    master[KEYS + COVS].to_csv(OUT / "covariates.csv", index=False)
    pd.concat(counts)[["dataset", "diagnosis", "feature", "n"]].to_csv(
        OUT / "merge_summary.csv", index=False)
    pd.DataFrame(log, columns=["dataset", "feature", "missing_fraction", "reason"]).to_csv(
        OUT / "merge_pruned.csv", index=False)
    print(master.groupby(["dataset", "diagnosis"])["subject_id"].nunique().to_string())


if __name__ == "__main__":
    main()
