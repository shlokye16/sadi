"""Do disorders differ in size most where healthy brains respond to music? (23 left right region pairs, 46 regions)

Music map: healthy people only, the ds000113b listeners (music against silence) and the ds000171 controls
(music against tones). Each scan ranks the regions and the two ranks are averaged.
Disorder map: size difference from controls per region, loss counted as positive (Cohen d).
First the two music maps must agree, because the result averages them. Then each disorder map is correlated
with the music map (Spearman). p comes from 10,000 shuffles of whole left right pairs and, apart from that,
from 10,000 shuffles of which people count as patients. q is Benjamini Hochberg across the 5 disorders.
Everything also runs without the four auditory pairs. Exploratory: associations across different people,
with no cause and no benefit. No detectable link never means sameness.
"""
import hashlib

import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy import stats

import music_fmri as mf
from common import OUT, SEED, TIV, bh, plt, save, write

REGIONS = OUT / "x2_regions.csv"
SHA256 = "7fac1ed2af6fa0ad3d0c884e9c1a95b121ca7bc478d5ba3914767df679bd55b1"
SHUFFLES = 10000
NM = "cat12roi_neuromorphometrics_Vgm_"
DISORDERS = {  # dataset, patient label, covariates
    "Dementia": ("oasis1", "AD", "age + male + educ + tiv"),
    "Schizophrenia": ("ds000030", "SCHZ", "age + male + C(site) + tiv"),
    "Bipolar disorder": ("ds000030", "BIPOLAR", "age + male + C(site) + tiv"),
    "ADHD": ("ds000030", "ADHD", "age + male + C(site) + tiv"),
    "Depression": ("ds000171", "MDD", "age + male + tiv"),
}


def regions():
    """The frozen 23 left right pairs, one row per side, left then right."""
    assert hashlib.sha256(REGIONS.read_bytes()).hexdigest() == SHA256, "frozen pair list changed"
    r = pd.read_csv(REGIONS, index_col="label")
    assert len(r) == 46 and list(r.index) == [f"{h}_{n}" for n in r.index[::2].str[2:] for h in "LR"]
    return r


def music_maps(r):
    """Mean response per region in healthy people, one map per scan."""
    W, _ = mf.units()
    parcels = r["harvard_oxford_parcels"].str.split("|")
    V = pd.DataFrame({k: pd.Series(1 / len(p), index=p) for k, p in parcels.items()}).reindex(W.index).fillna(0)
    assert np.allclose(V.sum(), 1), "a parcel lacks coverage"
    events = pd.read_csv(mf.DATA / "ds000113_events.csv")
    events.index = events["file"].str.removesuffix("_events.tsv")
    beta = mf.people(events, sorted(events["stim"].unique()), W)[0]
    listeners = (beta @ V.to_numpy()).mean(axis=1)
    Y, cov = mf.depression_data(V)
    controls = Y["music"].loc[cov["patient"] == 0]
    return [listeners.mean(0), controls.mean().to_numpy()], len(listeners), len(controls)


def samples(r):
    """Per disorder: design matrix and region volumes of patients and controls."""
    parts = r["cat12_neuromorphometrics"].str.split("|")
    cols = sorted({NM + x for names in parts for x in names})
    d = pd.read_csv(OUT / "master_table.csv", low_memory=False,
                    usecols=["dataset", "subject_id", "diagnosis", "age", "sex", "educ", "site", TIV, *cols])
    d = d.rename(columns={TIV: "tiv"}).assign(male=(d["sex"] == "M").astype(float),
                                              educ=pd.to_numeric(d["educ"], errors="coerce"))
    d = pd.concat([d, pd.DataFrame({k: d[[NM + x for x in n]].sum(axis=1, min_count=len(n))
                                    for k, n in parts.items()})], axis=1)
    out = {}
    for name, (dataset, group, terms) in DISORDERS.items():
        s = d[(d["dataset"] == dataset) & d["diagnosis"].isin([group, "Control"])]
        if name == "Dementia":
            s = s[(s["diagnosis"] == group) | (s["age"] >= 60)]
        s = s.dropna(subset=[*r.index, *terms.replace("C(site)", "site").split(" + ")])
        Z = dmatrix(terms, s, return_type="dataframe").to_numpy()  # covariates, with intercept
        out[name] = Z, s[r.index].to_numpy(), (s["diagnosis"] == group).to_numpy(float)
    return out


def effects(Z, Y, labels):
    """Cohen d per region, loss positive, for each column of labels (one column per assignment of people)."""
    Q = np.linalg.qr(Z)[0]
    Y = Y - Q @ (Q.T @ Y)
    P = labels - Q @ (Q.T @ labels)
    pp = (P ** 2).sum(0)
    beta = (P.T @ Y) / pp[:, None]
    mse = ((Y ** 2).sum(0) - beta ** 2 * pp[:, None]) / (len(Z) - Z.shape[1] - 1)
    return -beta / np.sqrt(mse)


def standard(x):
    """Ranks, standardised along the last axis, so a dot product over n is Spearman's r."""
    return stats.zscore(stats.rankdata(x, axis=-1), axis=-1)


def check_against_volume_scripts(r, data):
    """Dementia and psychiatric region effects must equal the ones the volume scripts saved."""
    s3 = pd.read_csv(OUT / "structural_crosssectional.csv")
    s4 = pd.read_csv(OUT / "psychiatric_structural.csv", comment="#")
    saved = {"Dementia": s3, **{name: s4[s4["group"] == DISORDERS[name][1]]
                                for name in ("Schizophrenia", "Bipolar disorder", "ADHD")}}
    for name, table in saved.items():
        o = table[table["level"] == "roi"].set_index("unit")["cohen_d"]
        Z, Y, y = data[name]
        mine = pd.Series(effects(Z, Y, y[:, None])[0], index=r.index)
        assert len(o) == 14 and np.allclose(mine[o.index], -o, atol=1e-6), f"{name}: differs from its volume script"


def run(r, music, data):
    rows, maps = [], {}
    for label, keep in (("all 23 pairs", np.ones(len(r), bool)), ("without auditory pairs", r["auditory"] == 0)):
        keep = np.asarray(keep)
        n, pairs = int(keep.sum()), int(keep.sum()) // 2
        a, b = (m[keep] for m in music)
        combined = standard((stats.rankdata(a) + stats.rankdata(b)) / 2)
        rng = np.random.default_rng(SEED)
        order = rng.permuted(np.tile(np.arange(pairs), (SHUFFLES, 1)), axis=1)
        order = (2 * order[:, :, None] + np.arange(2)).reshape(SHUFFLES, n)

        def p_value(null, rho):
            return (1 + (np.abs(null) >= abs(rho) - 1e-12).sum()) / (SHUFFLES + 1)

        x, y = standard(a), standard(b)
        rho = x @ y / n
        rows.append(dict(check="music maps agree", disorder="", run=label, n_regions=n, rho=rho,
                         p_pairs=p_value(y[order] @ x / n, rho)))
        part = []
        for name, (Z, Y, people) in data.items():
            d = effects(Z, Y, people[:, None])[0]
            maps[name] = d if label == "all 23 pairs" else maps[name]
            z = standard(d[keep])
            rho = combined @ z / n
            shuffled = rng.permuted(np.tile(people, (SHUFFLES, 1)), axis=1).T
            null = standard(effects(Z, Y, shuffled)[:, keep]) @ combined / n
            part.append(dict(check="disorder against music", disorder=name, run=label, n_regions=n,
                             n_patient=int(people.sum()), n_control=int((1 - people).sum()), rho=rho,
                             p_pairs=p_value(z[order] @ combined / n, rho), p_people=p_value(null, rho),
                             r_listeners=stats.spearmanr(a, d[keep]).statistic,
                             r_controls=stats.spearmanr(b, d[keep]).statistic))
        for key in ("pairs", "people"):
            for row, q in zip(part, bh([row[f"p_{key}"] for row in part])):
                row[f"q_{key}"] = q
        rows += part
    return pd.DataFrame(rows), maps


def figure(r, music, maps, res):
    auditory = r["auditory"].to_numpy(bool)
    x = (stats.rankdata(music[0]) + stats.rankdata(music[1])) / 2
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.2), layout="constrained")
    for ax, (name, d) in zip(axes.flat, maps.items()):
        c = res[res["disorder"] == name]
        ax.scatter(x[~auditory], d[~auditory], s=12, facecolors="none", edgecolors="0.4", label="other regions")
        ax.scatter(x[auditory], d[auditory], s=16, marker="^", color="#B2182B", label="auditory cortex")
        ax.set_title(f"{name}\nrho {c['rho'].iloc[0]:.2f}, without auditory {c['rho'].iloc[1]:.2f}", fontsize=8)
        ax.set_xlabel("music response rank", fontsize=7)
        ax.set_ylabel("smaller than healthy (d)", fontsize=7)
        ax.tick_params(labelsize=7)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False, fontsize=8)
    save(fig, "music_reach.png")


def main():
    r = regions()
    music, n_listeners, n_controls = music_maps(r)
    data = samples(r)
    check_against_volume_scripts(r, data)
    res, maps = run(r, music, data)
    write(res, "music_reach.csv",
          f"# Healthy music map: {n_listeners} ds000113b listeners and {n_controls} ds000171 controls. "
          "Exploratory, across different people, no cause and no benefit.\n")
    figure(r, music, maps, res)
    print(res.to_string(index=False, float_format="{:.3g}".format))


if __name__ == "__main__":
    main()
