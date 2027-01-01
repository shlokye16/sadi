"""Summary table and figure: the healthy music response beside each disorder's difference from healthy people.

No new tests. Every mark copies a result file. Each column names its measure, because disorders are not
measured the same way. The two sides come from different people, so a shared row marks a place to study
and shows no cause and no benefit.
"""
import textwrap

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from common import ALPHA, OUT, plt, save, write

SYSTEMS = ["auditory", "limbic", "music_all"]
LINKS = {"Hippocampus": "auditory to hippocampus link", "Amygdala": "auditory to amygdala link"}
ROWS = dict(zip([*SYSTEMS, *LINKS.values()], ["Auditory areas", "Limbic areas", "All 14 areas",
                                              "Auditory to\nhippocampus", "Auditory to\namygdala"]))
COLS = {"healthy": "Healthy\nmusic response", "depression": "Depression\nmusic response",
        "dementia": "Dementia\nsize", "SCHZ": "Schizophrenia\nsize, links", "BIPOLAR": "Bipolar\nsize, links",
        "ADHD": "ADHD\nsize, links"}
HEAD = ("# Columns are measured in different ways, so cells are not like for like across columns.\n"
        "# The areas handle hearing and emotion in general, so nothing here is special to music.\n")
MARKS = {"music": ("responds to music", "#1f4e79"), "differs": ("differs from healthy people", "#e69f00"),
         "none": ("no detectable difference or response", "#fbe3b5"), "na": ("not measured", "#f2f2f2")}
NA = ("na", "not measured")


def read(name):
    return pd.read_csv(OUT / f"{name}.csv", comment="#")


def q_text(q):
    return "q < .001" if q < 0.001 else f"q = {q:.3g}".replace("0.", ".")


def cells():
    out = {(row, col): NA for row in ROWS for col in COLS}
    clips = read("music_isc").set_index("unit")
    response = read("music_mdd_response").query("group == 'patients' and stimulus == 'music'").set_index("unit")
    dementia = read("structural_crosssectional").set_index("unit")
    volume = read("psychiatric_structural").query("level == 'system'").set_index(["unit", "group"])
    links = read("psychiatric_connectivity").set_index(["seed", "group"])
    for u in SYSTEMS:
        r = clips.loc[u]
        follows, together = r["clip_call"] == "follows the clips", r["isc_call"] == "listeners move together"
        out[u, "healthy"] = (("music", "follows the clips") if follows else
                             ("music", "listeners move together, no clip match") if together else
                             ("none", "no response found"))
        r = response.loc[u]
        out[u, "depression"] = (("music" if r["call"] == "music drives this system" else "none"),
                                f"{r['beta']:.2g}% ({q_text(r['q_fdr'])})")
        differences = [("dementia", dementia.loc[u]), *((g, volume.loc[(u, g)]) for g in ("SCHZ", "BIPOLAR", "ADHD"))]
        for col, r in differences:
            word = "smaller" if r["cohen_d"] < 0 else "larger"
            out[u, col] = (("differs", f"{word} (d {abs(r['cohen_d']):.2f})") if r["q_fdr"] < ALPHA
                           else ("none", "no detectable difference"))
    for seed, row in LINKS.items():
        for g in ("SCHZ", "BIPOLAR", "ADHD"):
            r = links.loc[(seed, g)]
            word = "weaker link" if r["cohen_d"] < 0 else "stronger link"
            out[row, g] = (("differs", f"{word} (d {abs(r['cohen_d']):.2f})") if r["q_fdr"] < ALPHA
                           else ("none", "no detectable difference"))
    return out


def figure(out):
    code = list(MARKS)
    grid = np.array([[code.index(out[r, c][0]) for c in COLS] for r in ROWS])
    fig, ax = plt.subplots(figsize=(7.2, 5), layout="constrained")
    ax.imshow(grid, cmap=ListedColormap([colour for _, colour in MARKS.values()]), vmin=0, vmax=len(code) - 1,
              aspect="auto")
    for i, r in enumerate(ROWS):
        for j, c in enumerate(COLS):
            mark, word = out[r, c]
            ax.text(j, i, "\n".join(textwrap.fill(line, 17) for line in word.replace(" (", "\n(").split("\n")), ha="center", va="center", fontsize=7,
                    color="white" if mark == "music" else "black")
    ax.set_xticks(range(len(COLS)), list(COLS.values()), fontsize=8)
    ax.set_yticks(range(len(ROWS)), list(ROWS.values()), fontsize=8)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(len(COLS) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(ROWS) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.axvline(1.5, color="black", lw=1.2)
    fig.legend(handles=[Patch(color=c, label=m) for m, c in MARKS.values()], loc="outside lower center", ncols=2,
               fontsize=7, frameon=False)
    save(fig, "music_and_disorder.png")


def main():
    out = cells()
    table = pd.DataFrame({" ".join(label.split()): [out[r, c][1] for r in ROWS] for c, label in COLS.items()},
                         index=pd.Index(ROWS, name="circuit"))
    write(table.reset_index().replace("\n", " ", regex=True), "summary_matrix.csv", HEAD)
    figure(out)
    print(table.T.to_string())


if __name__ == "__main__":
    main()
