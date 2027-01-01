"""
xtds000171.py, ds000171 (emotional music and nonmusical sounds in depression) extraction pipeline

Role: the clinical music dataset (Sprint 5B). 39 participants, 20 never depressed controls and 19 unmedicated adults in a current
depressive episode (MDD), 3T Siemens Skyra, one T1w and five BOLD runs each (three music runs, two nonmusic runs, 105 volumes, TR 3.0 s).
No DWI, no resting state. The data sits in data/ds000171 (DataLad layout, files already fetched, nothing is dropped unless DROP_AFTER).

Design (from the events files)
  music runs (run 1 to 3)      positive_music and negative_music blocks of 31.5 s
  nonmusic runs (run 4 and 5)  positive_nonmusic and negative_nonmusic blocks of 31.5 s
  tones                        31.5 s tone blocks between the stimuli, the baseline (not a regressor, so every beta is stimulus minus tones)
  response                     3 s response period after every block (a regressor)
  participants.tsv has only sex, age and group. The README gives no severity scores.

Design of the script (why memory stays flat, same as xtds000113)
  A small controller (this script without --unit) only starts work, watches memory and writes the final tables. Every unit of work
  runs as its own short lived process: one subject step, or one functional run. A unit above its memory limit, or a machine with less
  than MIN_AVAILABLE_GB free, is killed and logged, and the run goes on with the next unit (three failures in a row stop the run).

Units
  struct  BET, FAST (brain only input), FIRST (on the BET brain with -b), CAT12 (surface and thickness at 1 mm, falling back to volume only),
          XML reports kept only (TIV, tissue, thickness, quality and ROI volumes all come from them, no VBM maps or surfaces)
  run     one functional run: mcflirt, ANTs registration through the subject's cached atlases, ROI time series (Harvard Oxford cortical
          and subcortical, Schaefer 100 = 211 ROIs, the same columns as ds000113) with motion, FD, global, CSF and WM signals and run QC.
          No slice timing correction and no smoothing (block design, ROI means).
  ant1    deep_atropos tissue classes and Kelly-Kapowski thickness (25 iterations), TensorFlow
  ant2    DKT regional volumes and thickness (Heschl's gyrus = transversetemporal), TensorFlow, separate process from ant1

Outputs (../processed/ds000171)
  ds000171_feature_matrix.csv   one row per participant: pt_ columns (sex, age, group, group_short), FIRST (blanked when the QC fails),
                                FAST, CAT12 (TIV, tissue, thickness, quality), ants and DKT columns, functional QC pivots per task
  ds000171_cat12_roi.csv        CAT12 atlas ROI volumes, one row per participant
  ds000171_func_qc.csv, runs/<run>.csv.gz   functional QC and the ROI time series of every run
  ds000171_glm_betas.csv        ROI level first level GLM per run: condition betas, constant and resid_sd rows (211 ROI columns)
  ds000171_roi_contrasts.csv    per participant: four condition responses and six contrasts in percent signal change (211 ROI columns),
                                the table the Sprint 5B group by stimulus interaction reads
  ds000171_events.csv, ds000171_scan_params.csv, ds000171_roi_dictionary.csv (with the DKT crosswalk), ds000171_manifest.csv

Usage (every stage skips what is done, so the same command can be stopped and started again any time)
  caffeinate -i uv run xtds000171.py          everything in order (struct, func, ant), tables written at the end and also when you stop it
  uv run xtds000171.py test                   one subject of struct and one functional run, shows peak memory and minutes, run this first
  uv run xtds000171.py status                 what is done and what is still pending per stage
  uv run xtds000171.py check                  recompute values from the raw data and the tools, prints N/N passed
  uv run xtds000171.py check quick            the same without the raw BOLD reruns
  uv run xtds000171.py inspect                layout and tool check, nothing is processed
  uv run xtds000171.py assemble | prune       tables only | apply the XML only CAT12 keep rule to old CAT12 folders
  Optional words: nofunc noant (skip those stages), func or ant (only that stage), -N (stop each stage after N units).
"""

import csv
import gzip
import io
import json
import logging
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

import psutil

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
BUILD = "2026-12-15 unit controller, ROI contrasts, check mode"
MAX_CORES = 4   # most cores any library in a unit may use
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[_k] = str(MAX_CORES)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("FSLSUB_PARALLEL", "2")   # run_first_all starts its structures in parallel through the fsl_sub shell plugin, two at a time keeps memory down

DS_ROOT = Path("../data/ds000171")
OUT_DIR = Path("../processed/ds000171")
EXPECTED_N = 39
EXPECTED_GROUPS = {"Control": 20, "MDD": 19}
EXPECTED_VOLS = 105
EXCLUDED_SUBJECTS = set()
FUNC_TASKS = ["music", "nonmusic"]
DROP_AFTER = False   # False keeps the downloaded files. True drops every fetched file after use (DataLad streaming of a hosted copy)
FSLDIR = Path(os.environ.get("FSLDIR", "/usr/local/fsl"))
CAT12_STANDALONE_DIR = Path("/Users/shlok/cat12_mcr/standalone")
CAT12_SCRIPT = CAT12_STANDALONE_DIR / "cat_standalone.sh"
CAT12_ENIGMA_BATCH = CAT12_STANDALONE_DIR / "cat_standalone_segment_enigma.m"
MCR_PATH = Path("/Users/shlok/cat12_mcr/R2023b")
STRUCT_LIMIT_GB, ANT_LIMIT_GB, MIN_AVAILABLE_GB, MAX_FAILS_IN_A_ROW = 7.0, 10.0, 0.8, 3
UNIT_LIMIT = {"struct": STRUCT_LIMIT_GB, "run": STRUCT_LIMIT_GB, "ant1": ANT_LIMIT_GB, "ant2": ANT_LIMIT_GB}
OVERLAP = False   # True runs FIRST beside CAT12 inside the struct unit. The log prints each unit's peak memory, switch it on if struct stays under 3 GB.
MC_BUDGET = 3.0e9     # bytes mcflirt may hold for one part (it keeps about 12 bytes per voxel and volume)
READ_BUDGET = 0.4e9   # bytes read at once when the corrected volumes are processed (about 16 bytes per voxel and volume)
BET_FRAC, KK_ITERATIONS, SCHAEFER_N = 0.5, 25, 100
FIRST_STRUCTURES = "L_Hipp,R_Hipp,L_Amyg,R_Amyg,L_Thal,R_Thal,L_Caud,R_Caud"
FIRST_DIR = "fsl_first_v3"   # v2 (whole head input) failed its registration on sub-control01, the BET brain with -b gives volumes that match CAT12
FIRST_LABELS = {10: "L_Thalamus", 11: "L_Caudate", 17: "L_Hippocampus", 18: "L_Amygdala",
                49: "R_Thalamus", 50: "R_Caudate", 53: "R_Hippocampus", 54: "R_Amygdala"}
BET_VOL = (900, 2000)   # cm3, plausible brain mask volume
FIRST_FORCE_RIGID = {"sub-control17"}   # passed FIRST_RANGE but was far from CAT12 on every structure, so it gets the rigid retry too
FIRST_RANGE = {"Hippocampus": (2000, 6500), "Thalamus": (5000, 11000)}   # mm3, loose plausibility bounds
# FIRST (whole structure) over CAT12 neuromorphometrics grey matter of the same structure, cm3 over cm3. 21 of the 24 first passing subjects
# sat between 0.9 and 1.7 (amygdala 0.5 to 1.8). The bounds only catch a segmentation that is far off while still inside FIRST_RANGE
# (sub-control17 had hippocampus 0.57 and 0.64, left caudate 2.54, right amygdala 4.71).
FIRST_RATIO = {"Hippocampus": (0.7, 2.0), "Thalamus": (0.7, 2.0), "Caudate": (0.7, 2.0), "Amygdala": (0.4, 2.5)}
CAT12_NAME = {"Hippocampus": "Hippocampus", "Thalamus": "Thalamus_Proper", "Caudate": "Caudate", "Amygdala": "Amygdala"}
CAT12_PBTRES = 1.0   # mm, internal resolution of the thickness estimation (the 0.5 mm default died at 6 GB)
CAT12_MODES = [("surface_pbt1mm", f"matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.surface.pbtres = {CAT12_PBTRES};"),
               ("volume_only", "matlabbatch{1}.spm.tools.cat.estwrite.output.surface = 0;")]
ATROPOS = {1: "csf", 2: "gm", 3: "wm", 4: "deepgm", 5: "brainstem", 6: "cerebellum"}
DKT = dict(zip(
    [2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 34, 35],
    "caudalanteriorcingulate caudalmiddlefrontal cuneus entorhinal fusiform inferiorparietal inferiortemporal "
    "isthmuscingulate lateraloccipital lateralorbitofrontal lingual medialorbitofrontal middletemporal parahippocampal "
    "paracentral parsopercularis parsorbitalis parstriangularis pericalcarine postcentral posteriorcingulate precentral "
    "precuneus rostralanteriorcingulate rostralmiddlefrontal superiorfrontal superiorparietal superiortemporal "
    "supramarginal transversetemporal insula".split()))   # transversetemporal = Heschl's gyrus
MOTION = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
ROI_PREFIX = ("hoc_", "hos_", "sch_")
BASELINE = ("tones",)    # events left out of the GLM, they fill the run between stimuli and define the baseline
HIGH_PASS_S = 200        # cosine drift cutoff in s. One condition repeats about every 139 s here, the usual 128 s would sit on the task
COND = ("positive_music", "negative_music", "positive_nonmusic", "negative_nonmusic")
CONTRASTS = {   # name: {condition: weight}, every contrast is in percent signal change of the stimulus minus tones responses
    "music_vs_nonmusic": {"positive_music": .5, "negative_music": .5, "positive_nonmusic": -.5, "negative_nonmusic": -.5},
    "positive_vs_negative": {"positive_music": .5, "positive_nonmusic": .5, "negative_music": -.5, "negative_nonmusic": -.5},
    "positive_vs_negative_music": {"positive_music": 1, "negative_music": -1},
    "positive_vs_negative_nonmusic": {"positive_nonmusic": 1, "negative_nonmusic": -1},
    "music_vs_tones": {"positive_music": .5, "negative_music": .5},
    "nonmusic_vs_tones": {"positive_nonmusic": .5, "negative_nonmusic": .5},
}
# Crosswalk from the functional ROIs (Harvard Oxford labels) to the structural DKT columns, written into the ROI dictionary.
# same = the same region, part = the HO label is a subdivision of the DKT region, approx = overlapping, not identical (DKT has no planum temporale).
XWALK = {
    "hoc": [(r"Heschl", "transversetemporal", "same"), (r"Superior Temporal Gyrus", "superiortemporal", "part"),
            (r"Planum (Temporale|Polare)", "superiortemporal", "approx"), (r"Middle Temporal Gyrus", "middletemporal", "part"),
            (r"Inferior Temporal Gyrus", "inferiortemporal", "part"), (r"Insular Cortex", "insula", "same"),
            (r"Parahippocampal Gyrus", "parahippocampal", "part"), (r"pars triangularis", "parstriangularis", "same"),
            (r"pars opercularis", "parsopercularis", "same"), (r"Precentral Gyrus", "precentral", "same"),
            (r"Postcentral Gyrus", "postcentral", "same"), (r"Supramarginal Gyrus", "supramarginal", "part"),
            (r"Superior Frontal Gyrus", "superiorfrontal", "approx")],
    "hos": [(r"^Hippocampus$", "hippocampus", "same"), (r"^Amygdala$", "amygdala", "same")],
}

logging.basicConfig(level=logging.INFO, format="[xtds000171] %(levelname)s: %(message)s")
log = logging.getLogger("xtds000171")


def need(*names):
    """Import the heavy libraries only in the processes that use them, the controller stays small."""
    g = globals()
    for n in names:
        if n == "np":
            import numpy
            g["np"] = numpy
        elif n == "nib":
            import nibabel
            g["nib"] = nibabel
        elif n == "pd":
            import pandas
            g["pd"] = pandas
        elif n == "ants":
            import ants
            g["ants"] = ants
        elif n == "antspynet":
            import antspynet
            g["antspynet"] = antspynet
        elif n == "sparse":
            from scipy import sparse
            g["sparse"] = sparse


# ---------------------------------------------------------------------------
# SMALL HELPERS (standard library only)
# ---------------------------------------------------------------------------
def q(p):
    return shlex.quote(str(p))


def sh(cmd, cwd=None):
    rc = subprocess.run(cmd, shell=True, cwd=cwd).returncode
    if rc:
        log.warning(f"exit {rc}: {cmd[:240]}")
    return rc


def jdump(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d))


def clean(s):
    return re.sub(r"\W+", "_", str(s)).strip("_")


def floats(e):
    return [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", "".join(e.itertext()))] if e is not None else []


def nii_zooms(path):
    """Voxel size from the NIfTI header alone, no image library needed."""
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rb") as f:
        h = f.read(348)
    return struct.unpack("<8f", h[76:108])[1:4]


def fetched(p, min_bytes=10_000):
    try:
        return p.stat().st_size >= min_bytes   # stat follows the annex symlink, dangling means not fetched
    except OSError:
        return False


def dl_get(paths, min_bytes=10_000):
    todo = [p for p in paths if not fetched(p, min_bytes)]
    return not todo or sh("datalad get " + " ".join(q(p.relative_to(DS_ROOT)) for p in todo), cwd=DS_ROOT) == 0


def dl_drop(paths):
    """--reckless availability, OpenNeuro S3 remotes often lack version IDs and git-annex refuses a plain drop. Off unless DROP_AFTER."""
    if not DROP_AFTER:
        return
    todo = [p for p in paths if fetched(p)]
    if todo:
        sh("datalad drop --reckless availability " + " ".join(q(p.relative_to(DS_ROOT)) for p in todo), cwd=DS_ROOT)


def real(sd, pat):
    """rglob without the derivatives shadow trees, sorted so the pick is deterministic."""
    return sorted(p for p in sd.rglob(pat) if "derivatives" not in p.parts)


def run_id(p):
    return Path(p).name[:-len("_bold.nii.gz")]


def run_task(rid):
    return re.search(r"task-([A-Za-z0-9]+)", rid).group(1)


def run_num(rid):
    return int(re.search(r"run-(\d+)", rid).group(1))


def func_runs(sd):
    """Every BOLD file of the FUNC_TASKS, one per run (this dataset has no reconstructions)."""
    return [p for p in real(sd, "*_bold.nii.gz") if not FUNC_TASKS or any(f"task-{t}_" in p.name for t in FUNC_TASKS)]


def task_tr(task):
    """This dataset keeps one sidecar per task at the root, there are no per subject sidecars."""
    return float(json.loads((DS_ROOT / f"task-{task}_bold.json").read_text())["RepetitionTime"])


def run_ok(rid):
    return (OUT_DIR / "runs" / f"{rid}.json").exists()


def xwalk(atlas, name):
    m = re.match(r"(Left|Right) (.+)", name)
    if m:
        for pat, dkt, kind in XWALK.get(atlas, []):
            if re.search(pat, m.group(2)):
                return {"dkt_equiv": f"{m.group(1)[0]}_{dkt}", "dkt_match": kind}
    return {}


# ---------------------------------------------------------------------------
# DONE CHECKS (final outputs only, so a half finished step always counts as not done)
# ---------------------------------------------------------------------------
def feat(sub, step):
    return OUT_DIR / "feat" / f"{sub}.{step}.json"


def _voxel_ok(p):
    """Exists and has voxels of 0.9 mm or more. BET and FAST outputs made at the native 0.67 mm are stale, FIRST and CAT12 work at 1 mm."""
    try:
        return min(nii_zooms(p)) >= 0.9
    except Exception:
        return False


def _bet_vol_ok(p):
    """BET leaked into the skull and neck on sub-mdd12 and sub-mdd17 (2500 to 3100 cm3, a real mask holds 1300 to 1700)."""
    need("np", "nib")
    try:
        img = nib.load(str(p))
        return BET_VOL[0] <= float((np.asarray(img.dataobj) > 0).sum() * np.prod(img.header.get_zooms()[:3])) / 1000 <= BET_VOL[1]
    except Exception:
        return False


def bet_ok(sub):
    p = OUT_DIR / "bet" / sub / f"{sub}_brain.nii.gz"
    return _voxel_ok(p) and _bet_vol_ok(p)


def fast_ok(sub):
    d = OUT_DIR / "fsl_fast" / sub
    return all((d / f"{sub}_pve_{i}.nii.gz").exists() for i in range(3)) and _voxel_ok(d / f"{sub}_pve_1.nii.gz")


def first_route(sub):
    p = OUT_DIR / FIRST_DIR / sub / "route.txt"
    return p.read_text().strip() if p.exists() else ""


def first_attempted(sub):
    d = OUT_DIR / FIRST_DIR / sub
    return d.is_dir() and any(d.iterdir())


def first_ok(sub):
    """Done when the segmentation exists and either its volumes are plausible or the rigid retry already ran (that result is final)."""
    if not (OUT_DIR / FIRST_DIR / sub / f"{sub}_all_fast_firstseg.nii.gz").exists():
        return False
    if sub in FIRST_FORCE_RIGID and first_route(sub) != "rigid":
        return False
    need("np", "nib")
    return first_route(sub) == "rigid" or extract_first_volumes(sub, quiet=True).get("first_qc_pass", False)


def first_rigid(sub, brain):
    """Retry for a T1 whose direct registration to the template failed (tiny or doubled volumes, or no segmentation at all).
    The brain is first aligned to MNI with a rigid 6 dof flirt and a full rotation search, so volumes stay unchanged and first_flirt
    starts close to the template instead of from the scanner's oblique, cropped position."""
    work = OUT_DIR / "work" / sub
    work.mkdir(parents=True, exist_ok=True)
    out = work / f"{sub}_brain_rigid.nii.gz"
    sh(f"flirt -in {q(brain)} -ref {q(FSLDIR / 'data/standard/MNI152_T1_1mm_brain.nii.gz')} -out {q(out)} -dof 6 "
       f"-searchrx -180 180 -searchry -180 180 -searchrz -180 180 -interp spline")
    if not out.exists():
        raise RuntimeError("rigid alignment before FIRST failed")
    d = OUT_DIR / FIRST_DIR / sub
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    sh(f"run_first_all -b -m fast -i {q(out)} -o {q(d / sub)} -s {FIRST_STRUCTURES}")
    (d / "route.txt").write_text("rigid")


def cat12_ok(sub):
    """The final report exists. The mwp1 map is written long before the surface step and says nothing about a finished run."""
    return any((OUT_DIR / "cat12" / sub / "report").glob("cat_*.xml"))


def struct_ok(sub):
    return bet_ok(sub) and fast_ok(sub) and first_ok(sub) and cat12_ok(sub)


def ants_ok(sub):
    a = OUT_DIR / "ants" / sub
    return (a / f"{sub}_Segmentation.nii.gz").exists() and (a / f"{sub}_CorticalThickness.nii.gz").exists()



# ---------------------------------------------------------------------------
# ATLASES (FSL data dir and nilearn), loaded only by the units that need them
# ---------------------------------------------------------------------------
def fsl_xml(name):
    for p in (FSLDIR / "data/atlases" / name, FSLDIR / "data/atlases/HarvardOxford" / name, FSLDIR / "data/atlases/JHU" / name):
        if p.exists():
            return p
    raise FileNotFoundError(f"{name} not found under {FSLDIR}/data/atlases")


def fsl_atlas_labels(xml_path):
    """{image value: name}, label index i in the FSL atlas xml is image value i+1."""
    return {int(i) + 1: n.strip() for i, n in re.findall(r'<label index="(\d+)"[^>]*>([^<]+)</label>', xml_path.read_text())}


_ATLASES = []


def atlases():
    """[(prefix, nib image, {value: name})]: hoc Harvard-Oxford cortical lateralized, hos subcortical, sch Schaefer."""
    if _ATLASES:
        return _ATLASES
    need("nib")
    from nilearn import datasets
    h = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm", symmetric_split=True)
    hm = nib.load(h.maps) if isinstance(h.maps, (str, Path)) else h.maps
    hoc = {i: n for i, n in enumerate(h.labels) if i and n != "Background"}
    hos = {v: n for v, n in fsl_atlas_labels(fsl_xml("HarvardOxford-Subcortical.xml")).items()
           if not re.search(r"White Matter|Cerebral Cortex|Ventricle", n)}
    _ATLASES.append(("hoc", hm, hoc))
    _ATLASES.append(("hos", nib.load(FSLDIR / "data/atlases/HarvardOxford/HarvardOxford-sub-maxprob-thr25-2mm.nii.gz"), hos))
    s = datasets.fetch_atlas_schaefer_2018(n_rois=SCHAEFER_N, yeo_networks=7, resolution_mm=2)
    names = [x.decode() if isinstance(x, bytes) else str(x) for x in s["labels"]]
    _ATLASES.append(("sch", nib.load(s["maps"]), {i + 1: n for i, n in enumerate([n for n in names if n != "Background"])}))
    return _ATLASES



# ---------------------------------------------------------------------------
# UNIT: struct (BET, FAST, FIRST, CAT12)
# ---------------------------------------------------------------------------
def isotropic_t1(sub, t1):
    """Below 0.9 mm the T1 is resampled once to 1 mm. FAST, FIRST and CAT12 each hold dozens of copies of the volume and passed 6 GB
    at the study's 0.7 x 0.667 x 0.667 mm. Resampling is the lowest cost fix and matches the other datasets."""
    zooms = nii_zooms(t1)
    log.info(f"[{sub}] T1w voxel size {tuple(round(float(z), 2) for z in zooms)} mm, "
             f"{'used as it is' if min(zooms) >= 0.9 else 'resampled to 1 mm'}")
    if min(zooms) >= 0.9:
        return t1
    out = OUT_DIR / "work" / sub / f"{sub}_T1w_1mm.nii.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        sh(f"flirt -in {q(t1)} -ref {q(t1)} -out {q(out)} -applyisoxfm 1 -interp spline")
    if not out.exists():
        raise RuntimeError("1 mm resampling failed, the full resolution T1 would exceed the memory limit")
    return out


_CAT12_VERSION_DIR_RE = re.compile(r"^CAT12\.\d", re.IGNORECASE)


def _merge_dir_into(src, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        t = dest / item.name
        if t.exists():
            shutil.rmtree(t) if t.is_dir() else t.unlink()
        shutil.move(str(item), str(t))
    src.rmdir()


def consolidate_cat12(out):
    """The ENIGMA batch can write a CAT12.x folder beside the input folder, merge it back (one subject at a time, so the shared
    parent folders hold no other subject's output)."""
    for base in (out, out.parent, out.parent.parent):
        for d in list(base.iterdir()) if base.exists() else []:
            if not d.is_dir() or d.resolve() == out:
                continue
            try:
                out.relative_to(d.resolve())
                continue
            except ValueError:
                pass
            if _CAT12_VERSION_DIR_RE.match(d.name):
                _merge_dir_into(d, out)


def prune_cat12(out):
    """Keep only the XML reports (report/ and label/) and the CAT12 log. ROI volumes, thickness and quality come from the XML,
    so the mwp1 maps and the surfaces are not needed (KEEP_VBM stays off across the project)."""
    keep = {p for pat in ("report/*.xml", "label/*.xml") for p in out.glob(pat)}
    for p in sorted(out.rglob("*"), reverse=True):
        if p.is_file() and p not in keep and not p.name.endswith("_cat12.log"):
            p.unlink()
        elif p.is_dir():
            try:
                p.rmdir()
            except OSError:
                pass


def _mode0_failures():
    f = OUT_DIR / "cat12_mode0_failures.txt"
    return int(f.read_text()) if f.exists() else 0


def run_cat12(sub, t1r):
    """CAT12 in up to two modes: surface and thickness at CAT12_PBTRES, then volume only (TIV, tissue and ROI volumes).
    A mode counts only when the report XML exists, the exit code is not trusted. After two subjects where mode 1 failed it is skipped."""
    out = (OUT_DIR / "cat12" / sub).resolve()
    for i, (mode, extra) in enumerate(CAT12_MODES):
        if i == 0 and _mode0_failures() >= 2:
            continue
        shutil.rmtree(out, ignore_errors=True)   # a failed attempt leaves partial files
        out.mkdir(parents=True, exist_ok=True)
        copy = out / f"{sub}_T1w.nii.gz"
        shutil.copy2(t1r, copy)
        rc = sh(f"{q(CAT12_SCRIPT)} -m {q(MCR_PATH)} -b {q(CAT12_ENIGMA_BATCH)} -a {q(extra)} {q(copy)} >> {q(out / (sub + '_cat12.log'))} 2>&1", cwd=out)
        copy.unlink(missing_ok=True)
        if rc == 0:
            consolidate_cat12(out)
        if rc == 0 and any((out / "report").glob("cat_*.xml")):
            jdump(feat(sub, "cat12"), {"cat12_mode": mode})
            prune_cat12(out)
            return log.info(f"[{sub}] CAT12 finished in mode {mode}")
        log.warning(f"[{sub}] CAT12 mode {mode} failed (exit {rc}, no report), log {out / (sub + '_cat12.log')}")
        if i == 0:
            (OUT_DIR / "cat12_mode0_failures.txt").write_text(str(_mode0_failures() + 1))
    raise RuntimeError("CAT12 failed in every mode")


def unit_struct(sub):
    t1 = next(iter(real(DS_ROOT / sub, "*_T1w.nii.gz")), None)
    if t1 is None:
        raise RuntimeError("no T1w")
    if not dl_get([t1]):
        raise RuntimeError("T1w fetch failed")
    first_proc = None
    try:
        t1r = isotropic_t1(sub, t1)
        brain = OUT_DIR / "bet" / sub / f"{sub}_brain.nii.gz"
        if not bet_ok(sub):
            brain.parent.mkdir(parents=True, exist_ok=True)
            stem = q(brain.with_suffix('').with_suffix(''))
            sh(f"bet {q(t1r)} {stem} -R -f {BET_FRAC}")   # FAST needs a skull stripped input
            if not bet_ok(sub):   # a mask outside BET_VOL leaked into skull and neck, -B adds bias field and neck cleanup
                log.warning(f"[{sub}] BET -R mask outside {BET_VOL} cm3, retrying with -B")
                sh(f"bet {q(t1r)} {stem} -B -f {BET_FRAC}")
            if not bet_ok(sub):
                raise RuntimeError("BET failed")
        if not fast_ok(sub):
            d = OUT_DIR / "fsl_fast" / sub
            d.mkdir(parents=True, exist_ok=True)
            sh(f"fast -t 1 -n 3 -o {q(d / sub)} {q(brain)}")
            if not fast_ok(sub):
                raise RuntimeError("FAST failed")
        retry = False
        if not first_ok(sub):
            d = OUT_DIR / FIRST_DIR / sub
            if first_attempted(sub):
                retry = True   # the direct run already ran and failed or gave implausible volumes
            else:
                d.mkdir(parents=True, exist_ok=True)
                first_cmd = f"run_first_all -b -m fast -i {q(brain)} -o {q(d / sub)} -s {FIRST_STRUCTURES}"   # brain extracted input (-b) avoids the whole head registration that failed here, -m fast pins the boundary correction so every subject gets the same file name
                if OVERLAP:
                    first_proc = subprocess.Popen(first_cmd, shell=True)
                else:
                    sh(first_cmd)
        if not cat12_ok(sub):
            run_cat12(sub, t1r)
        if first_proc is not None:
            first_proc.wait()
        if not retry and not first_ok(sub):
            retry = True
        if retry:
            log.warning(f"[{sub}] FIRST direct run failed or gave implausible volumes, retrying on a rigidly MNI aligned brain")
            first_rigid(sub, brain)
        if not first_ok(sub):
            raise RuntimeError("FIRST failed")
    finally:
        if first_proc is not None and first_proc.poll() is None:
            first_proc.kill()
        dl_drop([t1])
        shutil.rmtree(OUT_DIR / "work" / sub, ignore_errors=True)


# ---------------------------------------------------------------------------
# UNIT: run (one functional run)
# ---------------------------------------------------------------------------
def subject_cache(sub, work):
    """Atlas labels and tissue masks in the subject's T1 space, made once per subject (one SyN registration) and reused by
    every run unit of that subject."""
    pres = [a[0] for a in atlases()]
    files = [work / f"labs_{p}.nii.gz" for p in pres] + [work / f"mask_{m}.nii.gz" for m in ("brain", "csf", "wm")]
    if all(f.exists() for f in files):
        return
    brain = OUT_DIR / "bet" / sub / f"{sub}_brain.nii.gz"
    T1b = ants.image_read(str(brain))
    reg1 = ants.registration(fixed=T1b, moving=ants.image_read(str(FSLDIR / "data/standard/MNI152_T1_2mm_brain.nii.gz")),
                             type_of_transform="SyN", verbose=False)
    for pre, img, _ in atlases():
        tmp = work / f"atlas_{pre}.nii.gz"
        nib.save(img, tmp)
        ants.image_write(ants.apply_transforms(fixed=T1b, moving=ants.image_read(str(tmp)), transformlist=reg1["fwdtransforms"],
                                               interpolator="genericLabel"), str(work / f"labs_{pre}.nii.gz"))
        tmp.unlink()
    fast = OUT_DIR / "fsl_fast" / sub / sub
    for name, path, thr in (("brain", brain, 0), ("csf", f"{fast}_pve_0.nii.gz", 0.9), ("wm", f"{fast}_pve_2.nii.gz", 0.95)):
        im = ants.image_read(str(path))   # binarized on the T1 grid, the brain file is an intensity image
        ants.image_write(im.new_image_like((im.numpy() > thr).astype("float32")), str(work / f"mask_{name}.nii.gz"))


def unit_run(sub, rid):
    need("np", "nib", "pd", "ants", "sparse")
    b = next((p for p in func_runs(DS_ROOT / sub) if run_id(p) == rid), None)
    if b is None:
        raise RuntimeError(f"run {rid} not found")
    if not (bet_ok(sub) and fast_ok(sub)):
        raise RuntimeError("run the struct stage for this subject first")
    work = OUT_DIR / "work" / sub
    work.mkdir(parents=True, exist_ok=True)

    def tidy():
        for f in list(work.glob("part*.nii")) + list(work.glob("mc*")) + [work / "ref.nii", work / "mean.nii.gz"]:
            f.unlink(missing_ok=True)

    tidy()
    subject_cache(sub, work)
    if not dl_get([b]):
        raise RuntimeError("BOLD fetch failed")
    try:
        hdr = nib.load(str(b))
        nvox_t, T_t = int(np.prod(hdr.shape[:3])), hdr.shape[3]
        # mcflirt runs on parts of at most K volumes, all aligned to the same middle volume of the whole run
        K = max(8, int(MC_BUDGET // (nvox_t * 12)))
        size = -(-T_t // -(-T_t // K))
        ref = work / "ref.nii"
        ok = sh(f"FSLOUTPUTTYPE=NIFTI fslroi {q(b)} {q(ref)} {T_t // 2} 1") == 0
        parts = []
        for i, a_ in enumerate(range(0, T_t, size)):
            if not ok:
                break
            part, mcp = work / f"part{i}.nii", work / f"mc{i}"
            ok = (sh(f"FSLOUTPUTTYPE=NIFTI fslroi {q(b)} {q(part)} {a_} {min(size, T_t - a_)}") == 0 and
                  sh(f"FSLOUTPUTTYPE=NIFTI mcflirt -in {q(part)} -reffile {q(ref)} -out {q(mcp)} -plots") == 0)
            part.unlink(missing_ok=True)
            parts.append(mcp)
        if not ok:
            raise RuntimeError("motion correction failed")
        imgs = [nib.load(f"{p}.nii") for p in parts]
        nvox, tr = int(np.prod(imgs[0].shape[:3])), float(imgs[0].header.get_zooms()[3])
        T = sum(im.shape[3] for im in imgs)
        c = max(4, int(READ_BUDGET // (16 * nvox)))

        def chunks():   # volumes of the corrected parts in order, a few at a time
            for im in imgs:
                for a2 in range(0, im.shape[3], c):
                    yield np.asarray(im.dataobj[..., a2:a2 + c], dtype=np.float32).reshape(nvox, -1, order="F")

        s1, s2 = np.zeros(nvox), np.zeros(nvox)   # pass 1: per voxel mean and variance
        for x in chunks():
            s1 += x.sum(1, dtype=np.float64)
            s2 += np.einsum("ij,ij->i", x, x, dtype=np.float64)
        mean = s1 / T
        sd = np.sqrt(np.maximum(s2 / T - mean ** 2, 0) * T / max(T - 1, 1))
        nib.save(nib.Nifti1Image(mean.reshape(imgs[0].shape[:3], order="F").astype(np.float32), imgs[0].affine), work / "mean.nii.gz")
        mean_a = ants.image_read(str(work / "mean.nii.gz"))
        T1b = ants.image_read(str(OUT_DIR / "bet" / sub / f"{sub}_brain.nii.gz"))
        reg2 = ants.registration(fixed=T1b, moving=mean_a, type_of_transform="Rigid", verbose=False)
        tob = lambda im: ants.apply_transforms(fixed=mean_a, moving=im, transformlist=reg2["fwdtransforms"],
                                               whichtoinvert=[True], interpolator="genericLabel").numpy()
        groups, names = [], []
        for pre, _, labs in atlases():
            lab = tob(ants.image_read(str(work / f"labs_{pre}.nii.gz"))).astype(int).ravel(order="F")
            for v in sorted(labs):
                groups.append(np.flatnonzero(lab == v))
                names.append(f"{pre}_{clean(labs[v])}")
        nroi = len(groups)
        masks = [tob(ants.image_read(str(work / f"mask_{m}.nii.gz"))).ravel(order="F") > 0 for m in ("brain", "csf", "wm")]
        groups += [np.flatnonzero(k) for k in masks]   # global, CSF and WM signals ride along as three more rows
        lens = np.array([len(g) for g in groups])
        M = sparse.csr_matrix((np.repeat(np.where(lens > 0, 1 / np.maximum(lens, 1), 0), lens).astype(np.float32),
                               np.concatenate(groups), np.r_[0, np.cumsum(lens)]), shape=(len(groups), nvox))
        out = np.empty((len(groups), T), np.float32)   # pass 2: all ROI means of a chunk with one sparse product
        t0 = 0
        for x in chunks():
            out[:, t0:t0 + x.shape[1]] = M @ x
            t0 += x.shape[1]
        out[lens == 0] = np.nan
        par = np.vstack([np.loadtxt(work / f"mc{i}.par") for i in range(len(parts))])   # mcflirt: 3 rotations (rad) then 3 translations (mm)
        fd = np.r_[np.nan, np.abs(np.diff(par[:, 3:], axis=0)).sum(1) + 50 * np.abs(np.diff(par[:, :3], axis=0)).sum(1)]
        conf = pd.DataFrame(np.c_[par[:, 3:], par[:, :3]], columns=MOTION).assign(
            framewise_displacement=fd, global_signal=out[nroi], csf=out[nroi + 1], white_matter=out[nroi + 2])
        df = pd.concat([pd.DataFrame({"volume": np.arange(T), "time_sec": np.arange(T) * tr}), conf,
                        pd.DataFrame(out[:nroi].T, columns=names)], axis=1)
        good = masks[0] & (sd > 0)
        cov = [masks[0][g].mean() if len(g) else 0.0 for g in groups[:nroi]]
        qc = {"subject_id": sub, "run": rid, "n_vol": T, "tr": tr, "n_mcflirt_parts": len(parts), "mean_fd": float(np.nanmean(fd)),
              "max_fd": float(np.nanmax(fd)), "pct_fd_gt_0p5": float(np.nanmean(fd > 0.5) * 100),
              "tsnr_median": float(np.median(mean[good] / sd[good])), "min_roi_coverage": float(min(cov)),
              "n_roi_empty": int(sum(k == 0 for k in cov)), "source_file": b.name}
        (OUT_DIR / "runs").mkdir(parents=True, exist_ok=True)
        df.to_csv(OUT_DIR / "runs" / f"{rid}.csv.gz", index=False, float_format="%.5g")
        jdump(OUT_DIR / "runs" / f"{rid}.json", qc)   # written last, it is the done marker
        log.info(f"[{sub}] {rid}: {T} volumes in {len(parts)} mcflirt part(s), chunks of {c}, mean FD {qc['mean_fd']:.3f}, "
                 f"tSNR {qc['tsnr_median']:.1f}, empty ROIs {qc['n_roi_empty']}")
    finally:
        dl_drop([b])
        tidy()



# ---------------------------------------------------------------------------
# UNITS: ant1 and ant2 (TensorFlow)
# ---------------------------------------------------------------------------
def unit_ant1(sub):
    """deep_atropos tissue classes and Kelly-Kapowski thickness on the 1 mm T1."""
    need("np", "ants", "antspynet")
    t1 = next(iter(real(DS_ROOT / sub, "*_T1w.nii.gz")), None)
    if t1 is None or not dl_get([t1]):
        raise RuntimeError("T1w missing or fetch failed")
    try:
        img = ants.image_read(str(isotropic_t1(sub, t1)))
        atr = antspynet.deep_atropos(img, do_preprocessing=True, verbose=False)
        seg, P = atr["segmentation_image"], atr["probability_images"]
        kk = seg.clone()
        kk[kk == 4] = 3   # deep GM folded into WM for Kelly-Kapowski
        thk = ants.kelly_kapowski(s=kk, g=P[2], w=P[3] + P[4], its=KK_ITERATIONS, r=0.025, m=1.5, x=0, verbose=0)
        a = OUT_DIR / "ants" / sub
        a.mkdir(parents=True, exist_ok=True)
        ants.image_write(seg, str(a / f"{sub}_Segmentation.nii.gz"))
        ants.image_write(thk, str(a / f"{sub}_CorticalThickness.nii.gz"))   # written last, with the segmentation it is the done marker
    finally:
        dl_drop([t1])
        shutil.rmtree(OUT_DIR / "work" / sub, ignore_errors=True)


def unit_ant2(sub):
    """DKT regional volume and mean thickness, in a fresh process so the TensorFlow memory of ant1 is gone."""
    need("np", "ants", "antspynet")
    if not ants_ok(sub):
        return log.warning(f"[{sub}] no thickness map yet, ant1 must finish first")
    t1 = next(iter(real(DS_ROOT / sub, "*_T1w.nii.gz")), None)
    if t1 is None or not dl_get([t1]):
        raise RuntimeError("T1w missing or fetch failed")
    try:
        img = ants.image_read(str(isotropic_t1(sub, t1)))
        vv = float(np.prod(img.spacing))
        thk = ants.image_read(str(OUT_DIR / "ants" / sub / f"{sub}_CorticalThickness.nii.gz")).numpy()
        dkt = antspynet.desikan_killiany_tourville_labeling(img, do_preprocessing=True, verbose=False).numpy().astype(int)
        if dkt.shape != thk.shape:
            raise RuntimeError("DKT labels and thickness are on different grids")
        ok = thk > 0
        cnt = np.bincount(dkt.ravel(), minlength=2036)
        ts = np.bincount(dkt[ok], weights=thk[ok], minlength=2036)
        tn = np.bincount(dkt[ok], minlength=2036)
        row = {}
        for s_, n in DKT.items():
            for h, base in (("L", 1000), ("R", 2000)):
                row[f"dkt_vol_{h}_{n}"] = float(cnt[base + s_] * vv)
                row[f"dkt_thk_{h}_{n}"] = float(ts[base + s_] / tn[base + s_]) if tn[base + s_] else np.nan
        for i, n in ((17, "L_hippocampus"), (53, "R_hippocampus"), (18, "L_amygdala"), (54, "R_amygdala")):
            row[f"dkt_vol_{n}"] = float(cnt[i] * vv)
        jdump(feat(sub, "dkt"), row)
    finally:
        dl_drop([t1])
        shutil.rmtree(OUT_DIR / "work" / sub, ignore_errors=True)


UNITS = {"struct": unit_struct, "ant1": unit_ant1, "ant2": unit_ant2}


def worker(kind, key):
    """Entry point of a unit process. Exit code 0 only when the unit finished."""
    os.environ["FSLOUTPUTTYPE"] = "NIFTI_GZ"
    try:
        if kind == "run":
            unit_run(*key.split("|"))
        else:
            UNITS[kind](key)
    except Exception as e:
        log.error(f"[{kind} {key}] failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        sys.exit(1)
    sys.exit(0)


# ---------------------------------------------------------------------------
# CONTROLLER
# ---------------------------------------------------------------------------
def tree_procs(pid):
    try:
        root = psutil.Process(pid)
        return [root] + root.children(recursive=True)
    except psutil.Error:
        return []


def uss(p):
    try:
        return p.memory_full_info().uss   # unique memory, shared libraries are not counted twice
    except (psutil.Error, AttributeError):
        try:
            return p.memory_info().rss
        except psutil.Error:
            return 0


def kill_tree(pid):
    for p in reversed(tree_procs(pid)):
        try:
            p.kill()
        except psutil.Error:
            pass


def run_unit(kind, key):
    """Run one unit in its own process and watch its whole process tree. Returns (ok, peak GB, reason)."""
    limit = UNIT_LIMIT[kind]
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--unit", kind, key])
    peak = 0
    try:
        while child.poll() is None:
            time.sleep(2)
            procs = tree_procs(child.pid)
            used = sum(uss(p) for p in procs)
            peak = max(peak, used)
            avail = psutil.virtual_memory().available
            if used > limit * 1e9 or avail < MIN_AVAILABLE_GB * 1e9:
                top = max(procs, key=uss, default=None)
                try:
                    what = f"{top.name()} {uss(top) / 1e9:.1f} GB ({' '.join(top.cmdline())[:110]})"
                except (psutil.Error, AttributeError):
                    what = "a process that had just ended"
                kill_tree(child.pid)
                child.wait()
                return False, peak / 1e9, (f"MEMORY GUARD: unit tree {used / 1e9:.1f} GB (limit {limit} GB), machine available "
                                           f"{avail / 1e9:.1f} GB (floor {MIN_AVAILABLE_GB} GB). Heaviest process: {what}")
    except BaseException:
        kill_tree(child.pid)
        raise
    return child.returncode == 0, peak / 1e9, "" if child.returncode == 0 else f"exit code {child.returncode}"


def subjects():
    return [d for d in sorted(DS_ROOT.glob("sub-*")) if d.is_dir() and d.name not in EXCLUDED_SUBJECTS]


def build_units(stage):
    units = []
    for sd in subjects():
        sub = sd.name
        has_t1 = bool(real(sd, "*_T1w.nii.gz"))
        if stage == "struct":
            if has_t1 and not struct_ok(sub):
                units.append(("struct", sub))
        elif stage == "func":
            pend = [run_id(b) for b in func_runs(sd) if not run_ok(run_id(b))]
            if pend and not (has_t1 and bet_ok(sub) and fast_ok(sub)):
                if has_t1:
                    log.warning(f"[{sub}] {len(pend)} runs waiting, run the struct stage for this subject first")
                continue
            units += [("run", f"{sub}|{rid}") for rid in pend]
        elif stage == "ant":
            if has_t1 and not ants_ok(sub):
                units.append(("ant1", sub))
            if has_t1 and not feat(sub, "dkt").exists():
                units.append(("ant2", sub))
    return units


def run_stage(stage, lim):
    units = build_units(stage)
    units = units[:lim] if lim else units
    log.info(f"stage {stage}: {len(units)} units, machine has {psutil.virtual_memory().available / 1e9:.1f} GB available"
             + (". Close other apps first." if stage == "ant" else ""))
    fails, in_a_row, t_stage = [], 0, time.time()
    for i, (kind, key) in enumerate(units, 1):
        t0 = time.time()
        ok, peak, why = run_unit(kind, key)
        log.info(f"[{kind} {key}] {'ok' if ok else 'FAILED'} in {(time.time() - t0) / 60:.1f} min, peak {peak:.1f} GB "
                 f"({i}/{len(units)}, {(time.time() - t_stage) / 3600:.1f} h in this stage)")
        if ok:
            in_a_row = 0
            continue
        log.error(why)
        fails.append((kind, key))
        in_a_row += 1
        time.sleep(20)   # let memory settle before the next unit
        if in_a_row >= MAX_FAILS_IN_A_ROW:
            log.error(f"{in_a_row} units failed in a row, stopping this stage. Fix the cause shown above and run the same command again.")
            break
    if stage == "func":
        shutil.rmtree(OUT_DIR / "work", ignore_errors=True)
    if fails:
        log.warning(f"stage {stage} finished with {len(fails)} failed units: {fails}")
    return fails


def stages(args):
    """func or ant on the command line runs only that stage (both words run both). Otherwise everything runs, and nofunc and
    noant take func and ant out. struct (BET, FAST, FIRST, CAT12) runs whenever neither func nor ant is named."""
    ant, func = "ant" in args or "ants" in args, "func" in args
    if ant or func:
        return {"struct": False, "func": func, "ant": ant}
    return {"struct": True, "func": "nofunc" not in args, "ant": "noant" not in args}



# TABLES (controller process, one subject at a time)
# ---------------------------------------------------------------------------
def first_cat12_flags(fm, roi):
    """fm indexed by subject, roi the CAT12 ROI table. Returns {subject: [structure=ratio, ...]} for FIRST volumes far from CAT12's."""
    r = roi.set_index("subject_id")
    out = {}
    for n in FIRST_LABELS.values():
        side, st = n.split("_")
        lo, hi = FIRST_RATIO[st]
        col = f"cat12roi_neuromorphometrics_Vgm_{'Left' if side == 'L' else 'Right'}_{CAT12_NAME[st]}"
        if col not in r or f"first_{n}_mm3" not in fm:
            continue
        for s, v in (fm[f"first_{n}_mm3"] / 1000 / r[col]).items():
            if pd.notna(v) and not lo <= v <= hi:
                out.setdefault(s, []).append(f"{n}={v:.2f}")
    return out


def extract_first_volumes(sub, quiet=False):
    p = OUT_DIR / FIRST_DIR / sub / f"{sub}_all_fast_firstseg.nii.gz"
    if not p.exists():
        return {}
    img = nib.load(str(p))
    cnt = np.bincount(np.asarray(img.dataobj).astype(int).ravel(), minlength=60)
    vv = float(np.prod(img.header.get_zooms()[:3]))
    out = {f"first_{n}_mm3": float(cnt[k] * vv) for k, n in FIRST_LABELS.items()}
    bad = [f"{n}={out[f'first_{n}_mm3']:.0f}" for n in FIRST_LABELS.values()
           for key, (lo, hi) in FIRST_RANGE.items() if key in n and not lo <= out[f"first_{n}_mm3"] <= hi]
    out["first_qc_pass"] = not bad
    if bad and not quiet:
        log.warning(f"[{sub}] FIRST volumes outside plausible range: {bad}")
    return out


def extract_fast_volumes(sub):
    out = {}
    for name, i in (("csf", 0), ("gm", 1), ("wm", 2)):
        p = OUT_DIR / "fsl_fast" / sub / f"{sub}_pve_{i}.nii.gz"
        if p.exists():
            img = nib.load(str(p))
            out[f"fast_{name}_volume_mm3"] = float(np.asarray(img.dataobj, dtype=np.float32).sum(dtype=np.float64) * np.prod(img.header.get_zooms()[:3]))
    return out


def extract_ants(sub):
    a = OUT_DIR / "ants" / sub
    if not ants_ok(sub):
        return {}
    thk = np.asarray(nib.load(str(a / f"{sub}_CorticalThickness.nii.gz")).dataobj)
    seg = nib.load(str(a / f"{sub}_Segmentation.nii.gz"))
    cnt = np.bincount(np.asarray(seg.dataobj).astype(int).ravel(), minlength=7)
    vv = float(np.prod(seg.header.get_zooms()[:3]))
    thk = thk[thk > 0]
    out = {f"ants_vol_{n}": float(cnt[k] * vv) for k, n in ATROPOS.items()}
    out.update(ants_thk_mean=float(thk.mean()) if thk.size else np.nan, ants_thk_median=float(np.median(thk)) if thk.size else np.nan)
    return out


def extract_cat12_measures(sub):
    """TIV, CSF/GM/WM in cm3, thickness and image quality. The real data is the <subjectmeasures> block holding vol_abs_CGW,
    a second block inside <ratings_help> is field documentation."""
    cand = list((OUT_DIR / "cat12" / sub / "report").glob(f"cat_{sub}*.xml"))
    if not cand:
        return {}
    try:
        root = ET.parse(str(cand[0])).getroot()
    except ET.ParseError:
        return {}
    sm = next((e for e in root.iter("subjectmeasures") if e.find("vol_abs_CGW") is not None), None)
    if sm is None:
        return {}
    out = {}
    tiv, cgw, thk = floats(sm.find("vol_TIV")), floats(sm.find("vol_abs_CGW")), floats(sm.find("dist_thickness"))
    if tiv:
        out["cat12_tiv_cm3"] = tiv[0]
    if len(cgw) >= 3:
        out["cat12_csf_volume_cm3"], out["cat12_gm_volume_cm3"], out["cat12_wm_volume_cm3"] = cgw[:3]
    if len(thk) >= 2:
        out["cat12_mean_thickness_mm"], out["cat12_thickness_sd_mm"] = thk[:2]
    for tag in ("NCR", "ICR", "IQR"):
        v = floats(next(root.iter(tag), None))
        if v:
            out[f"cat12_{tag}"] = v[0]
    return out


def extract_cat12_roi(sub):
    """CAT12 atlas ROI volumes (neuromorphometrics with the transverse temporal gyrus, planum temporale, hippocampus, parahippocampal
    gyrus and amygdala, and the other atlases the ENIGMA batch writes), best effort parse of label/catROI*.xml."""
    row = {}
    for f in sorted((OUT_DIR / "cat12" / sub / "label").glob("catROI*.xml")):
        try:
            root = ET.parse(str(f)).getroot()
        except ET.ParseError:
            continue
        for atlas in root:
            nm = ["".join(i.itertext()).strip() for i in atlas.findall("names/item")]
            for d in (atlas.find("data") if atlas.find("data") is not None else []):
                v = floats(d)
                if nm and len(v) == len(nm):
                    row.update({f"cat12roi_{atlas.tag}_{d.tag}_{clean(n)}": x for n, x in zip(nm, v)})
    return row


def extract_participants():
    """participants.tsv: participant_id, sex, age, group. group_short is Control or MDD. Columns get the pt_ prefix."""
    p = DS_ROOT / "participants.tsv"
    if not dl_get([p], 1):
        log.warning("participants.tsv not available")
        return pd.DataFrame(columns=["subject_id"])
    d = pd.read_csv(p, sep="\t", dtype=str, na_values=["n/a"])
    d.insert(0, "subject_id", d.participant_id.map(lambda x: x if x.startswith("sub-") else "sub-" + x))
    d["group_short"] = np.where(d.group.str.contains("Control", case=False, na=False), "Control", "MDD")
    d["age"] = pd.to_numeric(d.age, errors="coerce")
    return d.drop(columns="participant_id").rename(columns={c: f"pt_{c}" for c in ("sex", "age", "group", "group_short")})


def build_manifest():
    rows = []
    for sd in sorted(DS_ROOT.glob("sub-*")):
        if sd.is_dir():
            r = func_runs(sd)
            rows.append({"subject_id": sd.name, "has_t1": bool(real(sd, "*_T1w.nii.gz")), "n_func_runs": len(r),
                         **{f"n_{t}_runs": sum(f"task-{t}_" in p.name for p in r) for t in FUNC_TASKS}})
    m = pd.DataFrame(rows)
    log.info(f"Manifest: {len(m)} subject folders (expected {EXPECTED_N}), {int(m.has_t1.sum())} with T1w, {int(m.n_func_runs.sum())} functional runs")
    return m


# ---------------------------------------------------------------------------
# ROI LEVEL FIRST LEVEL GLM (controller process, from the stored ROI time series)
# ---------------------------------------------------------------------------
def design_matrix(d, ev):
    """Cosine drift plus the spm hrf for every event type except the baseline, motion (6), CSF and white matter as nuisance regressors."""
    from nilearn.glm.first_level import make_first_level_design_matrix
    conf = d[MOTION + ["csf", "white_matter"]]
    return make_first_level_design_matrix(d.time_sec.to_numpy(), ev[~ev.trial_type.isin(BASELINE)][["onset", "duration", "trial_type"]],
                                          hrf_model="spm", drift_model="cosine", high_pass=1 / HIGH_PASS_S,
                                          add_regs=conf.to_numpy(), add_reg_names=list(conf))


def events_file(sub, rid):
    t = next(iter(real(DS_ROOT / sub, f"{rid}_events.tsv")), None)
    return t if t is not None and dl_get([t], 1) else None


def glm_run(sub, rid):
    """Betas of every ROI. The ROI series is scaled to percent of its own run mean, and a condition beta is multiplied by the range of its
    regressor, so a value is the percent signal change of that condition against the baseline (tones). resid_sd is in percent too."""
    d = pd.read_csv(OUT_DIR / "runs" / f"{rid}.csv.gz")
    tsv = events_file(sub, rid)
    if tsv is None:
        log.warning(f"[{rid}] no events file, run skipped in the GLM")
        return None
    ev = pd.read_csv(tsv, sep="\t")
    X = design_matrix(d, ev)
    roi = [c for c in d if c.startswith(ROI_PREFIX)]
    Y = d[roi].to_numpy(float)
    mu = Y.mean(0)
    bad = ~(mu > 0)
    Yp = np.nan_to_num(100 * Y / np.where(bad, np.nan, mu))
    A = X.to_numpy()
    B = np.linalg.pinv(A) @ Yp
    sd = np.sqrt(((Yp - A @ B) ** 2).sum(0) / max(len(A) - np.linalg.matrix_rank(A), 1))
    scale = A.max(0) - A.min(0)
    rows = []
    for i, c in enumerate(X.columns):
        if c in COND or c in ("response", "constant"):
            v = B[i] * (1 if c == "constant" else scale[i])
            rows.append({"subject_id": sub, "run": rid, "task": run_task(rid), "term": c, **dict(zip(roi, np.where(bad, np.nan, v)))})
    rows.append({"subject_id": sub, "run": rid, "task": run_task(rid), "term": "resid_sd", **dict(zip(roi, np.where(bad, np.nan, sd)))})
    return rows


def condition_means(g):
    """Per subject mean of every condition over the runs holding it."""
    return g[g.term.isin(COND)].drop(columns=["run", "task"]).groupby(["subject_id", "term"]).mean(numeric_only=True)


def contrast_table(g, grp):
    cm = condition_means(g)
    out = []
    for s_ in sorted({i[0] for i in cm.index}):
        base = {"subject_id": s_, "group": grp.get(s_)}
        for c in COND:
            if (s_, c) in cm.index:
                out.append({**base, "kind": "condition", "name": c, "n_runs": int(((g.subject_id == s_) & (g.term == c)).sum()), **cm.loc[(s_, c)].to_dict()})
        for name, w in CONTRASTS.items():
            if all((s_, c) in cm.index for c in w):
                out.append({**base, "kind": "contrast", "name": name, "n_runs": int(sum(((g.subject_id == s_) & (g.term == c)).sum() for c in w)),
                            **sum(cm.loc[(s_, c)] * v for c, v in w.items()).to_dict()})
    return pd.DataFrame(out)


def assemble():
    need("np", "nib", "pd")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man = build_manifest()
    man.to_csv(OUT_DIR / "ds000171_manifest.csv", index=False)
    rows, roi_rows = [], []
    for _, r in man[man.has_t1 & ~man.subject_id.isin(EXCLUDED_SUBJECTS)].iterrows():
        s = r.subject_id
        row = {"subject_id": s, "n_func_runs": r.n_func_runs}
        for fn in (extract_first_volumes, extract_fast_volumes, extract_ants, extract_cat12_measures):
            row.update(fn(s))
        roi = extract_cat12_roi(s)
        if roi:
            roi_rows.append({"subject_id": s, **roi})
        for f in sorted((OUT_DIR / "feat").glob(f"{s}.*.json")):   # cat12_mode, dkt
            row.update(json.loads(f.read_text()))
        rows.append(row)
    fm = pd.DataFrame(rows)
    pt = extract_participants()
    fm = fm.merge(pt, on="subject_id", how="left")
    if "first_qc_pass" in fm and roi_rows:   # a segmentation far from CAT12's volumes fails QC even inside FIRST_RANGE
        flags = first_cat12_flags(fm.set_index("subject_id"), pd.DataFrame(roi_rows))
        for s_, why in flags.items():
            log.warning(f"[{s_}] FIRST volumes far from CAT12: {why}")
        fm.loc[fm.subject_id.isin(flags), "first_qc_pass"] = False
    if "first_qc_pass" in fm:   # FIRST values of a failing subject are blanked, the flag stays
        bad = fm.first_qc_pass == False
        fc = [c for c in fm if c.startswith("first_") and c.endswith("_mm3")]
        if bad.any():
            log.warning(f"FIRST QC failed, values blanked for {fm.subject_id[bad].tolist()}")
            fm.loc[bad, fc] = np.nan
    if roi_rows:
        pd.DataFrame(roi_rows).to_csv(OUT_DIR / "ds000171_cat12_roi.csv", index=False)
    qc = pd.DataFrame([json.loads(j.read_text()) for j in sorted((OUT_DIR / "runs").glob("*.json"))])
    if len(qc):
        qc.insert(2, "task", qc.run.map(run_task))
        qc.to_csv(OUT_DIR / "ds000171_func_qc.csv", index=False)
        piv = qc.groupby(["subject_id", "task"]).agg(runs=("run", "count"), mean_fd=("mean_fd", "mean"), max_fd=("max_fd", "max"),
                                                     tsnr=("tsnr_median", "mean")).unstack("task")
        piv.columns = [f"func_{t}_{m}" for m, t in piv.columns]
        fm = fm.merge(piv, left_on="subject_id", right_index=True, how="left")
        # first level GLM per run, then the subject level conditions and contrasts
        gl = []
        for _, r in qc.iterrows():
            x = glm_run(r.subject_id, r.run)
            gl += x or []
        if gl:
            g = pd.DataFrame(gl)
            g.to_csv(OUT_DIR / "ds000171_glm_betas.csv", index=False, float_format="%.5g")
            grp = dict(zip(pt.subject_id, pt.pt_group_short)) if "pt_group_short" in pt else {}
            ct = contrast_table(g, grp)
            ct.to_csv(OUT_DIR / "ds000171_roi_contrasts.csv", index=False, float_format="%.5g")
            log.info(f"GLM: {g.run.nunique()} runs, {ct.subject_id.nunique()} subjects with conditions, {int((ct.kind == 'contrast').sum())} contrast rows")
    fm.to_csv(OUT_DIR / "ds000171_feature_matrix.csv", index=False)
    ev = []
    for tsv in real(DS_ROOT, "sub-*_events.tsv"):
        if any(f"task-{t}_" in tsv.name for t in FUNC_TASKS) and dl_get([tsv], 1):
            d = pd.read_csv(tsv, sep="\t")
            d.insert(0, "file", tsv.name)
            d.insert(0, "subject_id", next(p for p in tsv.parts if p.startswith("sub-")))
            ev.append(d)
    if ev:
        pd.concat(ev, ignore_index=True).to_csv(OUT_DIR / "ds000171_events.csv", index=False)
    sp = []   # sidecars sit at the dataset root, one per task and one for the T1w
    for j in sorted(DS_ROOT.glob("*.json")):
        if j.name != "dataset_description.json" and dl_get([j], 1):
            sp.append({"file": j.name, **{k: (v if not isinstance(v, (list, dict)) else json.dumps(v)) for k, v in json.loads(j.read_text()).items()}})
    if sp:
        pd.DataFrame(sp).to_csv(OUT_DIR / "ds000171_scan_params.csv", index=False)
    try:
        d = [{"atlas": p, "value": v, "name": n, "column": f"{p}_{clean(n)}", **xwalk(p, n)} for p, _, labs in atlases() for v, n in labs.items()]
        d += [{"atlas": "dkt", "value": s_, "name": n} for s_, n in DKT.items()]
        pd.DataFrame(d).to_csv(OUT_DIR / "ds000171_roi_dictionary.csv", index=False)
    except Exception as e:
        log.warning(f"roi dictionary skipped: {e}")
    nn = fm.isna().sum()
    log.info(f"assembled: {fm.shape}, {len(qc)} runs, columns with nulls {int((nn > 0).sum())}")
    if "first_qc_pass" in fm:
        log.info(f"FIRST QC: {int(fm.first_qc_pass.sum())}/{int(fm.first_qc_pass.notna().sum())} subjects pass")
    if "pt_group_short" in fm:
        log.info(f"groups in the matrix: {fm.pt_group_short.value_counts().to_dict()} (expected {EXPECTED_GROUPS})")


def inspect():
    """What the code will pick, per subject. Confirms the layout and the tools before a long run."""
    for sd in sorted(DS_ROOT.glob("sub-*")):
        if sd.is_dir():
            t1, runs = real(sd, "*_T1w.nii.gz"), func_runs(sd)
            log.info(f"{sd.name}: T1w {[p.name for p in t1]} (fetched {all(fetched(p) for p in t1)}), runs {[run_id(p) for p in runs]} "
                     f"(fetched {sum(fetched(p) for p in runs)}/{len(runs)})")
    for t in FUNC_TASKS:
        j = DS_ROOT / f"task-{t}_bold.json"
        log.info(f"task {t}: sidecar {'ok, TR ' + str(task_tr(t)) if j.exists() else 'MISSING'}")
    for t in ("bet", "run_first_all", "fast", "flirt", "fslroi", "mcflirt", "datalad"):
        log.info(f"{t}: {shutil.which(t)}")
    for path in (CAT12_SCRIPT, CAT12_ENIGMA_BATCH, MCR_PATH):
        log.info(f"{path}: {'ok' if path.exists() else 'MISSING'}")


# ---------------------------------------------------------------------------
# CHECK: recompute values with separate code from the dataset files and the tools, compare with the tables
# ---------------------------------------------------------------------------
CHECK_SUBS = ["sub-control01", "sub-mdd01"]


def make_chk():
    res = []

    def chk(name, got, want, tol=0.0, rel=0.0, show=False):
        try:
            g, w = float(got), float(want)
            ok = (g != g and w != w) or abs(g - w) <= tol + rel * abs(w)
        except (TypeError, ValueError):
            ok = got == want
        res.append(ok)
        if show or not ok:
            (log.info if ok else log.error)(f"CHECK {'ok  ' if ok else 'FAIL'} {name}: got {got}, expected {want}")
    return chk, res


def fsl_stats(img, *flags):
    r = subprocess.run(["fslstats", str(img), *map(str, flags)], capture_output=True, text=True)
    return [float(x) for x in r.stdout.split()]


def check_matrix(chk, fm, qc):
    subs = [d.name for d in subjects() if real(d, "*_T1w.nii.gz")]
    chk("subjects in the matrix are the subjects with a T1w", sorted(fm.index), sorted(subs), show=True)
    chk("participants", len(fm), EXPECTED_N, show=True)
    chk("group counts", fm.pt_group_short.value_counts().to_dict(), EXPECTED_GROUPS, show=True)
    chk("FIRST QC passes", int(fm.first_qc_pass.sum()), len(fm), show=True)
    chk("every subject has 3 music and 2 nonmusic runs", int(((fm.func_music_runs == 3) & (fm.func_nonmusic_runs == 2)).sum()), len(fm), show=True)
    short = qc[qc.n_vol != EXPECTED_VOLS]   # runs cut short in the source data, each one is confirmed against its raw header
    log.info(f"INFO runs without {EXPECTED_VOLS} volumes: {dict(zip(short.run, short.n_vol))}")
    for _, r_ in short.iterrows():
        b = {run_id(p): p for p in func_runs(DS_ROOT / r_.subject_id)}.get(r_.run)
        if b is not None and dl_get([b]):
            chk(f"{r_.run} has {r_.n_vol} volumes, as the raw file", nib.load(str(b)).shape[3], r_.n_vol, show=True)
    chk("no run has more volumes than expected or fewer than 60", int(((qc.n_vol <= EXPECTED_VOLS) & (qc.n_vol >= 60)).sum()), len(qc), show=True)
    for s_ in fm.index:
        chk(f"{s_} TIV equals CSF+GM+WM", fm.at[s_, "cat12_tiv_cm3"], fm.loc[s_, ["cat12_csf_volume_cm3", "cat12_gm_volume_cm3", "cat12_wm_volume_cm3"]].sum(), tol=1e-6)
        chk(f"{s_} runs on disk vs extracted runs", len(func_runs(DS_ROOT / s_)), int((qc.subject_id == s_).sum()))
    log.info("CHECK matrix group done")


def check_participants(chk, fm):
    p = DS_ROOT / "participants.tsv"
    dl_get([p], 1)
    with open(p, encoding="utf-8") as f:
        raw = {(r["participant_id"] if r["participant_id"].startswith("sub-") else "sub-" + r["participant_id"]): r for r in csv.DictReader(f, delimiter="\t")}
    for s_ in fm.index:
        chk(f"{s_} pt_sex", fm.at[s_, "pt_sex"], raw[s_]["sex"])
        chk(f"{s_} pt_age", fm.at[s_, "pt_age"], float(raw[s_]["age"]))
        chk(f"{s_} pt_group", fm.at[s_, "pt_group"], raw[s_]["group"])
        chk(f"{s_} group_short matches the folder name", fm.at[s_, "pt_group_short"], "Control" if s_.startswith("sub-control") else "MDD")
    log.info("CHECK participants group done")


def check_cat12(chk, fm):
    """The XML parsed again with regular expressions instead of ElementTree."""
    num = lambda t: [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", t)]
    for s_ in fm.index:
        f = next(iter((OUT_DIR / "cat12" / s_ / "report").glob(f"cat_{s_}*.xml")))
        t = f.read_text()
        tiv = next(v for v in (num(m)[:1] for m in re.findall(r"<vol_TIV>([^<]*)</vol_TIV>", t)) if v)[0]
        cgw = next(v for v in (num(m) for m in re.findall(r"<vol_abs_CGW>([^<]*)</vol_abs_CGW>", t)) if len(v) >= 3)[:3]
        chk(f"{s_} cat12 TIV", fm.at[s_, "cat12_tiv_cm3"], tiv, rel=1e-9)
        for k, v in zip(("csf", "gm", "wm"), cgw):
            chk(f"{s_} cat12 {k}", fm.at[s_, f"cat12_{k}_volume_cm3"], v, rel=1e-9)
    log.info("CHECK cat12 group done")


def check_fsl(chk, fm):
    """FIRST, FAST and ANTs numbers again with fslstats (no nibabel, no bincount)."""
    for s_ in fm.index:
        seg = OUT_DIR / FIRST_DIR / s_ / f"{s_}_all_fast_firstseg.nii.gz"
        for k, n in FIRST_LABELS.items():
            if seg.exists() and fm.at[s_, "first_qc_pass"] == True:   # a blanked or missing segmentation has no values to compare
                chk(f"{s_} first_{n}", fm.at[s_, f"first_{n}_mm3"], fsl_stats(seg, "-l", k - 0.5, "-u", k + 0.5, "-V")[1], tol=0.5)
        for name, i in (("csf", 0), ("gm", 1), ("wm", 2)):
            m, _, vol = fsl_stats(OUT_DIR / "fsl_fast" / s_ / f"{s_}_pve_{i}.nii.gz", "-M", "-V")
            chk(f"{s_} fast_{name}", fm.at[s_, f"fast_{name}_volume_mm3"], m * vol, rel=1e-4)
        if ants_ok(s_):
            a = OUT_DIR / "ants" / s_
            for k, n in ATROPOS.items():
                chk(f"{s_} ants_vol_{n}", fm.at[s_, f"ants_vol_{n}"], fsl_stats(a / f"{s_}_Segmentation.nii.gz", "-l", k - 0.5, "-u", k + 0.5, "-V")[1], tol=0.5)
            chk(f"{s_} ants_thk_mean", fm.at[s_, "ants_thk_mean"], fsl_stats(a / f"{s_}_CorticalThickness.nii.gz", "-l", 0, "-M")[0], tol=1e-4)
    log.info("CHECK fsl group done")


def check_consistency(chk, fm):
    """Plausibility across methods, the same relations that held in the other datasets."""
    for a, b in (("ants_thk_mean", "cat12_mean_thickness_mm"), ("first_L_Hippocampus_mm3", "cat12_gm_volume_cm3")):
        if a in fm and b in fm:
            r = float(fm[a].corr(fm[b]))
            log.info(f"INFO corr {a} vs {b}: {r:.3f}")
    if "ants_thk_mean" in fm and "cat12_mean_thickness_mm" in fm:
        chk("ANTs thickness against CAT12 thickness, r above 0.6", float(fm.ants_thk_mean.corr(fm.cat12_mean_thickness_mm) > 0.6), 1.0, show=True)
    log.info(f"INFO corr FIRST hippocampus total vs CAT12 TIV: {float((fm.first_L_Hippocampus_mm3 + fm.first_R_Hippocampus_mm3).corr(fm.cat12_tiv_cm3)):.3f}")
    flags = first_cat12_flags(fm, pd.read_csv(OUT_DIR / "ds000171_cat12_roi.csv"))
    chk("no kept FIRST volume far from the CAT12 volume of the same structure", len(flags), 0, show=True)
    for s_, why in flags.items():
        log.info(f"INFO {s_} FIRST against CAT12: {why}")
    if "cat12_IQR" in fm:
        bad = fm.index[fm.cat12_IQR > 3].tolist()
        log.info(f"INFO CAT12 IQR above 3 (poor image quality): {bad}")


def check_runs(chk, qc):
    """Every run file: row count, time axis, TR 3.0, and the number of all-NaN ROI columns against the QC table."""
    for _, r in qc.iterrows():
        if not (OUT_DIR / "runs" / f"{r.run}.csv.gz").exists():
            chk(f"{r.run} run file exists", 0, 1, show=True)
            continue
        d = pd.read_csv(OUT_DIR / "runs" / f"{r.run}.csv.gz")
        chk(f"{r.run} rows", len(d), r.n_vol)
        chk(f"{r.run} TR from the root sidecar", r.tr, task_tr(run_task(r.run)), tol=1e-6)
        chk(f"{r.run} last time_sec", d.time_sec.iloc[-1], (r.n_vol - 1) * r.tr, rel=6e-5, tol=1e-6)
        rois = [c for c in d if c.startswith(ROI_PREFIX)]
        chk(f"{r.run} empty ROI count", sum(d[c].isna().all() for c in rois), r.n_roi_empty)
    chk("runs with more than 20 empty ROIs", int((qc.n_roi_empty > 20).sum()), 0, show=True)
    log.info(f"INFO ROI columns per run file: {len(rois)}, worst mean FD {qc.mean_fd.max():.3f}, runs with mean FD above 0.5: {qc.run[qc.mean_fd > 0.5].tolist()}")
    log.info("CHECK runs group done")


def check_glm(chk, fm, qc):
    """Betas file against the contrasts file (weights applied again from the betas), the design fitted again with lstsq,
    and the event counts against the raw events files."""
    g = pd.read_csv(OUT_DIR / "ds000171_glm_betas.csv")
    ct = pd.read_csv(OUT_DIR / "ds000171_roi_contrasts.csv")
    roi = [c for c in g if c.startswith(ROI_PREFIX)]
    chk("GLM runs", g.run.nunique(), len(qc), show=True)
    chk("GLM terms per music run (4 conditions are 2 of them, response, constant, resid_sd)", int((g[g.task == "music"].groupby("run").size() == 5).sum()),
        int(g[g.task == "music"].run.nunique()), show=True)
    for s_ in fm.index:
        cond = {c: g[(g.subject_id == s_) & (g.term == c)][roi].mean() for c in COND}
        for name, w in CONTRASTS.items():
            want = sum(cond[c] * v for c, v in w.items())
            got = ct[(ct.subject_id == s_) & (ct.name == name)][roi]
            if len(got):
                chk(f"{s_} contrast {name} from the betas file", float(np.nanmax(np.abs(got.iloc[0].to_numpy() - want.to_numpy()))) < 1e-3, True)
    for s_ in CHECK_SUBS:
        for rid in qc[qc.subject_id == s_].run:
            d = pd.read_csv(OUT_DIR / "runs" / f"{rid}.csv.gz")
            tsv = events_file(s_, rid)
            ev = pd.read_csv(tsv, sep="\t")
            X = design_matrix(d, ev)
            Y = d[roi].to_numpy(float)
            Y = 100 * Y / Y.mean(0)
            B = np.linalg.lstsq(X.to_numpy(), np.nan_to_num(Y), rcond=None)[0]
            i = list(X.columns).index("constant")
            row = g[(g.run == rid) & (g.term == "constant")][roi].to_numpy()[0]
            chk(f"{rid} constant of an lstsq fit", float(np.nanmax(np.abs(B[i] - row))) < 1e-2, True)
            n_ev = ev.trial_type.value_counts().to_dict()
            for c in COND:
                if c in n_ev:
                    chk(f"{rid} {c} blocks in the design", int(((X[c] > 0).astype(int).diff().fillna(0) > 0).sum()), n_ev[c])
    heschl = [c for c in roi if "Heschl" in c]
    s = ct[(ct.kind == "contrast") & (ct.name == "music_vs_tones")]
    if heschl and len(s):
        log.info(f"INFO music vs tones in Heschl's gyrus ROIs: mean {s[heschl].to_numpy().mean():.3f} percent, "
                 f"{float((s[heschl].mean(axis=1) > 0).mean() * 100):.0f} percent of subjects above 0")
    log.info("CHECK glm group done")


def raw_global(b, fracs=(0.5, 0.8), c=10):
    """Mean raw signal per volume inside two intensity masks (a fraction of the 95th percentile of the temporal mean image)."""
    img = nib.load(str(b))
    T = img.shape[3]
    tot = np.zeros(img.shape[:3])
    for a in range(0, T, c):
        tot += np.asarray(img.dataobj[..., a:a + c], dtype=np.float64).sum(3)
    mean = tot / T
    ref = np.percentile(mean[mean > 0], 95)
    ms = [mean > f * ref for f in fracs]
    out = [[] for _ in ms]
    for a in range(0, T, c):
        x = np.asarray(img.dataobj[..., a:a + c], dtype=np.float32)
        for o, m in zip(out, ms):
            o.append(x[m].mean(0))
    return [np.concatenate(o) for o in out]


def check_raw_func(chk, fm, qc):
    """Raw BOLD of a few runs: header against the QC table, global signal against the stored one, motion with a fresh mcflirt call
    and separate FD code (single part runs), events against the raw tsv."""
    ev = pd.read_csv(OUT_DIR / "ds000171_events.csv")
    work = OUT_DIR / "work" / "check"
    for s_ in CHECK_SUBS:
        runs = {run_id(p): p for p in func_runs(DS_ROOT / s_)}
        for rid in [k for k in runs if run_num(k) in (1, 4)]:
            b = runs[rid]
            q_ = qc[qc.run == rid].iloc[0]
            d = pd.read_csv(OUT_DIR / "runs" / f"{rid}.csv.gz")
            if not dl_get([b]):
                chk(f"{rid} fetch", 0, 1, show=True)
                continue
            try:
                img = nib.load(str(b))
                T, tr = img.shape[3], float(img.header.get_zooms()[3])
                chk(f"{rid} raw volumes", T, q_.n_vol, show=True)
                chk(f"{rid} raw TR", tr, q_.tr, show=True)
                if T == q_.n_vol:
                    cs = [float(np.corrcoef(g, d.global_signal)[0, 1]) for g in raw_global(b)]
                    log.info(f"INFO {rid} corr of raw signal (two brain masks) with stored global_signal: {cs[0]:.3f}, {cs[1]:.3f}")
                    chk(f"{rid} raw signal follows the stored global_signal (best corr above 0.8)", float(max(cs) > 0.8), 1.0, show=True)
                    nvox = int(np.prod(img.shape[:3]))
                    if T <= max(8, int(MC_BUDGET // (nvox * 12))):   # one mcflirt part in the pipeline, so the same call is repeated
                        shutil.rmtree(work, ignore_errors=True)
                        work.mkdir(parents=True)
                        env = "FSLOUTPUTTYPE=NIFTI "
                        sh(f"{env}fslroi {q(b)} {q(work / 'ref')} {T // 2} 1")
                        sh(f"{env}mcflirt -in {q(b)} -reffile {q(work / 'ref.nii')} -out {q(work / 'mc')} -plots")
                        par = np.loadtxt(work / "mc.par")
                        fd = np.r_[np.nan, np.abs(np.diff(par[:, 3:], axis=0)).sum(1) + 50 * np.abs(np.diff(par[:, :3], axis=0)).sum(1)]
                        chk(f"{rid} max abs diff of framewise displacement vs stored (below 2e-4)", float(np.nanmax(np.abs(fd - d.framewise_displacement.to_numpy()))) < 2e-4, True, show=True)
                        chk(f"{rid} max abs diff of translations vs stored (below 1e-4)", float(np.abs(par[:, 3:] - d[["trans_x", "trans_y", "trans_z"]].to_numpy()).max()) < 1e-4, True, show=True)
                    else:
                        log.info(f"CHECK skip motion rerun for {rid} (several mcflirt parts)")
            finally:
                dl_drop([b])
                shutil.rmtree(work, ignore_errors=True)
            tsv = events_file(s_, rid)
            if tsv is not None:
                r_, e_ = pd.read_csv(tsv, sep="\t"), ev[(ev.subject_id == s_) & (ev.file == tsv.name)].reset_index(drop=True)
                chk(f"{rid} events rows", len(e_), len(r_), show=True)
                chk(f"{rid} events onsets", float(np.abs(e_.onset.to_numpy() - r_.onset.to_numpy()).max()), 0.0, tol=1e-9, show=True)
                chk(f"{rid} events trial_type", list(e_.trial_type), list(r_.trial_type), show=True)


def run_check(quick=False):
    need("np", "nib", "pd")
    fm = pd.read_csv(OUT_DIR / "ds000171_feature_matrix.csv").set_index("subject_id", drop=False)
    qc = pd.read_csv(OUT_DIR / "ds000171_func_qc.csv")
    chk, res = make_chk()
    groups = [(check_matrix, (fm, qc)), (check_participants, (fm,)), (check_cat12, (fm,)), (check_fsl, (fm,)), (check_consistency, (fm,)),
              (check_runs, (qc,)), (check_glm, (fm, qc))]
    if not quick:
        groups.append((check_raw_func, (fm, qc)))
    for f, a in groups:
        try:
            f(chk, *a)
        except Exception as e:
            res.append(False)
            log.error(f"CHECK FAIL {f.__name__} crashed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
    log.info(f"CHECKS: {sum(res)}/{len(res)} passed" + ("" if all(res) else f", {len(res) - sum(res)} FAILED, read the CHECK FAIL lines above"))
    return all(res)


def status():
    for stage in ("struct", "func", "ant"):
        u = build_units(stage)
        log.info(f"{stage}: {len(u)} units pending" + (f", first {u[0][0]} {u[0][1]}" if u else ", all done"))


def main():
    args = sys.argv[1:]
    if "test" in args:
        args = ["noant", "-1"]   # one struct unit, then one functional run of that subject
    if "inspect" in args:
        return inspect()
    if "status" in args:
        return status()
    if "check" in args:
        return sys.exit(0 if run_check("quick" in args) else 1)
    if "prune" in args:
        for d in sorted((OUT_DIR / "cat12").glob("sub-*")):
            prune_cat12(d.resolve())
        return log.info("CAT12 folders pruned to the XML reports")
    if "assemble" not in args:
        st = stages(args)
        lim = next((int(a[1:]) for a in args if re.fullmatch(r"-\d+", a)), None)   # -N: stop each stage after N units
        log.info(f"script build {BUILD}, stages {[k for k, v in st.items() if v]}, {MAX_CORES} cores, limits struct/run "
                 f"{STRUCT_LIMIT_GB} GB and ant {ANT_LIMIT_GB} GB, machine floor {MIN_AVAILABLE_GB} GB available")
        try:
            for stage in ("struct", "func", "ant"):
                if st[stage]:
                    run_stage(stage, lim)
        finally:
            assemble()   # tables are written even when the run is stopped, whatever is done so far
        return
    assemble()


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--unit":
        worker(sys.argv[2], sys.argv[3])
    else:
        main()
