"""
xtds000113.py, ds000113 (StudyForrest) extraction pipeline

Role: naturalistic music and audio paradigm, healthy adults, 20 subjects with a T1w (sub-01 to sub-20). Secondary DTI source.
DataLad/git-annex dataset, every file is fetched, used and dropped again.

Design (why memory stays flat)
  A small controller (this script without --unit) only starts work, watches memory and writes the final tables. Every unit of
  work runs as its own short lived process: one subject step, or one functional run. When a unit ends, its memory returns to the
  operating system, so nothing accumulates over a multi day run, and a unit that fails or is stopped never takes the controller
  down. The controller sums the unique memory of the unit and everything it started (FSL, CAT12, ANTs, TensorFlow) every two
  seconds. A unit above its limit, or a machine with less than MIN_AVAILABLE_GB free, is killed, logged with the heaviest
  process, and the run goes on with the next unit (three failures in a row stop the run). Nothing is skipped or reduced
  to save memory, every step still runs, only in separate processes and in pieces.

Units
  struct  fetch the T1w, resample to 1 mm when the voxels are below 0.9 mm (the study T1w is 0.7 x 0.667 x 0.667 mm and FAST,
          FIRST and CAT12 pass 6 GB at that size), BET, FAST (brain only input), FIRST (whole head T1), CAT12 (surface and
          thickness at 1 mm, falling back to volume only), keeps the XML reports only (TIV, tissue, thickness, quality and ROI
          volumes all come from them, no VBM maps or surfaces are kept)
  dwi     (off, DWI = False) eddy_correct, dtifit, global FA/MD/AD/RD, JHU tract atlas means, two versions: tract (maxprob 25, FA above 0.2) and tractw (maxprob 0, FA above 0.1, more voxels for thin tracts), motion
  run     one functional run: mcflirt in parts of a few hundred volumes (every part aligned to the same reference volume),
          ANTs registration through the subject's cached atlases, ROI time series (Harvard Oxford cortical and subcortical,
          Schaefer 100) with motion, FD, global, CSF and WM signals and run QC, volumes read a few at a time
  ant1    deep_atropos tissue classes and Kelly-Kapowski thickness (25 iterations), TensorFlow
  cov     per subject and task: fraction of every ROI inside the functional field of view (7T covers part of the head), no motion correction needed
  ant2    DKT regional volumes and thickness (Heschl's gyrus = transversetemporal), TensorFlow, separate process from ant1

Outputs (../processed/ds000113)
  ds000113_feature_matrix.csv   one row per subject: participants.tsv (pt_ columns), FIRST, FAST, CAT12 (TIV, tissue, thickness, quality),
                                ants and DKT columns when the ant stage ran, DWI, functional QC pivots
  ds000113_cat12_roi.csv        CAT12 atlas ROI volumes, one row per subject
  ds000113_func_qc.csv, runs/<run>.csv.gz   functional QC and the ROI time series of every run
  ds000113_roi_coverage.csv     fraction of each ROI inside the field of view, per subject and task
  ds000113_roi_common.csv       ROIs covered at least COV_MIN in every subject, the set to use for ISC
  ds000113_events.csv, ds000113_scan_params.csv, ds000113_roi_dictionary.csv, ds000113_manifest.csv
                                roi_dictionary also carries dkt_equiv (for example L_superiortemporal, the stem of the dkt_vol_ and dkt_thk_
                                columns) and dkt_match (same, part, approx) for the Harvard Oxford ROIs that have a DKT counterpart

Usage (every stage skips what is done, so the same command can be stopped and started again any time)
  caffeinate -i uv run xtds000113.py          everything in order (struct and dwi, func, ant), tables written at the end and also when you stop it
  uv run xtds000113.py test                   one subject of struct and one of dwi, shows peak memory and minutes, run this first
  uv run xtds000113.py status                 what is done and what is still pending per stage
  uv run xtds000113.py check                  recompute values from the raw data and the tools (about 20 min, fetches and drops a few files), prints N/N passed
  uv run xtds000113.py inspect                layout and tool check, nothing is processed
  uv run xtds000113.py assemble | prune       tables only | apply the XML only CAT12 keep rule to old CAT12 folders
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
BUILD = "2026-12-10 wide tract atlas, ROI coverage unit, check mode, HO to DKT crosswalk, DWI off, music task only"
MAX_CORES = 4   # most cores any library in a unit may use
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[_k] = str(MAX_CORES)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

DS_ROOT = Path("../data/ds000113")
OUT_DIR = Path("../processed/ds000113")
EXPECTED_N = 36
EXCLUDED_SUBJECTS = {"sub-phantom"}   # the phantom has BOLD runs but no anatomy
FUNC_TASKS = ["auditoryperception"]   # the music clips task only. None = every task (7T movie, 3T movie, visual localizers, retinotopy)
DWI = False   # the DWI unit and its checks are off, white matter is not in the plan
FSLDIR = Path(os.environ.get("FSLDIR", "/usr/local/fsl"))
CAT12_STANDALONE_DIR = Path("/Users/shlok/cat12_mcr/standalone")
CAT12_SCRIPT = CAT12_STANDALONE_DIR / "cat_standalone.sh"
CAT12_ENIGMA_BATCH = CAT12_STANDALONE_DIR / "cat_standalone_segment_enigma.m"
MCR_PATH = Path("/Users/shlok/cat12_mcr/R2023b")
STRUCT_LIMIT_GB, ANT_LIMIT_GB, MIN_AVAILABLE_GB, MAX_FAILS_IN_A_ROW = 6.0, 10.0, 0.8, 3
UNIT_LIMIT = {"struct": STRUCT_LIMIT_GB, "dwi": STRUCT_LIMIT_GB, "run": STRUCT_LIMIT_GB, "ant1": ANT_LIMIT_GB, "ant2": ANT_LIMIT_GB, "cov": STRUCT_LIMIT_GB}
OVERLAP = False   # True runs FIRST beside CAT12 inside the struct unit. The log prints each unit's peak memory, switch it on if struct stays under 3 GB.
MC_BUDGET = 3.0e9     # bytes mcflirt may hold for one part (it keeps about 12 bytes per voxel and volume)
READ_BUDGET = 0.4e9   # bytes read at once when the corrected volumes are processed (about 16 bytes per voxel and volume)
COV_MIN, COV_N_VOL = 0.8, 20   # an ROI counts as covered above this fraction of its volume inside the functional field of view
BET_FRAC, DWI_BET_FRAC, FA_THR, KK_ITERATIONS, SCHAEFER_N = 0.5, 0.3, 0.2, 25, 100
FIRST_STRUCTURES = "L_Hipp,R_Hipp,L_Amyg,R_Amyg,L_Thal,R_Thal,L_Caud,R_Caud"
FIRST_DIR = "fsl_first_v2"
FIRST_LABELS = {10: "L_Thalamus", 11: "L_Caudate", 17: "L_Hippocampus", 18: "L_Amygdala",
                49: "R_Thalamus", 50: "R_Caudate", 53: "R_Hippocampus", 54: "R_Amygdala"}
FIRST_RANGE = {"Hippocampus": (2000, 6500), "Thalamus": (5000, 11000)}   # mm3, loose plausibility bounds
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
# Crosswalk from the functional ROIs (Harvard Oxford labels, the BOLD series) to the structural DKT columns, written into the ROI dictionary.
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


def xwalk(atlas, name):
    m = re.match(r"(Left|Right) (.+)", name)
    if m:
        for pat, dkt, kind in XWALK.get(atlas, []):
            if re.search(pat, m.group(2)):
                return {"dkt_equiv": f"{m.group(1)[0]}_{dkt}", "dkt_match": kind}
    return {}

logging.basicConfig(level=logging.INFO, format="[xtds000113] %(levelname)s: %(message)s")
log = logging.getLogger("xtds000113")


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
    """--reckless availability, OpenNeuro S3 remotes often lack version IDs and git-annex refuses a plain drop."""
    todo = [p for p in paths if fetched(p)]
    if todo:
        sh("datalad drop --reckless availability " + " ".join(q(p.relative_to(DS_ROOT)) for p in todo), cwd=DS_ROOT)


def real(sd, pat):
    """rglob without the derivatives and dicominfo shadow trees, sorted so the pick is deterministic."""
    return sorted(p for p in sd.rglob(pat) if "derivatives" not in p.parts and "dicominfo" not in p.parts)


def run_id(p):
    return re.sub(r"_(rec|acq)-[^_]+", "", p.name)[:-len("_bold.nii.gz")]


def func_runs(sd):
    """One file per run. The same run exists as several reconstructions (rec-*) and as acq-dico (distortion corrected) and acq-raw.
    The kept file is the one without rec- and, among those, the dico one. FUNC_TASKS limits the tasks."""
    g = {}
    for p in real(sd, "*_bold.nii.gz"):
        if FUNC_TASKS and not any(f"task-{t}" in p.name for t in FUNC_TASKS):
            continue
        k, rank = run_id(p), ("_rec-" in p.name, "_acq-raw" in p.name)
        if k not in g or rank < g[k][0]:
            g[k] = (rank, p)
    return [v[1] for v in g.values()]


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


def bet_ok(sub):
    return _voxel_ok(OUT_DIR / "bet" / sub / f"{sub}_brain.nii.gz")


def fast_ok(sub):
    d = OUT_DIR / "fsl_fast" / sub
    return all((d / f"{sub}_pve_{i}.nii.gz").exists() for i in range(3)) and _voxel_ok(d / f"{sub}_pve_1.nii.gz")


def first_ok(sub):
    return (OUT_DIR / FIRST_DIR / sub / f"{sub}_all_fast_firstseg.nii.gz").exists()


def cat12_ok(sub):
    """The final report exists. The mwp1 map is written long before the surface step and says nothing about a finished run."""
    return any((OUT_DIR / "cat12" / sub / "report").glob("cat_*.xml"))


def struct_ok(sub):
    return bet_ok(sub) and fast_ok(sub) and first_ok(sub) and cat12_ok(sub)


def ants_ok(sub):
    a = OUT_DIR / "ants" / sub
    return (a / f"{sub}_Segmentation.nii.gz").exists() and (a / f"{sub}_CorticalThickness.nii.gz").exists()


def dwi_ok(sub):
    """Done only when the json holds the wide tract columns, so DWI made by the older script runs again."""
    f = feat(sub, "dwi")
    return f.exists() and "dwi_tractw_nvox" in f.read_text()


def cov_tasks(sd):
    return sorted({re.search(r"task-([^_]+)", b.name).group(1) for b in func_runs(sd)})


def cov_ok(sub):
    return all((OUT_DIR / "cov" / f"{sub}.{t}.json").exists() for t in cov_tasks(DS_ROOT / sub))


def run_ok(rid):
    return (OUT_DIR / "runs" / f"{rid}.json").exists()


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
            sh(f"bet {q(t1r)} {q(brain.with_suffix('').with_suffix(''))} -R -f {BET_FRAC}")   # FAST needs a skull stripped input
            if not bet_ok(sub):
                raise RuntimeError("BET failed")
        if not fast_ok(sub):
            d = OUT_DIR / "fsl_fast" / sub
            d.mkdir(parents=True, exist_ok=True)
            sh(f"fast -t 1 -n 3 -o {q(d / sub)} {q(brain)}")
            if not fast_ok(sub):
                raise RuntimeError("FAST failed")
        first_cmd = None
        if not first_ok(sub):
            d = OUT_DIR / FIRST_DIR / sub
            d.mkdir(parents=True, exist_ok=True)
            first_cmd = f"run_first_all -i {q(t1r)} -o {q(d / sub)} -s {FIRST_STRUCTURES}"   # whole head T1, never the BET output
            if OVERLAP:
                first_proc = subprocess.Popen(first_cmd, shell=True)
            else:
                sh(first_cmd)
        if not cat12_ok(sub):
            run_cat12(sub, t1r)
        if first_proc is not None and first_proc.wait():
            raise RuntimeError("run_first_all failed")
        if not first_ok(sub):
            raise RuntimeError("FIRST failed")
    finally:
        if first_proc is not None and first_proc.poll() is None:
            first_proc.kill()
        dl_drop([t1])
        shutil.rmtree(OUT_DIR / "work" / sub, ignore_errors=True)


# ---------------------------------------------------------------------------
# UNIT: dwi
# ---------------------------------------------------------------------------
def ecc_motion(path):
    T = np.array([np.loadtxt(io.StringIO(b)) for b in re.findall(r"Final result:\s*\n((?:[^\n]*\n){4})", Path(path).read_text())])
    rot = np.degrees(np.arccos(np.clip((np.trace(T[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)))
    d = np.linalg.norm(T[:, :3, 3], axis=1)
    return {"dwi_mean_disp_mm": float(d.mean()), "dwi_max_disp_mm": float(d.max()),
            "dwi_mean_rot_deg": float(rot.mean()), "dwi_max_rot_deg": float(rot.max())}


def roi_stats(lab, valid, maps, names, pre):
    n = np.bincount(lab[valid], minlength=max(names) + 1)
    row = {}
    for m, a in maps.items():
        s = np.bincount(lab[valid], weights=a[valid], minlength=max(names) + 1)
        row.update({f"dwi_{pre}_{m}_{clean(nm)}": float(s[v] / n[v]) if n[v] else np.nan for v, nm in names.items()})
    row.update({f"dwi_{pre}_nvox_{clean(nm)}": int(n[v]) for v, nm in names.items()})
    return row


def unit_dwi(sub):
    need("np", "ants")
    sd = DS_ROOT / sub
    nii = next(iter(real(sd, "*_dwi.nii.gz")), None)
    if nii is None:
        raise RuntimeError("no DWI")
    bval, bvec = (nii.with_name(nii.name.replace(".nii.gz", e)) for e in (".bval", ".bvec"))
    if not dl_get([nii, bval, bvec], 1):
        raise RuntimeError("DWI fetch failed")
    out = OUT_DIR / "work" / sub / "dwi"
    try:
        out.mkdir(parents=True, exist_ok=True)
        o = lambda n: q(out / n)
        sh(f"fslroi {q(nii)} {o('nodif')} 0 1")
        sh(f"bet {o('nodif')} {o('nodif_brain')} -m -f {DWI_BET_FRAC}")
        sh(f"eddy_correct {q(nii)} {o('data_eddy')} 0")
        sh(f"dtifit -k {o('data_eddy.nii.gz')} -o {o('dti')} -m {o('nodif_brain_mask.nii.gz')} -r {q(bvec)} -b {q(bval)}")
        if not (out / "dti_FA.nii.gz").exists():
            raise RuntimeError("dtifit produced no FA")
        fa = ants.image_read(str(out / "dti_FA.nii.gz"))
        reg = ants.registration(fixed=fa, moving=ants.image_read(str(FSLDIR / "data/standard/FMRIB58_FA_1mm.nii.gz")),
                                type_of_transform="SyN", verbose=False)   # template to native, scalar maps are never resampled
        m = {k: ants.image_read(str(out / f"dti_{k}.nii.gz")).numpy() for k in ("FA", "MD", "L1", "L2", "L3")}
        maps = {"FA": m["FA"], "MD": m["MD"], "AD": m["L1"], "RD": (m["L2"] + m["L3"]) / 2}
        valid = maps["FA"] > FA_THR
        row = {f"dwi_global_{k}": float(a[valid].mean()) for k, a in maps.items()}
        row["dwi_n_voxels_fa_gt_thr"] = int(valid.sum())
        bv = np.loadtxt(bval)
        row.update(dwi_n_dirs=int((bv > 50).sum()), dwi_n_b0=int((bv <= 50).sum()), dwi_bmax=float(bv.max()))
        if (out / "data_eddy.ecclog").exists():
            row.update(ecc_motion(out / "data_eddy.ecclog"))
        validw = (maps["FA"] > 0.1) & (ants.image_read(str(out / "nodif_brain_mask.nii.gz")).numpy() > 0)
        for pre, img, vm in (("tract", "thr25", valid), ("tractw", "thr0", validw)):   # uncinate, ILF, cingulum, SLF temporal (arcuate) and the rest
            lab = ants.apply_transforms(fixed=fa, moving=ants.image_read(str(FSLDIR / f"data/atlases/JHU/JHU-ICBM-tracts-maxprob-{img}-1mm.nii.gz")),
                                        transformlist=reg["fwdtransforms"], interpolator="genericLabel").numpy().astype(int)
            row.update(roi_stats(lab, vm, maps, fsl_atlas_labels(fsl_xml("JHU-tracts.xml")), pre))
        jdump(feat(sub, "dwi"), row)
    finally:
        dl_drop([nii])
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


def unit_cov(sub):
    """Fraction of every ROI that lies inside the functional field of view, one json per task. The first volumes of the first run of
    the task are averaged (no motion correction, the shift is far below a voxel), registered rigidly to the T1 and the T1 space atlas
    labels are carried over. Coverage = ROI volume inside the BOLD grid divided by the ROI volume in T1 space."""
    need("np", "nib", "ants")
    work = OUT_DIR / "work" / sub
    work.mkdir(parents=True, exist_ok=True)
    subject_cache(sub, work)
    T1b = ants.image_read(str(OUT_DIR / "bet" / sub / f"{sub}_brain.nii.gz"))
    vt = float(np.prod(T1b.spacing))
    for task in cov_tasks(DS_ROOT / sub):
        done = OUT_DIR / "cov" / f"{sub}.{task}.json"
        if done.exists():
            continue
        b = next(p for p in sorted(func_runs(DS_ROOT / sub)) if f"task-{task}" in p.name)
        if not dl_get([b]):
            raise RuntimeError("BOLD fetch failed")
        try:
            img = nib.load(str(b))
            m = np.asarray(img.dataobj[..., :COV_N_VOL], dtype=np.float32).mean(3)
            nib.save(nib.Nifti1Image(m, img.affine), work / "covmean.nii.gz")
            mean_a = ants.image_read(str(work / "covmean.nii.gz"))
            vb = float(np.prod(mean_a.spacing))
            reg2 = ants.registration(fixed=T1b, moving=mean_a, type_of_transform="Rigid", verbose=False)
            res = {}
            for pre, _, labs in atlases():
                l1 = ants.image_read(str(work / f"labs_{pre}.nii.gz"))
                lb = ants.apply_transforms(fixed=mean_a, moving=l1, transformlist=reg2["fwdtransforms"], whichtoinvert=[True],
                                           interpolator="genericLabel").numpy().astype(int)
                n1, nb = np.bincount(l1.numpy().astype(int).ravel(), minlength=max(labs) + 1), np.bincount(lb.ravel(), minlength=max(labs) + 1)
                for v, nm in labs.items():
                    res[f"{pre}_{clean(nm)}"] = round(min(1.0, nb[v] * vb / (n1[v] * vt)), 4) if n1[v] else None
            jdump(done, res)   # written last, it is the done marker
            log.info(f"[{sub}] {task}: {sum(x is not None and x >= COV_MIN for x in res.values())}/{len(res)} ROIs covered at {COV_MIN} or more")
        finally:
            dl_drop([b])   # the subject's atlas cache stays in work for the run units, the func stage removes work at its end


UNITS = {"struct": unit_struct, "dwi": unit_dwi, "ant1": unit_ant1, "ant2": unit_ant2, "cov": unit_cov}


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
        has_t1, has_dwi = bool(real(sd, "*_T1w.nii.gz")), bool(real(sd, "*_dwi.nii.gz"))
        if stage == "struct":
            if has_t1 and not struct_ok(sub):
                units.append(("struct", sub))
            if DWI and has_dwi and not dwi_ok(sub):
                units.append(("dwi", sub))
        elif stage == "func":
            pend = [run_id(b) for b in func_runs(sd) if not run_ok(run_id(b))]
            need_cov = bool(func_runs(sd)) and not cov_ok(sub)
            if (pend or need_cov) and not (has_t1 and bet_ok(sub) and fast_ok(sub)):
                if has_t1:
                    log.warning(f"[{sub}] {len(pend)} runs waiting, run the struct stage for this subject first")
                continue
            if need_cov:
                units.append(("cov", sub))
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
    noant take func and ant out. struct (BET, FAST, FIRST, CAT12, DWI) runs whenever neither func nor ant is named."""
    ant, func = "ant" in args or "ants" in args, "func" in args
    if ant or func:
        return {"struct": False, "func": func, "ant": ant}
    return {"struct": True, "func": "nofunc" not in args, "ant": "noant" not in args}


# ---------------------------------------------------------------------------
# TABLES (controller process, one subject at a time)
# ---------------------------------------------------------------------------
def extract_first_volumes(sub):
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
    if bad:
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


PT_COLS = ["gender", "age", "handedness", "hearing_problems_current", "hearing_problems_past", "absolute_pitch", "melodic_stability",
           "musician", "music_lover", "music_training_harmonics", "music_training_composition", "music_training_analytics",
           "music_training_history", "music_training_other", "music_training_improv", "forrest_seen", "forrest_seen_count", "forrest_ad_known"]
PT_NUM = {"absolute_pitch", "melodic_stability", "forrest_seen_count"} | {c for c in PT_COLS if c.startswith("music_training")}


def extract_participants():
    """participants.tsv (ids are 01 to 36, age is a 5 year band such as 30-35), n/a becomes empty, columns get the pt_ prefix."""
    p = DS_ROOT / "participants.tsv"
    if not dl_get([p], 1):
        log.warning("participants.tsv not available")
        return pd.DataFrame(columns=["subject_id"])
    d = pd.read_csv(p, sep="\t", dtype=str, na_values=["n/a"])
    d = d[d.participant_id.str.fullmatch(r"\d+")].copy()
    d.insert(0, "subject_id", "sub-" + d.participant_id)
    for c in PT_NUM & set(d):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d[["subject_id"] + [c for c in PT_COLS if c in d]].rename(columns={c: f"pt_{c}" for c in PT_COLS})


def build_manifest():
    rows = []
    for sd in sorted(DS_ROOT.glob("sub-*")):
        if sd.is_dir():
            rows.append({"subject_id": sd.name, "has_t1": bool(real(sd, "*_T1w.nii.gz")), "has_dwi": bool(real(sd, "*_dwi.nii.gz")),
                         "n_func_runs": len(func_runs(sd)), "n_func_files_all_rec": len(real(sd, "*_bold.nii.gz"))})
    m = pd.DataFrame(rows)
    log.info(f"Manifest: {len(m)} subject folders (expected {EXPECTED_N}), {int(m.has_t1.sum())} with T1w, {int(m.has_dwi.sum())} with DWI")
    return m


def assemble():
    need("np", "nib", "pd")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man = build_manifest()
    man.to_csv(OUT_DIR / "ds000113_manifest.csv", index=False)
    rows, roi_rows = [], []
    for _, r in man[man.has_t1 & ~man.subject_id.isin(EXCLUDED_SUBJECTS)].iterrows():
        s = r.subject_id
        row = {"subject_id": s, "has_dwi": r.has_dwi, "n_func_runs": r.n_func_runs}
        for fn in (extract_first_volumes, extract_fast_volumes, extract_ants, extract_cat12_measures):
            row.update(fn(s))
        roi = extract_cat12_roi(s)
        if roi:
            roi_rows.append({"subject_id": s, **roi})
        for f in sorted((OUT_DIR / "feat").glob(f"{s}.*.json")):   # cat12_mode, dwi, dkt
            row.update(json.loads(f.read_text()))
        rows.append(row)
    fm = pd.DataFrame(rows)
    fm = fm.drop(columns=[c for c in fm if c.startswith("dwi_jhu_")])   # older dwi json files carry the dropped JHU label columns
    fm = fm.merge(extract_participants(), on="subject_id", how="left")
    if roi_rows:
        pd.DataFrame(roi_rows).to_csv(OUT_DIR / "ds000113_cat12_roi.csv", index=False)
    qc = pd.DataFrame([json.loads(j.read_text()) for j in sorted((OUT_DIR / "runs").glob("*.json"))])
    if len(qc):
        qc.to_csv(OUT_DIR / "ds000113_func_qc.csv", index=False)
        g = qc.groupby("subject_id").agg(func_runs_extracted=("run", "count"), func_mean_fd=("mean_fd", "mean"), func_tsnr_median=("tsnr_median", "mean"))
        fm = fm.merge(g, left_on="subject_id", right_index=True, how="left")
    fm.to_csv(OUT_DIR / "ds000113_feature_matrix.csv", index=False)
    # events of the FUNC_TASKS only (the 3T movie events hold one row per video frame, about 5 million rows). The same file can sit in
    # the subject folder and in its session folder, one copy is kept, the session one.
    chosen = {}
    for tsv in real(DS_ROOT, "sub-*_events.tsv"):
        if FUNC_TASKS and not any(f"task-{t}" in tsv.name for t in FUNC_TASKS):
            continue
        sub_ = next(p for p in tsv.parts if p.startswith("sub-"))
        key = (sub_, re.sub(r"_ses-[^_]+", "", tsv.name))
        if key not in chosen or ("/ses-" in str(tsv) and "/ses-" not in str(chosen[key])):
            chosen[key] = tsv
    ev = []
    for (sub_, _), tsv in sorted(chosen.items()):
        if dl_get([tsv], 1):
            d = pd.read_csv(tsv, sep="\t")
            d.insert(0, "file", tsv.name)
            d.insert(0, "subject_id", sub_)
            ev.append(d)
    if ev:
        pd.concat(ev, ignore_index=True).to_csv(OUT_DIR / "ds000113_events.csv", index=False)
    # scan parameters: the BIDS fields. The dcmmeta "global" and "time" blobs are DICOM header dumps (up to 1 MB per movie run)
    # and stay in the archived raw files.
    sp = []
    for j in real(DS_ROOT, "sub-*.json"):
        if dl_get([j], 1):
            sp.append({"file": j.name, **{k: (v if not isinstance(v, (list, dict)) else json.dumps(v))
                                           for k, v in json.loads(j.read_text()).items() if k not in ("global", "time")}})
    if sp:
        pd.DataFrame(sp).to_csv(OUT_DIR / "ds000113_scan_params.csv", index=False)
    try:
        d = [{"atlas": p, "value": v, "name": n, "column": f"{p}_{clean(n)}", **xwalk(p, n)} for p, _, labs in atlases() for v, n in labs.items()]
        d += [{"atlas": "dkt", "value": s_, "name": n} for s_, n in DKT.items()]
        pd.DataFrame(d).to_csv(OUT_DIR / "ds000113_roi_dictionary.csv", index=False)
    except Exception as e:
        log.warning(f"roi dictionary skipped: {e}")
    cv = [{"subject_id": f.name.split(".")[0], "task": f.name.split(".")[1], **json.loads(f.read_text())} for f in sorted((OUT_DIR / "cov").glob("sub-*.json"))]
    if cv:
        cv = pd.DataFrame(cv)
        cv.to_csv(OUT_DIR / "ds000113_roi_coverage.csv", index=False)
        roi_cols = [c for c in cv if c not in ("subject_id", "task")]
        mins = cv.groupby("task")[roi_cols].min().T   # worst subject per ROI and task, an ROI missing in a subject counts as 0
        common = pd.DataFrame({"roi": mins.index, **{f"min_cov_{t}": mins[t].fillna(0).values for t in mins}})
        common["usable"] = (common[[c for c in common if c.startswith("min_cov_")]] >= COV_MIN).all(axis=1)
        common.to_csv(OUT_DIR / "ds000113_roi_common.csv", index=False)
        log.info(f"ROI coverage: {int(common.usable.sum())}/{len(common)} ROIs covered at {COV_MIN} or more in every subject and task")
    nn = fm.isna().sum()
    log.info(f"assembled: {fm.shape}, {len(qc)} runs, columns with nulls {int((nn > 0).sum())}")
    if "first_qc_pass" in fm:
        log.info(f"FIRST QC: {int(fm.first_qc_pass.sum())}/{int(fm.first_qc_pass.notna().sum())} subjects pass, failing {fm.subject_id[fm.first_qc_pass == False].tolist()}")


def inspect():
    """What the code will pick, per subject. Confirms the session layout before a long run."""
    for sd in sorted(DS_ROOT.glob("sub-*")):
        if sd.is_dir():
            t1, dwi, runs = real(sd, "*_T1w.nii.gz"), real(sd, "*_dwi.nii.gz"), func_runs(sd)
            log.info(f"{sd.name}: T1w {[p.name for p in t1]}, DWI {[p.name for p in dwi]}, {len(runs)} runs "
                     f"({len(real(sd, '*_bold.nii.gz'))} files incl. reconstructions)")
    for t in ("bet", "run_first_all", "fast", "flirt", "fslroi", "eddy_correct", "dtifit", "mcflirt", "datalad"):
        log.info(f"{t}: {shutil.which(t)}")
    for path in (CAT12_SCRIPT, CAT12_ENIGMA_BATCH, MCR_PATH):
        log.info(f"{path}: {'ok' if path.exists() else 'MISSING'}")


# ---------------------------------------------------------------------------
# CHECK: recompute values with separate code from the dataset files and the tools, compare with the tables
# ---------------------------------------------------------------------------
CHECK_SUBS = ["sub-01", "sub-10", "sub-04"]   # sub-10 has acq-raw functional files, sub-04 has the short run 08
CHECK_DWI_SUB = "sub-05"                      # its rotation columns are exactly 0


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
    chk("no dwi_jhu columns", sum(c.startswith("dwi_jhu_") for c in fm), 0, show=True)
    chk("FIRST QC passes", int(fm.first_qc_pass.sum()), len(fm), show=True)
    for s_ in fm.index:
        chk(f"{s_} TIV equals CSF+GM+WM", fm.at[s_, "cat12_tiv_cm3"], fm.loc[s_, ["cat12_csf_volume_cm3", "cat12_gm_volume_cm3", "cat12_wm_volume_cm3"]].sum(), tol=1e-6)
        chk(f"{s_} runs on disk (dataset tree) vs extracted runs", len(func_runs(DS_ROOT / s_)), int((qc.subject_id == s_).sum()))
    log.info("CHECK matrix group done")


def check_participants(chk, fm):
    p = DS_ROOT / "participants.tsv"
    dl_get([p], 1)
    with open(p, encoding="utf-8") as f:
        raw = {"sub-" + r["participant_id"]: r for r in csv.DictReader(f, delimiter="\t")}
    for s_ in fm.index:
        for col in ("gender", "age", "handedness", "musician", "music_lover", "forrest_seen", "forrest_ad_known", "hearing_problems_past"):
            v = raw[s_][col]
            chk(f"{s_} pt_{col}", fm.at[s_, f"pt_{col}"], float("nan") if v == "n/a" else v)
        for col in ("absolute_pitch", "melodic_stability", "forrest_seen_count", "music_training_harmonics"):
            v = raw[s_][col]
            chk(f"{s_} pt_{col}", fm.at[s_, f"pt_{col}"], float("nan") if v == "n/a" else float(v))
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


def check_runs(chk, qc):
    """Every run file: row count, time axis, and the number of all-NaN ROI columns against the QC table and the coverage table.
    An ROI with coverage 0.5 or more must never be empty. (The reverse does not hold, coverage comes from the first run of a task and an edge ROI
    can hold a few voxels in another run.)"""
    cov = pd.read_csv(OUT_DIR / "ds000113_roi_coverage.csv").set_index(["subject_id", "task"])
    viol = 0
    for _, r in qc.iterrows():
        d = pd.read_csv(OUT_DIR / "runs" / f"{r.run}.csv.gz")
        chk(f"{r.run} rows", len(d), r.n_vol)
        chk(f"{r.run} last time_sec", d.time_sec.iloc[-1], (r.n_vol - 1) * r.tr, rel=6e-5, tol=1e-6)
        rois = [c for c in d if c.split("_")[0] in ("hoc", "hos", "sch")]
        empty = {c for c in rois if d[c].isna().all()}
        chk(f"{r.run} empty ROI count", len(empty), r.n_roi_empty)
        c = cov.loc[(r.subject_id, re.search(r"task-([^_]+)", r.run).group(1))]
        viol += sum(c[x] >= 0.5 for x in empty)
    chk("coverage table against empty ROI columns, violations over all runs", viol, 0, show=True)
    log.info("CHECK runs group done")


def check_dwi_headers(chk, fm):
    for s_ in fm.index:
        nii = next(iter(real(DS_ROOT / s_, "*_dwi.nii.gz")))
        bval = nii.with_name(nii.name.replace(".nii.gz", ".bval"))
        dl_get([bval], 1)
        bv = [float(x) for x in bval.read_text().split()]
        chk(f"{s_} dwi_n_dirs", fm.at[s_, "dwi_n_dirs"], sum(b > 50 for b in bv))
        chk(f"{s_} dwi_n_b0", fm.at[s_, "dwi_n_b0"], sum(b <= 50 for b in bv))
        chk(f"{s_} dwi_bmax", fm.at[s_, "dwi_bmax"], max(bv))
    log.info("CHECK dwi header group done")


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
    ev = pd.read_csv(OUT_DIR / "ds000113_events.csv")
    work = OUT_DIR / "work" / "check"
    for s_ in CHECK_SUBS:
        runs = {run_id(p): p for p in func_runs(DS_ROOT / s_)}
        pick = [k for k in runs if "auditoryperception" in k and k.endswith("run-01")] + [k for k in runs if "forrestgump" in k and k.endswith("run-01")]
        pick += [k for k in runs if k.endswith("forrestgump_run-08")] if s_ == "sub-04" else []
        for rid in pick:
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
        tsv = next((t for t in real(DS_ROOT / s_, "*task-auditoryperception_run-01_events.tsv")), None)
        if tsv is not None and dl_get([tsv], 1):
            r_, e_ = pd.read_csv(tsv, sep="\t"), ev[(ev.subject_id == s_) & (ev.file == tsv.name)].reset_index(drop=True)
            chk(f"{s_} events rows", len(e_), len(r_), show=True)
            chk(f"{s_} events onsets", float(np.abs(e_.onset.to_numpy() - r_.onset.to_numpy()).max()), 0.0, tol=1e-9, show=True)
            chk(f"{s_} events trial_type", list(e_.trial_type), list(r_.trial_type), show=True)


def check_dwi_rerun(chk, fm):
    """One subject's DWI processed again with the same FSL calls, global FA and MD from the tensor eigenvalues with own formulas."""
    s_ = CHECK_DWI_SUB
    nii = next(iter(real(DS_ROOT / s_, "*_dwi.nii.gz")))
    bval, bvec = (nii.with_name(nii.name.replace(".nii.gz", e)) for e in (".bval", ".bvec"))
    if not dl_get([nii, bval, bvec], 1):
        return chk("dwi fetch", 0, 1, show=True)
    out = OUT_DIR / "work" / "check_dwi"
    try:
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        o = lambda n: q(out / n)
        sh(f"fslroi {q(nii)} {o('nodif')} 0 1")
        sh(f"bet {o('nodif')} {o('nodif_brain')} -m -f {DWI_BET_FRAC}")
        sh(f"eddy_correct {q(nii)} {o('data_eddy')} 0")
        sh(f"dtifit -k {o('data_eddy.nii.gz')} -o {o('dti')} -m {o('nodif_brain_mask.nii.gz')} -r {q(bvec)} -b {q(bval)}")
        L = np.stack([np.asarray(nib.load(str(out / f"dti_L{i}.nii.gz")).dataobj, dtype=np.float64) for i in (1, 2, 3)])
        md = L.mean(0)
        fa = np.sqrt(1.5 * ((L - md) ** 2).sum(0) / np.maximum((L ** 2).sum(0), 1e-30))
        v = fa > FA_THR
        chk(f"{s_} global FA from eigenvalues", fm.at[s_, "dwi_global_FA"], fa[v].mean(), tol=5e-4, show=True)
        chk(f"{s_} global MD from eigenvalues", fm.at[s_, "dwi_global_MD"], md[v].mean(), rel=2e-3, show=True)
        chk(f"{s_} voxels above the FA threshold", fm.at[s_, "dwi_n_voxels_fa_gt_thr"], int(v.sum()), rel=2e-3, show=True)
        if (out / "data_eddy.ecclog").exists():
            m = ecc_motion(out / "data_eddy.ecclog")
            chk(f"{s_} mean displacement from the new ecclog", fm.at[s_, "dwi_mean_disp_mm"], m["dwi_mean_disp_mm"], tol=1e-3, show=True)
            log.info(f"INFO {s_} rotation columns of the rerun: {m['dwi_mean_rot_deg']:.4f} mean, {m['dwi_max_rot_deg']:.4f} max (matrix says {fm.at[s_, 'dwi_mean_rot_deg']:.4f})")
    finally:
        dl_drop([nii])
        shutil.rmtree(out, ignore_errors=True)


def run_check():
    need("np", "nib", "pd")
    fm = pd.read_csv(OUT_DIR / "ds000113_feature_matrix.csv").set_index("subject_id", drop=False)
    qc = pd.read_csv(OUT_DIR / "ds000113_func_qc.csv")
    chk, res = make_chk()
    for f, a in ((check_matrix, (fm, qc)), (check_participants, (fm,)), (check_cat12, (fm,)), (check_fsl, (fm,)), (check_runs, (qc,)),
                 (check_dwi_headers, (fm,)), (check_raw_func, (fm, qc)), (check_dwi_rerun, (fm,))):
        if not DWI and "dwi" in f.__name__:
            continue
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
        args = ["nofunc", "noant", "-1"]
    if "inspect" in args:
        return inspect()
    if "status" in args:
        return status()
    if "check" in args:
        return sys.exit(0 if run_check() else 1)
    if "prune" in args:
        for d in sorted((OUT_DIR / "cat12").glob("sub-*")):
            prune_cat12(d.resolve())
        return log.info("CAT12 folders pruned to the XML reports")
    if "assemble" not in args:
        st = stages(args)
        lim = next((int(a[1:]) for a in args if re.fullmatch(r"-\d+", a)), None)   # -N: stop each stage after N units
        log.info(f"script build {BUILD}, stages {[k for k, v in st.items() if v]}, {MAX_CORES} cores, limits struct/dwi/run "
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
