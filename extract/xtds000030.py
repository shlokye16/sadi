"""
xtds000030.py -- ds000030 (UCLA CNP LA5c) extraction pipeline

Role: psychiatric anchor (CONTROL, SCHZ, BIPOLAR, ADHD), n=272. Goal: pull everything usable for future research out
of the dataset into compact CSVs so the raw files can be archived. DataLad/git-annex dataset: every subject's imaging is
fetched, processed and dropped one subject at a time.

Inventory (tree + README): T1w, DWI (+bval/bvec), 7 BOLD tasks (rest bart scap stopsignal taskswitch pamenc pamret) plus
bht (breath hold), events for every task, rest and bht physio, stopsignal training behavior (beh/), 50+ phenotype
instruments, per scan JSON sidecars, participants.tsv.

Per subject steps, each writes its own small JSON/CSV and is skipped on rerun
  ants    deep_atropos tissue volumes, Kelly-Kapowski thickness (global and per DKT region), DKT region volumes
  fsl     FIRST subcortical volumes, FAST tissue volumes (FAST gets the skull stripped T1)
  cat12   TIV, GM/WM/CSF, thickness, quality ratings, atlas ROI volumes/thickness (best effort XML parse), VBM maps kept
  dwi     eddy_correct, dtifit, global FA/MD/AD/RD, JHU label and tract means (ANTs SyN template to native), motion (off, DO_DWI)
  func    fMRIPrep (MNI152NLin6Asym res-2), ROI time series (Harvard-Oxford lateralized + subcortical, Schaefer),
          confounds, run QC, rest ALFF/fALFF (rest only, FUNC_TASKS)
  physio  rest and bht traces: summaries, peak times, 2 Hz z scored waveforms (off, DO_PHYSIO)

Assembly (python3 xtds000030.py assemble) writes into ../processed/ds000030
  ds000030_feature_matrix.csv      one row per participant (participants.tsv + structural + DWI + run QC pivots)
  ds000030_cat12_roi.csv           CAT12 atlas ROI values
  ds000030_func_series_<task>.csv  ROI time series + confounds, one row per participant x volume
  ds000030_func_qc.csv             one row per run
  ds000030_rest_fc.csv             Fisher z FC upper triangle (HO and Schaefer), cleaned rest ROI series
  ds000030_rest_alff.csv           ALFF, mALFF, fALFF per ROI
  ds000030_glm_betas.csv           ROI level first level GLM per run (condition betas + resid_sd rows)
  ds000030_events.csv  ds000030_scan_params.csv  ds000030_phenotype.csv  ds000030_phenotype_dictionary.csv
  ds000030_physio_summary.csv  ds000030_physio_series.csv  ds000030_roi_dictionary.csv

Usage: python3 xtds000030.py [inspect | assemble | verify]    (no argument: process every subject, then assemble)
"""

import functools
import gzip
import io
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

import warnings
warnings.filterwarnings("ignore", message="The following conditions contain events with null duration")   # BART explosions are impulses
logging.basicConfig(level=logging.INFO, format="[xtds000030] %(levelname)s: %(message)s")
log = logging.getLogger("xtds000030")

# ---------------------------------------------------------------------------
# CONFIG -- edit before running
# ---------------------------------------------------------------------------
DS_ROOT = Path("../data/ds000030")
OUT_DIR = Path("../processed/ds000030")
EXPECTED_N = 272
DRY_RUN = False
N_CPUS, MEM_MB = 8, 16000
FSLDIR = Path(os.environ.get("FSLDIR", "/usr/local/fsl"))
CAT12_STANDALONE_DIR = Path("/Users/shlok/cat12_mcr/standalone")
CAT12_SCRIPT = CAT12_STANDALONE_DIR / "cat_standalone.sh"
CAT12_ENIGMA_BATCH = CAT12_STANDALONE_DIR / "cat_standalone_segment_enigma.m"
MCR_PATH = Path("/Users/shlok/cat12_mcr/R2023b")

BET_FRAC = 0.3             # bet on the DWI b0
FA_THR = 0.2               # DWI ROI means use voxels above this FA
FIRST_STRUCTURES = "L_Hipp,R_Hipp,L_Amyg,R_Amyg,L_Thal,R_Thal,L_Caud,R_Caud"
FIRST_LABELS = {10: "L_Thal", 11: "L_Caud", 17: "L_Hipp", 18: "L_Amyg", 49: "R_Thal", 50: "R_Caud", 53: "R_Hipp", 54: "R_Amyg"}
ATROPOS = {1: "csf", 2: "gm", 3: "wm", 4: "deepgm", 5: "brainstem", 6: "cerebellum"}
DKT = dict(zip(
    [2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 34, 35],
    "caudalanteriorcingulate caudalmiddlefrontal cuneus entorhinal fusiform inferiorparietal inferiortemporal "
    "isthmuscingulate lateraloccipital lateralorbitofrontal lingual medialorbitofrontal middletemporal parahippocampal "
    "paracentral parsopercularis parsorbitalis parstriangularis pericalcarine postcentral posteriorcingulate precentral "
    "precuneus rostralanteriorcingulate rostralmiddlefrontal superiorfrontal superiorparietal superiortemporal "
    "supramarginal transversetemporal insula".split()))   # transversetemporal = Heschl's gyrus
SPACE = "MNI152NLin6Asym"  # FSL's MNI space, same space as the Harvard-Oxford and Schaefer (FSLMNI152) atlases
SCHAEFER_N = 100
SERIES_ATLASES = ("hoc", "hos")   # atlases whose time series go into the series CSVs
SERIES_TASKS = None               # None = every task, or a tuple such as ("rest",) to shrink the series CSVs
# task -> events column(s) holding the condition (several columns are joined), default trial_type. Set from the real headers.
COND_COL = {"bart": ["trial_type", "action"], "scap": "Load", "stopsignal": "TrialOutcome",
            "taskswitch": ["Switching", "Congruency"]}
ALFF_BAND, FC_BAND, HIGH_PASS_S = (0.01, 0.08), (0.01, 0.1), 128
FUNC_TASKS = ("rest",)             # tasks processed and kept, the seven task runs are not in the plan
DO_DWI = False                    # DWI step off, white matter is not in the plan
DO_PHYSIO = False                 # physio step off
DO_EVENTS = False                 # task events table, it only served the task runs
KEEP_VBM = True                   # keep CAT12 mwp1 (gzipped), thickness surfaces, XML after parsing
CLEAN_WORK = True                 # delete fMRIPrep outputs, FIRST/FAST/DWI work files after extraction
MOTION = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
FUNC_MODE = "native"              # "native" (FSL mcflirt + ANTsPy, needs no extra binaries), "fmriprep", or "auto"
KK_ITERATIONS = 25                # Kelly-Kapowski iterations (45 in the first draft, 25 matches ds000113 and the report)
DROP_COND = {"bht": ["rest_ons"]}  # baseline conditions left out of the GLM (rest + prep + hold fill the run, collinear with the constant)
CONF_KEEP = MOTION + ["framewise_displacement", "std_dvars", "dvars_pct", "global_signal", "csf", "white_matter"] + \
    [f"a_comp_cor_{i:02d}" for i in range(5)]


# ---------------------------------------------------------------------------
# SHELL / DATALAD
# ---------------------------------------------------------------------------
def sh(cmd, cwd=None):
    if DRY_RUN:
        log.info(f"[DRY RUN] {cmd}")
        return 0
    rc = subprocess.run(cmd, shell=True, cwd=cwd).returncode
    if rc:
        log.warning(f"exit {rc}: {cmd}")
    return rc


def q(p):
    return shlex.quote(str(p))


def fetched(p, min_bytes=10_000):
    try:
        return p.stat().st_size >= min_bytes   # stat follows the annex symlink, dangling means not fetched
    except OSError:
        return False


def dl_get(paths):
    todo = [p for p in paths if not fetched(p)]
    return not todo or sh("datalad get " + " ".join(q(p.relative_to(DS_ROOT)) for p in todo), cwd=DS_ROOT) == 0


def dl_drop(paths):
    """--reckless availability: OpenNeuro S3 remotes often lack version IDs, which makes git-annex refuse a plain drop."""
    todo = [p for p in paths if fetched(p)]
    if todo:
        sh("datalad drop --reckless availability " + " ".join(q(p.relative_to(DS_ROOT)) for p in todo), cwd=DS_ROOT)


def jdump(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d))


def clean(s):
    return re.sub(r"\W+", "_", str(s)).strip("_")


def task_of(p):
    m = re.search(r"task-([A-Za-z0-9]+)", Path(p).name)
    return m.group(1) if m else None


def floats(e):
    return [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", "".join(e.itertext()))] if e is not None else []


# ---------------------------------------------------------------------------
# ATLASES (FSL data dir + nilearn Schaefer), resampled to each run's grid
# ---------------------------------------------------------------------------
def fsl_atlas_labels(xml_path):
    """{image value: name}; label index i in the FSL atlas xml is image value i+1."""
    return {int(i) + 1: n.strip() for i, n in re.findall(r'<label index="(\d+)"[^>]*>([^<]+)</label>', xml_path.read_text())}


def fsl_xml(name):
    """FSL keeps the atlas xml files in data/atlases/, beside the per atlas image folders."""
    for p in (FSLDIR / "data/atlases" / name, FSLDIR / "data/atlases/HarvardOxford" / name, FSLDIR / "data/atlases/JHU" / name):
        if p.exists():
            return p
    raise FileNotFoundError(f"{name} not found under {FSLDIR}/data/atlases")


@functools.lru_cache(maxsize=1)
def atlases():
    """[(prefix, nib image, {value: name})]: hoc Harvard-Oxford cortical lateralized (nilearn), hos subcortical (FSL), sch Schaefer."""
    from nilearn import datasets
    h = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm", symmetric_split=True)
    hm = nib.load(h.maps) if isinstance(h.maps, (str, Path)) else h.maps
    hoc = {i: n for i, n in enumerate(h.labels) if i and n != "Background"}
    hos = {v: n for v, n in fsl_atlas_labels(fsl_xml("HarvardOxford-Subcortical.xml")).items()
           if not re.search(r"White Matter|Cerebral Cortex|Ventricle", n)}
    out = [("hoc", hm, hoc),
           ("hos", nib.load(FSLDIR / "data/atlases/HarvardOxford/HarvardOxford-sub-maxprob-thr25-2mm.nii.gz"), hos)]
    s = datasets.fetch_atlas_schaefer_2018(n_rois=SCHAEFER_N, yeo_networks=7, resolution_mm=2)
    names = [x.decode() if isinstance(x, bytes) else str(x) for x in s["labels"]]
    out.append(("sch", nib.load(s["maps"]), {i + 1: n for i, n in enumerate([n for n in names if n != "Background"])}))
    return out


_GROUPS = {}


def roi_groups(ref):
    """([voxel index array per ROI, F order], ROI column names) for the grid of ref (3D nib image)."""
    key = (ref.shape[:3], tuple(np.round(ref.affine, 2).ravel()))
    if key not in _GROUPS:
        from nilearn.image import resample_to_img
        groups, names = [], []
        for pre, img, labs in atlases():
            lab = np.asarray(resample_to_img(img, ref, interpolation="nearest").dataobj).astype(int).ravel(order="F")
            for v in sorted(labs):
                groups.append(np.flatnonzero(lab == v))
                names.append(f"{pre}_{clean(labs[v])}")
        _GROUPS[key] = (groups, names)
    return _GROUPS[key]


# ---------------------------------------------------------------------------
# TABULAR EXTRACTION (no imaging)
# ---------------------------------------------------------------------------
def extract_phenotype():
    frames, dic = [], []
    for tsv in sorted((DS_ROOT / "phenotype").glob("*.tsv")):
        d = pd.read_csv(tsv, sep="\t")
        if "participant_id" not in d:
            log.warning(f"{tsv.name}: no participant_id column, skipped")
            continue
        if d.participant_id.duplicated().any():   # several rows per participant: join values so nothing is dropped
            d = d.groupby("participant_id").agg(lambda s: "|".join(map(str, s.dropna().unique()))).reset_index()
        d = d.set_index("participant_id").add_prefix(f"{tsv.stem}__")
        frames.append(d)
        jf = tsv.with_suffix(".json")
        meta = json.loads(jf.read_text()) if jf.exists() else {}
        for col in d.columns:
            m = meta.get(col.split("__", 1)[1], {})
            m = m if isinstance(m, dict) else {}
            dic.append({"instrument": tsv.stem, "column": col, "description": m.get("Description"),
                        "units": m.get("Units"), "levels": json.dumps(m["Levels"]) if "Levels" in m else None})
    pd.concat(frames, axis=1, join="outer").rename_axis("participant_id").reset_index().to_csv(
        OUT_DIR / "ds000030_phenotype.csv", index=False)
    pd.DataFrame(dic).to_csv(OUT_DIR / "ds000030_phenotype_dictionary.csv", index=False)
    log.info(f"phenotype: {len(frames)} instruments, {len(dic)} variables")


def extract_events():
    parts = []
    for tsv in sorted(DS_ROOT.glob("sub-*/*/*_events.tsv")):
        d = pd.read_csv(tsv, sep="\t")
        d.insert(0, "source", tsv.parent.name)
        d.insert(0, "task", task_of(tsv))
        d.insert(0, "subject_id", tsv.parts[-3])
        parts.append(d)
    pd.concat(parts, ignore_index=True).to_csv(OUT_DIR / "ds000030_events.csv", index=False)
    log.info(f"events: {len(parts)} files")


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v if not isinstance(v, list) else json.dumps(v)
    return out


def extract_scan_params():
    rows = []
    for j in sorted(DS_ROOT.glob("sub-*/*/*.json")):
        try:
            rows.append({"subject_id": j.parts[-3], "scan": j.stem, **flat(json.loads(j.read_text()))})
        except ValueError as e:
            log.warning(f"{j.name}: unreadable JSON, skipped ({e})")
    pd.DataFrame(rows).to_csv(OUT_DIR / "ds000030_scan_params.csv", index=False)
    log.info(f"scan params: {len(rows)} sidecars")


# ---------------------------------------------------------------------------
# STRUCTURAL
# ---------------------------------------------------------------------------
def labvols(path, labels, pre):
    img = nib.load(path)
    cnt = np.bincount(np.asarray(img.dataobj).astype(int).ravel(), minlength=max(labels) + 1)
    vv = float(np.prod(img.header.get_zooms()[:3]))
    return {f"{pre}_{n}": float(cnt[k] * vv) for k, n in labels.items()}


def ants_step(sub, t1):
    if DRY_RUN:
        return log.info(f"[DRY RUN] ants {sub}")
    import ants, antspynet
    img = ants.image_read(str(t1))
    vv = float(np.prod(img.spacing))
    atr = antspynet.deep_atropos(img, do_preprocessing=True, verbose=False)
    seg, P = atr["segmentation_image"], atr["probability_images"]
    kk = seg.clone()
    kk[kk == 4] = 3   # deep GM folded into WM for Kelly-Kapowski
    thk = ants.kelly_kapowski(s=kk, g=P[2], w=P[3] + P[4], its=KK_ITERATIONS, r=0.025, m=1.5, x=0, verbose=0).numpy()
    sa, ok = seg.numpy().astype(int), thk > 0
    row = {f"ants_vol_{n}": float((sa == k).sum() * vv) for k, n in ATROPOS.items()}
    row.update(ants_thk_mean=float(thk[ok].mean()), ants_thk_median=float(np.median(thk[ok])))
    dkt = antspynet.desikan_killiany_tourville_labeling(img, do_preprocessing=True, verbose=False).numpy().astype(int)
    assert dkt.shape == thk.shape, "DKT labels and thickness are on different grids"
    cnt = np.bincount(dkt.ravel(), minlength=2036)
    tsum = np.bincount(dkt[ok], weights=thk[ok], minlength=2036)
    tn = np.bincount(dkt[ok], minlength=2036)
    for s, n in DKT.items():
        for h, b in (("L", 1000), ("R", 2000)):
            row[f"dkt_vol_{h}_{n}"] = float(cnt[b + s] * vv)
            row[f"dkt_thk_{h}_{n}"] = float(tsum[b + s] / tn[b + s]) if tn[b + s] else np.nan
    for i, n in ((17, "L_hippocampus"), (53, "R_hippocampus"), (18, "L_amygdala"), (54, "R_amygdala")):
        row[f"dkt_vol_{n}"] = float(cnt[i] * vv)
    jdump(OUT_DIR / "feat" / f"{sub}.ants.json", row)


def ensure_anat(sub, t1):
    """T1 brain (antspynet mask), CSF/WM masks and FAST volumes, cached in anat/ for the fsl and native functional steps."""
    a = OUT_DIR / "anat"
    a.mkdir(parents=True, exist_ok=True)
    brain, csf, wm, vj = a / f"{sub}_brain.nii.gz", a / f"{sub}_csf.nii.gz", a / f"{sub}_wm.nii.gz", a / f"{sub}.pve.json"
    if all(p.exists() for p in (brain, csf, wm, vj)):
        return brain, csf, wm, json.loads(vj.read_text())
    import ants, antspynet
    work = OUT_DIR / "work" / sub
    work.mkdir(parents=True, exist_ok=True)
    img = ants.image_read(str(t1))
    mask = ants.threshold_image(antspynet.brain_extraction(img, modality="t1", verbose=False), 0.5, 1.0, 1, 0)
    ants.image_write(img * mask, str(brain))   # FAST must get the skull stripped image
    sh(f"fast -t 1 -n 3 -o {q(work / 'fast')} {q(brain)}")
    pve = [work / f"fast_pve_{i}.nii.gz" for i in range(3)]
    if not all(p.exists() for p in pve):
        return log.warning(f"[{sub}] FAST output incomplete, retries next run")
    vols = {}
    for i, n in enumerate(("csf", "gm", "wm")):
        im = nib.load(pve[i])
        vols[f"fast_vol_{n}"] = float(np.asarray(im.dataobj, dtype=np.float64).sum() * np.prod(im.header.get_zooms()[:3]))
    for p, i, thr in ((csf, 0, 0.9), (wm, 2, 0.95)):
        im = nib.load(pve[i])
        nib.save(nib.Nifti1Image((np.asarray(im.dataobj) > thr).astype(np.uint8), im.affine), p)
    vj.write_text(json.dumps(vols))
    return brain, csf, wm, vols


def fsl_step(sub, t1):
    if DRY_RUN:
        return log.info(f"[DRY RUN] fsl {sub}")
    anat = ensure_anat(sub, t1)
    work = OUT_DIR / "work" / sub
    seg = work / "first_all_fast_firstseg.nii.gz"
    if anat:
        sh(f"run_first_all -i {q(t1)} -o {q(work / 'first')} -s {FIRST_STRUCTURES}")
    if not (anat and seg.exists()):
        return log.warning(f"[{sub}] FIRST/FAST output incomplete, retries next run")
    jdump(OUT_DIR / "feat" / f"{sub}.fsl.json", {**labvols(seg, FIRST_LABELS, "first_vol"), **anat[3]})
    if CLEAN_WORK:
        shutil.rmtree(work, ignore_errors=True)


_CAT12_VERSION_DIR_RE = re.compile(r"^CAT12\.\d", re.IGNORECASE)


def _merge_dir_into(src, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        t = dest / item.name
        if t.exists():
            shutil.rmtree(t) if t.is_dir() else t.unlink()
        shutil.move(str(item), str(t))
    src.rmdir()


def _consolidate_cat12_output(out):
    """CAT12 BIDS-style output lands in a CAT12.x folder; look inside out, beside it and two levels up and merge it in."""
    for base in (out, out.parent, out.parent.parent):
        for d in list(base.iterdir()) if base.exists() else []:
            if not d.is_dir() or d.resolve() == out:
                continue
            try:
                out.relative_to(d)
                continue
            except ValueError:
                pass
            if _CAT12_VERSION_DIR_RE.match(d.name):
                _merge_dir_into(d, out)


def parse_cat12(out):
    row = {}
    xmls = sorted((out / "report").glob("cat_*.xml"))
    if not xmls:
        return row
    root = ET.parse(xmls[0]).getroot()
    # the real data block is the <subjectmeasures> holding vol_abs_CGW, a second one inside <ratings_help> is documentation
    sm = next((e for e in root.iter("subjectmeasures") if e.find("vol_abs_CGW") is not None), None)
    names = {"vol_abs_CGW": ("csf", "gm", "wm", "wmh", "sl"), "vol_rel_CGW": ("csf", "gm", "wm", "wmh", "sl"), "dist_thickness": ("mean", "sd")}
    for tag in ("vol_TIV", "vol_abs_CGW", "vol_rel_CGW", "dist_thickness", "surf_TSA", "dist_gyruswidth", "dist_sulcuswidth"):
        v = floats(sm.find(tag)) if sm is not None else []
        for i, x in enumerate(v):
            row[f"cat12_{tag}" + ("" if len(v) == 1 else f"_{names.get(tag, ())[i] if i < len(names.get(tag, ())) else i}")] = x
    for tag in ("NCR", "ICR", "IQR", "SIQR", "res_RMS"):
        e = next(root.iter(tag), None)
        v = floats(e)
        if v:
            row[f"cat12_{tag}"] = v[0]
    for f in sorted((out / "label").glob("catROI*.xml")):   # best effort: <atlas><names><item/>...<data><Vgm>[..]
        for atlas in ET.parse(f).getroot():
            nm = [("".join(i.itertext())).strip() for i in atlas.findall("names/item")]
            for d in (atlas.find("data") if atlas.find("data") is not None else []):
                v = floats(d)
                if nm and len(v) == len(nm):
                    row.update({f"cat12roi_{atlas.tag}_{d.tag}_{clean(n)}": x for n, x in zip(nm, v)})
    return row


def prune_cat12(out):
    keep = [p for pat in ("mri/mwp1*", "surf/*thickness*", "report/*.xml", "label/*.xml") for p in out.glob(pat)]
    for p in keep:
        if p.suffix == ".nii":
            with open(p, "rb") as a, gzip.open(str(p) + ".gz", "wb") as b:
                shutil.copyfileobj(a, b)
            p.unlink()
    for d in out.iterdir():
        if d.is_dir():
            for p in sorted(d.rglob("*"), reverse=True):
                if p.is_file() and not any(p.name == k.name or p.name == k.name + ".gz" for k in keep):
                    p.unlink()
        elif d.suffix in (".nii", ".gz", ".log") or d.name.endswith(".nii.gz"):
            d.unlink()


def cat12_step(sub, t1):
    out = (OUT_DIR / "cat12" / sub).resolve()
    if DRY_RUN:
        return log.info(f"[DRY RUN] cat12 {sub}")
    out.mkdir(parents=True, exist_ok=True)
    row = parse_cat12(out) if any((out / "report").glob("cat_*.xml")) else {}
    if "cat12_vol_TIV" in row:   # finished earlier, only the JSON is missing: reparse the kept XML
        jdump(OUT_DIR / "feat" / f"{sub}.cat12.json", row)
        return log.info(f"[{sub}] CAT12 outputs found, reparsed without rerunning")
    copy = out / f"{sub}_T1w.nii.gz"
    shutil.copy2(t1, copy)
    rc = sh(f"{q(CAT12_SCRIPT)} -m {q(MCR_PATH)} -b {q(CAT12_ENIGMA_BATCH)} {q(copy)} 2>&1 | tee -a {q(out / (sub + '_cat12.log'))}", cwd=out)
    copy.unlink(missing_ok=True)
    if rc:
        return log.warning(f"[{sub}] CAT12 exited {rc}, retries next run")
    _consolidate_cat12_output(out)
    row = parse_cat12(out)
    if "cat12_vol_TIV" not in row:
        return log.warning(f"[{sub}] CAT12 XML has no TIV, retries next run")
    jdump(OUT_DIR / "feat" / f"{sub}.cat12.json", row)
    if KEEP_VBM:
        prune_cat12(out)
    else:
        shutil.rmtree(out, ignore_errors=True)


# ---------------------------------------------------------------------------
# DWI
# ---------------------------------------------------------------------------
def ecc_motion(path):
    """Displacement of every volume relative to volume 0 from the final eddy_correct affines."""
    blocks = re.findall(r"Final result:\s*\n((?:[^\n]*\n){4})", Path(path).read_text())
    T = np.array([np.loadtxt(io.StringIO(b)) for b in blocks])
    rot = np.degrees(np.arccos(np.clip((np.trace(T[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)))
    d = np.linalg.norm(T[:, :3, 3], axis=1)
    return {"dwi_mean_disp_mm": float(d.mean()), "dwi_max_disp_mm": float(d.max()),
            "dwi_mean_rot_deg": float(rot.mean()), "dwi_max_rot_deg": float(rot.max())}


def roi_stats(lab, valid, maps, names, pre):
    """Per label mean of every map over voxels with valid FA, and the voxel count."""
    n = np.bincount(lab[valid], minlength=max(names) + 1)
    row = {}
    for m, a in maps.items():
        s = np.bincount(lab[valid], weights=a[valid], minlength=max(names) + 1)
        row.update({f"dwi_{pre}_{m}_{clean(nm)}": float(s[v] / n[v]) if n[v] else np.nan for v, nm in names.items()})
    row.update({f"dwi_{pre}_nvox_{clean(nm)}": int(n[v]) for v, nm in names.items()})
    return row


def dwi_step(sub, nii, bval, bvec):
    if DRY_RUN:
        return log.info(f"[DRY RUN] dwi {sub}")
    out = OUT_DIR / "work" / sub / "dwi"
    out.mkdir(parents=True, exist_ok=True)
    o = lambda n: q(out / n)
    sh(f"fslroi {q(nii)} {o('nodif')} 0 1")
    sh(f"bet {o('nodif')} {o('nodif_brain')} -m -f {BET_FRAC}")
    sh(f"eddy_correct {q(nii)} {o('data_eddy')} 0")
    sh(f"dtifit -k {o('data_eddy.nii.gz')} -o {o('dti')} -m {o('nodif_brain_mask.nii.gz')} -r {q(bvec)} -b {q(bval)}")
    if not (out / "dti_FA.nii.gz").exists():
        return log.warning(f"[{sub}] dtifit produced no FA, retries next run")
    import ants
    fa = ants.image_read(str(out / "dti_FA.nii.gz"))
    reg = ants.registration(fixed=fa, moving=ants.image_read(str(FSLDIR / "data/standard/FMRIB58_FA_1mm.nii.gz")),
                            type_of_transform="SyN", verbose=False)   # template to native, so scalar maps are never resampled
    maps = {k: ants.image_read(str(out / f"dti_{k}.nii.gz")).numpy() for k in ("FA", "MD", "L1", "L2", "L3")}
    maps = {"FA": maps["FA"], "MD": maps["MD"], "AD": maps["L1"], "RD": (maps["L2"] + maps["L3"]) / 2}
    valid = maps["FA"] > FA_THR
    row = {f"dwi_global_{k}": float(a[valid].mean()) for k, a in maps.items()}
    row["dwi_n_voxels_fa_gt_thr"] = int(valid.sum())
    bv = np.loadtxt(bval)
    row.update(dwi_n_dirs=int((bv > 50).sum()), dwi_n_b0=int((bv <= 50).sum()), dwi_bmax=float(bv.max()))
    if (out / "data_eddy.ecclog").exists():
        row.update(ecc_motion(out / "data_eddy.ecclog"))
    A = FSLDIR / "data" / "atlases"
    for pre, img, xml in (("jhu", "JHU/JHU-ICBM-labels-1mm", "JHU-labels.xml"), ("tract", "JHU/JHU-ICBM-tracts-maxprob-thr25-1mm", "JHU-tracts.xml")):
        lab = ants.apply_transforms(fixed=fa, moving=ants.image_read(str(A / f"{img}.nii.gz")),
                                    transformlist=reg["fwdtransforms"], interpolator="genericLabel").numpy().astype(int)
        row.update(roi_stats(lab, valid, maps, fsl_atlas_labels(fsl_xml(xml)), pre))
    jdump(OUT_DIR / "feat" / f"{sub}.dwi.json", row)
    if CLEAN_WORK:
        shutil.rmtree(out.parent, ignore_errors=True)


# ---------------------------------------------------------------------------
# FUNCTIONAL
# ---------------------------------------------------------------------------
def fmriprep_cmd(sub):
    out, work = OUT_DIR / "fmriprep", OUT_DIR / "work" / sub / "fmriprep"
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    return (f"fmriprep {q(DS_ROOT)} {q(out)} participant --participant-label {sub.replace('sub-', '')} --fs-no-reconall "
            f"--skip-bids-validation --bids-database-dir {q(OUT_DIR / 'bidsdb')} --nthreads {N_CPUS} --mem-mb {MEM_MB} "
            f"--output-spaces {SPACE}:res-2 -w {q(work)}")


def design_confounds(conf, T):
    cols = [c for c in MOTION + ["csf", "white_matter"] if c in conf]
    t = np.linspace(-1, 1, T)
    return np.c_[np.ones(T), t, t ** 2, conf[cols].fillna(0).to_numpy() if cols else np.zeros((T, 0))]


def alff_rows(Xm, conf, tr, groups, m):
    """Voxelwise ALFF/mALFF/fALFF on detrended, motion/CSF/WM regressed data, ROI means."""
    Y = Xm.T.astype(np.float64)
    D = design_confounds(conf, Y.shape[0])
    Y = Y - D @ np.linalg.lstsq(D, Y, rcond=None)[0]
    F = np.abs(np.fft.rfft(Y, axis=0))
    f = np.fft.rfftfreq(Y.shape[0], tr)
    band = (f >= ALFF_BAND[0]) & (f <= ALFF_BAND[1])
    alff = F[band].sum(0)
    maps = {"alff": alff, "malff": alff / alff.mean(), "falff": alff / np.maximum(F[f > 0].sum(0), 1e-12)}
    out = {}
    for k, v in maps.items():
        vol = np.zeros(m.size)
        vol[m] = v
        out[k] = [vol[g].mean() if len(g) else np.nan for g in groups]
    return out


def run_features(sub, task, data, groups, names, m, conf, tr, pipeline):
    """data (voxels, T) F order, groups = voxel indices per ROI, m = flat brain mask. Writes the run CSV, QC JSON, rest ALFF."""
    T = data.shape[1]
    ts = np.stack([data[g].astype(np.float32).mean(0) if len(g) else np.full(T, np.nan, np.float32) for g in groups], 1)
    Xm = data[m].astype(np.float32)
    conf = conf.assign(dvars_pct=np.r_[np.nan, np.sqrt((np.diff(Xm, axis=1) ** 2).mean(0)) / Xm.mean() * 100])
    if "global_signal" not in conf:
        conf = conf.assign(global_signal=Xm.mean(0))
    df = pd.concat([pd.DataFrame({"volume": np.arange(T), "time_sec": np.arange(T) * tr}),
                    conf[[c for c in CONF_KEEP + [c for c in conf if c.startswith("non_steady_state")] if c in conf]],
                    pd.DataFrame(ts, columns=names)], axis=1)
    sd = Xm.std(1)
    cov = [m[g].mean() if len(g) else 0.0 for g in groups]
    fd = conf["framewise_displacement"].to_numpy() if "framewise_displacement" in conf else np.full(T, np.nan)
    qc = {"subject_id": sub, "task": task, "pipeline": pipeline, "n_vol": T, "tr": tr, "mean_fd": float(np.nanmean(fd)),
          "max_fd": float(np.nanmax(fd)), "pct_fd_gt_0p5": float(np.nanmean(fd > 0.5) * 100),
          "mean_dvars_pct": float(np.nanmean(conf["dvars_pct"])), "tsnr_median": float(np.median(Xm.mean(1)[sd > 0] / sd[sd > 0])),
          "min_roi_coverage": float(min(cov)), "n_roi_empty": int(sum(c == 0 for c in cov))}
    run = OUT_DIR / "runs"
    run.mkdir(parents=True, exist_ok=True)
    df.to_csv(run / f"{sub}_{task}.csv.gz", index=False, float_format="%.5g")
    if task == "rest":
        a = alff_rows(Xm, conf, tr, groups, m)
        pd.DataFrame([{"metric": k, **dict(zip(names, v))} for k, v in a.items()]).to_csv(run / f"{sub}_rest.alff.csv", index=False, float_format="%.5g")
    jdump(run / f"{sub}_{task}.json", qc)


def extract_run(sub, task, bold, conf_tsv, mask, tr):
    img = nib.load(bold)
    data = np.asanyarray(img.dataobj).reshape(-1, img.shape[3], order="F")
    mimg = nib.load(mask)
    groups, names = roi_groups(mimg)
    run_features(sub, task, data, groups, names, np.asarray(mimg.dataobj).ravel(order="F") > 0, pd.read_csv(conf_tsv, sep="\t"), tr, "fmriprep")


def func_native(sub, t1, bolds):
    """No fMRIPrep: mcflirt motion correction, ANTs SyN MNI template to T1 once per subject, rigid T1 to mean BOLD per run.
    Atlases and tissue masks are carried into each run's native BOLD grid, so the time series are never resampled."""
    if DRY_RUN:
        return log.info(f"[DRY RUN] native functional {sub}: {len(bolds)} runs")
    import ants
    anat = ensure_anat(sub, t1)
    if not anat:
        return
    T1b = ants.image_read(str(anat[0]))
    reg1 = ants.registration(fixed=T1b, moving=ants.image_read(str(FSLDIR / "data/standard/MNI152_T1_2mm_brain.nii.gz")),
                             type_of_transform="SyN", verbose=False)
    work = OUT_DIR / "work" / sub / "func"
    work.mkdir(parents=True, exist_ok=True)
    lab_t1 = []
    for pre, img, labs in atlases():
        nib.save(img, work / f"atlas_{pre}.nii.gz")
        lab_t1.append((pre, ants.apply_transforms(fixed=T1b, moving=ants.image_read(str(work / f"atlas_{pre}.nii.gz")),
                                                  transformlist=reg1["fwdtransforms"], interpolator="genericLabel"), labs))
    for b in bolds:
        task = task_of(b)
        if sh(f"mcflirt -in {q(b)} -out {q(work / (task + '_mc'))} -plots"):
            continue
        img = nib.load(work / f"{task}_mc.nii.gz")
        arr = np.asanyarray(img.dataobj)
        T = arr.shape[3]
        mean = work / f"{task}_mean.nii.gz"
        nib.save(nib.Nifti1Image(arr.mean(3, dtype=np.float32), img.affine), mean)
        mean_a = ants.image_read(str(mean))
        reg2 = ants.registration(fixed=T1b, moving=mean_a, type_of_transform="Rigid", verbose=False)
        tob = lambda im, interp="genericLabel": ants.apply_transforms(fixed=mean_a, moving=im, transformlist=reg2["fwdtransforms"],
                                                                      whichtoinvert=[True], interpolator=interp).numpy()   # affine invtransforms is the same file, not inverted
        groups, names = [], []
        for pre, im, labs in lab_t1:
            lab = tob(im).astype(int).ravel(order="F")
            for v in sorted(labs):
                groups.append(np.flatnonzero(lab == v))
                names.append(f"{pre}_{clean(labs[v])}")
        def flat(p):   # binarize in T1 space first, the brain file is an intensity image
            im = ants.image_read(str(p))
            return tob(im.new_image_like((im.numpy() > 0).astype("float32"))).ravel(order="F") > 0
        m, cm, wm = flat(anat[0]), flat(anat[1]), flat(anat[2])
        data = arr.reshape(-1, T, order="F")
        par = np.loadtxt(work / f"{task}_mc.par")   # mcflirt: 3 rotations (rad) then 3 translations (mm)
        fd = np.r_[np.nan, np.abs(np.diff(par[:, 3:], axis=0)).sum(1) + 50 * np.abs(np.diff(par[:, :3], axis=0)).sum(1)]
        conf = pd.DataFrame(np.c_[par[:, 3:], par[:, :3]], columns=MOTION).assign(framewise_displacement=fd)
        conf["csf"] = data[cm].mean(0) if cm.any() else np.nan
        conf["white_matter"] = data[wm].mean(0) if wm.any() else np.nan
        run_features(sub, task, data, groups, names, m, conf, float(img.header.get_zooms()[3]), "native")
    if CLEAN_WORK:
        shutil.rmtree(OUT_DIR / "work" / sub, ignore_errors=True)


def func_step(sub, bolds):
    if sh(fmriprep_cmd(sub)) or DRY_RUN:
        return
    out = OUT_DIR / "fmriprep" / sub / "func"
    for b in bolds:
        task = task_of(b)
        g = lambda pat: next(iter(sorted(out.glob(f"*task-{task}_*{pat}"))), None)
        bold, mask, conf = g(f"space-{SPACE}*desc-preproc_bold.nii.gz"), g(f"space-{SPACE}*desc-brain_mask.nii.gz"), g("desc-confounds_timeseries.tsv")
        if not (bold and mask and conf):
            log.warning(f"[{sub}] {task}: fMRIPrep output incomplete")
            continue
        extract_run(sub, task, bold, conf, mask, float(nib.load(bold).header.get_zooms()[3]))
    if CLEAN_WORK:
        shutil.rmtree(OUT_DIR / "fmriprep" / sub, ignore_errors=True)
        (OUT_DIR / "fmriprep" / f"{sub}.html").unlink(missing_ok=True)
        shutil.rmtree(OUT_DIR / "work" / sub, ignore_errors=True)


# ---------------------------------------------------------------------------
# PHYSIO (rest, bht): summaries, peak times, 2 Hz z scored waveforms
# ---------------------------------------------------------------------------
def physio_run(tsv, jsn):
    meta = json.loads(jsn.read_text())
    fs, t0 = float(meta["SamplingFrequency"]), float(meta.get("StartTime", 0))
    df = pd.read_csv(tsv, sep="\t", header=None, names=meta.get("Columns"))
    k = max(int(round(fs / 2)), 1)
    n = len(df) // k
    ser, summ = {"time_sec": t0 + (np.arange(n) + 0.5) * k / fs}, {"physio_fs": fs, "physio_n_samples": len(df)}
    units = [str(u).upper() for u in meta.get("Units", [])]
    for i, c in enumerate(df.columns):
        x = pd.to_numeric(df[c], errors="coerce").interpolate().bfill().ffill().to_numpy(float)
        mu, sd = x.mean(), x.std()
        z = (x - mu) / sd if sd > 0 else x - mu
        summ.update({f"{c}_mean": float(mu), f"{c}_sd": float(sd), f"{c}_min": float(x.min()), f"{c}_max": float(x.max())})
        ser[str(c)] = z[:n * k].reshape(n, k).mean(1)
        name = str(c).lower()
        rate = i < len(units) and units[i] == "BPM"   # already a heart rate series (cardiac column), no peak detection
        card = not rate and any(s in name for s in ("puls", "ecg", "ppg"))
        resp = any(s in name for s in ("resp", "breath", "belt"))
        if not (card or resp) or sd == 0:
            continue
        if card:
            y = sosfiltfilt(butter(2, 0.5, "high", fs=fs, output="sos"), z)
            pk, _ = find_peaks(y, distance=int(0.4 * fs), prominence=y.std())
        else:
            y = sosfiltfilt(butter(2, 0.7, "low", fs=fs, output="sos"), z)
            pk, _ = find_peaks(y, distance=int(1.5 * fs), prominence=0.5 * y.std())
        times = t0 + pk / fs
        ibi = np.diff(times)
        dur = len(df) / fs
        summ[f"{c}_n_peaks"] = len(pk)
        summ[f"{c}_rate_bpm"] = len(pk) / dur * 60
        if card and len(ibi) > 2:
            good = ibi[(ibi > 0.3) & (ibi < 2)]
            summ.update({f"{c}_bad_ibi_frac": float(1 - len(good) / len(ibi)), f"{c}_hr_mean": float(60 / good.mean()) if len(good) else np.nan,
                         f"{c}_sdnn_ms": float(good.std(ddof=1) * 1000) if len(good) > 1 else np.nan,
                         f"{c}_rmssd_ms": float(np.sqrt(np.mean(np.diff(good) ** 2)) * 1000) if len(good) > 2 else np.nan})
        if resp and len(ibi) > 2:
            summ[f"{c}_ibi_cv"] = float(ibi.std() / ibi.mean())
        summ[f"{c}_peaks_sec"] = " ".join(f"{t:.3f}" for t in times)
    return summ, pd.DataFrame(ser)


def physio_step(sub, tsv):
    task = task_of(tsv)
    jsn = Path(str(tsv).replace(".tsv.gz", ".json"))
    if DRY_RUN:
        return log.info(f"[DRY RUN] physio {sub} {task}")
    summ, ser = physio_run(tsv, jsn)
    d = OUT_DIR / "physio"
    d.mkdir(parents=True, exist_ok=True)
    ser.to_csv(d / f"{sub}_{task}.csv.gz", index=False, float_format="%.4g")
    jdump(d / f"{sub}_{task}.json", {"subject_id": sub, "task": task, **summ})


def func_mode():
    """auto picks fMRIPrep only when everything bare metal fMRIPrep shells out to is present."""
    if FUNC_MODE != "auto":
        return FUNC_MODE
    ok = all(shutil.which(t) for t in ("fmriprep", "antsRegistration", "3dTshift", "mri_convert")) and os.environ.get("FS_LICENSE")
    return "fmriprep" if ok else "native"


# ---------------------------------------------------------------------------
# PER SUBJECT DRIVER
# ---------------------------------------------------------------------------
def feat_done(sub, step):
    return (OUT_DIR / "feat" / f"{sub}.{step}.json").exists()


def process_subject(sub):
    sd = DS_ROOT / sub
    t1 = next(iter(sorted(sd.glob("anat/*_T1w.nii.gz"))), None)
    dwi = next(iter(sorted(sd.glob("dwi/*_dwi.nii.gz"))), None) if DO_DWI else None
    bolds = [b for b in sorted(sd.glob("func/*_bold.nii.gz")) if task_of(b) in FUNC_TASKS]
    phys = sorted(sd.glob("func/*_physio.tsv.gz")) if DO_PHYSIO else []
    if not (t1 or dwi or bolds):
        return log.warning(f"[{sub}] no imaging files")
    steps = {"ants": ants_step, "fsl": fsl_step, "cat12": cat12_step}
    todo = [s for s in steps if t1 and not feat_done(sub, s)]
    pend = [b for b in bolds if not (OUT_DIR / "runs" / f"{sub}_{task_of(b)}.json").exists()] if t1 else []
    if bolds and not t1:
        log.warning(f"[{sub}] BOLD without T1w, fMRIPrep cannot run, no functional features")
    worked = bool(todo or pend)

    if todo or pend:
        if dl_get([t1]):
            for s in todo:
                steps[s](sub, t1)
            if pend:
                if dl_get(bolds):
                    func_step(sub, pend) if func_mode() == "fmriprep" else func_native(sub, t1, pend)
                else:
                    log.warning(f"[{sub}] BOLD fetch failed")
                dl_drop(bolds)
        else:
            log.warning(f"[{sub}] T1w fetch failed")
        dl_drop([t1])
    if dwi and not feat_done(sub, "dwi"):
        worked = True
        bval, bvec = dwi.with_name(dwi.name.replace(".nii.gz", ".bval")), dwi.with_name(dwi.name.replace(".nii.gz", ".bvec"))
        if dl_get([dwi]):
            dwi_step(sub, dwi, bval, bvec)
        dl_drop([dwi])
    for p in phys:
        if not (OUT_DIR / "physio" / f"{sub}_{task_of(p)}.json").exists():
            worked = True
            if dl_get([p]):
                physio_step(sub, p)
            dl_drop([p])
    return worked


# ---------------------------------------------------------------------------
# ASSEMBLY
# ---------------------------------------------------------------------------
def clean_ts(Y, conf, tr):
    D = design_confounds(conf, len(Y))
    Y = Y - D @ np.linalg.lstsq(D, Y, rcond=None)[0]
    return sosfiltfilt(butter(2, FC_BAND, btype="band", fs=1 / tr, output="sos"), Y, axis=0)


def glm(df, ev, tr, roi_cols, cond, task):
    from nilearn.glm.first_level import make_first_level_design_matrix
    c = ev[cond]
    ev = ev.assign(trial_type=functools.reduce(lambda a, b: a + "_" + b, [c[k].astype(str) for k in c]).where(c.notna().all(axis=1)))
    ev = ev.dropna(subset=["onset", "duration", "trial_type"])[["onset", "duration", "trial_type"]].drop_duplicates()   # identical rows would be summed by nilearn
    ev = ev[~ev.trial_type.isin(DROP_COND.get(task, []))]
    nuis = [c for c in MOTION + ["csf", "white_matter"] if c in df]
    X = make_first_level_design_matrix(np.arange(len(df)) * tr, ev, hrf_model="spm", drift_model="cosine", high_pass=1 / HIGH_PASS_S,
                                       add_regs=df[nuis].fillna(0).to_numpy(), add_reg_names=nuis)
    A, Y = X.to_numpy(), df[roi_cols].to_numpy(float)
    B = np.linalg.pinv(A) @ Y
    dof = len(df) - np.linalg.matrix_rank(A)
    rows = [{"term": c, "n_events": int((ev.trial_type == c).sum()), **dict(zip(roi_cols, B[X.columns.get_loc(c)]))}
            for c in sorted(ev.trial_type.unique()) if c in X.columns]
    rows.append({"term": "resid_sd", "n_events": np.nan, **dict(zip(roi_cols, np.sqrt(((Y - A @ B) ** 2).sum(0) / dof)))})
    return rows


def assemble():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for f in OUT_DIR.glob("ds000030_func_series_*.csv"):
        f.unlink()
    extract_phenotype(), extract_scan_params()
    if DO_EVENTS:
        extract_events()

    rows = {}
    for f in sorted((OUT_DIR / "feat").glob("*.json")):
        rows.setdefault(f.name.split(".")[0], {}).update(json.loads(f.read_text()))
    feat = pd.DataFrame.from_dict(rows, orient="index").rename_axis("participant_id").reset_index()

    qc, fc, betas, alff = [], [], [], []
    for j in sorted((OUT_DIR / "runs").glob("*.json")):
        q_ = json.loads(j.read_text())
        sub, task = q_["subject_id"], q_["task"]
        if task not in FUNC_TASKS:
            continue
        qc.append(q_)
        df = pd.read_csv(OUT_DIR / "runs" / f"{sub}_{task}.csv.gz")
        roi = [c for c in df if c.startswith(("hoc_", "hos_", "sch_"))]
        if SERIES_TASKS is None or task in SERIES_TASKS:
            cols = [c for c in df if not c.startswith(("hoc_", "hos_", "sch_")) or c.startswith(tuple(p + "_" for p in SERIES_ATLASES))]
            p = OUT_DIR / f"ds000030_func_series_{task}.csv"
            df[cols].assign(subject_id=sub).to_csv(p, mode="a", header=not p.exists(), index=False, float_format="%.5g")
        tr = q_["tr"]
        ev_p = DS_ROOT / sub / "func" / f"{sub}_task-{task}_events.tsv"
        if ev_p.exists():   # the BIDS validator flags runs whose last event is after the scan or before half of it
            last, dur = float(pd.read_csv(ev_p, sep="\t").onset.max()), q_["n_vol"] * tr
            q_.update(run_sec=dur, last_event_onset=last, events_after_run=bool(last > dur), events_before_half=bool(last < dur / 2))
        if task == "rest":
            Yc = clean_ts(df[roi].to_numpy(float), df, tr)
            Z = np.arctanh(np.clip(np.corrcoef(Yc.T), -0.999999, 0.999999))
            r = {"subject_id": sub}
            for grp in (("hoc_", "hos_"), ("sch_",)):
                idx = [i for i, c in enumerate(roi) if c.startswith(grp)]
                a, b = np.triu_indices(len(idx), 1)
                r.update({f"fc_{roi[idx[i]]}__{roi[idx[k]]}": Z[idx[i], idx[k]] for i, k in zip(a, b)})
            fc.append(r)
            af = OUT_DIR / "runs" / f"{sub}_rest.alff.csv"
            if af.exists():
                alff.append(pd.read_csv(af).assign(subject_id=sub))
        if ev_p.exists():
            ev = pd.read_csv(ev_p, sep="\t")
            cond = COND_COL.get(task, "trial_type")
            cond = [cond] if isinstance(cond, str) else list(cond)
            if all(c in ev for c in cond):
                betas += [{"subject_id": sub, "task": task, **r_} for r_ in glm(df, ev, tr, roi, cond, task)]
            else:
                log.warning(f"{sub} {task}: missing {cond} in events ({list(ev.columns)}), GLM skipped, set COND_COL")
    qcd = pd.DataFrame(qc)
    qcd.to_csv(OUT_DIR / "ds000030_func_qc.csv", index=False)
    if fc:
        pd.DataFrame(fc).to_csv(OUT_DIR / "ds000030_rest_fc.csv", index=False, float_format="%.4g")
    if alff:
        pd.concat(alff).to_csv(OUT_DIR / "ds000030_rest_alff.csv", index=False)
    if betas:
        pd.DataFrame(betas).to_csv(OUT_DIR / "ds000030_glm_betas.csv", index=False, float_format="%.5g")

    roi_cols = [c for c in feat if c.startswith("cat12roi_")]
    if roi_cols:
        feat[["participant_id"] + roi_cols].to_csv(OUT_DIR / "ds000030_cat12_roi.csv", index=False)
    main = pd.read_csv(DS_ROOT / "participants.tsv", sep="\t").merge(feat.drop(columns=roi_cols), on="participant_id", how="left")
    if len(qcd):
        piv = qcd.pivot(index="subject_id", columns="task", values=["mean_fd", "tsnr_median", "n_vol"])
        piv.columns = [f"{t}_{v}" for v, t in piv.columns]
        main = main.merge(piv, left_on="participant_id", right_index=True, how="left")
    main.to_csv(OUT_DIR / "ds000030_feature_matrix.csv", index=False)

    ph = [json.loads(f.read_text()) for f in sorted((OUT_DIR / "physio").glob("*.json"))]
    if ph:
        pd.DataFrame(ph).to_csv(OUT_DIR / "ds000030_physio_summary.csv", index=False, float_format="%.5g")
        pd.concat([pd.read_csv(f).assign(subject_id=f.name.split("_")[0], task=f.name.split("_")[1].split(".")[0])
                   for f in sorted((OUT_DIR / "physio").glob("*.csv.gz"))]).to_csv(OUT_DIR / "ds000030_physio_series.csv", index=False, float_format="%.4g")
    try:
        d = [{"atlas": p, "value": v, "name": n, "column": f"{p}_{clean(n)}"} for p, _, labs in atlases() for v, n in labs.items()]
        d += [{"atlas": "dkt", "value": s, "name": n} for s, n in DKT.items()]
        pd.DataFrame(d).to_csv(OUT_DIR / "ds000030_roi_dictionary.csv", index=False)
    except Exception as e:
        log.warning(f"roi dictionary skipped: {e}")
    log.info(f"assembled: {len(main)} participants, {len(qcd)} runs, {len(ph)} physio runs")


# ---------------------------------------------------------------------------
# VERIFY / INSPECT
# ---------------------------------------------------------------------------
def verify():
    part = pd.read_csv(DS_ROOT / "participants.tsv", sep="\t")
    log.info(f"participants.tsv rows {len(part)} (expected {EXPECTED_N}), subject folders {len(list(DS_ROOT.glob('sub-*')))}")
    has = lambda col: set(part.participant_id[part[col].notna()])
    done = lambda step: {p.name.split(".")[0] for p in (OUT_DIR / "feat").glob(f"*.{step}.json")}
    for step, col in (("ants", "T1w"), ("fsl", "T1w"), ("cat12", "T1w")):
        log.info(f"{step}: {len(done(step))} done of {len(has(col))} participants with {col}; missing {sorted(has(col) - done(step))[:8]}")
    qc = pd.DataFrame([json.loads(j.read_text()) for j in (OUT_DIR / "runs").glob("*.json")])   # per run QC json, no assemble needed
    if qc.empty:
        qc = pd.DataFrame(columns=["task", "subject_id"])
    for t in FUNC_TASKS:
        need = has(t) & has("T1w")
        got = set(qc.subject_id[qc.task == t])
        log.info(f"func {t}: {len(got)} runs extracted of {len(need)} expected (participants with the task and a T1w); missing {sorted(need - got)[:6]}")
    if "pipeline" in qc:
        log.info(f"functional pipeline per run: {qc.pipeline.value_counts().to_dict()} (should be a single value)")
    log.info(f"BOLD without T1w, no functional features possible: {sorted(set(part.participant_id[part.T1w.isna()]))}")
    log.info(f"physio: {len(list((OUT_DIR / 'physio').glob('*.json')))} runs of {len(list(DS_ROOT.glob('sub-*/func/*_physio.json')))} in the tree")
    f = OUT_DIR / "ds000030_feature_matrix.csv"
    if f.exists():
        m = pd.read_csv(f)
        nn = m.isna().sum()
        log.info(f"feature matrix {m.shape}, columns with nulls: {int((nn > 0).sum())}; worst: {nn.sort_values(ascending=False).head(6).to_dict()}")
    for p in sorted(OUT_DIR.glob("ds000030_*.csv")):
        log.info(f"{p.name}: {p.stat().st_size / 1e6:.1f} MB")


def inspect():
    """Print what the real files look like (columns, headers, tools). No processing."""
    global DRY_RUN
    p = pd.read_csv(DS_ROOT / "participants.tsv", sep="\t")
    log.info(f"participants.tsv columns: {list(p.columns)}\n{p.head(3).to_string()}")
    if "diagnosis" in p:
        log.info(f"diagnosis counts: {p.diagnosis.value_counts().to_dict()}")
    log.info(f"phenotype files: {len(list((DS_ROOT / 'phenotype').glob('*.tsv')))}")
    seen = set()
    for tsv in sorted(DS_ROOT.glob("sub-*/*/*_events.tsv")):
        k = (tsv.parent.name, task_of(tsv))
        if k not in seen:
            seen.add(k)
            log.info(f"events {k}: {pd.read_csv(tsv, sep=chr(9), nrows=3).to_string()}")
    j = next(DS_ROOT.glob("sub-*/func/*task-rest_bold.json"))
    log.info(f"{j.name} keys: {sorted(json.loads(j.read_text()))}")
    for t in ("rest", "bht"):
        pj = next(DS_ROOT.glob(f"sub-*/func/*task-{t}_physio.json"))
        tsv = Path(str(pj).replace(".json", ".tsv.gz"))
        DRY_RUN = False
        dl_get([tsv])
        log.info(f"physio {t} json: {pj.read_text()}")
        log.info(f"physio {t} head:\n{pd.read_csv(tsv, sep=chr(9), header=None, nrows=4).to_string()}")
        dl_drop([tsv])
    log.info(f"python: {sys.executable}")
    log.info(f"FS_LICENSE={os.environ.get('FS_LICENSE')}, functional pipeline resolves to: {func_mode()}")
    for tool in ("antsRegistration", "3dTshift", "mri_convert", "mcflirt", "fmriprep", "run_first_all", "fast", "bet", "eddy_correct", "dtifit", "datalad"):
        log.info(f"{tool}: {shutil.which(tool)}")
    for path in (CAT12_SCRIPT, CAT12_ENIGMA_BATCH, MCR_PATH, FSLDIR / "data/atlases/HarvardOxford", FSLDIR / "data/atlases/JHU",
                 FSLDIR / "data/standard/FMRIB58_FA_1mm.nii.gz"):
        log.info(f"{path}: {'ok' if path.exists() else 'MISSING'}")
    for mod in ("ants", "antspynet", "nilearn", "nibabel"):
        try:
            __import__(mod)
            log.info(f"{mod}: importable")
        except ImportError:
            log.warning(f"{mod}: NOT importable")


def ensure_env():
    """ANTsPy/antspynet live in a specific interpreter (the one that ran xtoasis2.py). Find it and restart with it."""
    probe = "import ants, antspynet, nibabel, pandas, scipy, nilearn"
    good = lambda py: subprocess.run([str(py), "-c", probe], capture_output=True).returncode == 0
    if os.environ.get("XT_REEXEC") or good(sys.executable):
        return
    home = Path.home()
    cands = [shutil.which(f"python3.{v}") for v in range(9, 15)]
    cands += sorted(map(str, [*Path("/Library/Frameworks/Python.framework/Versions").glob("*/bin/python3"),
                              *Path("/opt/homebrew/bin").glob("python3.*"), *Path("/usr/local/bin").glob("python3.*"),
                              *home.glob("*/bin/python3"), *home.glob("*/*/bin/python3"), *home.glob("*/*/*/bin/python3"),
                              *Path("..").glob("*/bin/python3"), *Path("../..").glob("*/*/bin/python3")]))
    for py in dict.fromkeys(c for c in cands if c and Path(c).exists() and "/Library/Python" not in c):
        if good(py):
            log.info(f"{sys.executable} lacks ANTs, restarting with {py}")
            os.environ.update(XT_REEXEC="1", PATH=str(Path(py).parent) + os.pathsep + os.environ["PATH"])
            os.execv(py, [py, *sys.argv])
    sys.exit("no Python with ants, antspynet, nibabel, pandas, scipy and nilearn found: activate the environment that ran "
             "xtoasis2.py (or pip install antspyx antspynet nilearn there) and rerun")


def preflight():
    """Fail in seconds, not after a 15 minute CAT12 run: every FSL file, tool and atlas the pipeline will touch."""
    A = FSLDIR / "data/atlases"
    need = [A / "HarvardOxford/HarvardOxford-sub-maxprob-thr25-2mm.nii.gz",
            A / "JHU/JHU-ICBM-labels-1mm.nii.gz", A / "JHU/JHU-ICBM-tracts-maxprob-thr25-1mm.nii.gz",
            FSLDIR / "data/standard/FMRIB58_FA_1mm.nii.gz", FSLDIR / "data/standard/MNI152_T1_2mm_brain.nii.gz"]
    bad = [str(p) for p in need if not p.exists()]
    for x in ("HarvardOxford-Subcortical.xml", "JHU-labels.xml", "JHU-tracts.xml"):
        try:
            fsl_xml(x)
        except FileNotFoundError as e:
            bad.append(str(e))
    bad += [f"{t} not on PATH" for t in ("run_first_all", "fast", "fslroi", "bet", "eddy_correct", "dtifit", "mcflirt", "datalad") if not shutil.which(t)]
    bad += [str(p) for p in (CAT12_SCRIPT, CAT12_ENIGMA_BATCH, MCR_PATH) if not p.exists()]
    if bad:
        sys.exit("preflight failed:\n  " + "\n  ".join(bad))
    names = [len(atlases()[i][2]) for i in range(3)]   # also downloads Schaefer once
    log.info(f"preflight ok, ROIs per atlas hoc/hos/sch: {names}")


def main():
    args = sys.argv[1:]
    lim = next((int(a[1:]) for a in args if re.fullmatch(r"-\d+", a)), None)   # -5 = process 5 unfinished subjects, then stop
    args = [a for a in args if not re.fullmatch(r"-\d+", a)]
    mode = args[0] if args else "run"
    stopped = False
    if mode == "run":
        preflight()
    if mode == "run" and not DRY_RUN:
        ensure_env()
    if mode == "inspect":
        return inspect()
    if mode == "verify":
        return verify()
    if mode == "run":
        log.info(f"functional pipeline: {func_mode()}")
        n = 0
        for d in sorted(DS_ROOT.glob("sub-*")):
            if d.is_dir():
                t0 = time.time()
                if process_subject(d.name):
                    n += 1
                    log.info(f"[{d.name}] {(time.time() - t0) / 60:.1f} min ({n}{f'/{lim}' if lim else ''} this run)")
                    if lim and n >= lim:
                        stopped = True
                        log.info(f"stopped after {n} subjects. Run again for more, `assemble` once all 272 are done.")
                        break
    if mode == "assemble" or (not DRY_RUN and not stopped):
        assemble()
    elif DRY_RUN:
        log.info("DRY_RUN=True: set it to False after reading the commands above")


if __name__ == "__main__":
    main()
