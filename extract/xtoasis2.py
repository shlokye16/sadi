"""
xtoasis2.py, OASIS-2 (longitudinal) structural extraction pipeline

Role: trajectory and degeneration argument, 150 subjects, 373 sessions (OAS2_XXXX_MRY). Labels come from the CDR column
(0 Control, 0.5 MCI, 1 and above AD), never from Group or the folder name. Converters (Group == Converted) are flagged.
Every visit is kept, a baseline flag marks visit 1, MR Delay and Hand are carried, SES is not imputed.

Design (why memory stays flat)
  A small controller (this script without --unit) only starts work, watches memory and writes the final tables. Every unit of
  work runs as its own short lived process: one session step. When a unit ends, its memory returns to the operating system, so
  nothing accumulates over a multi day run, and a unit that fails or is stopped never takes the controller down. The controller
  sums the unique memory of the unit and everything it started (FSL, CAT12, ANTs, TensorFlow) every two seconds. A unit above its
  limit, or a machine with less than MIN_AVAILABLE_GB free, is killed, logged with the heaviest process, and the run goes on with
  the next unit (three failures in a row stop the run). Nothing is skipped or reduced to save memory, every step still runs.
  Visit 1 sessions go first, so a partial run already gives a baseline set.

Raw download (the original OASIS-2 files, nothing else is needed)
  Unpack the download into ../data/oasis/oasis2 so that it holds OAS2_RAW_PART1, OAS2_RAW_PART2 and the demographics xlsx
  (oasis_longitudinal_demographics-....xlsx). The conv stage turns every .hdr/.img pair into a gzip NIfTI, bit for bit (voxel values,
  affine, data type and scaling are kept, each file is read back and compared), copies the other files through unchanged and writes the
  converted session next to the originals as ../data/oasis/oasis2/OAS2_XXXX_MRY. A session is written to a .partial folder and renamed
  only when everything was verified. Only then is the original session folder deleted (set KEEP_ORIGINAL = True to keep it), and the
  OAS2_RAW_PART folders are removed when they are empty. A stopped run never leaves a half converted session and never deletes an
  original that was not verified, so the same command can be run again. If the folder already holds converted sessions only, the stage does
  nothing. Needs only nibabel and numpy, no FSL.

Units, per session
  conv    (first, once) lossless conversion of the raw Analyze files, see above
  struct  average the mpr-N acquisitions, CAT12 first (surface and thickness at 1 mm,
          falling back to volume only): TIV, CSF/GM/WM volumes, surface thickness, quality ratings, atlas ROI volumes (neuromorphometrics
          with transverse temporal gyrus, planum temporale, hippocampus, parahippocampal gyrus, amygdala). No VBM maps or surfaces are kept,
          the values are read from the CAT12 XML into the feat json and only the XML reports stay on disk), then BET and FAST (brain only input)
          and FIRST (whole head T1). The BET mask must have a volume within BET_RATIO of the CAT12 TIV, else BET -B and BET on a robustfov crop
          are tried (bet_mode column). FIRST volumes are compared with the CAT12 volume of the same structure (FIRST_RATIO). A fit outside the
          band gets a second route, a rigid MNI alignment of the BET brain (first_route rigid), and the better of the two is kept. A session
          with an fsl json from before these checks is redone when its FIRST fit is outside the band or its BET brain is over BET_RATIO of
          the TIV. When only the BET mask is too large, FAST is redone and the FIRST volumes already in the json are kept.
  ant1    deep_atropos tissue classes and Kelly-Kapowski thickness (25 iterations), TensorFlow
  ant2    DKT regional volumes and thickness (31 cortical regions per hemisphere, transversetemporal is Heschl's gyrus), TensorFlow,
          separate process from ant1

Outputs (../processed/oasis2)
  feat/<mri_id>.<step>.json     results per step
  cat12/<mri_id>/cat12/         CAT12 XML reports (report/ and label/) and the CAT12 log
  oasis2_feature_matrix.csv     all sessions, written by assemble
  oasis2_cat12_roi.csv          CAT12 atlas ROI values, one row per session
  ../data/oasis/oasis2/oasis2_manifest.csv

Usage (each stage skips what is done, so any stage can be repeated, and a run with no word checks that everything exists)
  python3 xtoasis2.py convert     only the conversion of the original download (no FSL needed)
  python3 xtoasis2.py noant       conv (when the original download is present) and struct units
  python3 xtoasis2.py ant         ant1 and ant2 units (TensorFlow, limit ANT_LIMIT_GB, close other apps first)
  python3 xtoasis2.py             conv, struct, ant in that order, then the tables
  python3 xtoasis2.py check      recompute values with separate code and compare (about 45 min: two sessions through FSL again, one through ANTs again)
  python3 xtoasis2.py check quick   the same without the reruns (about 1 min)
  python3 xtoasis2.py assemble | prune   (prune applies the XML only keep rule to CAT12 folders that already exist)
  Add -N to stop each stage after N units (-150 is about Visit 1 for the ant stage, which is 2 units per session).
"""

import hashlib
import gzip
import json
import logging
import os
import re
import shlex
import shutil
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
BUILD = "2026-12-27 BET size check against the CAT12 TIV with BET retry modes, FIRST on the whole head with a rigid MNI retry and a CAT12 ratio QC, check mode"
MAX_CORES = 4   # most cores any library in a unit may use
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[_k] = str(MAX_CORES)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("FSLSUB_PARALLEL", "2")   # run_first_all starts its structures in parallel through the fsl_sub shell plugin, two at a time keeps memory down

RAW_DIR = Path("../data/oasis/oasis2")   # converted sessions OAS2_XXXX_MRY/mpr-N.nii.gz and the demographics xlsx
SOURCE_DIR = RAW_DIR   # the original download (OAS2_RAW_PART1, OAS2_RAW_PART2) sits in the same folder and is replaced by the converted sessions
KEEP_ORIGINAL = False   # True keeps the original session folders after a verified conversion
META_DIR = Path("../data/oasis/oasis2")
OUT_DIR = Path("../processed/oasis/oasis2")
CONV_DIR, CONV_LEVEL = OUT_DIR / "convert", 6   # one json per converted session, gzip level (lossless at every level)
FEAT_DIR, CAT_DIR, SCRATCH, ANT_TMP = OUT_DIR / "feat", OUT_DIR / "cat12", OUT_DIR / "scratch", OUT_DIR / "ants_tmp"
MANIFEST = META_DIR / "oasis2_manifest.csv"
CAT12_STANDALONE_DIR = Path("/Users/shlok/cat12_mcr/standalone")
CAT12_SCRIPT = CAT12_STANDALONE_DIR / "cat_standalone.sh"
CAT12_ENIGMA_BATCH = CAT12_STANDALONE_DIR / "cat_standalone_segment_enigma.m"
MCR_PATH = Path("/Users/shlok/cat12_mcr/R2023b")
STRUCT_LIMIT_GB, ANT_LIMIT_GB, MIN_AVAILABLE_GB, MAX_FAILS_IN_A_ROW = 7.0, 10.0, 0.8, 3
UNIT_LIMIT = {"conv": 3.0, "struct": STRUCT_LIMIT_GB, "ant1": ANT_LIMIT_GB, "ant2": ANT_LIMIT_GB}
BET_RATIO = (0.7, 1.15)   # BET brain volume over CAT12 TIV, a mask above the upper bound kept skull or neck (25% of the sessions of the first run, it broke FAST)
FIRST_RATIO = {"Hipp": ("Hippocampus", 0.6, 2.0), "Thal": ("Thalamus_Proper", 0.6, 2.0), "Caud": ("Caudate", 0.6, 2.0), "Amyg": ("Amygdala", 0.4, 2.5)}   # FIRST volume over the CAT12 grey matter volume of the same structure
MIN_BYTES, KK_ITERATIONS, BET_FRAC = 500_000, 25, 0.5
FIRST_STRUCTURES = "L_Hipp,R_Hipp,L_Amyg,R_Amyg,L_Thal,R_Thal,L_Caud,R_Caud"
FIRST_LABELS = {10: "L_Thal", 11: "L_Caud", 17: "L_Hipp", 18: "L_Amyg", 49: "R_Thal", 50: "R_Caud", 53: "R_Hipp", 54: "R_Amyg"}
CAT12_PBTRES = 1.0   # mm, internal resolution of the thickness estimation (the 0.5 mm default died at 6 GB in the ds000113 test)
CAT12_MODES = [("surface_pbt1mm", f"matlabbatch{{1}}.spm.tools.cat.estwrite.extopts.surface.pbtres = {CAT12_PBTRES};"),
               ("volume_only", "matlabbatch{1}.spm.tools.cat.estwrite.output.surface = 0;")]
ATROPOS = {1: "csf", 2: "gm", 3: "wm", 4: "deepgm", 5: "brainstem", 6: "cerebellum"}
DKT = dict(zip(
    [2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 34, 35],
    "caudalanteriorcingulate caudalmiddlefrontal cuneus entorhinal fusiform inferiorparietal inferiortemporal "
    "isthmuscingulate lateraloccipital lateralorbitofrontal lingual medialorbitofrontal middletemporal parahippocampal "
    "paracentral parsopercularis parsorbitalis parstriangularis pericalcarine postcentral posteriorcingulate precentral "
    "precuneus rostralanteriorcingulate rostralmiddlefrontal superiorfrontal superiorparietal superiortemporal "
    "supramarginal transversetemporal insula".split()))
SUBCORT = {17: "L_hippocampus", 53: "R_hippocampus", 18: "L_amygdala", 54: "R_amygdala"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("xtoasis2")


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


# ---------------------------------------------------------------------------
# SMALL HELPERS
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


def feat(mid, step):
    return FEAT_DIR / f"{mid}.{step}.json"


def clean(s):
    return re.sub(r"\W+", "_", str(s)).strip("_")


def floats(e):
    return [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", "".join(e.itertext()))] if e is not None else []


def cdr_to_label(cdr):
    return "Control" if cdr == 0 else "MCI" if cdr == 0.5 else "AD"


def build_manifest():
    """Demographics joined with what is on disk, visit 1 first."""
    need("pd")
    xl = sorted(META_DIR.glob("oasis_longitudinal_demographics*.xlsx"))
    if not xl:
        raise FileNotFoundError(f"no oasis_longitudinal_demographics*.xlsx in {META_DIR}")
    df = pd.read_excel(str(xl[0]))
    df.columns = df.columns.str.strip()
    rows, missing = [], []
    for _, r in df.iterrows():
        mid = str(r["MRI ID"]).strip()
        d = RAW_DIR / mid
        n = [f for f in d.glob("mpr-*.nii.gz") if f.stat().st_size >= MIN_BYTES] if d.exists() else []
        if not n:
            missing.append(mid)
            continue
        rows.append({"mri_id": mid, "subject_id": str(r["Subject ID"]).strip(), "visit": int(r["Visit"]),
                     "mr_delay_days": r.get("MR Delay"), "group": str(r["Group"]).strip(),
                     "is_converter": str(r["Group"]).strip() == "Converted", "cdr": r["CDR"], "label": cdr_to_label(r["CDR"]),
                     "age": r["Age"], "sex": str(r["M/F"]).strip(), "hand": r.get("Hand"), "educ": r.get("EDUC"),
                     "ses": r["SES"], "ses_missing": bool(pd.isna(r["SES"])), "mmse": r["MMSE"],
                     "mmse_missing": bool(pd.isna(r["MMSE"])), "etiv": r["eTIV"], "nwbv": r["nWBV"], "asf": r["ASF"],
                     "n_acquisitions": len(n), "raw_path": str(d)})
    m = pd.DataFrame(rows).sort_values(["visit", "subject_id"]).reset_index(drop=True)
    m.to_csv(MANIFEST, index=False)
    log.info(f"Manifest: {len(m)} sessions on disk, {len(missing)} missing {missing[:5]}, labels {m.label.value_counts().to_dict()}, "
             f"converter sessions {int(m.is_converter.sum())}, visits {m.visit.value_counts().sort_index().to_dict()}")
    return m


def average_acquisitions(raw_dir, out):
    """Average every real mpr-N.nii.gz (repeated acquisitions of one session), one volume in memory at a time."""
    need("np", "nib")
    files = [f for f in sorted(raw_dir.glob("mpr-*.nii.gz")) if f.stat().st_size >= MIN_BYTES]
    if not files:
        raise FileNotFoundError(f"no valid mpr-*.nii.gz in {raw_dir}")
    acc, aff = None, None
    for f in files:
        img = nib.load(str(f))
        a = np.squeeze(img.get_fdata(dtype=np.float32))   # some volumes load as (X, Y, Z, 1)
        if a.ndim != 3:
            raise ValueError(f"unexpected shape {a.shape} in {f.name}")
        acc = a if acc is None else acc + a
        aff = img.affine if aff is None else aff
        del a
    out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(acc / len(files), aff), str(out))


def session_t1(mid, sc):
    """The averaged T1 of one session in a scratch folder."""
    need("pd")
    row = pd.read_csv(MANIFEST).set_index("mri_id").loc[mid]
    t1 = sc / f"{mid}_T1w.nii.gz"
    average_acquisitions(Path(row.raw_path), t1)
    return t1


# ---------------------------------------------------------------------------
# UNIT: conv (lossless Analyze .hdr/.img to .nii.gz, one session)
# ---------------------------------------------------------------------------
SESSION_RE = re.compile(r"OAS2_\d{4}_MR\d+")


def source_sessions():
    """{session id: folder} of the original download, found one level below the OAS2_RAW_PART folders."""
    if not SOURCE_DIR.exists():
        return {}
    return {d.name: d for part in sorted(SOURCE_DIR.glob("OAS2_RAW*")) if part.is_dir() for d in sorted(part.iterdir())
            if d.is_dir() and SESSION_RE.fullmatch(d.name)}


def conv_done(mid):
    return (RAW_DIR / mid).is_dir()   # the folder appears only by rename after a verified conversion


def convert_pair(hdr, out):
    """Same voxel values, affine, data type and scaling, only gzip compressed. Raw on disk values are written (no rescaling)."""
    nib.openers.Opener.default_compresslevel = CONV_LEVEL
    img = nib.load(str(hdr))
    try:
        raw = img.dataobj.get_unscaled()
    except AttributeError:
        raw = np.asanyarray(img.dataobj)
    new = nib.Nifti1Image(raw, img.affine, img.header)
    new.header.set_data_dtype(img.get_data_dtype())
    try:
        slope, inter = img.header.get_slope_inter()
        if slope is not None:
            new.header.set_slope_inter(slope, inter)
    except Exception:
        pass
    out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(new, str(out))
    return img, raw


def verify_pair(hdr, out):
    """Both files read again from disk, physical values compared (a trailing singleton dimension is ignored, the affine is compared
    to a thousandth of a millimetre)."""
    a = np.squeeze(np.asarray(nib.load(str(hdr)).get_fdata(dtype=np.float64)))
    r = nib.load(str(out))
    b = np.squeeze(np.asarray(r.get_fdata(dtype=np.float64)))
    return (a.shape == b.shape and np.allclose(a, b, rtol=1e-6, atol=1e-6)
            and np.allclose(np.asarray(r.affine), np.asarray(nib.load(str(hdr)).affine), rtol=1e-3, atol=1e-3))


def target_nii_name(name):
    for suf in (".nifti.hdr", ".hdr"):
        if name.endswith(suf):
            return name[:-len(suf)] + ".nii.gz"
    return name


def unit_conv(mid):
    need("np", "nib")
    src = source_sessions().get(mid)
    if src is None:
        raise RuntimeError(f"{mid} not found under {SOURCE_DIR}")
    tmp, final = RAW_DIR / f"{mid}.partial", RAW_DIR / mid
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    entry = {"session": mid, "converted": [], "copied": []}
    try:
        files = [p for p in src.rglob("*") if p.is_file()]
        for f in files:
            parts = f.relative_to(src).parts
            rel = Path(*(parts[1:] if parts[0] == "RAW" and len(parts) > 1 else parts))   # the RAW container folder is dropped
            if f.suffix == ".img" and f.with_suffix(".hdr").exists():
                continue   # consumed with its .hdr
            if f.suffix == ".hdr" and f.with_suffix(".img").exists():
                out = tmp / rel.parent / target_nii_name(f.name)
                img, raw = convert_pair(f, out)
                if not verify_pair(f, out):
                    raise RuntimeError(f"lossless check failed for {f}")
                entry["converted"].append({"source": str(f), "output": out.name, "shape": list(img.shape), "dtype": str(img.get_data_dtype()),
                                           "raw_bytes": f.stat().st_size + f.with_suffix(".img").stat().st_size, "compressed_bytes": out.stat().st_size,
                                           "sha256_unscaled": hashlib.sha256(np.ascontiguousarray(raw)).hexdigest(), "verified_lossless": True})
                del raw
            else:
                (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, tmp / rel)
                entry["copied"].append(str(f))
        if not [f for f in tmp.glob("mpr-*.nii.gz") if f.stat().st_size >= MIN_BYTES]:
            raise RuntimeError(f"no mpr-N image was converted for {mid}")
        jdump(CONV_DIR / f"{mid}.json", entry)
        tmp.rename(final)   # the session exists for the pipeline only from here on
        if not KEEP_ORIGINAL:
            shutil.rmtree(src, ignore_errors=True)   # reached only after every file of the session passed the lossless check
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def cleanup_source():
    """Originals of sessions this script converted and verified are removed (a leftover from a stopped run), then empty OAS2_RAW_PART folders."""
    if not KEEP_ORIGINAL:
        for mid, d in source_sessions().items():
            if conv_done(mid) and (CONV_DIR / f"{mid}.json").exists():
                shutil.rmtree(d, ignore_errors=True)
        for part in SOURCE_DIR.glob("OAS2_RAW*"):
            if part.is_dir() and not [p for p in part.iterdir() if not p.name.startswith(".")]:
                shutil.rmtree(part, ignore_errors=True)


def check_ready():
    if not any(RAW_DIR.glob("OAS2_*_MR*/mpr-*.nii.gz")):
        sys.exit(f"No OASIS-2 images found in {RAW_DIR.resolve()}.\nUnpack the original download into that folder so that it holds OAS2_RAW_PART1, "
                 f"OAS2_RAW_PART2 and the demographics xlsx, then run the same command again (the conversion runs first).")
    if not list(META_DIR.glob("oasis_longitudinal_demographics*.xlsx")):
        sys.exit(f"The demographics file oasis_longitudinal_demographics-....xlsx is missing, put it in {META_DIR.resolve()}.")


# ---------------------------------------------------------------------------
# UNIT: struct (BET, FAST, FIRST, CAT12)
# ---------------------------------------------------------------------------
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
    """The ENIGMA batch can write a CAT12.x folder beside the input folder. Each session's input sits in cat12/<mri_id>/cat12, so
    the folder lands in cat12/<mri_id>, unique to the session, and is merged back. The shared cat12 level is never touched."""
    for base in (out, out.parent):
        for d in list(base.iterdir()):
            if not d.is_dir() or d.resolve() == out:
                continue
            try:
                out.relative_to(d.resolve())
                continue
            except ValueError:
                pass
            if _CAT12_VERSION_DIR_RE.match(d.name):
                _merge_dir_into(d, out)


def parse_cat12(out):
    row = {}
    xmls = sorted((out / "report").glob(f"cat_{out.parent.name}*.xml"))   # this session only
    if not xmls:
        return row
    root = ET.parse(str(xmls[0])).getroot()
    # the real data block is the <subjectmeasures> holding vol_abs_CGW, a second one inside <ratings_help> is documentation
    sm = next((e for e in root.iter("subjectmeasures") if e.find("vol_abs_CGW") is not None), None)
    names = {"vol_abs_CGW": ("csf", "gm", "wm", "wmh", "sl"), "vol_rel_CGW": ("csf", "gm", "wm", "wmh", "sl"), "dist_thickness": ("mean", "sd")}
    for tag in ("vol_TIV", "vol_abs_CGW", "vol_rel_CGW", "dist_thickness", "surf_TSA", "dist_gyruswidth", "dist_sulcuswidth"):
        v = floats(sm.find(tag)) if sm is not None else []
        for i, x in enumerate(v):
            row[f"cat12_{tag}" + ("" if len(v) == 1 else f"_{names.get(tag, ())[i] if i < len(names.get(tag, ())) else i}")] = x
    for tag in ("NCR", "ICR", "IQR", "SIQR", "res_RMS"):
        v = floats(next(root.iter(tag), None))
        if v:
            row[f"cat12_{tag}"] = v[0]
    for f in sorted((out / "label").glob("catROI*.xml")):   # best effort: <atlas><names><item/>...<data><Vgm>[..]
        for atlas in ET.parse(str(f)).getroot():
            nm = ["".join(i.itertext()).strip() for i in atlas.findall("names/item")]
            for d in (atlas.find("data") if atlas.find("data") is not None else []):
                v = floats(d)
                if nm and len(v) == len(nm):
                    row.update({f"cat12roi_{atlas.tag}_{d.tag}_{clean(n)}": x for n, x in zip(nm, v)})
    return row


def prune_cat12(out):
    """Keep only the XML reports (report/ and label/) and the CAT12 log. TIV, tissue, thickness, quality and ROI volumes are read
    from the XML, so the mwp1 maps and the surfaces are not needed (no VBM anywhere in the project)."""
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


def run_cat12(mid, t1):
    """CAT12 in up to two modes: surface and thickness at CAT12_PBTRES, then volume only (TIV, tissue and ROI volumes).
    A mode counts only when the report XML with the TIV exists, the exit code is not trusted. After two sessions where mode 1
    failed it is skipped."""
    out = (CAT_DIR / mid / "cat12").resolve()
    for i, (mode, extra) in enumerate(CAT12_MODES):
        if i == 0 and _mode0_failures() >= 2:
            continue
        shutil.rmtree(out, ignore_errors=True)   # a failed attempt leaves partial files
        out.mkdir(parents=True, exist_ok=True)
        copy = out / f"{mid}_T1w.nii.gz"
        shutil.copy2(t1, copy)
        rc = sh(f"{q(CAT12_SCRIPT)} -m {q(MCR_PATH)} -b {q(CAT12_ENIGMA_BATCH)} -a {q(extra)} {q(copy)} >> {q(out / (mid + '_cat12.log'))} 2>&1", cwd=out)
        copy.unlink(missing_ok=True)
        if rc == 0:
            consolidate_cat12(out)
        row = parse_cat12(out) if rc == 0 else {}
        if "cat12_vol_TIV" in row:
            jdump(feat(mid, "cat12"), {**row, "cat12_mode": mode})
            prune_cat12(out)
            return log.info(f"[{mid}] CAT12 finished in mode {mode}")
        log.warning(f"[{mid}] CAT12 mode {mode} failed (exit {rc}, TIV {'found' if 'cat12_vol_TIV' in row else 'missing'}), "
                    f"log {out / (mid + '_cat12.log')}")
        if i == 0:
            (OUT_DIR / "cat12_mode0_failures.txt").write_text(str(_mode0_failures() + 1))
    raise RuntimeError("CAT12 failed in every mode")


def fsl_row(work, first=True):
    """FAST tissue volumes and (first=True) FIRST subcortical volumes of one session, as a dict, when the outputs are complete."""
    need("np", "nib")
    seg = work / "first_all_fast_firstseg.nii.gz"
    pve = [work / f"fast_pve_{i}.nii.gz" for i in range(3)]
    if not all(p.exists() for p in pve):
        raise RuntimeError("FAST output incomplete")
    row = {}
    if first:
        row = {f"first_vol_{n}": float("nan") for n in FIRST_LABELS.values()}   # a FIRST crash leaves these empty, the session is then blanked by the QC
        if seg.exists():
            img = nib.load(str(seg))
            cnt = np.bincount(np.asarray(img.dataobj).astype(int).ravel(), minlength=60)
            vv = float(np.prod(img.header.get_zooms()[:3]))
            row = {f"first_vol_{n}": float(cnt[k] * vv) for k, n in FIRST_LABELS.items()}
    for i, n in enumerate(("csf", "gm", "wm")):
        im = nib.load(str(pve[i]))
        row[f"fast_vol_{n}"] = float(np.asarray(im.dataobj, dtype=np.float32).sum(dtype=np.float64) * np.prod(im.header.get_zooms()[:3]))
    return row


def first_flags(row):
    """Structures whose FIRST volume is outside FIRST_RATIO of the CAT12 volume, as 'L_Hipp=0.21' strings (empty list: the fit is plausible).
    row holds the first_vol_* values and the cat12roi_neuromorphometrics_Vgm_* values (cm3) of one session. A missing value is flagged."""
    nan, out = float("nan"), []
    for k, (nm, lo, hi) in FIRST_RATIO.items():
        for s, side in (("L", "Left"), ("R", "Right")):
            f, c = row.get(f"first_vol_{s}_{k}", nan), row.get(f"cat12roi_neuromorphometrics_Vgm_{side}_{nm}", nan)
            r = f / (c * 1000) if c else nan
            if not lo <= r <= hi:
                out.append(f"{s}_{k}={r:.2f}")
    return out


def bet_ratio(d, cat):
    """BET brain volume (the FAST tissue total) over the CAT12 TIV. About 1 for a clean mask, far above 1 when BET kept skull or neck."""
    return (d["fast_vol_csf"] + d["fast_vol_gm"] + d["fast_vol_wm"]) / 1000 / cat["cat12_vol_TIV"]


def fsl_state(mid):
    """'missing' (no fsl json), 'retry' (a json from before the BET size check, with a FIRST fit outside the CAT12 band or a BET brain much
    larger than the TIV) or 'done'."""
    f, c = feat(mid, "fsl"), feat(mid, "cat12")
    if not f.exists():
        return "missing"
    d = json.loads(f.read_text())
    if "bet_mode" in d or not c.exists():
        return "done"
    cat = json.loads(c.read_text())
    return "retry" if first_flags({**d, **cat}) or bet_ratio(d, cat) > BET_RATIO[1] else "done"


def brain_cm3(p):
    need("np", "nib")
    img = nib.load(str(p))
    return float((np.asarray(img.dataobj) > 0).sum() * np.prod(img.header.get_zooms()[:3])) / 1000


def make_brain(mid, t1, sc, tiv):
    """The skull stripped brain for FAST. BET -R first (the mode of the first run), then -B, then BET -R on the head cropped by robustfov
    (BET can keep neck and skull in these images). The first mask whose volume is within BET_RATIO of the CAT12 TIV wins, else the one
    nearest 0.97. Returns (path, mode, volume over TIV)."""
    best = None
    for mode, flag in (("R", "-R"), ("B", "-B"), ("crop_R", "-R")):
        src = t1
        if mode == "crop_R":
            src = sc / f"{mid}_t1_crop.nii.gz"
            sh(f"robustfov -i {q(t1)} -r {q(src)}")
            if not src.exists():
                continue
        out = sc / f"{mid}_brain_{mode}"
        sh(f"bet {q(src)} {q(out)} {flag} -f {BET_FRAC}")
        p = Path(f"{out}.nii.gz")
        if not p.exists():
            continue
        ratio = brain_cm3(p) / tiv
        if best is None or abs(ratio - 0.97) < abs(best[2] - 0.97):
            best = (p, mode, ratio)
        if BET_RATIO[0] <= ratio <= BET_RATIO[1]:
            break
    if best is None:
        raise RuntimeError("BET failed")
    if not BET_RATIO[0] <= best[2] <= BET_RATIO[1]:
        log.warning(f"[{mid}] no BET mode gave a brain volume within {BET_RATIO} of the TIV, using {best[1]} ({best[2]:.2f})")
    return best


def first_rigid(brain, work):
    """Second route for FIRST: align the BET brain to the MNI152 1 mm brain with a rigid body fit (volumes are preserved), then run
    FIRST on the aligned brain (the same fix as in ds000171 and OASIS-1)."""
    for p in work.glob("first*"):
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    mni = work / "brain_mni.nii.gz"
    sh(f"flirt -in {q(brain)} -ref ${{FSLDIR}}/data/standard/MNI152_T1_1mm_brain -out {q(mni)} -dof 6 "
       f"-searchrx -45 45 -searchry -45 45 -searchrz -45 45 -interp spline")   # a wide search fitted brains rotated 180 degrees in OASIS-1
    if not mni.exists():
        raise RuntimeError("rigid alignment to MNI failed")
    sh(f"run_first_all -b -m fast -i {q(mni)} -o {q(work / 'first')} -s {FIRST_STRUCTURES}")


def unit_struct(mid):
    sc = SCRATCH / mid
    work = sc / "work"
    work.mkdir(parents=True, exist_ok=True)
    try:
        t1 = session_t1(mid, sc)
        if not feat(mid, "cat12").exists():   # CAT12 first, its TIV judges the BET mask
            run_cat12(mid, t1)
        state = fsl_state(mid)
        if state != "done":
            cat = json.loads(feat(mid, "cat12").read_text())
            brain, bet_mode, ratio = make_brain(mid, t1, sc, cat["cat12_vol_TIV"])
            sh(f"fast -t 1 -n 3 -o {q(work / 'fast')} {q(brain)}")
            if state == "missing":
                sh(f"run_first_all -i {q(t1)} -o {q(work / 'first')} -s {FIRST_STRUCTURES}")   # whole head T1, never the BET output
                row = fsl_row(work)
                route = "head"
            else:   # the FIRST volumes of the old json came from the same whole head run, they are not repeated
                old = json.loads(feat(mid, "fsl").read_text())
                row = {**{k: v for k, v in old.items() if k.startswith("first_vol_")}, **fsl_row(work, first=False)}
                route = old.get("first_route", "head")
            bad = first_flags({**row, **cat})
            if bad:
                log.warning(f"[{mid}] FIRST {route} route outside the CAT12 ratio band (brain over TIV {ratio:.2f}, BET mode {bet_mode}): {bad}, "
                            f"trying a rigidly MNI aligned brain")
                first_rigid(brain, work)
                row2 = fsl_row(work)
                if len(first_flags({**row2, **cat})) <= len(bad):   # keep the better of the two
                    row, route = row2, "rigid"
            jdump(feat(mid, "fsl"), {**row, "first_route": route, "bet_mode": bet_mode})   # written last, it is the done marker
    finally:
        shutil.rmtree(sc, ignore_errors=True)


# ---------------------------------------------------------------------------
# UNITS: ant1 and ant2 (TensorFlow)
# ---------------------------------------------------------------------------
def unit_ant1(mid):
    """deep_atropos tissue classes and Kelly-Kapowski thickness. The thickness map is kept in ants_tmp for ant2."""
    need("np", "ants", "antspynet")
    sc = SCRATCH / mid
    try:
        img = ants.image_read(str(session_t1(mid, sc)))
        vv = float(np.prod(img.spacing))
        atr = antspynet.deep_atropos(img, do_preprocessing=True, verbose=False)
        seg, P = atr["segmentation_image"], atr["probability_images"]
        kk = seg.clone()
        kk[kk == 4] = 3   # deep GM folded into WM for Kelly-Kapowski
        thk_img = ants.kelly_kapowski(s=kk, g=P[2], w=P[3] + P[4], its=KK_ITERATIONS, r=0.025, m=1.5, x=0, verbose=0)
        sa, thk = seg.numpy().astype(int), thk_img.numpy()
        ok = thk > 0
        row = {f"ants_vol_{n}": float((sa == k).sum() * vv) for k, n in ATROPOS.items()}
        row.update(ants_thk_mean=float(thk[ok].mean()), ants_thk_median=float(np.median(thk[ok])))
        ANT_TMP.joinpath(mid).mkdir(parents=True, exist_ok=True)
        ants.image_write(thk_img, str(ANT_TMP / mid / "thk.nii.gz"))
        jdump(feat(mid, "ants"), row)   # written last, it is the done marker
    finally:
        shutil.rmtree(sc, ignore_errors=True)


def unit_ant2(mid):
    """DKT regional volume and mean thickness, in a fresh process so the TensorFlow memory of ant1 is gone."""
    need("np", "ants", "antspynet")
    tmp = ANT_TMP / mid / "thk.nii.gz"
    if not tmp.exists():
        return log.warning(f"[{mid}] no thickness map in ants_tmp, ant1 must finish first")
    sc = SCRATCH / mid
    try:
        img = ants.image_read(str(session_t1(mid, sc)))
        vv = float(np.prod(img.spacing))
        thk = ants.image_read(str(tmp)).numpy()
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
        for s_, n in SUBCORT.items():
            row[f"dkt_vol_{n}"] = float(cnt[s_] * vv)
        jdump(feat(mid, "dkt"), row)
        shutil.rmtree(ANT_TMP / mid, ignore_errors=True)
    finally:
        shutil.rmtree(sc, ignore_errors=True)


UNITS = {"conv": unit_conv, "struct": unit_struct, "ant1": unit_ant1, "ant2": unit_ant2}


def worker(kind, key):
    """Entry point of a unit process. Exit code 0 only when the unit finished."""
    os.environ["FSLOUTPUTTYPE"] = "NIFTI_GZ"
    try:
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


def build_units(stage, man):
    if stage == "conv":
        return [("conv", m) for m in source_sessions() if not conv_done(m)]
    units = []
    for mid in man.mri_id:   # visit 1 first, the manifest is sorted that way
        if stage == "struct" and not (fsl_state(mid) == "done" and feat(mid, "cat12").exists()):
            units.append(("struct", mid))
        elif stage == "ant":
            if not feat(mid, "ants").exists():
                units.append(("ant1", mid))
            if not feat(mid, "dkt").exists():
                units.append(("ant2", mid))
    return units


def run_stage(stage, man, lim):
    units = build_units(stage, man)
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
    if fails:
        log.warning(f"stage {stage} finished with {len(fails)} failed units: {fails}")
    return fails


# ---------------------------------------------------------------------------
# TABLES
# ---------------------------------------------------------------------------
def assemble():
    need("np", "pd")
    man = pd.read_csv(MANIFEST) if MANIFEST.exists() else build_manifest()
    rows = {}
    for f in sorted(FEAT_DIR.glob("*.json")):
        mid = f.name.split(".")[0]
        rows.setdefault(mid, {"mri_id": mid}).update(json.loads(f.read_text()))
    if not rows:
        raise FileNotFoundError(f"no step results in {FEAT_DIR}")
    ft = pd.DataFrame(list(rows.values()))
    roi = [c for c in ft if c.startswith("cat12roi_")]
    if roi:
        ft[["mri_id"] + roi].to_csv(OUT_DIR / "oasis2_cat12_roi.csv", index=False)
    man["n_visits"] = man.groupby("subject_id").visit.transform("count")
    man["baseline"] = man.visit == 1
    df = man.merge(ft.drop(columns=roi), on="mri_id", how="inner")
    if "fast_vol_gm" in df:   # sessions from before these checks have no route or mode in their json, they used the whole head route and BET -R
        df["first_route"] = (df["first_route"] if "first_route" in df else pd.Series(index=df.index, dtype=object)).fillna("head").where(df.fast_vol_gm.notna())
        log.info(f"FIRST route {df.first_route.value_counts().to_dict()}")
        df["bet_mode"] = (df["bet_mode"] if "bet_mode" in df else pd.Series(index=df.index, dtype=object)).fillna("R").where(df.fast_vol_gm.notna())
        df["bet_over_tiv"] = (df.fast_vol_csf + df.fast_vol_gm + df.fast_vol_wm) / 1000 / df.cat12_vol_TIV
        log.info(f"BET mode {df.bet_mode.value_counts().to_dict()}, sessions with a BET brain over {BET_RATIO[1]} of the TIV: {df.mri_id[df.bet_over_tiv > BET_RATIO[1]].tolist()}")
    if {"first_vol_L_Hipp", "first_vol_R_Hipp", "first_vol_L_Thal", "first_vol_R_Thal"} <= set(df):
        hl, hr = df.first_vol_L_Hipp, df.first_vol_R_Hipp
        df["hippo_first_vol_bilateral"], df["hippo_first_vol_bilateral_norm"] = hl + hr, (hl + hr) / df.etiv
        df["hippo_first_asymmetry_index"] = (hl - hr) / (hl + hr)
        # FIRST against the CAT12 volume of the same structure (FIRST_RATIO), a failed FIRST fit is far outside, atrophy is not
        flags = {r["mri_id"]: first_flags(r) for r in ft.to_dict("records")}
        df["first_qc_pass"] = ~df.mri_id.map(lambda m: bool(flags.get(m, ["missing"])))
        if not df.first_qc_pass.all():
            log.warning(f"FIRST QC: {int((~df.first_qc_pass).sum())} sessions outside plausible volumes, FIRST values set to NaN: "
                        f"{ {m: flags.get(m) for m in df.mri_id[~df.first_qc_pass]} }")
            bad_cols = [c for c in df if c.startswith(("first_vol_", "hippo_first_"))]
            df.loc[~df.first_qc_pass, bad_cols] = np.nan   # a failed FIRST fit is not atrophy, CAT12 and DKT volumes of the session stay
    if {"dkt_vol_L_hippocampus", "dkt_vol_R_hippocampus"} <= set(df):
        hl, hr = df.dkt_vol_L_hippocampus, df.dkt_vol_R_hippocampus
        df["hippo_dkt_vol_bilateral"], df["hippo_dkt_vol_bilateral_norm"] = hl + hr, (hl + hr) / df.etiv
    df.to_csv(OUT_DIR / "oasis2_feature_matrix.csv", index=False, float_format="%.6g")
    log.info(f"Feature matrix {df.shape}: {len(df)} sessions, {df.subject_id.nunique()} subjects, "
             f"{len(man) - len(df)} manifest sessions not yet processed")
    b = df[df.baseline]
    cols = [c for c in ("hippo_first_vol_bilateral_norm", "cat12_dist_thickness_mean", "cat12_vol_rel_CGW_gm", "ants_thk_mean", "nwbv") if c in b]
    if cols and len(b):
        log.info("SANITY baseline means by label (expect Control > MCI > AD):\n" + b.groupby("label")[cols].mean().round(4).to_string())
    if "cat12_vol_TIV" in df:
        log.info(f"SANITY CAT12 TIV vs demographic eTIV: r={df.cat12_vol_TIV.corr(df.etiv):.3f} (expect above 0.8)")


# ---------------------------------------------------------------------------
# CHECK: recompute values with separate code from the raw files and the tools, compare with the tables
# ---------------------------------------------------------------------------
CHECK_RERUN_ANTS = True   # one session through deep_atropos, Kelly-Kapowski and DKT again (about 15 min), skipped by "check quick"
FINGERPRINT = (("Putamen", True, 0.70), ("TTG_transverse_temporal_gyrus", True, 0.60),   # (CAT12 ROI, left larger, minimum share of sessions)
               ("Hippocampus", False, 0.65), ("AnG_angular_gyrus", False, 0.70))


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


def acquisitions(mid):
    return [f for f in sorted((RAW_DIR / mid).glob("mpr-*.nii.gz")) if f.stat().st_size >= MIN_BYTES]


def check_matrix(chk, fm):
    """Demographics read again from the xlsx, acquisition counts from the disk, the QC blanking and the derived hippocampus columns."""
    xl = sorted(META_DIR.glob("oasis_longitudinal_demographics*.xlsx"))
    raw = pd.read_excel(str(xl[0]))
    raw.columns = raw.columns.str.strip()
    raw["mid"] = raw["MRI ID"].astype(str).str.strip()
    chk("sessions in the matrix, sessions in the xlsx with data on disk", len(fm), sum(bool(acquisitions(m)) for m in raw.mid), show=True)
    chk("no duplicate sessions", fm.mri_id.is_unique, True)
    chk("no missing CDR in the xlsx (a missing CDR would be labelled AD)", int(raw["CDR"].isna().sum()), 0, show=True)
    raw = raw.set_index("mid").loc[fm.mri_id]
    bad = {}
    for src, dst in (("Age", "age"), ("EDUC", "educ"), ("SES", "ses"), ("MMSE", "mmse"), ("eTIV", "etiv"), ("nWBV", "nwbv"),
                     ("ASF", "asf"), ("CDR", "cdr"), ("Visit", "visit"), ("MR Delay", "mr_delay_days")):
        a = pd.to_numeric(raw[src], errors="coerce").to_numpy(float)
        b = pd.to_numeric(fm[dst], errors="coerce").to_numpy(float)
        bad[dst] = int((~np.isclose(a, b, rtol=1e-5, atol=1e-9, equal_nan=True)).sum())
    bad["sex"] = int((raw["M/F"].astype(str).str.strip().to_numpy() != fm.sex.astype(str).to_numpy()).sum())
    bad["label"] = int((raw["CDR"].map(cdr_to_label).to_numpy() != fm.label.to_numpy()).sum())
    chk(f"demographic cells that differ from the xlsx {bad}", sum(bad.values()), 0, show=True)
    chk("n_acquisitions against mpr files on disk, sessions that differ", sum(len(acquisitions(m)) != n for m, n in zip(fm.mri_id, fm.n_acquisitions)), 0, show=True)
    chk("baseline flag equals visit 1", int((fm.baseline != (fm.visit == 1)).sum()), 0)
    chk("n_visits equals the visits per subject", int((fm.n_visits != fm.groupby("subject_id").mri_id.transform("count")).sum()), 0)
    fc = [c for c in fm if c.startswith(("first_vol_", "hippo_first_"))]
    ok = fm.first_qc_pass.astype(bool)
    chk(f"FIRST QC failures {fm.mri_id[~ok].tolist()}: FIRST values left in them", int(fm.loc[~ok, fc].notna().sum().sum()), 0, show=True)
    chk("FIRST QC passes: empty FIRST values", int(fm.loc[ok, fc].isna().sum().sum()), 0)
    chk("hippo_first_vol_bilateral equals left plus right", float(np.nanmax(np.abs(fm.hippo_first_vol_bilateral - fm.first_vol_L_Hipp - fm.first_vol_R_Hipp))), 0, tol=0.5)   # the csv keeps 6 significant digits
    num = fm.select_dtypes("number")
    chk("infinite values in the matrix", int(np.isinf(num.to_numpy()).sum()), 0)
    empty = [c for c in fm if fm[c].isna().all()]
    log.info(f"INFO columns that are empty in every session: {empty}")
    for step in ("fsl", "cat12", "ants", "dkt"):
        chk(f"sessions without the {step} json", sum(not feat(m, step).exists() for m in fm.mri_id), 0, show=True)
    log.info("CHECK matrix group done")


def check_files(chk, fm):
    extra = [p for p in CAT_DIR.rglob("*") if p.is_file() and p.suffix != ".xml" and not p.name.endswith("_cat12.log") and not p.name.startswith(".")]
    chk(f"CAT12 files other than XML and log {[str(p) for p in extra[:3]]}", len(extra), 0, show=True)
    miss = [m for m in fm.mri_id if not list((CAT_DIR / m / "cat12" / "report").glob(f"cat_{m}*.xml"))
            or not list((CAT_DIR / m / "cat12" / "label").glob("catROI*.xml"))]
    chk(f"sessions without a CAT12 report or ROI xml {miss[:5]}", len(miss), 0, show=True)
    left = [p.name for p in SCRATCH.glob("*") if not p.name.startswith(".")] if SCRATCH.exists() else []
    chk(f"leftover scratch folders {left[:3]}", len(left), 0)
    log.info(f"INFO CAT12 folder size {sum(p.stat().st_size for p in CAT_DIR.rglob('*') if p.is_file()) / 1e6:.0f} MB")
    logs = [json.loads(p.read_text()) for p in sorted(CONV_DIR.glob("*.json"))] if CONV_DIR.exists() else []
    bad = [l["session"] for l in logs if not all(e["verified_lossless"] for e in l["converted"])]
    chk(f"sessions converted by this script that failed the lossless check {bad[:5]}", len(bad), 0, show=True)
    chk(f"unfinished conversion folders {[p.name for p in RAW_DIR.glob('*.partial')][:3]}", len(list(RAW_DIR.glob("*.partial"))), 0)
    log.info(f"INFO {len(logs)} sessions were converted by this script (the rest were converted earlier, outside it)")
    left = list(SOURCE_DIR.glob("OAS2_RAW*"))
    chk(f"original OAS2_RAW folders still present {[p.name for p in left]}", len(left) if not KEEP_ORIGINAL else 0, 0, show=True)
    log.info("CHECK files group done")


def check_raw_headers(chk, fm):
    """Every acquisition of every session: orientation code, and one shape and voxel size inside a session (the averaging needs it)."""
    need("nib")
    bad_ax, bad_grid = [], []
    for mid in fm.mri_id:
        hs = [nib.load(str(f)) for f in acquisitions(mid)]
        if any(nib.aff2axcodes(h.affine) != ("A", "S", "L") for h in hs):
            bad_ax.append(mid)
        if len({(tuple(h.shape[:3]), tuple(round(float(z), 3) for z in h.header.get_zooms()[:3])) for h in hs}) > 1:
            bad_grid.append(mid)
    chk(f"sessions with an orientation other than A,S,L {bad_ax[:5]}", len(bad_ax), 0, show=True)
    chk(f"sessions whose acquisitions differ in shape or voxel size {bad_grid[:5]}", len(bad_grid), 0, show=True)
    log.info("CHECK raw header group done")


def check_cat12(chk, fm, roi):
    """The XML parsed again with regular expressions instead of ElementTree, then ROI totals against the tissue volume."""
    num = lambda t: [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", re.sub(r"<[^>]+>", " ", t))]   # a tag can hold child elements (dist_thickness holds an item)
    fi = fm.set_index("mri_id")
    for mid in fi.index:
        t = sorted((CAT_DIR / mid / "cat12" / "report").glob(f"cat_{mid}*.xml"))[0].read_text()
        tiv = next(v for v in (num(m)[:1] for m in re.findall(r"<vol_TIV>(.*?)</vol_TIV>", t, re.S)) if v)[0]
        cgw = next(v for v in (num(m) for m in re.findall(r"<vol_abs_CGW>(.*?)</vol_abs_CGW>", t, re.S)) if len(v) >= 3)[:3]
        thk = next(v for v in (num(m) for m in re.findall(r"<dist_thickness>(.*?)</dist_thickness>", t, re.S)) if len(v) >= 2)[0]
        iqr = next(v for v in (num(m)[:1] for m in re.findall(r"<IQR>(.*?)</IQR>", t, re.S)) if v)[0]
        chk(f"{mid} cat12 TIV", fi.at[mid, "cat12_vol_TIV"], tiv, rel=1e-5)
        for k, v in zip(("csf", "gm", "wm"), cgw):
            chk(f"{mid} cat12 {k}", fi.at[mid, f"cat12_vol_abs_CGW_{k}"], v, rel=1e-5)
        chk(f"{mid} cat12 thickness", fi.at[mid, "cat12_dist_thickness_mean"], thk, rel=1e-5)
        chk(f"{mid} cat12 IQR", fi.at[mid, "cat12_IQR"], iqr, rel=1e-5)
    cols = [c for c in roi if c.startswith("cat12roi_neuromorphometrics_Vgm_")]
    ratio = (roi.set_index("mri_id")[cols].sum(axis=1) / fi.cat12_vol_abs_CGW_gm.reindex(roi.mri_id).to_numpy())
    log.info(f"INFO neuromorphometrics grey matter total over CAT12 grey matter: min {ratio.min():.2f}, median {ratio.median():.2f}, max {ratio.max():.2f}")
    chk("sessions where the ROI grey matter total is far from the tissue volume (outside 0.6 to 1.2)", int(((ratio < 0.6) | (ratio > 1.2)).sum()), 0, show=True)
    chk("TIV from CAT12 against eTIV from the xlsx, r above 0.85", float(fm.cat12_vol_TIV.corr(fm.etiv) > 0.85), 1, show=True)
    log.info(f"INFO CAT12 IQR (1 is A, 2 B, 3 C, 4 D): sessions above 3 {fm.mri_id[fm.cat12_IQR > 3].tolist()}, max {fm.cat12_IQR.max():.2f}")
    log.info("CHECK cat12 group done")


def check_fingerprint(chk, roi):
    """Left right asymmetry of known structures over all sessions, calibrated on ds000113. A flipped orientation reverses every sign."""
    p = "cat12roi_neuromorphometrics_Vgm_"
    for k, left_bigger, thr in FINGERPRINT:
        d = roi[f"{p}Left_{k}"] - roi[f"{p}Right_{k}"]
        frac = float((d > 0).mean() if left_bigger else (d < 0).mean())
        log.info(f"INFO {k}: {'left' if left_bigger else 'right'} larger in {frac:.0%} of {len(d)} sessions (minimum {thr:.0%})")
        chk(f"{k} asymmetry direction", frac >= thr, True)
    log.info("CHECK fingerprint group done")


def check_consistency(chk, fm, roi):
    """The same person across visits, and the measures against each other. Failures here are listed for review, they do not stop the check."""
    d = fm.merge(roi, on="mri_id", how="left").sort_values(["subject_id", "visit"])
    g = d.groupby("subject_id").cat12_vol_TIV
    spread = (g.max() / g.min() - 1)[g.size() > 1]
    chk("subjects whose TIV differs by more than 10% between visits", int((spread > 0.10).sum()), 0, show=True)
    log.info(f"INFO TIV spread inside a subject: median {spread.median():.3f}, max {spread.max():.3f} ({spread.idxmax()})")
    d["hip_cat12"] = d["cat12roi_neuromorphometrics_Vgm_Left_Hippocampus"] + d["cat12roi_neuromorphometrics_Vgm_Right_Hippocampus"]
    for name, col in (("CAT12", "hip_cat12"), ("FIRST", "hippo_first_vol_bilateral")):
        ch = d.groupby("subject_id")[col].pct_change(fill_method=None).abs()
        log.info(f"INFO {name} hippocampus changes over 25% between consecutive visits (review these, atrophy rarely does that): {d.mri_id[ch > 0.25].tolist()}")
    chk("ANTs against CAT12 thickness, r above 0.6", float(fm.ants_thk_mean.corr(fm.cat12_dist_thickness_mean) > 0.6), 1, show=True)
    chk("FIRST against CAT12 hippocampus, r above 0.6", float(d.hippo_first_vol_bilateral.corr(d.hip_cat12) > 0.6), 1, show=True)
    if "bet_over_tiv" in fm:
        log.info(f"INFO sessions whose BET brain is over {BET_RATIO[1]} of the TIV (FAST values of these are unreliable): {fm.mri_id[fm.bet_over_tiv > BET_RATIO[1]].tolist()}")
        log.info(f"INFO sessions with blanked FIRST volumes (failed on both routes): {fm.mri_id[~fm.first_qc_pass.astype(bool)].tolist()}")
        kept = d[d.first_qc_pass.astype(bool)]
        chk("kept FIRST sessions with a structure outside the CAT12 ratio band", sum(bool(first_flags(r)) for r in kept.to_dict("records")), 0, show=True)
        chk("sessions with a BET brain over the TIV bound", int((fm.bet_over_tiv > BET_RATIO[1]).sum()), 0, show=True)
    log.info(f"INFO r ANTs thickness vs CAT12 thickness {fm.ants_thk_mean.corr(fm.cat12_dist_thickness_mean):.3f}, FIRST vs CAT12 hippocampus "
             f"{d.hippo_first_vol_bilateral.corr(d.hip_cat12):.3f}, DKT vs CAT12 hippocampus "
             f"{(d.dkt_vol_L_hippocampus + d.dkt_vol_R_hippocampus).corr(d.hip_cat12):.3f}")
    log.info("CHECK consistency group done")


def check_struct_rerun(chk, mid):
    """One session again from the raw files: fslmaths average, BET, FAST, FIRST, then fslstats instead of nibabel and bincount.
    Compared with the json the pipeline wrote (not the matrix, where failed FIRST values are blanked)."""
    old = json.loads(feat(mid, "fsl").read_text())
    tmp = OUT_DIR / "check_tmp" / mid
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        fs = acquisitions(mid)
        t1 = tmp / "t1.nii.gz"
        sh(f"fslmaths {q(fs[0])}" + "".join(f" -add {q(f)}" for f in fs[1:]) + f" -div {len(fs)} {q(t1)} -odt float")
        sh(f"bet {q(t1)} {q(tmp / 'brain')} -R -f {BET_FRAC}")
        sh(f"fast -t 1 -n 3 -o {q(tmp / 'fast')} {q(tmp / 'brain.nii.gz')}")
        sh(f"run_first_all -i {q(t1)} -o {q(tmp / 'first')} -s {FIRST_STRUCTURES}")
        seg = tmp / "first_all_fast_firstseg.nii.gz"
        for k, n in FIRST_LABELS.items():
            chk(f"{mid} first_{n} ({len(fs)} acquisitions averaged)", old[f"first_vol_{n}"], fsl_stats(seg, "-l", k - 0.5, "-u", k + 0.5, "-V")[1], rel=0.01, tol=1.0, show=True)
        for i, n in enumerate(("csf", "gm", "wm")):
            m, _, vol = fsl_stats(tmp / f"fast_pve_{i}.nii.gz", "-M", "-V")
            chk(f"{mid} fast_{n}", old[f"fast_vol_{n}"], m * vol, rel=0.01, show=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log.info(f"CHECK struct rerun of {mid} done")


def check_ants_rerun(chk, mid):
    """deep_atropos, Kelly-Kapowski and DKT again in this process, written to a temporary folder and compared with the stored json."""
    global FEAT_DIR, ANT_TMP
    need("np", "ants", "antspynet")
    old = {**json.loads(feat(mid, "ants").read_text()), **json.loads(feat(mid, "dkt").read_text())}
    keep, tmp = (FEAT_DIR, ANT_TMP), OUT_DIR / "check_tmp" / "ants"
    FEAT_DIR, ANT_TMP = tmp / "feat", tmp / "ants_tmp"
    try:
        unit_ant1(mid)
        unit_ant2(mid)
        new = {**json.loads(feat(mid, "ants").read_text()), **json.loads(feat(mid, "dkt").read_text())}
    finally:
        FEAT_DIR, ANT_TMP = keep
        shutil.rmtree(tmp, ignore_errors=True)
    bad = [k for k in old if k not in new or not np.isclose(new[k], old[k], rtol=0.02, atol=0.05 if "thk" in k else 2.0, equal_nan=True)]
    log.info(f"INFO {mid} values over 2% apart on a rerun (a deep learning label can flip a few voxels, small regions move most): "
             f"{[(k, round(old[k], 3), round(new.get(k, float('nan')), 3)) for k in bad]}")
    chk(f"{mid} share of the {len(old)} ANTs and DKT values within 2% on a rerun, at least 95%", float(1 - len(bad) / len(old) >= 0.95), 1, show=True)
    chk(f"{mid} ants_thk_mean", old["ants_thk_mean"], new["ants_thk_mean"], rel=0.01, show=True)
    log.info(f"CHECK ants rerun of {mid} done")


def run_check(quick=False):
    need("np", "nib", "pd")
    fm = pd.read_csv(OUT_DIR / "oasis2_feature_matrix.csv")
    roi = pd.read_csv(OUT_DIR / "oasis2_cat12_roi.csv")
    chk, res = make_chk()
    base = fm.mri_id.iloc[0]
    multi = fm.loc[fm.n_acquisitions.idxmax(), "mri_id"]   # the session with most acquisitions tests the averaging
    ok_first = [m for m, p, rt, bm in zip(fm.mri_id, fm.first_qc_pass.astype(bool), fm.first_route, fm.bet_mode) if p and rt == "head" and bm == "R"]   # the rerun uses BET -R and the whole head route
    sessions = [m for m in dict.fromkeys([base, multi]) if m in ok_first]
    groups = [(check_matrix, (fm,)), (check_files, (fm,)), (check_raw_headers, (fm,)), (check_cat12, (fm, roi)),
              (check_fingerprint, (roi,)), (check_consistency, (fm, roi))]
    if not quick:
        groups += [(check_struct_rerun, (m,)) for m in sessions]
        if CHECK_RERUN_ANTS:
            groups.append((check_ants_rerun, (base,)))
    for f, a in groups:
        try:
            f(chk, *a)
        except Exception as e:
            res.append(False)
            log.error(f"CHECK FAIL {f.__name__} crashed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
    shutil.rmtree(OUT_DIR / "check_tmp", ignore_errors=True)
    log.info(f"CHECKS: {sum(res)}/{len(res)} passed" + ("" if all(res) else f", {len(res) - sum(res)} FAILED, read the CHECK FAIL lines above"))
    return all(res)


def preflight():
    bad = [f"{t} not on PATH" for t in ("run_first_all", "fast", "bet", "flirt", "robustfov") if not shutil.which(t)]
    bad += [str(p) for p in (CAT12_SCRIPT, CAT12_ENIGMA_BATCH, MCR_PATH) if not p.exists()]
    if bad:
        sys.exit("preflight failed:\n  " + "\n  ".join(bad))


def main():
    args = sys.argv[1:]
    if "check" in args:
        return sys.exit(0 if run_check("quick" in args) else 1)
    if "prune" in args:
        for d in sorted(CAT_DIR.glob("*/cat12")):
            prune_cat12(d.resolve())
        return log.info("CAT12 folders pruned to the XML reports")
    if "assemble" in args:
        return assemble()
    ant_only = "ant" in args or "ants" in args
    if "convert" in args:
        stage_list = ["conv"]
    else:
        stage_list = ((["conv"] if source_sessions() else []) + ["struct"] if not ant_only else []) + (["ant"] if ant_only or "noant" not in args else [])
    lim = next((int(a[1:]) for a in args if re.fullmatch(r"-\d+", a)), None)   # -N: stop each stage after N units (the conversion only in convert mode)
    log.info(f"script build {BUILD}, stages {stage_list}, {MAX_CORES} cores, limits struct {STRUCT_LIMIT_GB} GB and ant {ANT_LIMIT_GB} GB, "
             f"machine floor {MIN_AVAILABLE_GB} GB available")
    if "struct" in stage_list:
        preflight()
    man = None
    for stage in stage_list:
        if stage == "conv":
            cleanup_source()
            run_stage("conv", None, lim if "convert" in args else None)
            cleanup_source()
            continue
        if man is None:
            check_ready()
            man = build_manifest()
        run_stage(stage, man, lim)
    if man is None:
        return log.info(f"conversion done, {len(list(CONV_DIR.glob('*.json')))} sessions converted by this script, originals {'kept' if KEEP_ORIGINAL else 'deleted after verification'}")
    shutil.rmtree(ANT_TMP, ignore_errors=True) if all(feat(m, "dkt").exists() for m in man.mri_id) else None
    assemble()


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--unit":
        worker(sys.argv[2], sys.argv[3])
    else:
        main()
