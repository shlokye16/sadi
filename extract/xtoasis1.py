"""
xtoasis1.py, OASIS-1 (cross-sectional) structural extraction pipeline

Role: the lifespan and degeneration reference, 416 subjects aged 18 to 96 (OAS1_XXXX_MR1) and 20 reliability repeats (OAS1_XXXX_MR2),
436 sessions. Labels come from the CDR column (0 Control, 0.5 MCI, 1 and above AD). CDR was only assessed in the older participants, a
session without a CDR is labelled NoCDR (never AD, never Control), age and the other columns stay available. An MR2 session is a
reliability repeat of the same subject a few days to weeks after MR1 (is_reliability_repeat), its demographics and CDR are copied from MR1
(demo_from_mr1), its eTIV, nWBV, ASF and delay come from the reliability xlsx.

Input (the unpacked OASIS-1 discs, read in place, nothing is copied or changed)
  ../data/oasis/oasis1/disc1 ... disc12/OAS1_XXXX_MRY/  and the two xlsx files (cross-sectional and reliability) in ../data/oasis/oasis1
  Image of a session: PROCESSED/MPRAGE/SUBJ_111/*_sbj_111.hdr/.img (the native space, bias corrected average of the session's scans,
  256 x 256 x 160 at 1 mm). Two sessions (OAS1_0129_MR1, OAS1_0198_MR1) only have it as a 4dfp file that nibabel cannot read, they use the
  first raw scan RAW/*_mpr-1_anon (256 x 256 x 128 at 1 x 1 x 1.25 mm) and carry native_source = raw_mpr1. The atlas registered T88 images
  and the FSL_SEG segmentations on the discs are not used.

Orientation (checked on the previews of two sessions)
  The Analyze files are sagittal stacks: first axis toward anterior, second toward superior (read off the images in FSLeyes), third axis
  toward left or right (cannot be seen on a symmetric brain, Z_TOWARD = "L" follows OASIS-2, whose raw files have the same A,S,L layout).
  The converted image gets that affine and is reordered to RAS. Settle the third axis with the left right fingerprint of the first sessions,
  see "Usage", before the long run: a wrong sign flips every left and right structure.

Design (why memory stays flat)
  A small controller (this script without --unit) only starts work, watches memory and writes the final tables. Every unit of
  work runs as its own short lived process: one session step. When a unit ends, its memory returns to the operating system, so
  nothing accumulates over a multi day run, and a unit that fails or is stopped never takes the controller down. The controller
  sums the unique memory of the unit and everything it started (FSL, CAT12, ANTs, TensorFlow) every two seconds. A unit above its
  limit, or a machine with less than MIN_AVAILABLE_GB free, is killed, logged with the heaviest process, and the run goes on with
  the next unit (three failures in a row stop the run). Nothing is skipped or reduced to save memory, every step still runs.
  MR1 sessions go first, so a partial run already gives the main set.

Units, per session
  struct  convert the image to a scratch NIfTI, BET, FAST (brain only input), FIRST (on the BET brain with -b -m fast, the whole head
          registration failed on the oblique ds000171 T1 and the brain input matched CAT12 there), CAT12 (surface and thickness at 1 mm, falling
          back to volume only): TIV, CSF/GM/WM volumes, surface thickness, quality ratings, atlas ROI volumes (neuromorphometrics with transverse
          temporal gyrus, planum temporale, hippocampus, parahippocampal gyrus, amygdala). No VBM maps or surfaces are kept, the values are
          read from the CAT12 XML into the feat json and only the XML reports stay on disk
  ant1    deep_atropos tissue classes and Kelly-Kapowski thickness (25 iterations), TensorFlow
  ant2    DKT regional volumes and thickness (31 cortical regions per hemisphere, transversetemporal is Heschl's gyrus), TensorFlow,
          separate process from ant1

FIRST routes (first_route column)
  direct  run_first_all on the BET brain. Its volumes are compared with the CAT12 volume of the same structure (FIRST_RATIO). A crash, or
          a structure outside the band, sends the session to the second route.
  rigid   the BET brain is aligned to the MNI152 1 mm brain with a rigid body fit (search within 45 degrees, volumes are preserved) and
          FIRST runs on that. The better of the two routes is kept.
  BET     CAT12 runs first. The BET mask must have a volume within BET_RATIO of the CAT12 TIV, else BET -B and BET on a robustfov crop
          are tried (bet_mode column). A BET mask that kept skull or neck broke FAST and FIRST in 20 sessions. A session whose fsl json
          comes from before this check and fails the ratio check or has a mask over BET_RATIO is redone by a normal run (struct stage).
  A session still outside the band after the rigid route keeps its FIRST values blank (first_qc_pass False), everything else stays.

Outputs (../processed/oasis/oasis1)
  feat/<mri_id>.<step>.json     results per step
  cat12/<mri_id>/cat12/         CAT12 XML reports (report/ and label/) and the CAT12 log
  oasis1_feature_matrix.csv     all sessions, written by assemble
  oasis1_cat12_roi.csv          CAT12 atlas ROI values, one row per session
  ../data/oasis/oasis1/oasis1_manifest.csv

Usage (each stage skips what is done, so any stage can be repeated, and a run with no word checks that everything exists)
  uv run xtoasis1.py preview OAS1_0001_MR1   write the converted image of one session to ../processed/oasis1/preview to look at it (FSLeyes)
  uv run xtoasis1.py noant -25    25 struct units, then the left right fingerprint (see the snippet in the chat) decides Z_TOWARD
  uv run xtoasis1.py noant -2     two struct units, a test of the whole chain
  uv run xtoasis1.py noant        struct units
  uv run xtoasis1.py ant          ant1 and ant2 units (TensorFlow, limit ANT_LIMIT_GB, close other apps first)
  uv run xtoasis1.py              both in that order, then the tables
  uv run xtoasis1.py check        recompute values with separate code and compare (about 45 min: two sessions through FSL again, one through ANTs again)
  uv run xtoasis1.py check quick  the same without the reruns (about 1 min)
  uv run xtoasis1.py assemble | prune   (prune applies the XML only keep rule to CAT12 folders that already exist)
  Add -N to stop each stage after N units (-416 is about all MR1 sessions for the struct stage, 2 units per session for the ant stage).
"""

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
BUILD = "2026-12-26 OASIS-1 native images read in place, FIRST on the BET brain with a rigid MNI retry and a CAT12 ratio QC, check mode"
MAX_CORES = 4   # most cores any library in a unit may use
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[_k] = str(MAX_CORES)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("FSLSUB_PARALLEL", "2")   # run_first_all starts its structures in parallel through the fsl_sub shell plugin, two at a time keeps memory down

RAW_DIR = Path("../data/oasis/oasis1")   # the unpacked discs, disc1 to disc12
META_DIR = Path("../data/oasis/oasis1")
OUT_DIR = Path("../processed/oasis/oasis1")
FEAT_DIR, CAT_DIR, SCRATCH, ANT_TMP = OUT_DIR / "feat", OUT_DIR / "cat12", OUT_DIR / "scratch", OUT_DIR / "ants_tmp"
MANIFEST = META_DIR / "oasis1_manifest.csv"
CAT12_STANDALONE_DIR = Path("/Users/shlok/cat12_mcr/standalone")
CAT12_SCRIPT = CAT12_STANDALONE_DIR / "cat_standalone.sh"
CAT12_ENIGMA_BATCH = CAT12_STANDALONE_DIR / "cat_standalone_segment_enigma.m"
MCR_PATH = Path("/Users/shlok/cat12_mcr/R2023b")
STRUCT_LIMIT_GB, ANT_LIMIT_GB, MIN_AVAILABLE_GB, MAX_FAILS_IN_A_ROW = 7.0, 10.0, 0.8, 3
UNIT_LIMIT = {"struct": STRUCT_LIMIT_GB, "ant1": ANT_LIMIT_GB, "ant2": ANT_LIMIT_GB}
MIN_BYTES, KK_ITERATIONS, BET_FRAC = 500_000, 25, 0.5
Z_TOWARD = "L"   # the third file axis (sagittal slice stack) runs toward the subject's left ("L") or right ("R"). First axis anterior and second superior were read off the images, this one needs the fingerprint of check, see the docstring
NO_CDR = "NoCDR"   # sessions where CDR was not assessed (the younger participants)
FIRST_STRUCTURES = "L_Hipp,R_Hipp,L_Amyg,R_Amyg,L_Thal,R_Thal,L_Caud,R_Caud"
FIRST_LABELS = {10: "L_Thal", 11: "L_Caud", 17: "L_Hipp", 18: "L_Amyg", 49: "R_Thal", 50: "R_Caud", 53: "R_Hipp", 54: "R_Amyg"}
# FIRST volume (mm3) over the CAT12 neuromorphometrics grey matter volume (cm3 x 1000) of the same structure. A good fit sits near 0.8 to 1.7
# (OASIS-1 passers: 0.58 to 2.15), a failed fit far outside. These bounds replace the absolute volume floor, which blanked good FIRST fits of
# very old, atrophied brains (OAS1_0179, 0247, 0339).
BET_RATIO = (0.7, 1.15)   # BET brain volume over CAT12 TIV, a mask above the upper bound kept skull or neck (it broke FAST and FIRST in 19 sessions of the first run)
FIRST_RATIO = {"Hipp": ("Hippocampus", 0.6, 2.0), "Thal": ("Thalamus_Proper", 0.6, 2.0), "Caud": ("Caudate", 0.6, 2.0), "Amyg": ("Amygdala", 0.4, 2.5)}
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
log = logging.getLogger("xtoasis1")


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
    if cdr != cdr:   # NaN, no CDR assessed
        return NO_CDR
    return "Control" if cdr == 0 else "MCI" if cdr == 0.5 else "AD"


def session_dirs():
    """{session id: folder} for every session folder on the discs."""
    return {d.name: d for d in sorted(RAW_DIR.glob("disc*/OAS1_*_MR*")) if d.is_dir()}


def native_image(d):
    """(hdr path, source) of the image of a session: the native space image, else the first raw scan, else (None, None).
    The 4dfp variant of the native image (fdcanon) is not readable and never matches."""
    for pat, src in (("PROCESSED/MPRAGE/SUBJ_111/*_sbj_111.hdr", "sbj_111"), ("RAW/*_mpr-1_anon.hdr", "raw_mpr1")):
        for h in sorted(d.glob(pat)):
            img = h.with_suffix(".img")
            if ".4dfp" not in h.name and img.exists() and img.stat().st_size >= MIN_BYTES:
                return h, src
    return None, None


def read_demographics():
    """(cross-sectional table, reliability table), both indexed by ID."""
    need("pd")
    xl = sorted(META_DIR.glob("oasis_cross-sectional-*.xlsx"))
    main = [p for p in xl if "reliability" not in p.name]
    rel = [p for p in xl if "reliability" in p.name]
    if not main or not rel:
        raise FileNotFoundError(f"need oasis_cross-sectional-....xlsx and oasis_cross-sectional-reliability-....xlsx in {META_DIR}")
    out = []
    for p in (main[0], rel[0]):
        d = pd.read_excel(str(p))
        d.columns = d.columns.str.strip()
        d["ID"] = d["ID"].astype(str).str.strip()
        out.append(d.set_index("ID"))
    return out


def build_manifest():
    """Demographics joined with what is on disk, MR1 first."""
    need("pd")
    main, rel = read_demographics()
    rows, missing = [], []
    for mid, d in session_dirs().items():
        img, src = native_image(d)
        base = mid[:-1] + "1"
        own = mid in main.index
        r = main.loc[mid] if own else (main.loc[base] if base in main.index else None)
        x = rel.loc[mid] if mid in rel.index else r   # eTIV, nWBV, ASF and delay of the session itself
        if img is None or r is None:
            missing.append(mid)
            continue
        visit = int(mid[-1])
        rows.append({"mri_id": mid, "subject_id": mid[:-4], "visit": visit, "is_reliability_repeat": visit > 1, "demo_from_mr1": not own,
                     "delay_days": x.get("Delay"), "cdr": r["CDR"], "label": cdr_to_label(r["CDR"]), "age": r["Age"], "sex": str(r["M/F"]).strip(),
                     "hand": r.get("Hand"), "educ": r.get("Educ"), "ses": r["SES"], "ses_missing": bool(pd.isna(r["SES"])), "mmse": r["MMSE"],
                     "mmse_missing": bool(pd.isna(r["MMSE"])), "etiv": x["eTIV"], "nwbv": x["nWBV"], "asf": x["ASF"],
                     "native_source": src, "raw_path": str(d)})
    m = pd.DataFrame(rows).sort_values(["visit", "subject_id"]).reset_index(drop=True)
    m.to_csv(MANIFEST, index=False)
    log.info(f"Manifest: {len(m)} sessions on disk, {len(missing)} missing {missing[:5]}, labels {m.label.value_counts().to_dict()}, "
             f"image sources {m.native_source.value_counts().to_dict()}, reliability repeats {int(m.is_reliability_repeat.sum())}, "
             f"visits {m.visit.value_counts().sort_index().to_dict()}")
    return m


def oriented_affine(shape, zooms):
    """The Analyze headers carry no orientation, nibabel assumes L,A,S and that is wrong for these files: they are sagittal stacks with the
    first axis toward anterior, the second toward superior and the third toward Z_TOWARD. Origin at the volume centre."""
    vx, vy, vz = (float(z) for z in zooms[:3])
    aff = np.array([[0, 0, (-1.0 if Z_TOWARD == "L" else 1.0) * vz, 0], [vx, 0, 0, 0], [0, vy, 0, 0], [0, 0, 0, 1.0]])
    aff[:3, 3] = -aff[:3, :3] @ ((np.array(shape[:3]) - 1) / 2)
    return aff


def session_t1(mid, sc):
    """The image of one session as a float32 NIfTI in a scratch folder, same voxel values, the true orientation as the affine and the
    array reordered to RAS."""
    need("pd", "np", "nib")
    row = pd.read_csv(MANIFEST).set_index("mri_id").loc[mid]
    img, _ = native_image(Path(row.raw_path))
    if img is None:
        raise FileNotFoundError(f"no readable image for {mid}")
    im = nib.load(str(img))
    a = np.squeeze(im.get_fdata(dtype=np.float32))   # the Analyze volume loads as (X, Y, Z, 1)
    if a.ndim != 3:
        raise ValueError(f"unexpected shape {a.shape} in {img.name}")
    t1 = sc / f"{mid}_T1w.nii.gz"
    t1.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.as_closest_canonical(nib.Nifti1Image(a, oriented_affine(a.shape, im.header.get_zooms()))), str(t1))
    return t1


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


def fsl_row(work):
    """FIRST subcortical volumes and FAST tissue volumes of one session, as a dict, when both outputs are complete."""
    need("np", "nib")
    seg = work / "first_all_fast_firstseg.nii.gz"
    pve = [work / f"fast_pve_{i}.nii.gz" for i in range(3)]
    if not all(p.exists() for p in pve):
        raise RuntimeError("FAST output incomplete")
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
    """BET brain volume (the FAST tissue total) over the CAT12 TIV. About 0.98 for a clean mask, far above 1 when BET kept skull or neck."""
    return (d["fast_vol_csf"] + d["fast_vol_gm"] + d["fast_vol_wm"]) / 1000 / cat["cat12_vol_TIV"]


def fsl_state(mid):
    """'missing' (no fsl json), 'retry' (a json from before the BET size check, with a failed FIRST fit or a BET brain much larger than the
    TIV) or 'done'."""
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
    """The skull stripped brain for FAST and FIRST. BET -R first, then -B, then BET -R on the head cropped by robustfov (BET can keep neck
    and skull in these images). The first mask whose volume is within BET_RATIO of the CAT12 TIV wins, else the one nearest 0.97.
    Returns (path, mode, volume over TIV)."""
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
    FIRST on the aligned brain. Fixes the crashes and the tiny or doubled fits of the direct route (the same fix as in ds000171)."""
    for p in work.glob("first*"):
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    mni = work / "brain_mni.nii.gz"
    sh(f"flirt -in {q(brain)} -ref ${{FSLDIR}}/data/standard/MNI152_T1_1mm_brain -out {q(mni)} -dof 6 "
       f"-searchrx -45 45 -searchry -45 45 -searchrz -45 45 -interp spline")   # the image axes are already right, a wide search fitted brains rotated 180 degrees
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
        if fsl_state(mid) != "done":
            cat = json.loads(feat(mid, "cat12").read_text())
            brain, bet_mode, ratio = make_brain(mid, t1, sc, cat["cat12_vol_TIV"])
            sh(f"fast -t 1 -n 3 -o {q(work / 'fast')} {q(brain)}")
            sh(f"run_first_all -b -m fast -i {q(brain)} -o {q(work / 'first')} -s {FIRST_STRUCTURES}")   # BET brain with -b, the whole head registration failed on an oblique T1 in ds000171
            row, route = fsl_row(work), "direct"
            bad = first_flags({**row, **cat})
            if bad:
                log.warning(f"[{mid}] FIRST direct route outside the CAT12 ratio band on BET mode {bet_mode} (brain over TIV {ratio:.2f}): {bad}, "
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


UNITS = {"struct": unit_struct, "ant1": unit_ant1, "ant2": unit_ant2}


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
        ft[["mri_id"] + roi].to_csv(OUT_DIR / "oasis1_cat12_roi.csv", index=False)
    man["n_visits"] = man.groupby("subject_id").visit.transform("count")
    man["baseline"] = man.visit == 1
    df = man.merge(ft.drop(columns=roi), on="mri_id", how="inner")
    if "fast_vol_gm" in df:   # sessions from before the rigid route have no route in their json, they used the direct one
        df["first_route"] = (df["first_route"] if "first_route" in df else pd.Series(index=df.index, dtype=object)).fillna("direct").where(df.fast_vol_gm.notna())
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
    df.to_csv(OUT_DIR / "oasis1_feature_matrix.csv", index=False, float_format="%.6g")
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


def same(a, b):
    import numpy as _np
    return int((~_np.isclose(a, b, rtol=1e-5, atol=1e-9, equal_nan=True)).sum())


def check_matrix(chk, fm):
    """Demographics read again from the two xlsx files, the image source from the disc, the QC blanking and the derived hippocampus columns."""
    main, rel = read_demographics()
    sess = session_dirs()
    chk("sessions in the matrix, sessions on the discs with an image", len(fm), sum(native_image(d)[0] is not None for d in sess.values()), show=True)
    chk("no duplicate sessions", fm.mri_id.is_unique, True)
    chk("reliability sessions in the matrix, rows of the reliability xlsx", int(fm.is_reliability_repeat.sum()), len(rel), show=True)
    chk("native_source is raw_mpr1 only where the native image is unreadable", sorted(fm.mri_id[fm.native_source == "raw_mpr1"]), sorted(m for m, d in sess.items() if native_image(d)[1] == "raw_mpr1" and m in set(fm.mri_id)), show=True)
    log.info(f"INFO labels {fm.label.value_counts().to_dict()} (NoCDR is a session without a CDR assessment, not a diagnosis)")
    m1 = fm[~fm.is_reliability_repeat]
    raw = main.loc[m1.mri_id]
    bad = {dst: same(pd.to_numeric(raw[src], errors="coerce").to_numpy(float), pd.to_numeric(m1[dst], errors="coerce").to_numpy(float))
           for src, dst in (("Age", "age"), ("Educ", "educ"), ("SES", "ses"), ("MMSE", "mmse"), ("CDR", "cdr"), ("eTIV", "etiv"), ("nWBV", "nwbv"), ("ASF", "asf"), ("Delay", "delay_days"))}
    bad["sex"] = int((raw["M/F"].astype(str).str.strip().to_numpy() != m1.sex.astype(str).to_numpy()).sum())
    bad["label"] = int((raw["CDR"].map(cdr_to_label).to_numpy() != m1.label.to_numpy()).sum())
    chk(f"MR1 demographic cells that differ from the cross-sectional xlsx {bad}", sum(bad.values()), 0, show=True)
    m2 = fm[fm.is_reliability_repeat]
    r2 = rel.loc[m2.mri_id]
    b1 = main.loc[[i[:-1] + "1" for i in m2.mri_id]]
    bad2 = {dst: same(pd.to_numeric(r2[src], errors="coerce").to_numpy(float), pd.to_numeric(m2[dst], errors="coerce").to_numpy(float))
            for src, dst in (("eTIV", "etiv"), ("nWBV", "nwbv"), ("ASF", "asf"), ("Delay", "delay_days"))}
    bad2.update({dst: same(pd.to_numeric(b1[src], errors="coerce").to_numpy(float), pd.to_numeric(m2[dst], errors="coerce").to_numpy(float))
                 for src, dst in (("Age", "age"), ("CDR", "cdr"), ("Educ", "educ"), ("SES", "ses"))})
    chk(f"MR2 cells that differ from the reliability xlsx (volumes) or from the same subject's MR1 (age, CDR, education, SES) {bad2}", sum(bad2.values()), 0, show=True)
    chk("MR2 sessions flagged demo_from_mr1 (only those with no row of their own in the cross-sectional xlsx)", int(m2.demo_from_mr1.sum()), sum(i not in main.index for i in m2.mri_id), show=True)
    chk("baseline flag equals visit 1", int((fm.baseline != (fm.visit == 1)).sum()), 0)
    chk("n_visits equals the sessions per subject", int((fm.n_visits != fm.groupby("subject_id").mri_id.transform("count")).sum()), 0)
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
    log.info("CHECK files group done")


def check_raw_headers(chk, fm):
    """Every image of every session: shape and voxel size of its source (native 256 x 256 x 160 at 1 mm, raw 256 x 256 x 128 at 1 x 1 x 1.25),
    the header orientation nibabel reports (L,A,S is its default for Analyze files, not a measurement) and the orientation after our conversion (R,A,S)."""
    need("nib")
    sess = session_dirs()
    want = {"sbj_111": ((256, 256, 160), (1.0, 1.0, 1.0)), "raw_mpr1": ((256, 256, 128), (1.0, 1.0, 1.25))}
    bad_ax, bad_grid = [], []
    for mid, src in zip(fm.mri_id, fm.native_source):
        h = nib.load(str(native_image(sess[mid])[0]))
        if nib.aff2axcodes(h.affine) != ("L", "A", "S") or nib.aff2axcodes(nib.as_closest_canonical(nib.Nifti1Image(np.zeros((2, 2, 2), np.uint8), oriented_affine(h.shape, h.header.get_zooms()))).affine) != ("R", "A", "S"):
            bad_ax.append(mid)
        if (tuple(h.shape[:3]), tuple(round(float(z), 3) for z in h.header.get_zooms()[:3])) != want[src]:
            bad_grid.append(mid)
    chk(f"sessions whose header or converted orientation is not the expected L,A,S and R,A,S {bad_ax[:5]}", len(bad_ax), 0, show=True)
    chk(f"sessions whose image differs in shape or voxel size from its source type {bad_grid[:5]}", len(bad_grid), 0, show=True)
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
    chk("subjects whose TIV differs by more than 10% between the MR1 and MR2 sessions", int((spread > 0.10).sum()), 0, show=True)
    if len(spread):
        log.info(f"INFO TIV spread inside a subject (reliability pairs): median {spread.median():.3f}, max {spread.max():.3f} ({spread.idxmax()})")
    log.info(f"INFO nWBV against age r={fm.nwbv.corr(fm.age):.3f}, CAT12 grey matter against age r={fm.cat12_vol_abs_CGW_gm.corr(fm.age):.3f} (both negative across the lifespan)")
    d["hip_cat12"] = d["cat12roi_neuromorphometrics_Vgm_Left_Hippocampus"] + d["cat12roi_neuromorphometrics_Vgm_Right_Hippocampus"]
    for name, col in (("CAT12", "hip_cat12"), ("FIRST", "hippo_first_vol_bilateral")):
        ch = d.groupby("subject_id")[col].pct_change(fill_method=None).abs()
        log.info(f"INFO {name} hippocampus changes over 25% between consecutive visits (review these, atrophy rarely does that): {d.mri_id[ch > 0.25].tolist()}")
    log.info(f"INFO sessions whose BET brain is over {BET_RATIO[1]} of the TIV (FAST values of these are unreliable): {d.mri_id[d.bet_over_tiv > BET_RATIO[1]].tolist()}")
    kept = d[d.first_qc_pass.astype(bool)]
    chk("kept FIRST sessions with a structure outside the CAT12 ratio band", sum(bool(first_flags(r)) for r in kept.to_dict("records")), 0, show=True)
    log.info(f"INFO sessions with blanked FIRST volumes (failed on both routes): {d.mri_id[~d.first_qc_pass.astype(bool)].tolist()}")
    chk("ANTs against CAT12 thickness, r above 0.6",float(fm.ants_thk_mean.corr(fm.cat12_dist_thickness_mean) > 0.6), 1, show=True)
    chk("FIRST against CAT12 hippocampus, r above 0.6", float(d.hippo_first_vol_bilateral.corr(d.hip_cat12) > 0.6), 1, show=True)
    log.info(f"INFO r ANTs thickness vs CAT12 thickness {fm.ants_thk_mean.corr(fm.cat12_dist_thickness_mean):.3f}, FIRST vs CAT12 hippocampus "
             f"{d.hippo_first_vol_bilateral.corr(d.hip_cat12):.3f}, DKT vs CAT12 hippocampus "
             f"{(d.dkt_vol_L_hippocampus + d.dkt_vol_R_hippocampus).corr(d.hip_cat12):.3f}")
    log.info("CHECK consistency group done")


def check_struct_rerun(chk, mid):
    """One session again from the disc image: BET, FAST, FIRST, then fslstats instead of nibabel and bincount.
    Compared with the json the pipeline wrote (not the matrix, where failed FIRST values are blanked)."""
    old = json.loads(feat(mid, "fsl").read_text())
    tmp = OUT_DIR / "check_tmp" / mid
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        t1 = session_t1(mid, tmp)   # the conversion is the same code, everything after it is run again
        sh(f"bet {q(t1)} {q(tmp / 'brain')} -R -f {BET_FRAC}")
        sh(f"fast -t 1 -n 3 -o {q(tmp / 'fast')} {q(tmp / 'brain.nii.gz')}")
        sh(f"run_first_all -b -m fast -i {q(tmp / 'brain.nii.gz')} -o {q(tmp / 'first')} -s {FIRST_STRUCTURES}")
        seg = tmp / "first_all_fast_firstseg.nii.gz"
        for k, n in FIRST_LABELS.items():
            chk(f"{mid} first_{n}", old[f"first_vol_{n}"], fsl_stats(seg, "-l", k - 0.5, "-u", k + 0.5, "-V")[1], rel=0.01, tol=1.0, show=True)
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
    fm = pd.read_csv(OUT_DIR / "oasis1_feature_matrix.csv")
    roi = pd.read_csv(OUT_DIR / "oasis1_cat12_roi.csv")
    chk, res = make_chk()
    base = fm.mri_id.iloc[0]
    raw1 = fm.mri_id[fm.native_source == "raw_mpr1"]   # one of the two sessions that use the raw scan tests that conversion path
    ok_first = [m for m, p, rt, bm in zip(fm.mri_id, fm.first_qc_pass.astype(bool), fm.first_route, fm.bet_mode) if p and rt == "direct" and bm == "R"]   # the rerun uses BET -R and the direct route
    sessions = [m for m in dict.fromkeys([base] + raw1.tolist()[:1]) if m in ok_first]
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
    bad = [f"{t} not on PATH" for t in ("run_first_all", "fast", "bet", "flirt") if not shutil.which(t)]
    bad += [str(p) for p in (CAT12_SCRIPT, CAT12_ENIGMA_BATCH, MCR_PATH) if not p.exists()]
    if bad:
        sys.exit("preflight failed:\n  " + "\n  ".join(bad))


def main():
    args = sys.argv[1:]
    if "check" in args:
        return sys.exit(0 if run_check("quick" in args) else 1)
    if "preview" in args:
        mid = next(a for a in args if a.startswith("OAS1_"))
        man = build_manifest()
        need("np", "nib")
        out = session_t1(mid, OUT_DIR / "preview")
        return log.info(f"written {out}, open it with: fsleyes {out}")
    if "prune" in args:
        for d in sorted(CAT_DIR.glob("*/cat12")):
            prune_cat12(d.resolve())
        return log.info("CAT12 folders pruned to the XML reports")
    if "assemble" not in args:
        ant_only = "ant" in args or "ants" in args
        stage_list = (["struct"] if not ant_only else []) + (["ant"] if ant_only or "noant" not in args else [])
        lim = next((int(a[1:]) for a in args if re.fullmatch(r"-\d+", a)), None)   # -N: stop each stage after N units
        log.info(f"script build {BUILD}, stages {stage_list}, {MAX_CORES} cores, limits struct {STRUCT_LIMIT_GB} GB and ant {ANT_LIMIT_GB} GB, "
                 f"machine floor {MIN_AVAILABLE_GB} GB available")
        preflight()
        man = build_manifest()
        for stage in stage_list:
            run_stage(stage, man, lim)
        shutil.rmtree(ANT_TMP, ignore_errors=True) if all(feat(m, "dkt").exists() for m in man.mri_id) else None
    assemble()


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--unit":
        worker(sys.argv[2], sys.argv[3])
    else:
        main()
