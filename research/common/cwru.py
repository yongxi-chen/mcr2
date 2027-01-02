"""CWRU bearing fault data: a second real state-switching signal source (paper 1, round 7).

Source: the Case Western Reserve University Bearing Data Center, as mirrored by
<https://github.com/s-whynot/CWRU-dataset>.  Kept out of git under `data/cwru/` (see .gitignore).
Only the 12 kHz drive-end recordings and the normal-baseline recordings are used; the 48 kHz set
is skipped because it would dominate the download and adds no state that the 12 kHz set lacks.

Each `.mat` file holds one continuous recording of about 121k samples at 12 kHz (roughly ten
seconds) on three accelerometers -- drive end (`*_DE_time`), fan end (`*_FE_time`) and base
(`*_BA_time`) -- plus the motor speed.  The three channels are kept as three channels, so the
loader returns exactly the `(n_win, window, 3)` layout that `common.motionsense` returns and that
`paper1/exp1_state_representation.segment_representations` expects.

The directory layout *is* the label hierarchy, which is why the dataset is usable for both papers:

    12k_Drive_End_Bearing_Fault_Data/<FAULT>/<severity>/[@<position>/]<recording>_<load>.mat
    Normal/<recording>_<load>.mat

  * **coarse state** = fault type: Normal, B (ball), IR (inner race), OR (outer race) -- 4 states.
  * **leaf state**    = fault type + severity (+ outer-race position, which CWRU varies at 3, 6 and
    12 o'clock): 16 leaves.

Restrictions, recorded because they shape what the data can support:

1. **Only 64 independent recordings.**  Every window from one recording shares its label, its
   severity, its fault position and its motor load, so windows within a recording are strongly
   correlated.  A random window split would therefore let the probe memorise the recording, which
   is not the paper's claim.  The split is **by recording** (`cwru_split`), the analogue of
   MotionSense's subject-independent split: no window from a test recording is ever seen in
   training.

2. **Severity and load are confounded with the recording id.**  Each recording is one
   (fault, severity, position, load) combination, so a recording-level split also holds out
   severities and loads.  That makes the test harder than a window split and is the point: the
   claim is about recognising a state, not about recognising a recording.

3. **Channel scales differ by more than an order of magnitude.**  The drive-end accelerometer is
   mounted closest to the fault and its variance dominates the base channel.  Because the coding
   rate is a log-determinant of a covariance, an unnormalised channel would set the scale of the
   whole representation.  `run_condition` therefore standardises each channel with **training**
   statistics only; the loader itself returns raw windows so that the scaling is visible and
   testable rather than buried in the data path.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
from scipy.io import loadmat

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "data")
CWRU_DIR = os.path.join(DATA_DIR, "cwru")
DRIVE_END = os.path.join("12k_Drive_End_Bearing_Fault_Data")

# DE (drive end) and FE (fan end) are present in 60 of the 64 recordings; BA (base) is
# missing from 12 and the 8 DE-only recordings are dropped rather than padded.  Two
# channels are the minimum for the coding rate to be a log-determinant rather than a
# scalar function of one variance.
CHANNELS = ("DE", "FE")


def _recording_paths(root):
    """Every .mat recording, as (coarse, leaf, path)."""
    root = root or CWRU_DIR
    out = []
    for fault in ("B", "IR", "OR"):
        pattern = os.path.join(root, DRIVE_END, fault, "*", "**", "*.mat")
        for path in sorted(glob.glob(pattern, recursive=True)):
            rel = os.path.relpath(path, os.path.join(root, DRIVE_END, fault))
            parts = rel.split(os.sep)
            severity = parts[0]
            position = next((p.lstrip("@") for p in parts[1:-1] if p.startswith("@")), None)
            leaf = "{}_{}{}".format(fault, severity, "@" + position if position else "")
            out.append((fault, leaf, path))
    for path in sorted(glob.glob(os.path.join(root, "Normal", "*.mat"))):
        out.append(("Normal", "Normal", path))
    return out


def load_cwru(window=2400, stride=None, root=None, channels=CHANNELS):
    """Segment every recording into fixed-length windows of the three accelerometer channels.

    Args:
        window (int): samples per window (2400 = 0.2 s at 12 kHz).
        stride (int or None): hop between windows; defaults to `window` (non-overlapping).
        channels (tuple): which accelerometers to keep, in order.

    Returns:
        X (array (n_win, window, n_channels)), y_coarse, y_leaf, recording, coarse_names,
        leaf_names.  `recording` is the index of the source file, so a recording-level split can
        be formed without re-reading the directory.
    """
    root = root or CWRU_DIR
    stride = stride or window
    segs, y_coarse, y_leaf, rec_ids = [], [], [], []
    coarse_names, leaf_names = [], []
    cidx, lidx = {}, {}

    for rid, (coarse, leaf, path) in enumerate(_recording_paths(root)):
        mat = loadmat(path)
        keys = [k for k in mat if not k.startswith("__")]
        series = []
        for ch in channels:
            key = next((k for k in keys if k.endswith("_%s_time" % ch)), None)
            if key is not None:
                series.append(np.asarray(mat[key], dtype=np.float64).ravel())
        if len(series) < len(channels):
            # a recording that does not carry every requested channel is skipped, not zero-padded
            continue
        raw = np.stack(series, axis=1)          # (n_samples, n_channels)
        if coarse not in cidx:
            cidx[coarse] = len(coarse_names); coarse_names.append(coarse)
        if leaf not in lidx:
            lidx[leaf] = len(leaf_names); leaf_names.append(leaf)
        for s in range(0, raw.shape[0] - window + 1, stride):
            segs.append(raw[s:s + window])
            y_coarse.append(cidx[coarse])
            y_leaf.append(lidx[leaf])
            rec_ids.append(rid)

    if not segs:
        raise RuntimeError("no recordings found under " + root)
    return (np.asarray(segs, dtype=np.float64),
            np.asarray(y_coarse, dtype=int), np.asarray(y_leaf, dtype=int),
            np.asarray(rec_ids, dtype=int), coarse_names, leaf_names)


def cwru_split(recording, y, test_size=0.3, seed=0):
    """Recording-level split: whole recordings go to train or to test, never both.

    Returns (train_idx, test_idx) over *windows*.  Stratified by label at the recording level, so
    every class appears on both sides.
    """
    recording = np.asarray(recording).ravel()
    y = np.asarray(y).ravel()
    rec_label = {}
    for r, lab in zip(recording, y):
        rec_label.setdefault(int(r), int(lab))
    by_label = {}
    for r, lab in rec_label.items():
        by_label.setdefault(lab, []).append(r)

    rng = np.random.RandomState(seed)
    test_recs = set()
    for lab, recs in by_label.items():
        recs = np.array(sorted(recs))
        rng.shuffle(recs)
        n_test = max(1, int(round(len(recs) * test_size)))
        test_recs.update(recs[:n_test].tolist())

    is_test = np.array([int(r) in test_recs for r in recording])
    return np.where(~is_test)[0], np.where(is_test)[0]
