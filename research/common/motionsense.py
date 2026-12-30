"""MotionSense: real segmented accelerometer data with activity labels (paper 1, round 5).

Source: Malekzadeh et al., "MotionSense: A Dataset for Human Activity and Attribute Recognition"
(2020), <https://github.com/mmalekzadeh/motion-sense>, file `data/B_Accelerometer_data.zip`
(kept out of git under `data/`, see .gitignore).

Layout after unzipping: `B_Accelerometer_data/<activity>_<trial>/sub_<subject>.csv`, one row per
sample at 50 Hz with columns `x,y,z` (accelerometer, in g).  Six activities -- `dws` downstairs,
`ups` upstairs, `sit`, `std` standing, `wlk` walking, `jog` -- over 24 subjects and 2-3 trials
each, 360 files in total.

This is the real-data counterpart of `switching_system`: fixed-length windows of a 3-channel
signal, each window labelled with the activity that produced it.  The paper-1 question is whether
the configuration probabilities *plus* the within-configuration coding rate give a better activity
representation than the probabilities alone, so the split is **subject-independent** -- a window
from a test subject must never appear in training, otherwise the probe can memorise the subject.
"""
from __future__ import annotations

import glob
import os

import numpy as np

ACTIVITIES = ["dws", "ups", "sit", "std", "wlk", "jog"]
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "data")
ACCEL_ROOT = os.path.join(DATA_DIR, "accel", "B_Accelerometer_data")


def load_motionsense(root=None, window=128, stride=None, min_len=None):
    """Segment every recording into fixed-length windows.

    Parameters:
        root (str or None): the `B_Accelerometer_data` directory.
        window (int): samples per window (128 = 2.56 s at 50 Hz).
        stride (int or None): hop between windows; defaults to `window` (non-overlapping).
        min_len (int or None): drop recordings shorter than this; defaults to `window`.

    Returns:
        X (array (n_win, window, 3)): the windows.
        y (array (n_win,)): activity index into `ACTIVITIES`.
        subject (array (n_win,)): subject id 1-24, for the subject-independent split.
        trial (array (n_win,)): trial id, so a trial can be held out as well.
    """
    root = root or ACCEL_ROOT
    stride = stride or window
    min_len = min_len or window
    segs, acts, subs, trials = [], [], [], []
    for path in sorted(glob.glob(os.path.join(root, "*", "sub_*.csv"))):
        folder = os.path.basename(os.path.dirname(path))
        act, trial = folder.split("_")[0], int(folder.split("_")[1])
        sub = int(os.path.basename(path)[4:-4])
        raw = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(1, 2, 3))
        if raw.ndim != 2 or raw.shape[0] < min_len:
            continue
        for s in range(0, raw.shape[0] - window + 1, stride):
            segs.append(raw[s:s + window])
            acts.append(ACTIVITIES.index(act))
            subs.append(sub)
            trials.append(trial)
    return (np.asarray(segs, dtype=np.float64), np.asarray(acts), np.asarray(subs),
            np.asarray(trials))


def subject_split(subject, n_train_subjects=16, seed=0):
    """Subject-independent train/test split: the first `n_train_subjects` subjects train.

    Returns (train_idx, test_idx).  No window from a test subject is ever seen in training.
    """
    order = np.unique(subject)
    rng = np.random.RandomState(seed)
    order = rng.permutation(order)
    train_subjects = set(order[:n_train_subjects].tolist())
    is_train = np.array([s in train_subjects for s in subject])
    return np.where(is_train)[0], np.where(~is_train)[0]
