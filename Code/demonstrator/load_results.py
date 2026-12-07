"""Load exported runs and prepare them for plotting (no plotting code here)."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

DATA_DIR = Path(__file__).resolve().parent / 'data'


def list_runs(root=DATA_DIR):
    """{folder name: meta} for every complete export."""
    runs = {p.parent.name: json.loads(p.read_text(encoding='utf-8')) for p in sorted(Path(root).glob('*/meta.json'))}
    return {name: meta for name, meta in runs.items() if 'method' in meta}  # data/eeg/meta.json is not a run


def load_subject(run, subject, root=DATA_DIR):
    with np.load(Path(root) / run / f'{subject}.npz') as z:
        d = {k: z[k] for k in z.files}
    for k in ('fs', 'start_s', 'end_s'):
        d[k] = float(d[k])
    return d


def run_length(labels):
    """(start index, end index, label) of each run of identical labels; removed samples (-1) are left out."""
    if len(labels) == 0:
        return (np.array([], int),) * 3
    edges = np.flatnonzero(np.diff(labels)) + 1
    starts, ends = np.r_[0, edges], np.r_[edges, len(labels)]
    keep = labels[starts] >= 0
    return starts[keep], ends[keep], labels[starts][keep]


def coverage(labels, fs, K, step_s=0.25, window_s=2.0):
    """Fraction of the labelled samples of each state in a sliding window.
    Returns window centres (s from the window start) and (n, K); rows without labelled samples are NaN."""
    n = len(labels)
    t = np.arange(step_s / 2, n / fs, step_s)
    onehot = np.zeros((n + 1, K))
    valid = np.flatnonzero(labels >= 0)
    onehot[valid + 1, labels[valid]] = 1
    cum = onehot.cumsum(axis=0)
    lo = np.clip(np.round((t - window_s / 2) * fs).astype(int), 0, n)
    hi = np.clip(np.round((t + window_s / 2) * fs).astype(int), 0, n)
    counts = cum[hi] - cum[lo]
    total = counts.sum(axis=1, keepdims=True)
    return t, np.divide(counts, total, out=np.full_like(counts, np.nan), where=total > 0)


def _overlap(ref, new, runs, root):
    """C[i, j]: number of time points where the reference is in state i and the new run in state j."""
    C = np.zeros((runs[ref]['K'], runs[new]['K']))
    for subject in sorted(set(runs[ref]['subjects']) & set(runs[new]['subjects'])):
        a, b = load_subject(ref, subject, root), load_subject(new, subject, root)
        t = b['start_s'] + (np.arange(len(b['labels'])) + 0.5) / b['fs']  # absolute time of each new sample
        i = np.floor((t - a['start_s']) * a['fs']).astype(int)
        inside = (i >= 0) & (i < len(a['labels']))
        za, zb = a['labels'][i[inside]], b['labels'][inside]
        ok = (za >= 0) & (zb >= 0)
        np.add.at(C, (za[ok], zb[ok]), 1)
    return C


def _template_similarity(meta_ref, meta_new):
    """Absolute spatial correlation between the templates, on the shared channels."""
    common = [c for c in meta_ref['ch_names'] if c in meta_new['ch_names']]

    def unit(meta):
        G = np.array(meta['templates'])[:, [meta['ch_names'].index(c) for c in common]]
        G = G - G.mean(axis=1, keepdims=True)
        return G / np.linalg.norm(G, axis=1, keepdims=True)

    return np.abs(unit(meta_ref) @ unit(meta_new).T)


def match_states(ref, new, runs, root=DATA_DIR):
    """Colour index of each state of `new`, matched one-to-one to the states of `ref` (same method).
    Returns (colour index per new state, {new state: (ref state, score)}).
    Score: HMM, share of the time of the new state spent in the matched reference state (computed on the shared
    subjects); microstates, |spatial correlation|. Unmatched states get new colour indices."""
    assert runs[ref]['method'] == runs[new]['method']
    if runs[new]['method'] == 'microstates':
        S = _template_similarity(runs[ref], runs[new])
        score = S
    else:
        S = _overlap(ref, new, runs, root)
        score = S / np.maximum(S.sum(axis=0, keepdims=True), 1)
    colour, info = [None] * runs[new]['K'], {}
    for i, j in zip(*linear_sum_assignment(S, maximize=True)):
        if S[i, j] > 0:
            colour[j] = int(i)
            info[int(j)] = (int(i), float(score[i, j]))
    next_free = runs[ref]['K']
    for j in range(len(colour)):
        if colour[j] is None:
            colour[j], next_free = next_free, next_free + 1
    return colour, info


# ---------------------------------------------------------------------------------------------------------------
# EEG excerpts (written by export_eeg.py)

def list_eeg(root=DATA_DIR):
    """Meta of the EEG export ({'ch_names': [...], 'subjects': [...]}), None if export_eeg.py has not been run."""
    p = Path(root) / 'eeg' / 'meta.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def load_eeg(subject, root=DATA_DIR):
    """{'signal': (n_channels, n_samples) in uV, 'fs', 'start_s', 'ch_names'}; None when the subject has no EEG file."""
    p = Path(root) / 'eeg' / f'{subject}.npz'
    if not p.exists():
        return None
    with np.load(p) as z:
        d = {k: z[k] for k in z.files}
    d['fs'], d['start_s'] = float(d['fs']), float(d['start_s'])
    d['ch_names'] = [str(c) for c in d['ch_names']]
    return d


def eeg_slice(sig, fs, t0, t1, max_pts=3000):
    """Samples of sig in [t0, t1) s (from the start of sig), min/max-decimated when there are too many to draw.
    Returns times (s from the start of sig) and values."""
    i0, i1 = max(int(np.floor(t0 * fs)), 0), min(int(np.ceil(t1 * fs)), len(sig))
    y = np.asarray(sig[i0:i1], float)
    if len(y) == 0:
        return np.array([]), y
    t = (i0 + np.arange(len(y))) / fs
    if len(y) <= 2 * max_pts:
        return t, y
    k = len(y) // max_pts
    m = len(y) // k * k
    yb, tb = y[:m].reshape(-1, k), t[:m].reshape(-1, k)
    r = np.arange(len(yb))
    a, b = np.minimum(yb.argmin(1), yb.argmax(1)), np.maximum(yb.argmin(1), yb.argmax(1))  # keep the peaks, in time order
    return np.column_stack([tb[r, a], tb[r, b]]).ravel(), np.column_stack([yb[r, a], yb[r, b]]).ravel()


# ---------------------------------------------------------------------------------------------------------------
# Drawing helpers

def state_runs(labels, fs, t0, t1, K, max_runs=1500, max_bins=800):
    """Runs of identical states in [t0, t1) s from the start of the labels, as (start s, end s, state).
    When there are more than max_runs (100 Hz microstates over minutes), the most frequent state of each of at most
    max_bins bins is returned instead. Removed samples (-1) are left out."""
    none = (np.array([]), np.array([]), np.array([], int))
    i0, i1 = max(int(np.floor(t0 * fs)), 0), min(int(np.ceil(t1 * fs)), len(labels))
    if i1 <= i0:
        return none
    seg = np.asarray(labels[i0:i1]).astype(int)
    s, e, st = run_length(seg)
    if len(s) <= max_runs:
        return (i0 + s) / fs, (i0 + e) / fs, st
    binlen = int(np.ceil(len(seg) / max_bins))
    nb = -(-len(seg) // binlen)
    counts, ok = np.zeros((nb, K)), seg >= 0
    np.add.at(counts, (np.arange(len(seg))[ok] // binlen, seg[ok]), 1)
    dom = np.where(counts.sum(axis=1) > 0, counts.argmax(axis=1), -1)
    s, e, st = run_length(dom)
    return (i0 + s * binlen) / fs, (i0 + np.minimum(e * binlen, len(seg))) / fs, st


def parse_time(text):
    """'h:mm:ss', 'mm:ss' or a number of minutes -> seconds; None when it cannot be read."""
    try:
        parts = [float(p) for p in str(text).strip().split(':')]
    except ValueError:
        return None
    if not 1 <= len(parts) <= 3 or any(p < 0 for p in parts):
        return None
    if len(parts) == 1:
        return parts[0] * 60
    total = 0.0
    for p in parts:
        total = total * 60 + p
    return total


def fmt_time(s):
    s = int(round(s))
    return f'{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}'


def time_ticks(t0, t1, target=6):
    """Tick positions (s) and their hh:mm:ss labels for the range [t0, t1]."""
    step = next((s for s in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800) if (t1 - t0) / s <= target), 3600)
    vals = np.arange(np.ceil(t0 / step) * step, t1 + 1e-9, step)
    return vals.tolist(), [fmt_time(v) for v in vals]


def load_presses(root=DATA_DIR):
    """{(subject, session): {'Response': times, 'Reset': times}}, times in s from the recording start; None when
    export_presses.py has not been run."""
    p = Path(root) / 'presses.csv'
    if not p.exists():
        return None
    out = {}
    with open(p, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            out.setdefault((r['subname'], r['session']), {}).setdefault(r['event'], []).append(float(r['onset_abs_s']))
    return {k: {e: np.array(sorted(v)) for e, v in d.items()} for k, d in out.items()}
