"""Load exported runs and prepare them for plotting (no plotting code here)."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

DATA_DIR = Path(__file__).resolve().parent / 'data'


def list_runs(root=DATA_DIR):
    """{folder name: meta} for every complete export."""
    return {p.parent.name: json.loads(p.read_text(encoding='utf-8'))
            for p in sorted(Path(root).glob('*/meta.json'))}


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
