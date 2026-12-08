"""Compare the preprocessing methods (baseline, ocular_ica, autoreject, rare_state).

Scorecard computed from the runs exported for the demonstrator (demonstrator/data/hmm__*): each subject has the HMM state
of every sample of its window on the 4 Hz grid (-1 = sample removed by the preprocessing) and the scored 30-s epochs.
The functions use numpy and pandas only. A run is one fitted HMM per method, so run-to-run variation of the fit itself
(see seed_stability in the notebook) has to be read next to any difference between methods.
"""
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = ['W', '1', '2', '3']
STAGE_LABEL = {'W': 'W', '1': 'N1', '2': 'N2', '3': 'N3'}


# ---------------------------------------------------------------------------------------------------------------
# Reproducible fits

@contextmanager
def seeded_default_rng(seed):
    """glhmm draws the initial state sequence of every fit from an unseeded np.random.default_rng(), so
    np.random.seed does not make a fit reproducible. Inside this block every default_rng() call returns one shared
    generator seeded with `seed`: the repetitions of a fit still differ from each other, but the whole fit repeats exactly.
    It only works if glhmm calls np.random.default_rng() at run time: check it with a double fit (see the notebook)."""
    rng, original = np.random.default_rng(seed), np.random.default_rng
    np.random.default_rng = lambda *args, **kwargs: rng
    try:
        yield rng
    finally:
        np.random.default_rng = original


# ---------------------------------------------------------------------------------------------------------------
# Label-free comparison of two state sequences

def nmi(a, b):
    """Normalised mutual information 2 I(A;B) / (H(A) + H(B)) of two label sequences (non-negative integers).
    State numbers are arbitrary, so no matching of the states is needed. 1: same partition, 0: independent."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    assert len(a) == len(b) and len(a) > 0 and a.min() >= 0 and b.min() >= 0
    C = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(C, (a, b), 1)
    P = C / C.sum()
    pa, pb = P.sum(axis=1), P.sum(axis=0)
    nz = P > 0
    mi = float((P[nz] * np.log(P[nz] / np.outer(pa, pb)[nz])).sum())
    ha = float(-(pa[pa > 0] * np.log(pa[pa > 0])).sum())
    hb = float(-(pb[pb > 0] * np.log(pb[pb > 0])).sum())
    return 1.0 if ha + hb == 0 else 2 * mi / (ha + hb)


def pairwise_nmi(paths):
    """(n, n) matrix of the NMI between the state sequences of n fits (e.g. one per seed)."""
    n = len(paths)
    M = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = nmi(paths[i], paths[j])
    return M


# ---------------------------------------------------------------------------------------------------------------
# Loading the exported runs

def find_run(data_dir, method, K, covtype, stage):
    """Folder name of the most recent exported HMM run of this preprocessing method, K, covtype and stage (None if none).
    Runs exported before the comparison have no 'preproc' parameter: they are the baseline."""
    found = []
    for f in Path(data_dir).glob('hmm__*/meta.json'):
        meta = json.loads(f.read_text(encoding='utf-8'))
        p = meta.get('params', {})
        if (meta.get('method') == 'hmm' and meta.get('K') == K and p.get('covtype') == covtype
                and p.get('stage') == stage and p.get('preproc', 'baseline') == method):
            found.append((f.stat().st_mtime, f.parent.name))
    return max(found)[1] if found else None


def load_run(data_dir, run):
    """{subject: dict(labels, fs, start_s, hyp_on, hyp_off, hyp_stage)} of one exported run."""
    meta = json.loads((Path(data_dir) / run / 'meta.json').read_text(encoding='utf-8'))
    out = {}
    for s in meta['subjects']:
        f = Path(data_dir) / run / f'{s}.npz'
        if f.exists():
            with np.load(f) as z:
                d = {k: z[k] for k in z.files}
            d['labels'] = d['labels'].astype(int)
            d['fs'], d['start_s'] = float(d['fs']), float(d['start_s'])
            out[s] = d
    return out


def stage_per_sample(d):
    """Scored stage (index in STAGES) of every sample of a window; -1 where the epoch is not scored."""
    n, fs = len(d['labels']), d['fs']
    out = np.full(n, -1, int)
    for on, off, st in zip(d['hyp_on'], d['hyp_off'], d['hyp_stage']):
        if str(st) in STAGES:
            i0, i1 = int(round((on - d['start_s']) * fs)), int(round((off - d['start_s']) * fs))
            out[max(i0, 0):min(i1, n)] = STAGES.index(str(st))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Scorecard

def _events(presses_csv, session):
    df = pd.read_csv(presses_csv)
    return df[df.session == session][['subname', 'event', 'onset_abs_s']]


def _event_kept(d, t, window_s, min_labelled=0.5):
    """An event is kept when at least `min_labelled` of the window before it is labelled (same rule as the demonstrator)."""
    n = int(round(window_s * d['fs']))
    i1 = int(round((t - d['start_s']) * d['fs']))
    i0 = i1 - n
    lab = d['labels'][max(i0, 0):min(i1, len(d['labels']))]
    return bool((lab >= 0).sum() >= min_labelled * n)


def scorecard(runs, presses_csv=None, session='Nap1', pre_window_s=30, min_subject_share=0.05):
    """runs: {method: {subject: d}} (load_run of each method). Only the subjects present in every method are used.
    Returns a dict of DataFrames:
      summary      one row per method: data kept (all, and per scored stage), events kept, NMI with the hypnogram
      state_table  one row per method and state: share of the time, subjects where the state takes at least
                   `min_subject_share` of the time, share of its samples removed by at least one OTHER method
      state_stage  P(stage | state) in %, per method and state
    The NMI, state_stage and the events 'kept by all' use the COMMON set M: samples labelled by every method (events kept
    by every method). Comparing on M keeps a method that removes more from looking better only because it kept easier data."""
    methods = list(runs)
    subjects = sorted(set.intersection(*[set(r) for r in runs.values()]))
    assert subjects, 'no subject in common between the methods'
    K = {m: int(max(d['labels'].max() for d in runs[m].values())) + 1 for m in methods}

    pooled = {m: [] for m in methods}
    stage_all, common_all, subj_all = [], [], []
    for s in subjects:
        n = min(len(runs[m][s]['labels']) for m in methods)
        L = np.stack([runs[m][s]['labels'][:n] for m in methods])
        for i, m in enumerate(methods):
            pooled[m].append(L[i])
        stage_all.append(stage_per_sample(runs[methods[0]][s])[:n])
        common_all.append((L >= 0).all(axis=0))
        subj_all.append(np.full(n, subjects.index(s)))
    stage, M, subj = np.concatenate(stage_all), np.concatenate(common_all), np.concatenate(subj_all)
    lab = {m: np.concatenate(pooled[m]) for m in methods}
    scored = stage >= 0

    events = _events(presses_csv, session) if presses_csv and Path(presses_csv).exists() else None
    kept_ev = {m: [] for m in methods}
    if events is not None:
        events = events[events.subname.isin(subjects)]
        for _, e in events.iterrows():
            for m in methods:
                kept_ev[m].append(_event_kept(runs[m][e.subname], e.onset_abs_s, pre_window_s))
    all_kept = np.all([kept_ev[m] for m in methods], axis=0) if events is not None and len(events) else np.array([])

    rows, table, stage_state = [], [], []
    for m in methods:
        x = lab[m]
        row = {'method': m, 'kept_%': 100 * (x >= 0).mean()}
        for k, st in enumerate(STAGES):
            sel = stage == k
            row[f'kept_{STAGE_LABEL[st]}_%'] = 100 * (x[sel] >= 0).mean() if sel.any() else np.nan
        if events is not None:
            row['events_kept'], row['events_total'] = int(np.sum(kept_ev[m])), len(events)
            row['events_kept_by_all'] = int(all_kept.sum())
        sel = M & scored
        row['nmi_hypnogram'] = nmi(x[sel], stage[sel]) if sel.any() else np.nan
        row['n_common_samples'] = int(M.sum())
        rows.append(row)

        others = np.stack([lab[o] < 0 for o in methods if o != m]) if len(methods) > 1 else np.zeros((1, len(x)), bool)
        removed_elsewhere = others.any(axis=0)
        kept = x >= 0
        for k in range(K[m]):
            ink = x == k
            per_subject = [(ink & (subj == j)).sum() / max((kept & (subj == j)).sum(), 1) for j in range(len(subjects))]
            table.append({'method': m, 'state': k + 1, 'time_%': 100 * ink.sum() / max(kept.sum(), 1),
                          'subjects_with_state': int(np.sum(np.array(per_subject) >= min_subject_share)),
                          'removed_by_other_method_%': 100 * (ink & removed_elsewhere).sum() / max(ink.sum(), 1)})
            sel = ink & M & scored
            r = {'method': m, 'state': k + 1}
            r.update({STAGE_LABEL[st]: 100 * (sel & (stage == i)).sum() / max(sel.sum(), 1) for i, st in enumerate(STAGES)})
            stage_state.append(r)
    return {'summary': pd.DataFrame(rows).set_index('method'),
            'state_table': pd.DataFrame(table).set_index(['method', 'state']),
            'state_stage': pd.DataFrame(stage_state).set_index(['method', 'state']),
            'n_subjects': len(subjects)}
