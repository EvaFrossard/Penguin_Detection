"""Pre-event state occupancy (Nap 1, 4-state GLHMM Viterbi labels): Reset vs Response, isolated events only.

Steps 1 and 2 of the plan: per-event FO in a window before the press, stage-matched pseudo-events,
per-subject class means, paired differences and sign-flip max-t tests across subjects.

An event is kept for a window [a, b] (a < 0) only if no other press (Response or Reset, same subject)
falls inside it, i.e. the previous press is more than -a seconds before the event.

Subjects listed in EXCLUDE_SUBJECTS are left out of every step.

Reads only the demonstrator labels and the GAMM tables; writes to OUT_BASE/fo_nap1_isolated.

Usage (bash or PowerShell, from anywhere):
    python Code/state_occupancy/fo_analysis.py
    python Code/state_occupancy/perm_and_figs.py      # event-level permutation + figures
Paths: ILO_ROOT (default: the Ilo folder, two levels above this file) and OUT_BASE
(default: <ILO_ROOT>/Outputs/state_occupancy) can be overridden with environment variables.
"""
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('ILO_ROOT', Path(__file__).resolve().parents[2]))
OUT_BASE = Path(os.environ.get('OUT_BASE', ROOT / 'Outputs' / 'state_occupancy'))
RUN = ROOT / 'Code/demonstrator/data/hmm__bandpower_Nap1_full_stage_preproc_nobad_4states_sharedfull'
OUT = OUT_BASE / 'fo_nap1_isolated'
OUT.mkdir(parents=True, exist_ok=True)

K, FS = 4, 4.0
EXCLUDE_SUBJECTS = {'TT018'}   # left out of every analysis
M_PSEUDO = 20          # pseudo-events drawn per real event
MIN_EVENTS = 3         # per class and subject
MIN_VALID = 0.8        # fraction of the window covered by kept (non-removed) samples
MIN_GAP_S = 15.0       # pseudo-events keep this distance from every real press
RNG = np.random.default_rng(0)

WINDOWS = {
    '[-15,0]': (-15.0, 0.0),
    '[-5,0]': (-5.0, 0.0),
    '[-15,-2] (margin)': (-15.0, -2.0),   # sensitivity: 2-s envelope smoothing + 1-s safety
    '[-5,-2] (margin)': (-5.0, -2.0),
}

# ----------------------------------------------------------------------------- load
meta = json.loads((RUN / 'meta.json').read_text())
subjects = [s for s in meta['subjects'] if s not in EXCLUDE_SUBJECTS]
D = {}
for s in subjects:
    z = np.load(RUN / f'{s}.npz')
    D[s] = dict(labels=z['labels'].astype(int), start=float(z['start_s']), end=float(z['end_s']),
                hyp_on=z['hyp_on'], hyp_off=z['hyp_off'], hyp_stage=z['hyp_stage'])

presses = pd.read_csv(ROOT / 'Data/GAMM/09_presses_staged.csv')
presses = presses[(presses.session == 'Nap1') & presses.event.isin(['Response', 'Reset'])
                  & (presses.usable.astype(str) == 'True') & presses.subname.isin(subjects)].copy()

stg = pd.read_csv(ROOT / 'Data/GAMM/08_sleep_stages.csv')


def paused_intervals(sub):
    ev = stg[stg.subname == sub].drop_duplicates(['event', 'onset_s'])
    iv = []
    for on_name, off_name in [(None, 'End Probe'), ('Break', 'EndBreak')]:
        if on_name is None:
            on = ev[ev.event.str.contains('Probe') & (ev.event != 'End Probe')].onset_s.values
        else:
            on = ev[ev.event == on_name].onset_s.values
        off = np.sort(ev[ev.event == off_name].onset_s.values)
        for a in on:
            b = off[off > a].min() if (off > a).any() else np.inf
            iv.append((a, b))
    return iv


PAUSED = {s: paused_intervals(s) for s in subjects}


def stage_at(sub, t):
    d = D[sub]
    i = np.searchsorted(d['hyp_on'], t, side='right') - 1
    if i < 0 or t >= d['hyp_off'][min(i, len(d['hyp_off']) - 1)]:
        return 'NA'
    return str(d['hyp_stage'][i])


def window_fo(sub, t, a, b):
    """FO of the K states in [t+a, t+b); None if the window is not usable."""
    d = D[sub]
    i0, i1 = int(round((t + a - d['start']) * FS)), int(round((t + b - d['start']) * FS))
    if i0 < 0 or i1 > len(d['labels']) or i1 <= i0:
        return None
    for p0, p1 in PAUSED[sub]:
        if p0 < t + b and p1 > t + a:
            return None
    lab = d['labels'][i0:i1]
    ok = lab >= 0
    if ok.mean() < MIN_VALID:
        return None
    return np.bincount(lab[ok], minlength=K)[:K] / ok.sum()


# ----------------------------------------------------------------------------- sanity: inter-press gaps
gaps = []
for s, g in presses.groupby('subname'):
    t = np.sort(g.onset_abs_s.values)
    gaps += list(np.diff(t))
gaps = np.array(gaps)
print(f'Nap1 usable presses: {len(presses)}; min / 1st pct of inter-press gap: {gaps.min():.1f} / {np.percentile(gaps, 1):.1f} s; '
      f'n gaps < 15 s: {(gaps < 15).sum()}')

# ----------------------------------------------------------------------------- step 1
press_times = {s: np.sort(g.onset_abs_s.values) for s, g in presses.groupby('subname')}
rows, pseudo_rows, excl = [], [], []
for wname, (a, b) in WINDOWS.items():
    for s in subjects:
        d = D[s]
        pt = press_times.get(s, np.array([]))
        grid = np.arange(d['start'] - a, d['end'], 0.5)   # candidate pseudo-event times
        if len(pt):
            far = np.abs(grid[:, None] - pt[None, :]).min(1) >= MIN_GAP_S
        else:
            far = np.ones(len(grid), bool)
        cand = {}
        for t in grid[far]:
            fo = window_fo(s, t, a, b)
            if fo is not None:
                cand.setdefault(stage_at(s, t), []).append(fo)
        cand = {k: np.array(v) for k, v in cand.items()}
        for _, r in presses[presses.subname == s].iterrows():
            t = r.onset_abs_s
            fo = window_fo(s, t, a, b)
            st = stage_at(s, t)
            if fo is None:
                excl.append(dict(window=wname, subject=s, event=r.event, onset=t, reason='window not usable'))
                continue
            before = pt[pt < t - 1e-6]
            pg = t - before.max() if len(before) else np.inf
            rows.append(dict(window=wname, subject=s, event=r.event, onset=t, stage=st, prev_gap=pg,
                             **{f'FO{k+1}': fo[k] for k in range(K)}))
            pool = cand.get(st)
            used = st
            if pool is None or len(pool) == 0:      # no candidate of that stage: fall back to all stages
                pool = np.concatenate(list(cand.values())) if cand else None
                used = 'ALL(fallback)'
            if pool is None:
                continue
            idx = RNG.integers(0, len(pool), M_PSEUDO)
            for fo_p in pool[idx]:
                pseudo_rows.append(dict(window=wname, subject=s, event=r.event, onset=t, stage=st, matched=used,
                                        **{f'FO{k+1}': fo_p[k] for k in range(K)}))

ev = pd.DataFrame(rows)
ps = pd.DataFrame(pseudo_rows)
# keep only the isolated events: no earlier press inside the window (the pseudo-events of the dropped events go too)
wlen = {w: -a for w, (a, b) in WINDOWS.items()}
keep = np.array([pg > wlen[w] for w, pg in zip(ev.window, ev.prev_gap)])
keys = set(zip(ev.window[keep], ev.subject[keep], ev.onset[keep]))
ev = ev[keep]
ps = ps[[(w, sb, o) in keys for w, sb, o in zip(ps.window, ps.subject, ps.onset)]]
ex = pd.DataFrame(excl)
ev.to_csv(OUT / 'event_FO.csv', index=False)
print('\nEvents kept per window and class:\n', ev.groupby(['window', 'event']).size().unstack())
print('\nExcluded (window not usable):\n', ex.groupby(['window', 'event']).size().unstack() if len(ex) else 'none')
print('\nStage of kept events ([-15,0]):\n', ev[ev.window == '[-15,0]'].groupby(['event', 'stage']).size().unstack(fill_value=0))
print('\nFallback-matched pseudo draws:', (ps.matched != ps.stage).sum(), 'of', len(ps))

FO = [f'FO{k+1}' for k in range(K)]


def per_subject(df):
    return df.groupby(['window', 'subject', 'event'])[FO].mean()


evm, psm = per_subject(ev), per_subject(ps)
cnt = ev.groupby(['window', 'subject', 'event']).size().unstack(fill_value=0)
cnt.to_csv(OUT / 'event_counts_per_subject.csv')

# ----------------------------------------------------------------------------- step 2
def tstat(x):
    sd = x.std(0, ddof=1)
    sd = np.where(sd == 0, np.nan, sd)
    return x.mean(0) / (sd / np.sqrt(len(x)))


def signflip_maxt(x):
    """x: (S, K). One sign per subject shared by all states. Exact enumeration up to S = 16."""
    S = x.shape[0]
    t_obs = tstat(x)
    if S <= 16:
        signs = np.array(list(itertools.product([-1, 1], repeat=S)))
    else:
        signs = RNG.choice([-1, 1], size=(20000, S))
    M = np.array([np.nanmax(np.abs(tstat(sg[:, None] * x))) for sg in signs])
    ge = (M[None, :] >= np.abs(t_obs)[:, None] - 1e-12).sum(1)
    # exact enumeration contains the observed pattern itself; random sign draws need the +1 correction
    p = ge / len(M) if S <= 16 else (1 + ge) / (1 + len(M))
    return t_obs, p, len(signs)


results, per_subj_tables = [], {}
for wname in WINDOWS:
    sub_ok = [s for s in subjects if (wname, s) in cnt.index
              and cnt.loc[(wname, s), 'Reset'] >= MIN_EVENTS and cnt.loc[(wname, s), 'Response'] >= MIN_EVENTS]
    S = len(sub_ok)
    exc = {c: np.array([evm.loc[(wname, s, c)].values - psm.loc[(wname, s, c)].values for s in sub_ok]) for c in ['Reset', 'Response']}
    raw = {c: np.array([evm.loc[(wname, s, c)].values for s in sub_ok]) for c in ['Reset', 'Response']}
    tests = {
        'Reset - Response (stage-adjusted)': exc['Reset'] - exc['Response'],
        'Reset - Response (raw)': raw['Reset'] - raw['Response'],
        'Reset vs matched background': exc['Reset'],
        'Response vs matched background': exc['Response'],
    }
    per_subj_tables[wname] = dict(subjects=sub_ok, **{k: v for k, v in tests.items()}, raw=raw, exc=exc)
    for name, x in tests.items():
        t, p, nperm = signflip_maxt(x)
        for k in range(K):
            results.append(dict(window=wname, test=name, state=k + 1, S=S, mean_diff_pp=100 * x[:, k].mean(),
                                t=t[k], p_maxT=p[k], n_subj_positive=int((x[:, k] > 0).sum()), n_perm=nperm))

res = pd.DataFrame(results)
res.to_csv(OUT / 'signflip_maxT_results.csv', index=False)
pd.set_option('display.width', 200)
print('\n', res.round(3).to_string(index=False))

# class means across subjects (for the bar plot)
summ = []
for wname, T in per_subj_tables.items():
    for c in ['Reset', 'Response']:
        for k in range(K):
            summ.append(dict(window=wname, event=c, state=k + 1, mean_FO=T['raw'][c][:, k].mean(),
                             mean_bg=(T['raw'][c] - T['exc'][c])[:, k].mean()))
pd.DataFrame(summ).to_csv(OUT / 'class_mean_FO.csv', index=False)
pd.to_pickle(per_subj_tables, OUT / 'per_subject_tables.pkl')
