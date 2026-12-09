"""Event-level within-subject label permutation (supplementary) and figures for the Nap 1 pre-event FO analysis
(isolated events only). Run fo_analysis.py first."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(os.environ.get('ILO_ROOT', Path(__file__).resolve().parents[2]))
BASE = Path(os.environ.get('OUT_BASE', ROOT / 'Outputs' / 'state_occupancy'))
OUT = BASE / 'fo_nap1_isolated'
K = 4
FO = [f'FO{k+1}' for k in range(K)]
rng = np.random.default_rng(1)
NPERM = 10000


# ---------------------------------------------------------------- event-level permutation
def stat(X, y, subj):
    """Weighted mean over subjects of (mean Reset - mean Response); weights nZ*nR/(nZ+nR)."""
    num, den = np.zeros(K), 0.0
    for s in np.unique(subj):
        m = subj == s
        z, r = m & (y == 1), m & (y == 0)
        if z.sum() == 0 or r.sum() == 0:
            continue
        w = z.sum() * r.sum() / (z.sum() + r.sum())
        num += w * (X[z].mean(0) - X[r].mean(0))
        den += w
    return num / den


rows = []
ev = pd.read_csv(OUT / 'event_FO.csv')
for w, g in ev.groupby('window', sort=False):
    # same subject inclusion as the sign-flip test: >= 3 events in each class
    c = g.groupby(['subject', 'event']).size().unstack(fill_value=0)
    ok = c[(c.get('Reset', 0) >= 3) & (c.get('Response', 0) >= 3)].index
    g = g[g.subject.isin(ok)]
    X, y, subj = g[FO].values, (g.event == 'Reset').astype(int).values, g.subject.values
    t_obs = stat(X, y, subj)
    idx = {s: np.where(subj == s)[0] for s in np.unique(subj)}
    M = np.empty(NPERM)
    for b in range(NPERM):
        yp = y.copy()
        for s, i in idx.items():
            yp[i] = rng.permutation(y[i])
        M[b] = np.abs(stat(X, yp, subj)).max()
    for k in range(K):
        rows.append(dict(window=w, state=k + 1, n_Reset=int(y.sum()), n_Response=int((1 - y).sum()),
                         n_subj=len(ok), diff_pp=100 * t_obs[k],
                         p_maxT=(1 + (M >= abs(t_obs[k])).sum()) / (1 + NPERM)))
ep = pd.DataFrame(rows)
ep.to_csv(OUT / 'event_level_permutation.csv', index=False)
pd.set_option('display.width', 200)
print(ep[ep.window.isin(['[-15,0]', '[-5,0]'])].round(4).to_string(index=False))

# ---------------------------------------------------------------- figures
INK, SUB, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#a8a8a8'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': SUB,
                     'xtick.color': SUB, 'ytick.color': SUB, 'text.color': INK})
STATE_LAB = ['State 1', 'State 2', 'State 3', 'State 4']

# Fig 1: per-subject Reset - Response difference, one panel per window
T = pd.read_pickle(OUT / 'per_subject_tables.pkl')
R = pd.read_csv(OUT / 'signflip_maxT_results.csv')
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
for c, w in enumerate(['[-15,0]', '[-5,0]']):
    ax = axes[c]
    x = T[w]['Reset - Response (stage-adjusted)'] * 100
    p = R[(R.window == w) & (R.test == 'Reset - Response (stage-adjusted)')].p_maxT.values
    ax.axhline(0, color=INK, lw=0.8)
    for k in range(K):
        jit = np.linspace(-0.18, 0.18, x.shape[0])
        ax.scatter(k + jit, np.sort(x[:, k]), s=22, color=GRAY, edgecolor='white', linewidth=0.8, zorder=2)
        ax.plot([k - 0.28, k + 0.28], [x[:, k].mean()] * 2, color=BLUE, lw=3, solid_capstyle='round', zorder=3)
        ax.text(k, 1.015, f'p = {p[k]:.3f}' if p[k] >= 0.001 else 'p < 0.001', transform=ax.get_xaxis_transform(),
                va='bottom', ha='center', fontsize=9, color=INK if p[k] < 0.05 else SUB,
                fontweight='bold' if p[k] < 0.05 else 'normal')
    ax.set_xticks(range(K))
    ax.set_xticklabels(STATE_LAB, fontsize=9)
    ax.set_ylim(-70, 80)
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ['top', 'right', 'left']:
        ax.spines[sp].set_visible(False)
    ax.tick_params(left=False)
    ax.set_title(f'Window {w} s (n = {x.shape[0]} subjects)', loc='left', fontsize=10, color=INK, pad=20)
    if c == 0:
        ax.set_ylabel('Reset minus Response\n(percentage points of window time)')
fig.text(0.01, 0.89, 'Isolated events (no earlier press inside the window). One grey dot per subject. '
         'p = sign-flip max-t across the 4 states.', fontsize=9, color=SUB)
fig.tight_layout(rect=[0, 0, 1, 0.87])
fig.savefig(OUT / 'fig1_reset_minus_response_per_subject.png', dpi=160)

# Fig 2: mean FO by class and matched background, one panel per window
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, w in zip(axes, ['[-15,0]', '[-5,0]']):
    Tw = T[w]
    reset = Tw['raw']['Reset'].mean(0) * 100
    resp = Tw['raw']['Response'].mean(0) * 100
    bg = np.mean([(Tw['raw'][c] - Tw['exc'][c]).mean(0) for c in ['Reset', 'Response']], axis=0) * 100
    xx = np.arange(K); wd = 0.26
    for off, vals, col, lab in [(-wd, resp, BLUE, 'Before a Response'), (0, reset, ORANGE, 'Before a Reset'),
                                (wd, bg, GRAY, 'Stage-matched background')]:
        ax.bar(xx + off, vals, width=wd - 0.03, color=col, label=lab, zorder=2)
        for xi, v in zip(xx + off, vals):
            ax.text(xi, v + 1.2, f'{v:.0f}', ha='center', fontsize=8, color=SUB)
    ax.set_xticks(xx); ax.set_xticklabels(STATE_LAB, fontsize=9)
    ax.set_ylim(0, 62)
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ['top', 'right', 'left']:
        ax.spines[sp].set_visible(False)
    ax.tick_params(left=False)
    ax.set_title(f'Window {w} s)', loc='left', fontsize=10, color=INK, pad=8)
axes[0].set_ylabel('Occupancy (%)')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, loc='upper left', ncol=3, fontsize=9, bbox_to_anchor=(0.01, 0.97))
fig.text(0.01, 0.99, f'State occupancy before the press, isolated events (mean over {len(T["subjects"])} subjects)', fontsize=12, fontweight='bold', va='top')
fig.tight_layout(rect=[0, 0, 1, 0.88])
fig.savefig(OUT / 'fig2_mean_occupancy_by_class.png', dpi=160)
print('figures written')
