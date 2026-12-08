"""Demonstrator: EEG, sleep stages and model predictions on a shared time axis.
    python app.py      then open http://127.0.0.1:8050
Data: data/<run>/ (export_results.py) and data/eeg/ (export_eeg.py, optional).
"""
from functools import lru_cache

import numpy as np
import plotly.colors as pc
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from plotly.subplots import make_subplots

from load_results import (eeg_slice, fmt_time, list_eeg, list_runs, load_eeg, load_presses, load_subject, match_states,
                          parse_time, state_runs, time_ticks)

# Colours of the notebooks: sleep stages as in hmm_physiological.ipynb, HMM states from Set3. The microstates get
# another palette, so that the two methods do not look linked.
STAGE_NAMES = {'W': 'Wake', '1': 'N1', '2': 'N2', '3': 'N3'}
STAGE_COLORS = {'W': '#f4a261', '1': '#8ecae6', '2': '#219ebc', '3': '#126782'}
STAGE_LEVEL = {'W': 3, '1': 2, '2': 1, '3': 0}
PALETTES = {'hmm': pc.qualitative.Set3 + pc.qualitative.Alphabet, 'microstates': pc.qualitative.Set2 + pc.qualitative.Dark24}
PREFIX = {'hmm': 'H', 'microstates': 'B'}
METHOD_TITLE = {'hmm': 'HMM', 'microstates': 'Brain state analysis'}
EEG_COLORS = ['#126782', '#2a9d8f']
DEFAULT_CHANNELS = ['F3', 'C3', 'O1']
DURATIONS = [('30 s', 30), ('1 min', 60), ('2 min', 120), ('5 min', 300), ('10 min', 600), ('20 min', 1200),
             ('Whole session', 'whole')]

RUNS = list_runs()
EXCLUDED_SUBJECTS = {'TT018'}  # participants left out of the demonstrator
for _meta in RUNS.values():
    _meta['subjects'] = [s for s in _meta['subjects'] if s not in EXCLUDED_SUBJECTS]
if not RUNS:
    raise SystemExit('No exported results in demonstrator/data: see README.md')
PRESSES = load_presses()
PRESS_STYLE = {'Response': dict(symbol='circle', color='#2563eb', size=7),
               'Reset': dict(symbol='triangle-up', color='#ea7a1a', size=9)}
EEG_META = list_eeg()
PHYSIO = {'eog': 'EOG', 'emg': 'EMG'}  # signal track -> name of its channel in data/eeg
EEG_CHANNELS = ((EEG_META.get('groups', {}).get('EEG') or [c for c in EEG_META['ch_names'] if c not in PHYSIO.values()])
                if EEG_META else [])
SIGNAL_COLORS = {'eeg': EEG_COLORS, 'eog': ['#6a4c93'], 'emg': ['#dc7258']}
SIGNAL_TITLES = {'eeg': 'EEG signals', 'eog': 'EOG', 'emg': 'EMG'}


# ---------------------------------------------------------------------------------------------------------------
# Runs, labels, defaults

def stage_of(meta):
    return meta['params'].get('stage', 'All')


def stage_label(stage):
    return stage.replace('Nap', 'Nap ')


def _run_label(name, meta):
    p = meta['params']
    if meta['method'] == 'hmm':  # runs exported before the preprocessing comparison have no 'preproc': they are the baseline
        return f"{meta['K']} states · {p.get('covtype', '')} · {p.get('preproc', 'baseline')}".strip(' ·')
    return f"{meta['K']} states · b={p.get('b_s', '?')} s · λ={p.get('lam', '?')}"


_labels = {n: _run_label(n, m) for n, m in RUNS.items()}
RUN_LABELS = {n: (l if list(_labels.values()).count(l) == 1 else f'{l} ({n})') for n, l in _labels.items()}
STAGES = sorted({stage_of(m) for m in RUNS.values()})
SUBJECTS = sorted({s for m in RUNS.values() for s in m['subjects']})
REFERENCE = {}  # method -> run whose state numbering gives the colours (a baseline run when there is one)
for _n, _m in RUNS.items():
    if _m['params'].get('preproc', 'baseline') == 'baseline':
        REFERENCE.setdefault(_m['method'], _n)
for _n, _m in RUNS.items():
    REFERENCE.setdefault(_m['method'], _n)


def runs_for(method, subject, stage):
    return [n for n, m in RUNS.items() if m['method'] == method and stage_of(m) == stage and subject in m['subjects']]


def options(names):
    return [{'label': RUN_LABELS[n], 'value': n} for n in names]


DEFAULT_STAGE = STAGES[0]
DEFAULT_SUBJECT = next((s for s in SUBJECTS if runs_for('hmm', s, DEFAULT_STAGE) and runs_for('microstates', s, DEFAULT_STAGE)),
                       SUBJECTS[0])
# Run B: a brain state analysis run, or another HMM run (e.g. another preprocessing method) to compare with run A
INIT_A = runs_for('hmm', DEFAULT_SUBJECT, DEFAULT_STAGE)
INIT_B = runs_for('microstates', DEFAULT_SUBJECT, DEFAULT_STAGE) + runs_for('hmm', DEFAULT_SUBJECT, DEFAULT_STAGE)


@lru_cache(maxsize=128)
def _load(run, subject):
    return load_subject(run, subject)


@lru_cache(maxsize=32)
def _eeg(subject):
    return load_eeg(subject)


@lru_cache(maxsize=256)
def _colours(ref, run):
    return match_states(ref, run, RUNS)


@lru_cache(maxsize=None)
def _window(run, subject):
    d = _load(run, subject)
    return d['start_s'], d['end_s']


def bounds(applied):
    """(first, last) second of what is shown: recording time for one subject, time from the window start for all."""
    sel = [r for r in (applied['run_a'], applied['run_b']) if r]
    if applied['whole']:
        spans = [_window(r, s) for r in sel for s in RUNS[r]['subjects']]
        return (0.0, max(e - s for s, e in spans)) if spans else (0.0, 300.0)
    spans = [_window(r, applied['subject']) for r in sel if applied['subject'] in RUNS[r]['subjects']]
    return (min(s for s, _ in spans), max(e for _, e in spans)) if spans else (0.0, 300.0)


# ---------------------------------------------------------------------------------------------------------------
# Figure

def add_hypnogram(fig, d, row, shift, seen):
    for st, level in STAGE_LEVEL.items():
        m = d['hyp_stage'] == st
        if not m.any():
            continue
        fig.add_trace(go.Bar(orientation='h', base=d['hyp_on'][m] - shift, x=d['hyp_off'][m] - d['hyp_on'][m],
                             y=np.full(int(m.sum()), level), width=0.8, marker=dict(color=STAGE_COLORS[st], line_width=0),
                             name=STAGE_NAMES[st], legend='legend', showlegend=st not in seen, hoverinfo='name'),
                      row=row, col=1)
        seen.add(st)


def add_presses(fig, presses, row, shift, small, seen):
    """Blue dots at the responses and orange triangles at the resets, in the strip below the N3 level of the hypnogram."""
    for event, style in PRESS_STYLE.items():
        t = presses.get(event, np.array([])) - shift
        fig.add_trace(go.Scatter(x=t, y=np.full(len(t), -1.0), mode='markers', name=event, legend='legend',
                                 showlegend=('press', event) not in seen,
                                 marker=dict(symbol=style['symbol'], color=style['color'],
                                             size=style['size'] * (0.6 if small else 1), line_width=0),
                                 hovertext=[f'{event} · {fmt_time(v)}' for v in t], hoverinfo='text'), row=row, col=1)
        seen.add(('press', event))


def add_states(fig, run, d, colour, row, shift, rng, key, seen):
    meta = RUNS[run]
    palette, prefix, K = PALETTES[meta['method']], PREFIX[meta['method']], meta['K']
    lo, hi = rng[0] + shift - d['start_s'], rng[1] + shift - d['start_s']  # visible range, s from the window start
    margin = 0.05 * (hi - lo)
    s, e, st = state_runs(d['labels'].astype(int), d['fs'], lo - margin, hi + margin, K)
    x0, x1 = s + d['start_s'] - shift, e + d['start_s'] - shift
    for k in range(K):
        m = st == k
        fig.add_trace(go.Bar(orientation='h', base=x0[m], x=x1[m] - x0[m], y=np.zeros(int(m.sum())), width=1,
                             marker=dict(color=palette[colour[k] % len(palette)], line_width=0), name=f'{prefix}{k + 1}',
                             legend='legend2' if key == 'a' else 'legend3', showlegend=(key, k) not in seen,
                             hovertext=[f'{prefix}{k + 1} · {fmt_time(a)}–{fmt_time(b)}' for a, b in zip(x0[m], x1[m])],
                             hoverinfo='text'), row=row, col=1)
        seen.add((key, k))


def add_signal(fig, e, chans, row, amp, rng, colors):
    n = len(chans)
    for j, c in enumerate(chans):
        t, y = eeg_slice(e['signal'][e['ch_names'].index(c)], e['fs'], rng[0] - e['start_s'], rng[1] - e['start_s'])
        fig.add_trace(go.Scattergl(x=t + e['start_s'], y=(n - 1 - j) + np.clip(y / amp, -1, 1) * 0.45, mode='lines',
                                   line=dict(width=1, color=colors[j % len(colors)]), showlegend=False, hoverinfo='skip'),
                      row=row, col=1)
    fig.update_yaxes(tickvals=list(range(n - 1, -1, -1)), ticktext=chans, range=[-0.6, n - 0.4], row=row, col=1)


@lru_cache(maxsize=None)
def _empty():
    return go.Figure()


def build(applied, view, amps, linked):
    whole, tracks = applied['whole'], set(applied['tracks'])
    sel = {k: applied[f'run_{k}'] for k in 'ab' if applied.get(f'run_{k}')}
    subjects = sorted({s for r in sel.values() for s in RUNS[r]['subjects']}) if whole else [applied['subject']]
    rows, notes = [], []
    if 'press' in tracks and PRESSES is None:
        notes.append('No presses exported: run export_presses.py to show the responses and resets.')
    for sub in subjects:
        data = {k: _load(r, sub) for k, r in sel.items() if sub in RUNS[r]['subjects']}
        if not data:
            notes.append(f'{sub} is not in the selected results.')
            continue
        h_small = 46 if whole else None
        if 'hyp' in tracks:
            rows.append(dict(kind='hyp', sub=sub, d=max(data.values(), key=lambda d: d['end_s']), title='Hypnogram',
                             h=h_small or 150, short='Hypnogram'))
        for sig in ('eeg', 'eog', 'emg'):
            if sig not in tracks or whole:
                continue
            e = _eeg(sub)
            want = applied['channels'] if sig == 'eeg' else [PHYSIO[sig]]
            chans = [c for c in want if e and c in e['ch_names']]
            if chans:
                rows.append(dict(kind='sig', sig=sig, sub=sub, e=e, chans=chans, h=max(140, 60 * len(chans) + 30) if sig == 'eeg' else 100,
                                 title=f"{SIGNAL_TITLES[sig]} · ±{amps[sig]:g} µV"))
            else:
                notes.append(f'No {SIGNAL_TITLES[sig]} for {sub} (run export_eeg.py; some recordings have no EMG).')
        for k, run in sel.items():
            if k in data and k in tracks:
                rows.append(dict(kind='state', key=k, run=run, sub=sub, d=data[k], h=h_small or 90,
                                 title=f"{METHOD_TITLE[RUNS[run]['method']]} · {RUN_LABELS[run]}",
                                 short=f'Run {k.upper()}'))
                if not whole:  # the samples removed by the preprocessing are labelled -1
                    removed = float(np.mean(data[k]['labels'] < 0))
                    notes.append(f'Run {k.upper()} ({RUN_LABELS[run]}): {removed:.1%} of the window removed.')
    if not rows:
        return _empty(), notes
    n, spacing = len(rows), (14 if whole else 52)
    total = sum(r['h'] for r in rows) + spacing * (n - 1)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=linked, row_heights=[r['h'] for r in rows],
                        vertical_spacing=spacing / total if n > 1 else 0.0,
                        subplot_titles=None if whole else [r['title'] for r in rows])
    fig.update_annotations(x=0, xanchor='left', font=dict(size=13))

    seen_h, seen_s, first = set(), set(), {}
    for i, r in enumerate(rows, 1):
        shift = r['d']['start_s'] if (whole and r['kind'] != 'sig') else 0.0
        rng = view['all'] if linked else view.get('rows', {}).get(str(i), view['all'])
        if r['kind'] == 'hyp':
            add_hypnogram(fig, r['d'], i, shift, seen_h)
            show_press = 'press' in tracks and PRESSES is not None
            if show_press:
                add_presses(fig, PRESSES.get((r['sub'], applied['session']), {}), i, shift, whole, seen_h)
            fig.update_yaxes(tickvals=[3, 2, 1, 0], ticktext=['W', 'N1', 'N2', 'N3'], range=[-1.5 if show_press else -0.6, 3.6],
                             showticklabels=not whole, row=i, col=1)
            first.setdefault('hyp', i)
        elif r['kind'] == 'sig':
            add_signal(fig, r['e'], r['chans'], i, float(amps[r['sig']]), rng, SIGNAL_COLORS[r['sig']])
        else:
            ref = REFERENCE[RUNS[r['run']]['method']]
            colour, matches = _colours(ref, r['run'])
            if ref != r['run'] and not whole:
                pairs = ', '.join(f'{j + 1}→{a + 1} ({sc:.2f})' for j, (a, sc) in sorted(matches.items()))
                notes.append(f"Colours of {RUN_LABELS[r['run']]} matched to {RUN_LABELS[ref]} "
                             f"(state→reference state (score)): {pairs or 'none'}")
            add_states(fig, r['run'], r['d'], colour, i, shift, rng, r['key'], seen_s)
            fig.update_yaxes(showticklabels=False, range=[-0.5, 0.5], row=i, col=1)
            first.setdefault(r['key'], i)
        tv, tt = time_ticks(*rng)
        fig.update_xaxes(range=rng, tickvals=tv, ticktext=tt, showticklabels=(not linked or i == n), showgrid=True,
                         gridcolor='#e8ebf0', zeroline=False, row=i, col=1)
        if whole:
            fig.add_annotation(xref='paper', x=-0.005, xanchor='right', yref='y domain' if i == 1 else f'y{i} domain', y=0.5,
                               text=f"{r['sub']} {r['short']}", showarrow=False, font=dict(size=9))

    ydom = lambda i: fig.layout['yaxis' if i == 1 else f'yaxis{i}'].domain[1]
    legend_id = {'hyp': 'legend', 'a': 'legend2', 'b': 'legend3'}
    legends = {legend_id[k]: dict(x=1.01, xanchor='left', y=ydom(i), yanchor='top', font=dict(size=11), tracegroupgap=2)
               for k, i in first.items()}
    fig.update_yaxes(fixedrange=True, showgrid=False, zeroline=False)
    fig.update_layout(height=int(total + 90), barmode='overlay', bargap=0, plot_bgcolor='white', paper_bgcolor='white',
                      margin=dict(l=110 if whole else 70, r=120, t=30, b=50), font=dict(size=11), dragmode='zoom', **legends)
    return fig, notes



# ---------------------------------------------------------------------------------------------------------------
# Resets/Responses page: states in the window before each press

EVENT_COLORS = {e: s['color'] for e, s in PRESS_STYLE.items()}
ROW_PX = 12  # height of one event row


def message_fig(text, height=180):
    fig = go.Figure()
    fig.add_annotation(text=text, showarrow=False, xref='paper', yref='paper', x=0.5, y=0.5,
                       font=dict(size=12, color='#6b7686'))
    fig.update_layout(height=height, xaxis_visible=False, yaxis_visible=False, plot_bgcolor='white', paper_bgcolor='white',
                      margin=dict(l=10, r=10, t=10, b=10))
    return fig


@lru_cache(maxsize=16)
def pre_event(run, session, window_s, bin_s=0.5):
    """States before each press. Returns ({event: [dict(sub, n, t, dom, props)]}, {event: n excluded}).
    dom: most frequent state in each bin of the window (-1: no label); props: share of the labelled time in each state.
    An event whose window has less than half of its samples labelled (before the start of the exported window, in a removed
    span, or outside it) is excluded."""
    meta, K = RUNS[run], RUNS[run]['K']
    nb = max(1, int(round(window_s / bin_s)))
    out, excluded = {'Response': [], 'Reset': []}, {'Response': 0, 'Reset': 0}
    for sub in sorted(meta['subjects']):
        presses = (PRESSES or {}).get((sub, session))
        if not presses:
            continue
        d = _load(run, sub)
        labels, fs = d['labels'].astype(int), d['fs']
        n_s = int(round(window_s * fs))
        bins = np.minimum(np.arange(n_s) * nb // n_s, nb - 1)
        for event in out:
            for n, t in enumerate(presses.get(event, []), 1):
                i1 = int(round((t - d['start_s']) * fs))
                i0 = i1 - n_s
                full = np.full(n_s, -1)
                lo, hi = max(i0, 0), min(i1, len(labels))
                if hi > lo:
                    full[lo - i0:hi - i0] = labels[lo:hi]
                ok = full >= 0
                if ok.sum() < 0.5 * n_s:
                    excluded[event] += 1
                    continue
                counts = np.zeros((nb, K))
                np.add.at(counts, (bins[ok], full[ok]), 1)
                out[event].append(dict(sub=sub, n=n, t=float(t), props=np.bincount(full[ok], minlength=K) / ok.sum(),
                                       dom=np.where(counts.sum(axis=1) > 0, counts.argmax(axis=1), -1)))
    return out, excluded


def event_heatmap(events, run, window_s):
    """One row per event (grouped by subject, a blank row between subjects), coloured by the state in each time bin."""
    if not events:
        return message_fig('No event with enough labelled time before it.')
    meta = RUNS[run]
    palette, prefix, K = PALETTES[meta['method']], PREFIX[meta['method']], meta['K']
    colour, _ = _colours(REFERENCE[meta['method']], run)
    n_col, nb = max(colour) + 1, len(events[0]['dom'])
    z, ticks, mids = [], {}, []
    for sub in dict.fromkeys(e['sub'] for e in events):
        first = len(z)
        for e in (e for e in events if e['sub'] == sub):
            z.append(np.where(e['dom'] >= 0, np.asarray(colour)[e['dom']], np.nan))
            ticks[len(z) - 1] = f"E{e['n']}"
        mids.append((sub, (first + len(z) - 1) / 2))
        z.append(np.full(nb, np.nan))  # separator between subjects
    z.pop()
    colorscale = [pair for c in range(n_col) for pair in ([c / n_col, palette[c % len(palette)]],
                                                          [(c + 1) / n_col, palette[c % len(palette)]])]
    height = len(z) * ROW_PX + 95
    fig = go.Figure(go.Heatmap(z=np.array(z), x=-window_s + (np.arange(nb) + 0.5) * window_s / nb, y=np.arange(len(z)),
                               colorscale=colorscale, zmin=-0.5, zmax=n_col - 0.5, showscale=False, ygap=1,
                               hoverongaps=False, hovertemplate='%{x:.1f} s before the event<extra></extra>'))
    for k in range(K):  # legend entries (a heatmap has none)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=f'{prefix}{k + 1}',
                                 marker=dict(symbol='square', size=10, color=palette[colour[k] % len(palette)])))
    for sub, mid in mids:
        fig.add_annotation(xref='paper', x=0, xanchor='right', xshift=-34, yref='y', y=mid, text=sub, showarrow=False,
                           font=dict(size=11))
    fig.update_xaxes(range=[-window_s, 0], tickvals=np.linspace(-window_s, 0, 5).tolist(),
                     ticktext=[f'{v:g}' for v in np.linspace(-window_s, 0, 5)], title_text='Time before event [s]',
                     showgrid=False, zeroline=False)
    fig.update_yaxes(range=[len(z) - 0.5, -0.5], tickvals=list(ticks), ticktext=list(ticks.values()), tickfont=dict(size=8),
                     showgrid=False, zeroline=False, fixedrange=True)
    fig.update_layout(height=height, margin=dict(l=95, r=15, t=10, b=70), plot_bgcolor='white', paper_bgcolor='white',
                      font=dict(size=11), legend=dict(orientation='h', x=0, y=-45 / height, yanchor='top'))
    return fig


def event_space(events_by_type, run, ax, ay, az):
    """One point per event: share of the labelled time spent in the three chosen states."""
    meta = RUNS[run]
    prefix, K = PREFIX[meta['method']], meta['K']
    if K < 3:
        return message_fig('At least 3 states are needed for the 3D view.', 300), ''
    sel = [ax, ay, az]
    shares = [e['props'][sel] for ev in events_by_type.values() for e in ev]
    if not shares:
        return message_fig('No event with enough labelled time before it.', 300), ''
    top = max(0.1, float(np.ceil(np.max(shares) * 10) / 10))
    fig = go.Figure()
    for event, evs in events_by_type.items():
        p = np.array([e['props'][sel] for e in evs]).reshape(-1, 3)
        fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode='markers', name=f'{event}s',
                                   marker=dict(size=4, color=EVENT_COLORS[event], opacity=0.85),
                                   hovertext=[f"{e['sub']} · {event} {e['n']} · {fmt_time(e['t'])}" for e in evs],
                                   hoverinfo='text'))
    axis = lambda k: dict(title=f'{prefix}{k + 1} proportion', range=[0, top], tickformat='.0%')
    fig.update_layout(height=520, showlegend=False, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor='white',
                      scene=dict(xaxis=axis(ax), yaxis=axis(ay), zaxis=axis(az), aspectmode='cube'))
    return fig, f'Axis range: 0–{top:.0%}'


# ---------------------------------------------------------------------------------------------------------------
# Layout

def field(label, control):
    return html.Div([html.Label(label, className='field-label'), control], className='field')


sidebar = html.Div(className='card sidebar', children=[
    html.Div(className='side-head', children=[html.H3('Workspace settings'), html.A('Reset', href='/', className='link')]),
    html.Div('01 RECORDING', className='step'),
    field('Participant', dcc.Dropdown(SUBJECTS, DEFAULT_SUBJECT, id='subject', clearable=False)),
    field('Session', dcc.Dropdown([{'label': stage_label(s), 'value': s} for s in STAGES], DEFAULT_STAGE, id='session',
                                  clearable=False)),
    html.Div("Nap 1 has variable length since it stops when the participant doesn't answer for 90 s or more.", className='note'),
    html.Div('02 MODEL CONFIGURATIONS', className='step'),
    html.Div(className='run-card a', children=[
        html.Div([html.Strong('HMM'), html.Span('Run A', className='badge')], className='run-head'),
        field('Configuration', dcc.Dropdown(options(INIT_A), INIT_A[0] if INIT_A else None, id='run-a', clearable=False))]),
    html.Div(className='run-card b', children=[
        html.Div([html.Strong('Comparison'), html.Span('Run B', className='badge')], className='run-head'),
        field('Configuration', dcc.Dropdown(options(INIT_B), INIT_B[0] if INIT_B else None, id='run-b'))]),
    html.Div('03 EEG CHANNELS', className='step'),
    html.Div(className='checks scroll', children=[dcc.Checklist(EEG_CHANNELS, [c for c in DEFAULT_CHANNELS if c in EEG_CHANNELS],
                                                                id='channels')]),
    html.Div('' if EEG_CHANNELS else 'No EEG exported yet: run export_eeg.py', className='note'),
    html.Div('04 VISIBLE TRACKS', className='step'),
    html.Div(className='checks', children=[dcc.Checklist(
        [{'label': 'Hypnogram', 'value': 'hyp'}, {'label': 'Responses / resets (on the hypnogram)', 'value': 'press'},
         {'label': 'EEG signals', 'value': 'eeg'}, {'label': 'EOG', 'value': 'eog'}, {'label': 'EMG', 'value': 'emg'},
         {'label': 'Run A', 'value': 'a'}, {'label': 'Run B', 'value': 'b'}],
        ['hyp', 'press', 'eeg', 'eog', 'emg', 'a', 'b'], id='tracks')]),
    html.Div('05 WHOLE SESSION', className='step'),
    html.Div(className='checks', children=[dcc.Checklist(
        [{'label': 'Display the whole session for all participants', 'value': 'whole'}], [], id='whole')]),
    html.Button('Apply configuration  →', id='apply', className='btn-primary'),
])

window_card = html.Div(className='card', children=[
    html.Div(className='card-head', children=[
        html.H3('Display window'),
        html.Div(className='checks', children=[dcc.Checklist([{'label': 'Link the time axes', 'value': 'link'}], ['link'], id='link')])]),
    html.Div(className='controls', children=[
        field('Start time (hh:mm:ss, recording time)', dcc.Input(id='start', type='text', debounce=True, value='')),
        field('Duration', dcc.Dropdown([{'label': l, 'value': v} for l, v in DURATIONS], 300, id='duration', clearable=False)),
        field('EEG amplitude', dcc.Dropdown([{'label': f'±{a} µV', 'value': a} for a in (25, 50, 100, 200, 500)], 100, id='amp',
                                            clearable=False)),
        field('EOG amplitude', dcc.Dropdown([{'label': f'±{a} µV', 'value': a} for a in (50, 100, 200, 500, 1000)], 200,
                                            id='amp-eog', clearable=False)),
        field('EMG amplitude', dcc.Dropdown([{'label': f'±{a} µV', 'value': a} for a in (10, 25, 50, 100, 200)], 50,
                                            id='amp-emg', clearable=False)),
        field('Move window', html.Div(className='move', children=[html.Button('←', id='prev'), html.Button('→', id='next')])),
    ]),
])

plot_card = html.Div(className='card', children=[
    html.Div(className='card-head', children=[
        html.Div([html.H3('Synchronized timeline'), html.Div(id='subtitle', className='note')]),
        html.Div(id='chip', className='chip')]),
    dcc.Graph(id='graph', config={'scrollZoom': True, 'displaylogo': False}),
    html.Div('H1, H2… and B1, B2… are model-specific categories, not equivalent sleep-stage labels.', className='footnote'),
    html.Details([html.Summary('Notes on this view'), html.Pre(id='info')]),
])

PAGES = ['explorer', 'resets', 'about']
app = Dash(__name__, title='Brain state analysis')
app.layout = html.Div([
    html.Div(className='header', children=[
        html.Div([html.Div(className='logo'), html.Span('Brain state analysis')], className='brand'),
        html.Div(className='nav-row', children=[
            html.Button('Signal explorer', id='nav-explorer', className='nav active'),
            html.Button('Resets/Responses', id='nav-resets', className='nav'),
            html.Button('About this demo', id='nav-about', className='nav')]),
        html.Div('Research demonstrator', className='tag')]),
    html.Div(id='page-explorer', className='page', children=[
        html.H1('Comparison of the results obtained with HMM and microstate analysis'),
        html.P('Inspect synchronized EEG, sleep stages and model predictions', className='sub'),
        html.Div(className='layout', children=[sidebar, html.Div([window_card, plot_card])])]),
    html.Div(id='page-resets', className='page', style={'display': 'none'}, children=[
        html.H1("Analysis of the time periods preceding the participants' reactions"),
        html.P('Comparison between the responses and resets and their patterns', className='sub'),
        html.Div(className='card', children=[
            html.Div(className='card-head', children=[html.H3('Display window')]),
            html.Div(className='row', children=[
                html.Span('Analysis', className='field-label'),
                dcc.RadioItems([{'label': 'Run A', 'value': 'hmm'}, {'label': 'Run B', 'value': 'bsa'}], 'hmm',
                               id='analysis', className='segmented', inputStyle={'display': 'none'}),
                html.Span('Applies to both event plots. The configuration is the one applied in the Signal explorer.',
                          className='note')]),
            html.Div(className='row', children=[
                html.Span('Pre-event window', className='field-label'),
                dcc.Input(id='pre-window', type='number', min=5, max=120, step=1, value=30, debounce=True, className='num'),
                html.Span('s before each event', className='note')]),
            dcc.Slider(5, 120, 1, value=30, id='pre-slider', marks=None,
                       tooltip={'always_visible': False})]),
        html.Div(className='section-head', children=[html.H3('Pre-event comparison'), html.Span(id='ev-label', className='note')]),
        html.Div(className='grid2', children=[
            html.Div(className='card', children=[
                html.Div(className='card-head', children=[html.H3('Responses'), html.Span(id='ev-badge-resp', className='chip')]),
                html.Div('One row per event · grouped by subject', className='note'),
                html.Div(dcc.Graph(id='ev-resp', config={'displaylogo': False}), className='plot-scroll')]),
            html.Div(className='card', children=[
                html.Div(className='card-head', children=[html.H3('Resets'), html.Span(id='ev-badge-reset', className='chip warm')]),
                html.Div('One row per event · grouped by subject', className='note'),
                html.Div(dcc.Graph(id='ev-reset', config={'displaylogo': False}), className='plot-scroll')])]),
        html.Div(id='ev-notes', className='note', style={'margin': '0 0 16px'}),
        html.Div(className='card', children=[
            html.Div(className='card-head', children=[html.H3('Event state space')]),
            html.Div(id='space-sub', className='note'),
            html.Div(className='row', children=[
                html.Span('X axis', className='field-label'), dcc.Dropdown(id='ax-x', clearable=False, className='ax'),
                html.Span('Y axis', className='field-label'), dcc.Dropdown(id='ax-y', clearable=False, className='ax'),
                html.Span('Z axis', className='field-label'), dcc.Dropdown(id='ax-z', clearable=False, className='ax'),
                html.Span(id='space-note', className='note')]),
            html.Div(className='space-grid', children=[
                dcc.Graph(id='ev-3d', config={'displaylogo': False}),
                html.Div([
                    html.Div('EVENT TYPE', className='step'),
                    html.Div([html.Span(className='dot', style={'background': EVENT_COLORS['Reset']}), 'Resets'], className='legend-row'),
                    html.Div([html.Span(className='dot', style={'background': EVENT_COLORS['Response']}), 'Responses'],
                             className='legend-row'),
                    html.Div([html.Strong('One point = one event'),
                              html.Div('Each coordinate is the fraction of the pre-event window spent in that state.', className='note')],
                             className='info-box')])])])]),
    html.Div(id='page-about', className='page', style={'display': 'none'}, children=[
        html.H1('About this demo'),
        html.P('Hypnogram, EEG, HMM states and microstates of the sleep-onset study on a shared time axis. '
               'State numbers are arbitrary: colours of runs of the same method are matched to a reference run '
               '(time overlap for the HMM, spatial correlation of the templates for microstates). '
               'Illustrative research tool, not for clinical use.', className='sub')]),
    dcc.Store(id='applied'), dcc.Store(id='view'), dcc.Store(id='resize-dummy'),
])


# ---------------------------------------------------------------------------------------------------------------
# Callbacks

@app.callback([Output(f'page-{p}', 'style') for p in PAGES] + [Output(f'nav-{p}', 'className') for p in PAGES],
              [Input(f'nav-{p}', 'n_clicks') for p in PAGES])
def navigate(*_):
    current = (ctx.triggered_id or 'nav-explorer').replace('nav-', '')
    return [{} if p == current else {'display': 'none'} for p in PAGES] + ['nav active' if p == current else 'nav' for p in PAGES]


@app.callback(Output('run-a', 'options'), Output('run-a', 'value'), Output('run-b', 'options'), Output('run-b', 'value'),
              Input('subject', 'value'), Input('session', 'value'), State('run-a', 'value'), State('run-b', 'value'),
              prevent_initial_call=True)
def update_run_options(subject, session, cur_a, cur_b):
    a = runs_for('hmm', subject, session)
    b = runs_for('microstates', subject, session) + a
    return options(a), (cur_a if cur_a in a else (a[0] if a else None)), options(b), (cur_b if cur_b in b else (b[0] if b else None))


@app.callback(Output('applied', 'data'), Input('apply', 'n_clicks'), State('subject', 'value'), State('session', 'value'),
              State('run-a', 'value'), State('run-b', 'value'), State('tracks', 'value'), State('channels', 'value'),
              State('whole', 'value'))
def apply_settings(_, subject, session, run_a, run_b, tracks, channels, whole):
    return dict(subject=subject, session=session, run_a=run_a, run_b=run_b, tracks=tracks or [], channels=channels or [],
                whole=bool(whole))


@app.callback(Output('view', 'data'), Input('applied', 'data'), Input('graph', 'relayoutData'), Input('start', 'n_submit'),
              Input('start', 'n_blur'), Input('duration', 'value'), Input('prev', 'n_clicks'), Input('next', 'n_clicks'),
              Input('link', 'value'), State('start', 'value'), State('view', 'data'))
def update_view(applied, relayout, _s, _b, duration, n_prev, n_next, link, start_text, view):
    """view = {'all': [first, last] visible second of every track, 'rows': {row number: own range when unlinked}}."""
    if not applied:
        return no_update
    tid = ctx.triggered_id
    lo, hi = bounds(applied)
    dur = (hi - lo) if duration == 'whole' else float(duration)
    default = {'all': [0.0, hi] if applied['whole'] else [lo, min(lo + dur, hi)], 'rows': {}}
    if tid in (None, 'applied') or not view or 'all' not in view:
        return default
    cur_start, cur_end = view['all']
    cur_dur = cur_end - cur_start
    new = {'all': list(view['all']), 'rows': dict(view.get('rows', {}))}

    def window(a, d):
        a = min(max(a, lo), max(lo, hi - d))
        return [a, a + d]

    if tid == 'link':
        new['rows'] = {}
    elif tid in ('start', 'duration', 'prev', 'next'):
        if applied['whole']:
            return no_update
        new['rows'] = {}
        if tid == 'duration':
            new['all'] = window(cur_start, dur)
        elif tid == 'start':
            t = parse_time(start_text)
            if t is None or abs(t - cur_start) < 1:
                return no_update
            new['all'] = window(t, cur_dur)
        else:
            new['all'] = window(cur_start + (cur_dur if tid == 'next' else -cur_dur), cur_dur)
    elif tid == 'graph':
        for key, val in (relayout or {}).items():
            axis, _, prop = key.partition('.')
            if not axis.startswith('xaxis'):
                continue
            row = axis[5:] or '1'
            if prop == 'autorange' and val:
                if link:
                    new['all'], new['rows'] = default['all'], {}
                else:
                    new['rows'].pop(row, None)
                break
            if prop in ('range[0]', 'range'):
                rng = [val, relayout[f'{axis}.range[1]']] if prop == 'range[0]' else list(val)
                if link:
                    new['all'], new['rows'] = rng, {}
                    break
                new['rows'][row] = rng
    return new if new != view else no_update


@app.callback(Output('start', 'value'), Output('chip', 'children'), Input('view', 'data'))
def show_view(view):
    if not view or 'all' not in view:
        return no_update, ''
    a, b = view['all']
    return fmt_time(a), f'{fmt_time(a)} — {fmt_time(b)}'


@app.callback(Output('graph', 'figure'), Output('subtitle', 'children'), Output('info', 'children'),
              Input('applied', 'data'), Input('view', 'data'), Input('amp', 'value'), Input('amp-eog', 'value'),
              Input('amp-emg', 'value'), Input('link', 'value'))
def draw(applied, view, amp, amp_eog, amp_emg, link):
    if not applied or not view or 'all' not in view:
        return go.Figure(), '', ''
    amps = {'eeg': amp or 100, 'eog': amp_eog or 200, 'emg': amp_emg or 50}
    fig, notes = build(applied, view, amps, bool(link))
    who = 'All participants' if applied['whole'] else applied['subject']
    return fig, f"{who} · {stage_label(applied['session'])} · 30 s epochs", '\n'.join(notes)


# Resets/Responses page ---------------------------------------------------------------------------------------------

# A graph drawn while its page is hidden has no width: ask the browser to lay the graphs out again when a tab is opened
app.clientside_callback(
    "function(a, b, c) { setTimeout(function() { window.dispatchEvent(new Event('resize')); }, 60);"
    " return window.dash_clientside.no_update; }",
    Output('resize-dummy', 'data'), [Input(f'nav-{p}', 'n_clicks') for p in PAGES])


@app.callback(Output('pre-window', 'value'), Input('pre-slider', 'value'))
def slider_to_input(v):
    return v


@app.callback(Output('pre-slider', 'value'), Input('pre-window', 'value'), prevent_initial_call=True)
def input_to_slider(v):
    return min(max(int(v), 5), 120) if v else no_update


def event_run(applied, analysis):
    return (applied or {}).get('run_a' if analysis == 'hmm' else 'run_b')


@app.callback(Output('ev-resp', 'figure'), Output('ev-reset', 'figure'), Output('ev-label', 'children'),
              Output('ev-badge-resp', 'children'), Output('ev-badge-reset', 'children'), Output('ev-notes', 'children'),
              Input('applied', 'data'), Input('analysis', 'value'), Input('pre-window', 'value'))
def draw_events(applied, analysis, window):
    run = event_run(applied, analysis)
    window = min(max(int(window or 30), 5), 120)
    name = 'Run A' if analysis == 'hmm' else 'Run B'
    if not applied or not run:
        empty = message_fig(f'No {name} configuration selected in the Signal explorer.')
        return empty, empty, '', name, name, ''
    if PRESSES is None:
        empty = message_fig('No presses exported: run export_presses.py.')
        return empty, empty, '', name, name, ''
    events, excluded = pre_event(run, applied['session'], window)
    label = f'{RUN_LABELS[run]} · −{window} to 0 s'
    subjects = len({e['sub'] for ev in events.values() for e in ev})
    notes = (f"{len(events['Response'])} responses and {len(events['Reset'])} resets of {subjects} participants. Excluded: "
             f"{excluded['Response']} responses and {excluded['Reset']} resets with less than half of their window labelled. "
             "Rows are one event each; blank rows separate participants. Colours follow the explorer's colour matching.")
    return (event_heatmap(events['Response'], run, window), event_heatmap(events['Reset'], run, window), label,
            f'{name} · 0 s: response', f'{name} · 0 s: reset', notes)


@app.callback(Output('ax-x', 'options'), Output('ax-x', 'value'), Output('ax-y', 'options'), Output('ax-y', 'value'),
              Output('ax-z', 'options'), Output('ax-z', 'value'), Input('applied', 'data'), Input('analysis', 'value'),
              State('ax-x', 'value'), State('ax-y', 'value'), State('ax-z', 'value'))
def axis_options(applied, analysis, vx, vy, vz):
    run = event_run(applied, analysis)
    if not run:
        return [], None, [], None, [], None
    K, prefix = RUNS[run]['K'], PREFIX[RUNS[run]['method']]
    opts = [{'label': f'{prefix}{k + 1}', 'value': k} for k in range(K)]
    pick = lambda v, default: v if isinstance(v, int) and v < K else min(default, K - 1)
    return opts, pick(vx, 0), opts, pick(vy, 1), opts, pick(vz, 2)


@app.callback(Output('ev-3d', 'figure'), Output('space-note', 'children'), Output('space-sub', 'children'),
              Input('applied', 'data'), Input('analysis', 'value'), Input('pre-window', 'value'),
              Input('ax-x', 'value'), Input('ax-y', 'value'), Input('ax-z', 'value'))
def draw_space(applied, analysis, window, ax, ay, az):
    run = event_run(applied, analysis)
    window = min(max(int(window or 30), 5), 120)
    if not applied or not run or PRESSES is None or None in (ax, ay, az):
        return message_fig('Nothing to show yet.', 300), '', ''
    if max(ax, ay, az) >= RUNS[run]['K']:
        return no_update, no_update, no_update  # the axis menus are still being updated for the new run
    events, _ = pre_event(run, applied['session'], window)
    fig, note = event_space(events, run, ax, ay, az)
    sub = (f"Proportion of time in each selected state during the {window} s before each event. "
           f"{'Run A' if analysis == 'hmm' else 'Run B'} · window: −{window} to 0 s")
    return fig, note, sub


if __name__ == '__main__':
    app.run(debug=False, host='127.0.0.1', port=8050)
