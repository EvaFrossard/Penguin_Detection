"""Demonstrator: hypnogram and HMM states / microstates on adjustable time axes.
    python app.py      then open http://127.0.0.1:8050
"""
import json

import numpy as np
import plotly.colors as pc
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from plotly.subplots import make_subplots

from load_results import coverage, list_runs, load_subject, match_states, run_length

RAW_MAX_MIN = 1.0  # microstates: raw labels when the visible window is at most this long, coverage otherwise
STAGE_Y = {'W': 3, '1': 2, '2': 1, '3': 0}
# One palette per method: HMM states and microstates must not look linked
PALETTES = {'hmm': pc.qualitative.Set3 + pc.qualitative.Alphabet,
            'microstates': pc.qualitative.Dark24 + pc.qualitative.Light24}

RUNS = list_runs()
if not RUNS:
    raise SystemExit('No exported results in demonstrator/data: see README.md')
SUBJECTS = sorted({s for m in RUNS.values() for s in m['subjects']})


def run_options():
    return [{'label': f"{m['method']} | {m['run_name']} (K={m['K']})", 'value': name} for name, m in RUNS.items()]


def add_hypnogram(fig, d, row):
    x, y, previous_end = [], [], None
    for on, off, stage in zip(d['hyp_on'], d['hyp_off'], d['hyp_stage']):
        if previous_end is not None and on > previous_end + 1e-6:
            x.append(None); y.append(None)  # gap over unscored time
        level = STAGE_Y.get(str(stage))
        x += [(on - d['start_s']) / 60, (off - d['start_s']) / 60]
        y += [level, level]
        previous_end = off
    fig.add_trace(go.Scatter(x=x, y=y, mode='lines', line_color='#126782', showlegend=False,
                             hovertemplate='%{x:.2f} min<extra></extra>'), row=row, col=1)
    fig.update_yaxes(tickvals=[3, 2, 1, 0], ticktext=['W', 'N1', 'N2', 'N3'], range=[-0.3, 3.3], row=row, col=1)


def add_states(fig, run, d, colour, xrange, row):
    meta, method = RUNS[run], RUNS[run]['method']
    palette = PALETTES[method]
    labels, fs, K = d['labels'].astype(int), d['fs'], meta['K']
    legend = 'legend' if row == 2 else 'legend2'
    narrow = xrange is not None and xrange[1] - xrange[0] <= RAW_MAX_MIN

    if method == 'microstates' and not narrow:
        t, cov = coverage(labels, fs, K)
        cov = np.nan_to_num(cov)
        for k in range(K):
            fig.add_trace(go.Scatter(x=t / 60, y=cov[:, k], mode='lines', line_width=0, stackgroup=f'row{row}',
                                     fillcolor=palette[colour[k] % len(palette)], name=f'MS {k + 1}', legend=legend,
                                     hovertemplate='%{y:.0%}'), row=row, col=1)
        fig.update_yaxes(title_text='coverage (2 s)', range=[0, 1], row=row, col=1)
        return

    starts, ends, states = run_length(labels)
    x0, width = starts / fs / 60, (ends - starts) / fs / 60
    if method == 'microstates':  # only draw what is near the visible window
        near = (x0 + width >= xrange[0] - RAW_MAX_MIN) & (x0 <= xrange[1] + RAW_MAX_MIN)
        x0, width, states = x0[near], width[near], states[near]
    name = 'MS' if method == 'microstates' else 'State'
    for k in range(K):
        m = states == k
        fig.add_trace(go.Bar(orientation='h', base=x0[m], x=width[m], y=np.zeros(m.sum()), width=1,
                             marker_color=palette[colour[k] % len(palette)], marker_line_width=0,
                             name=f'{name} {k + 1}', legend=legend, showlegend=True,
                             customdata=np.column_stack([x0[m], x0[m] + width[m]]),
                             hovertemplate=f'{name} {k + 1}: ' + '%{customdata[0]:.3f} to %{customdata[1]:.3f} min'
                                           '<extra></extra>'), row=row, col=1)
    fig.update_yaxes(showticklabels=False, range=[-0.5, 0.5], row=row, col=1)


app = Dash(__name__)
label = lambda text, control: html.Div([html.Label(text), control], style={'marginBottom': '8px'})
app.layout = html.Div(style={'fontFamily': 'sans-serif', 'margin': '16px'}, children=[
    html.H3('Sleep-onset demonstrator'),
    label('Subject', dcc.Dropdown(SUBJECTS, SUBJECTS[0], id='subject', clearable=False)),
    label('Results A', dcc.Dropdown(run_options(), next(iter(RUNS)), id='run-a', clearable=False)),
    label('Results B (optional comparison)', dcc.Dropdown(run_options(), None, id='run-b')),
    label('Colour reference (used for runs of the same method)',
          dcc.Dropdown(run_options(), next(iter(RUNS)), id='reference', clearable=False)),
    dcc.Checklist([{'label': ' Link the time axes', 'value': 'link'}], ['link'], id='link'),
    label('Hypnogram height (px)', dcc.Slider(100, 500, 20, value=180, id='h-hyp', marks=None,
                                              tooltip={'always_visible': True})),
    label('State plot height (px)', dcc.Slider(100, 500, 20, value=220, id='h-states', marks=None,
                                               tooltip={'always_visible': True})),
    dcc.Store(id='view', data={}),
    dcc.Graph(id='graph', config={'scrollZoom': True}),
    html.Pre(id='info', style={'whiteSpace': 'pre-wrap'}),
])


@app.callback(Output('view', 'data'), Input('graph', 'relayoutData'), Input('subject', 'value'),
              Input('link', 'value'), Input('run-b', 'value'), State('view', 'data'))
def remember_view(relayout, subject, link, run_b, view):
    """Visible time range of each row ({row number: [min, max]}), kept when the settings change."""
    if ctx.triggered_id in ('subject', 'link'):
        return {}
    if ctx.triggered_id == 'run-b' or not relayout:
        return no_update
    new = dict(view or {})
    for key, value in relayout.items():
        axis, _, prop = key.partition('.')
        if not axis.startswith('xaxis'):
            continue
        row = 'all' if link else (axis[5:] or '1')
        if prop == 'autorange':
            new.pop(row, None)
        elif prop == 'range[0]':
            new[row] = [value, relayout[f'{axis}.range[1]']]
        elif prop == 'range':
            new[row] = list(value)
    return new if new != view else no_update


@app.callback(Output('graph', 'figure'), Output('info', 'children'),
              Input('subject', 'value'), Input('run-a', 'value'), Input('run-b', 'value'),
              Input('reference', 'value'), Input('link', 'value'), Input('h-hyp', 'value'),
              Input('h-states', 'value'), Input('view', 'data'))
def draw(subject, run_a, run_b, reference, link, h_hyp, h_states, view):
    chosen = [r for r in (run_a, run_b) if r]
    available = [r for r in chosen if subject in RUNS[r]['subjects']]
    if not available:
        return go.Figure(), f'{subject} is not in the selected results.'
    data = {r: load_subject(r, subject) for r in available}
    first = data[available[0]]
    # All rows share one time origin: the window start of the first run shown
    info = []
    for r in available[1:]:
        if abs(data[r]['start_s'] - first['start_s']) > 1e-3:
            return go.Figure(), ('The two runs start at different times (e.g. Nap1 vs Nap2): '
                                 'compare them in two browser tabs.')

    heights = [h_hyp] + [h_states] * len(available)
    titles = ['Hypnogram'] + [f"{RUNS[r]['method']} | {RUNS[r]['run_name']}" for r in available]
    gap_px, total = 60, sum(heights) + 60 * (len(heights) - 1)
    fig = make_subplots(rows=len(heights), cols=1, shared_xaxes=bool(link), row_heights=heights,
                        vertical_spacing=gap_px / total, subplot_titles=titles)
    view = view or {}
    ranges = [view.get('all') if link else view.get(str(i + 1)) for i in range(len(heights))]
    duration_min = max(d['end_s'] - d['start_s'] for d in data.values()) / 60

    # The hypnogram covers the longest window among the runs shown
    add_hypnogram(fig, max(data.values(), key=lambda d: d['end_s']), 1)
    for i, run in enumerate(available):
        row = i + 2
        meta = RUNS[run]
        if RUNS[reference]['method'] == meta['method']:
            ref = reference
        else:
            ref = next(n for n, m in RUNS.items() if m['method'] == meta['method'])
        colour, matches = match_states(ref, run, RUNS)
        if ref != run:
            pairs = ', '.join(f'{j + 1}->{i_ + 1} ({s:.2f})' for j, (i_, s) in sorted(matches.items()))
            info.append(f"{meta['run_name']}: colour matches to {RUNS[ref]['run_name']} "
                        f"(state->reference state (score)): {pairs or 'none'}")
        add_states(fig, run, data[run], colour, ranges[row - 1], row)
        info.append(f"{meta['run_name']} parameters: {json.dumps(meta['params'])}")

    for i, xr in enumerate(ranges):
        fig.update_xaxes(range=xr or [0, duration_min], showticklabels=True, row=i + 1, col=1)
    fig.update_xaxes(title_text='Time from window start (min)', row=len(heights), col=1)
    legend_top = lambda row: fig.layout['yaxis' if row == 1 else f'yaxis{row}'].domain[1]
    fig.update_layout(height=total + 110, barmode='overlay', bargap=0, uirevision=f'{subject}|{bool(link)}',
                      margin=dict(l=70, r=130, t=40, b=60),
                      **{('legend' if r == 2 else 'legend2'): dict(y=legend_top(r), yanchor='top', x=1.01)
                         for r in range(2, len(heights) + 1)})
    missing = [r for r in chosen if r not in available]
    if missing:
        info.insert(0, f'{subject} is missing from: {", ".join(missing)}')
    return fig, '\n'.join(info)


if __name__ == '__main__':
    app.run(debug=False, host='127.0.0.1', port=8050)
