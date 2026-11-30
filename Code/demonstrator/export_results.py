"""Export HMM / microstate results from the notebooks into the files read by app.py.

Call these functions from a notebook, after the model has been decoded: the labels are then guaranteed to match the
data in memory. One run (= one parameter setting) is one folder:
    data/<method>__<run_name>/meta.json  and one <subject>.npz per subject
All times are in seconds from the start of the recording.
"""
import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / 'data'
EPOCH_S = 30


def _prepare_dir(method, run_name, out_root, overwrite):
    run_dir = Path(out_root or DATA_DIR) / f'{method}__{run_name}'
    if (run_dir / 'meta.json').exists():
        if not overwrite:
            raise FileExistsError(f'{run_dir} already exists: choose another run_name or pass overwrite=True')
        (run_dir / 'meta.json').unlink()  # the run is invisible to the app until the new export is complete
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _hypnogram(stages, start_s, end_s):
    """Scored 30-s epochs that overlap [start_s, end_s), clipped to it. stages: {epoch_idx: stage}."""
    rows = []
    for ep in range(int(start_s // EPOCH_S), int(np.ceil(end_s / EPOCH_S))):
        x0, x1 = max(ep * EPOCH_S, start_s), min((ep + 1) * EPOCH_S, end_s)
        if x1 > x0 and ep in stages:
            rows.append((x0, x1, str(stages[ep])))
    return (np.array([r[0] for r in rows], float), np.array([r[1] for r in rows], float),
            np.array([r[2] for r in rows], dtype='U8'))


def _save_subject(run_dir, subject, labels, fs, start_s, end_s, stages):
    on, off, stage = _hypnogram(stages, start_s, end_s)
    np.savez_compressed(run_dir / f'{subject}.npz', labels=labels.astype(np.int16), fs=float(fs),
                        start_s=float(start_s), end_s=float(end_s), hyp_on=on, hyp_off=off, hyp_stage=stage)


def _write_meta(run_dir, meta):
    (run_dir / 'meta.json').write_text(json.dumps(meta, indent=2, default=str), encoding='utf-8')
    print(f'Exported {len(meta["subjects"])} subject(s) to {run_dir}')


def export_hmm(run_name, vpath, K, sessions_meta, indices, indices_prep, indices_seg, fs, fs_prep,
               sleep_stages, params=None, out_root=None, overwrite=False):
    """Run from hmm_physiological.ipynb after `vpath = hmm.decode(...)`.
    vpath: (n_samples, K) one-hot array, or (n_samples,) state indices starting at 0."""
    vpath = np.asarray(vpath)
    states = vpath.argmax(axis=1) if vpath.ndim == 2 and vpath.shape[1] > 1 else vpath.ravel().astype(int)
    assert len(states) == int(np.max(indices_seg)), 'vpath and indices_seg do not belong to the same data'
    assert states.min() >= 0 and states.max() < K, 'state indices must lie in 0..K-1'
    assert sessions_meta.subject.is_unique, 'expected one session per subject'
    run_dir = _prepare_dir('hmm', run_name, out_root, overwrite)

    for s in range(len(sessions_meta)):
        row = sessions_meta.iloc[s]
        window_s = (indices[s][1] - indices[s][0]) / fs  # whole window, bad spans included
        full = np.full(int(round(window_s * fs_prep)), -1)  # -1: removed sample
        if 'kept_spans' in sessions_meta:  # bad spans were cut out: put each segment back at its own time
            segs = [(a, b, t0) for (a, b), (t0, _) in
                    zip(indices_seg[row.seg_start:row.seg_end], row.kept_spans)]
        else:
            segs = [(indices_prep[s][0], indices_prep[s][1], 0.0)]
        for a, b, t0 in segs:
            i0 = int(round(t0 * fs_prep))
            chunk = states[a:b][:len(full) - i0]
            full[i0:i0 + len(chunk)] = chunk
        _save_subject(run_dir, row.subject, full, fs_prep, row.crop_start_s,
                      row.crop_start_s + window_s, sleep_stages.get(row.subject, {}))

    _write_meta(run_dir, {'method': 'hmm', 'run_name': run_name, 'K': int(K),
                          'subjects': list(sessions_meta.subject), 'params': params or {}})


def export_microstates(run_name, results, templates, ch_names, sleep_stages, params=None,
                       out_root=None, overwrite=False):
    """Run from brain_microstates.ipynb after the "Labels" cell.
    results: the notebook's list of dicts; templates: G, (K, n_channels), in the same state order as the labels."""
    templates = np.asarray(templates, float)
    K = len(templates)
    assert templates.shape[1] == len(ch_names), 'templates must be (K, n_channels)'
    assert len({r['subject'] for r in results}) == len(results), 'expected one session per subject'
    run_dir = _prepare_dir('microstates', run_name, out_root, overwrite)

    for r in results:
        labels = np.asarray(r['labels_masked'])  # -1: bad span or unlabelled sample
        _save_subject(run_dir, r['subject'], labels, r['fs'], r['crop_start_s'],
                      r['crop_start_s'] + len(labels) / r['fs'], sleep_stages.get(r['subject'], {}))

    _write_meta(run_dir, {'method': 'microstates', 'run_name': run_name, 'K': K,
                          'subjects': [r['subject'] for r in results], 'params': params or {},
                          'ch_names': list(ch_names), 'templates': templates.tolist()})
