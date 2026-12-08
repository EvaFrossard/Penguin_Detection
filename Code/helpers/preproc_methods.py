"""Bad-span sources used to compare preprocessing methods. Spans are (start_s, end_s) from the start of the window."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import mne


SPANS_DIR = Path(r'C:/Users/eva/Documents/Master/ICM/Ilo/Outputs/GLHMM/spans')


def window_tag(stage, full_stage, nap_min, crop_end_probe):
    return f"{stage}_{'full' if full_stage else f'first{nap_min}min'}_{'probe' if crop_end_probe else 'end'}"


def merge_spans(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def annotation_spans(raw):  # what load_eeg_data does today
    return [(max(o - raw.first_time, 0), min(o - raw.first_time + d, raw.times[-1]))
            for o, d, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description)
            if desc.upper().startswith('BAD')]


def autoreject_spans(subject, raw, tag, epoch_s=5.0, n_jobs=4, seed=42):
    """Bad epochs of autoreject on fixed-length epochs of the cropped window. Cached per subject and window."""
    f = SPANS_DIR / f'autoreject_{tag}_{subject}.csv'
    if f.exists():
        return [tuple(r) for r in pd.read_csv(f).to_numpy()]
    from autoreject import AutoReject   # pip install autoreject; imported here so the other methods do not need it
    raw = raw.copy().load_data()
    ep = mne.make_fixed_length_epochs(raw, duration=epoch_s, preload=True, reject_by_annotation=False, verbose=False)
    ar = AutoReject(n_interpolate=[1, 2, 4], random_state=seed, n_jobs=n_jobs, verbose=False).fit(ep)
    bad = ar.get_reject_log(ep).bad_epochs
    e = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
    spans = [(a * epoch_s, b * epoch_s) for a, b in zip(e[::2], e[1::2])]
    SPANS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(spans, columns=['start_s', 'end_s']).to_csv(f, index=False)
    return spans


def rare_state_file(tag):
    return SPANS_DIR / f'rare_state_{tag}.csv'


def file_hash(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def rare_state_spans(subject, raw, tag):
    """Annotated spans + the runs of the baseline state with the least coverage (written by utils_glhmm.export_state_spans)."""
    df = pd.read_csv(rare_state_file(tag))
    extra = list(df[df.subject == subject][['start_s', 'end_s']].itertuples(index=False, name=None))
    return merge_spans(annotation_spans(raw) + extra)