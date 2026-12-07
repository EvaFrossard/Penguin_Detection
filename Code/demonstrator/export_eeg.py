"""Save short EEG excerpts for the demonstrator's EEG track.

Run once from this folder, in the environment that has MNE (the one of the notebooks):
    python export_eeg.py
    python export_eeg.py --channels F3 F4 C3 C4 O1 O2 --eeg-dir ../../Data/EEG

For every subject found in data/<run>/, the window of the exported runs is cut out of <subject>_preprocessed.fif,
the chosen channels are kept (in microvolts, 0.5-35 Hz zero-phase band-pass for display unless --no-filter) and saved in
data/eeg/<subject>.npz, with data/eeg/meta.json listing the channels. The signal is shown as it is in the preprocessed
files (no ocular ICA removal, same reference as the file).

The EOG ('IO' in the files, shown as 'EOG') and the EMG ('EMG', only some recordings have it) are saved with them, each
with its own display band (--eog-band, --emg-band; the EMG band is the one of the HMM features). --no-physio leaves them out.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from load_results import DATA_DIR, list_runs, load_subject

DEFAULT_CHANNELS = ['F3', 'F4', 'C3', 'C4', 'O1', 'O2']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--channels', nargs='+', default=DEFAULT_CHANNELS)
    ap.add_argument('--eeg-dir', type=Path, default=Path(__file__).resolve().parents[2] / 'Data' / 'EEG')
    ap.add_argument('--l-freq', type=float, default=0.5)
    ap.add_argument('--h-freq', type=float, default=35.0)
    ap.add_argument('--eog-band', type=float, nargs=2, default=[0.3, 15.0])
    ap.add_argument('--emg-band', type=float, nargs=2, default=[20.0, 35.0])
    ap.add_argument('--no-physio', action='store_true')
    ap.add_argument('--no-filter', action='store_true')
    args = ap.parse_args()

    import mne  # imported here so that the app itself does not need it
    from scipy.signal import butter, sosfiltfilt

    windows = {}  # subject -> (first start, last end), s from the recording start
    for name, meta in list_runs().items():
        for sub in meta['subjects']:
            d = load_subject(name, sub)
            s, e = windows.get(sub, (np.inf, -np.inf))
            windows[sub] = (min(s, d['start_s']), max(e, d['end_s']))
    if not windows:
        raise SystemExit('No exported runs in data/: run the export cells of the notebooks first')

    out = DATA_DIR / 'eeg'
    out.mkdir(parents=True, exist_ok=True)
    found = []
    for sub, (start, end) in sorted(windows.items()):
        f = args.eeg_dir / f'{sub}_preprocessed.fif'
        if not f.exists():
            print(f'{sub}: {f} not found, skipped')
            continue
        raw = mne.io.read_raw_fif(f, preload=False, verbose=0)
        raw.crop(tmin=start, tmax=min(end, raw.times[-1]), include_tmax=False)
        chans = [c for c in args.channels if c in raw.ch_names]
        if len(chans) < len(args.channels):
            print(f'{sub}: missing channels {sorted(set(args.channels) - set(chans))}')
        if not chans:
            continue
        # (file channel, display name, band, filter order)
        wanted = [(c, c, (args.l_freq, args.h_freq), 2) for c in chans]
        if not args.no_physio:
            for file_name, shown, band, order in (('IO', 'EOG', args.eog_band, 2), ('EMG', 'EMG', args.emg_band, 4)):
                if file_name in raw.ch_names:
                    wanted.append((file_name, shown, tuple(band), order))
                else:
                    print(f'{sub}: no {file_name} channel')
        picks = [w[0] for w in wanted]
        raw.pick(picks)
        raw.reorder_channels(picks)
        raw.load_data(verbose=False)
        fs = float(raw.info['sfreq'])
        X = raw.get_data(reject_by_annotation=None) * 1e6
        if not args.no_filter:
            for i, (_, _, band, order) in enumerate(wanted):
                X[i] = sosfiltfilt(butter(order, list(band), btype='band', fs=fs, output='sos'), X[i])
        shown = [w[1] for w in wanted]
        np.savez_compressed(out / f'{sub}.npz', signal=X.astype(np.float32), fs=fs, start_s=float(start),
                            ch_names=np.array(shown))
        found.append((sub, shown))
        print(f'{sub}: {X.shape[1] / fs / 60:.1f} min, {", ".join(shown)}')

    eeg_names = [c for c in args.channels if any(c in shown for _, shown in found)]
    physio = [c for c in ('EOG', 'EMG') if any(c in shown for _, shown in found)]
    (out / 'meta.json').write_text(json.dumps({'ch_names': eeg_names + physio, 'groups': {'EEG': eeg_names, 'physio': physio},
                                               'subjects': [s for s, _ in found],
                                               'filters': None if args.no_filter else {
                                                   'EEG': [args.l_freq, args.h_freq], 'EOG': args.eog_band,
                                                   'EMG': args.emg_band}}), encoding='utf-8')
    print(f'EEG excerpts of {len(found)} subject(s) saved in {out}')


if __name__ == '__main__':
    main()
