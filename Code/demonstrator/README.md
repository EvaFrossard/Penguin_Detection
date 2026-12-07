# Demonstrator

Hypnogram and HMM states / microstates, with adjustable time axes and comparison of two parameter settings.

## 1. Install
In the environment you use for the notebooks: `pip install -r requirements.txt`

## 2. Export results (new cell at the end of each notebook)

`hmm_physiological.ipynb`, after the Viterbi cell:

```python
import sys; sys.path.append('demonstrator')  # the notebook runs from Code/
from export_results import export_hmm

K = hmm.hyperparameters["K"]
export_hmm(f'{MODEL_TAG}_{K}states_{COVTYPE}', vpath, K, sessions_meta, indices, indices_prep, indices_seg,
           fs, fs_prep, sleep_stages,
           params=dict(stage=EXPERIMENT_STAGE, K=K, covtype=COVTYPE, tag=MODEL_TAG))
```

`brain_microstates.ipynb`, after the "Labels" cell:

```python
import sys; sys.path.append('demonstrator')
from export_results import export_microstates

export_microstates(f'{EXPERIMENT_STAGE}_K{K_MS}_b{SMOOTH_B_S}_lam{LAMBDA}', results, G, common_ch, sleep_stages,
                   params=dict(stage=EXPERIMENT_STAGE, K=K_MS, method=METHOD, b_s=SMOOTH_B_S, lam=LAMBDA,
                               ocular_ica=REMOVE_OCULAR_ICA, scale=SCALE_SUBJECTS))
```

Give every parameter setting its own run name (add any setting you vary to the name): an existing run is not
replaced unless you pass `overwrite=True`.

## 3. Export EEG excerpts (for the EEG track, optional)
In the environment with MNE (the one of the notebooks), from this folder:

```
python export_eeg.py
```
It saves F3, F4, C3, C4, O1 and O2 (0.5-35 Hz for display) over the window of each exported subject, read from
`Data/EEG/<subject>_preprocessed.fif`. It also saves the EOG (`IO` channel) and the EMG, each with its own display band (`--eog-band 0.3 15`, `--emg-band 20 35`; the EMG band is the one of the HMM features). Not every recording has an EMG channel: its row is then left out with a note. `--no-physio` skips them. Other channels: `python export_eeg.py --channels F3 Cz Pz`.
Run it again after exporting new subjects.

## 3b. Export the presses (for the response / reset markers on the hypnogram, optional)
```
python export_presses.py
```
Reads `Data/GAMM/09_presses_staged.csv`: blue dots mark the responses and orange triangles the resets, in a strip at the
bottom of the hypnogram. Switch them off with "Responses / resets" under Visible tracks.

## 4. Run
From this folder: `python app.py`, then open http://127.0.0.1:8050

- Choose participant, session, runs, channels and tracks in the left panel, then press **Apply configuration**.
  The display window (start time, duration, amplitude, move buttons) updates immediately.
- Drag on a track to zoom in time; double-click to reset. Untick "Link the time axes" to zoom each track separately.
- "Display the whole session for all participants" shows one row per participant, from the start of its window.
- Long microstate windows show the most frequent state in each short bin; zoom in to see every label.

## Resets/Responses page
Needs `export_presses.py` (step 3b) and the state exports; it uses the run configurations applied in the Signal explorer
(Run A for "HMM", Run B for "Brain state analysis"), the session chosen there, and all the participants of that run.
- **Pre-event comparison:** one row per response (left) or reset (right), grouped by participant, coloured by the state in each
  0.5 s bin of the window before the press (0 s = the press). The plots scroll; change the window length (5-120 s) with the box or slider.
- **Event state space:** one point per event, placed by the share of the window spent in three chosen states (X, Y, Z menus).
- An event is left out when less than half of its window has labels (it starts before the exported window, or overlaps removed bad spans).

## Colours
State numbers are arbitrary, so runs of the same method are coloured by one-to-one matching to a reference run:
time overlap for the HMM (over the shared subjects), absolute template correlation for microstates.
A match is the best available pairing, not proof that two states are equivalent: check the score under the plot.
If an HMM run shares no time points with the reference (e.g. another nap), its colours carry no correspondence.

## Data
`data/` holds participant results. It is listed in `.gitignore`; check before sharing it.
