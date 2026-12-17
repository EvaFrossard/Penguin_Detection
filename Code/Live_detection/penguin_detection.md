# Penguin_Detection
The aim of this project is to detect, in real time, the presses on a "penguin" force sensor (a squeeze sensor held in the hand), so that the responses of the time-production task are recorded automatically during sleep-onset experiments.

The same detector runs in two modes:
- **Offline** ([detection.ipynb](detection.ipynb)): on a full BrainVision recording, to tune the parameters and to export the automatic events for comparison with the manual scoring.
- **Live** ([live_detection.py](live_detection.py)): on the stream sent by BrainVision Recorder during the experiment. The detections are passed to the MATLAB task ([script_TickToz_Eva_new_GUI.m](script_TickToz_Eva_new_GUI.m)): after the channel selection every press is a Response or Reset button press; before it (test, Wake 1, Nap 1) a press on any channel only restarts the no-response timer.

Both modes call the same per-sample function (`_step_detector` in [helpers_detection.py](helpers_detection.py)), so they give identical results on the same samples.

## Data
Every subject has five force channels: Left Thumb, Left Index+Middle, Left Ring+Pinky, Right Thumb and Right Ring+Pinky. One channel per hand is used: the **Response** channel (Response hand) and the **Reset** channel (other hand). They are selected automatically after Nap 1 (see [Channel selection](#channel-selection)). `Subjects.csv` (columns `Subject`, `Response`, `Reset`) lists the channels that were chosen by hand, and is what the selection is checked against.

Offline, a channel is read directly from the raw BrainVision recording (`.vhdr`/`.eeg`/`.vmrk`) with `load_channel`. All times are in seconds from the start of the recording.

The trigger markers sent by the MATLAB task are read from the `.vmrk` file (`load_events`) and used to:
- **find the session starts** (`load_session_starts`): every `S  1` marker. Repeats less than 5 s apart count as one start, because MATLAB sends the start trigger twice. The baseline and the adaptive floor are reset at each one.
- **find the windows where no press can count** (`load_exclusion_intervals`). The task is paused or between sessions there, so a press there is not a response:
  - probes and pauses: from a probe-start or pause marker (codes 2, 3, 4, 7, 12, 13, 14) to the next end-probe or resume marker (5, 8);
  - inter-session gaps: from a session-end marker (6) to the next session start (1).

  A probe that is still open when a session starts or ends is dropped instead of carried over. This handles the trigger test at the beginning of a recording, which fires every code once and can leave a probe-start marker with no matching end.

| Code | Event | Code | Event |
|---|---|---|---|
| 1 | Session start | 8 | Resume |
| 2 | Behavioural probe (90 s without a press) | 9 | Undo / correction |
| 3 | Scheduled final probe | 10 | Response button press |
| 4 | Manual probe | 11 | Reset button press |
| 5 | End of probe | 12 | Probe after a response streak (Nap2) |
| 6 | Session end | 13 | Probe after a reset streak (Nap2) |
| 7 | Pause | 14 | Safety probe, 15 min without a probe (Nap2) |

## Repository layout
```text
Code/Live_detection/
  detection.ipynb               # offline detection: tuning, plots, CSV export
  detection_phileine.py         # offline detection of one subject with the current parameters, CSV export (no notebook needed)
  scoring_comparison.ipynb      # confusion matrices of the automatic events against the manual scoring
  parameter_grid_search.ipynb   # grid search of the detector parameters, offline and with the live channel selection
  grid_search.py                # fast detector (numba) and metrics used by parameter_grid_search.ipynb
  helpers_detection.py          # BrainVision readers, baseline, detector, channel selection, export helpers, plots
  live_detection.py             # live detection over RDA, writes the flag files read by MATLAB
  online_baseline.py            # sample-by-sample version of rolling_baseline (used live)
  rda_client.py                 # minimal client for BrainVision Recorder's RDA stream
  script_TickToz_Eva_new_GUI.m  # MATLAB time-production task: reads the flag files of live_detect/sub<ID>/, writes auto_detections/
  script_TickToz_Eva.m          # earlier version of the task: reads resp_flag.txt / reset_flag.txt directly in live_detect/ (no subject folder, no activity flag), not compatible with live_detection.py --subject
  Scoring_Pingouin_Claude_V4.py # Ilona's GUI to visualise the channels and the events (has been modified to show the automatically detected presses)
  penguin_detection.md          # this file: full description of the detection
  README_Phileine.md            # short how-to: which file to run, offline and live, and troubleshooting

<DATA_ROOT>/
  TT001/TT001.vhdr, .eeg, .vmrk # raw recording of each subject
  Scoring_Pingouin/
    Subjects.csv                # Response and Reset channel of each subject
    TT001_events.csv            # events from the manual scoring
    TT001_Phi_events.csv        # manual scoring read by the comparison and the grid search
    TT001_auto_presses.csv      # automatic detections, all candidates (offline export)
    TT001_events_auto.csv       # automatic events, confirmed and merged (offline export)
    TT001_events_auto_selected.csv  # same, for the channels selected after Nap 1 (earlier offline export, see Outputs)
    ...

<OUTPUT_DIR>/                   # Outputs/press_detector, not in git
  parameter_grid_search.csv                 # one row per parameter set and event type
  parameter_grid_search_confusion.png       # best parameter sets
  parameter_grid_search_live.csv            # best parameters, channels of Subjects.csv vs selected channels
  parameter_grid_search_confusion_live.png
```

## Detection algorithm

### Rolling baseline
`rolling_baseline` (`_rolling_baseline_1d`) estimates the local resting level of the signal over a trailing window of `BASELINE_WINDOW_S` seconds:
- `med`: rolling median of the signal.
- `sigma`: rolling MAD (median of `|x - med|`), scaled by 1.4826 so that it approximates a standard deviation.

The median is used instead of the mean so that the baseline is not pulled up by the amplitude peaks of the presses (see https://bop.unibe.ch/JEMR/article/view/JEMR.12.8.3).

`min_periods=1` gives an expanding window at the start, so there are no NaNs at the beginning of the recording. When `session_starts` is given, the signal is split at every session start and the baseline is computed separately in each segment, so the window never carries statistics from one session into the next.

### Double-threshold detector
`detect_presses` runs a per-sample state machine (`REST` → `CANDIDATE` → `ACTIVE` → `REFRACTORY` → `REST`) with two thresholds built from the baseline. Values are in the units of the recording.
- **High threshold** `hi = min(max(med + k_high*sigma, med + floor), med + 400)`: crossing it from `REST` opens a candidate press. It is never lower than `med + floor` (see below) and never higher than `med + 400`.
- **Low threshold** `lo = min(med + k_low*sigma, med + 100)`: dropping back below it ends the press.

A candidate must stay above `lo` for at least `min_duration_s` to become `ACTIVE`, which rejects short noise blips. An active press ends when the signal drops below `lo`. If it lasts longer than `max_duration_s`, it is ended and flagged `rejected` (drift or repositioning of the hand rather than a squeeze).

A press is only reported **at its offset**, once the signal has dropped below `lo`.

A `refractory_s` window after every press stops its own trailing edge from triggering a new one. It was first added against noise, but became unnecessary once the thresholds were adaptive, so it is set to 0. The parameter is kept in case it is needed again.

### Adaptive floor
`floor` sets the minimum height of the high threshold above the baseline. It keeps `hi` from coming too close to the baseline when the signal is very quiet (`sigma` close to 0). It is updated at every sample:
- It starts at `floor_max` and goes back there at every session start.
- If `quiet_s` seconds pass without a *confirmed* (accepted, not rejected) press, it is multiplied by `decay_rate`, and again after every further `quiet_s` of silence. It never goes below `med + floor_min`.
- Every confirmed press pulls it toward `rise_frac * peak_amp`: `floor = rise_alpha * floor + (1 - rise_alpha) * rise_frac * peak_amp`, kept within `[floor_min, floor_max]`.

So the threshold drops when the participant stops pressing (weaker presses when falling asleep are still caught) and adapts to the strength of their recent presses.


## Parameters
There are two sets of values:
- **Current** (grid-search optimum, "best accuracy", see [parameter_grid_search.ipynb](#parameter_grid_searchipynb)): `RESPONSE_PARAMS` / `RESET_PARAMS` at the top of [live_detection.py](live_detection.py) and [detection_phileine.py](detection_phileine.py), and `response_params` / `reset_params` in the "Channel selection" section of [detection.ipynb](detection.ipynb). These three copies are kept in sync by hand.
- **Initial** (tuned by eye): the notebook globals of [detection.ipynb](detection.ipynb), still used by its exploration and "Create csv" sections, and the fixed values of the grid search.

| Parameter | Meaning | Current: Response | Current: Reset | Initial |
|---|---|---|---|---|
| `BASELINE_WINDOW_S` | Trailing window (s) of the rolling baseline | 600 | 600 | 600 |
| `K_HIGH` | Multiplier of `sigma` for the high (onset) threshold, high to limit false positives | 21 | 28 | 28 |
| `K_LOW` | Multiplier of `sigma` for the low (offset) threshold, low because the force drops below the baseline after most presses | 3 | 3 | 5 |
| `MIN_DURATION` | Minimum time (s) above the low threshold for a candidate to be confirmed | 0.10 | 0.10 | 0.15 |
| `MAX_DURATION` | Maximum time (s) above the low threshold before a press is flagged rejected | 3.5 | 2.5 | 3.5 |
| `REFRACTORY` | Time (s) after a press during which no new one can start | 0 | 0 | 0 |
| `FLOOR_MAX` | Starting and maximum value of the adaptive floor, restored at every session start | 100 | 100 | 150 |
| `FLOOR_MIN` | Minimum value of the adaptive floor | 10 | 110 | 10 (Response), 110 (Reset) |
| `QUIET_S` | Time (s) without a confirmed press before the floor decays | 60 | 60 | 60 |
| `DECAY_RATE` | Factor applied to the floor every `QUIET_S` of silence | 0.9 | 0.9 | 0.9 |
| `RISE_FRAC` | Fraction of `peak_amp` the floor moves toward after a confirmed press | 0.5 | 0.5 | 0.5 |
| `RISE_ALPHA` | Smoothing of that rise (closer to 1 = slower) | 0.7 | 0.7 | 0.7 |
| merge gap | Presses whose onset is at most this many seconds after the previous one are merged | 5 | 5 | 5 |

The Reset channel uses `FLOOR_MIN + 100` to reduce false positives. In the notebook's "Create csv" section this is the `incr` added to the second channel of `channels_of_interest`; elsewhere it is written directly in the Reset parameters.

## Channel selection
The Response hand is given (`--response R|L` live, the hand of the Response channel in `Subjects.csv` offline), and the other hand gives the Reset. For each hand the channel to use is chosen from its presses:
- **Until Nap 1 ends**, all five force channels are detected. The Response hand uses the Response parameters and the other hand the Reset parameters. Live, no Response or Reset is sent to MATLAB in this period; every confirmed press on any of the five channels only increments the activity flag, which restarts MATLAB's no-response timer (see [Live detection](#live-detection)).
- **Nap 1 ends** when the 3rd *real session* ends, i.e. at its closing end probe (`SELECT_AFTER_SESSION`). A real session is a START..END span of at least 60 s (`MIN_SESSION_S`, `RealSessions`). The calibration burst at the start of every recording and short restarts are shorter, so the real sessions are, in order: test, Wake1, Nap1, Nap2, Wake2.
- **The choice** (`select_channels`): for each hand, the channel with the most confirmed presses in Wake1 and Nap1 (`COUNT_SESSIONS`; the test session is not counted). Presses less than 5 s apart count once (`merged_presses`), so one squeeze is not counted twice. A tie goes to the channel whose counted presses have the higher median peak (each press group is represented by its largest peak), and if that is equal too (e.g. no press at all) to the channel listed first in `FORCE_CHANNELS`.
- **After the choice** only the two selected channels are detected. Only their presses are saved, and live only their presses increment the flag files (Nap 2 and Wake 2).

The channels are independent of each other (own baseline, floor and state), so offline the detector can run on all five channels over the whole recording and keep the selected ones afterwards. The result is identical to running live.

## Offline workflow

### [detection_phileine.py](detection_phileine.py)
The simplest way to export the automatic events of one subject with the current parameters. Set `DATA_ROOT`, `SUBJECT`, `RESPONSE_CHANNEL` and `RESET_CHANNEL` at the top, then run `python detection_phileine.py` from this folder. It writes `{SUBJECT}_auto_presses.csv` and `{SUBJECT}_events_auto.csv` (pre-session events already removed). See [README_Phileine.md](README_Phileine.md).

### [detection.ipynb](detection.ipynb)
Exploration notebook, with the initial parameters (see [Parameters](#parameters)) except in step 6.
1. Set `DATA_ROOT`, `SUBJECT`, `CHANNEL` and the parameters.
2. Load the channel, the session starts and the exclusion windows, then compute the baseline.
3. Run `detect_presses` and check the result with `plot_channel`. It draws the signal, baseline, thresholds and automatic presses (green = accepted, grey = rejected), and optionally the manual presses.
4. "Create csv": run the detector on both channels of interest of `SUBJECT` (from `Subjects.csv`) and write the outputs below.
5. Remove the events detected before the first session start (`pre-session`) from `{SUBJECT}_events_auto.csv`.
6. "Channel selection": with the current parameters, run the detector on the five force channels, select one per hand (`select_channels`) and compare with `Subjects.csv`.

### Outputs
The CSVs are written to `<DATA_ROOT>/Scoring_Pingouin/`, where [Scoring_Pingouin_Claude_V4.py](Scoring_Pingouin_Claude_V4.py) reads them:

- **`{SUBJECT}_auto_presses.csv`**: one row per candidate press (confirmed and rejected) on both channels. Columns `channel`, `onset_absolute`, `offset_absolute`, `peak_amp`, `rejected`. Shown as the pink "AUTO" overlay in the GUI (key `d` / button `[3] AUTO`).
- **`{SUBJECT}_events_auto.csv`**: confirmed presses only. Presses whose onset is at most 5 s after the previous one are merged by `merge_close_events` into one event, from the first onset to the last offset (repeated triggers of one squeeze). Columns `subject`, `session` (`Session N` as in the manual export, from `label_sessions`), `event` (`Response`/`Reset`), `channel`, `onset_s`, `offset_s`, `duration_s`. Same format as the manual `{SUBJECT}_events.csv`, so the two can be compared.
- **`{SUBJECT}_events_auto_selected.csv`**: same columns as `{SUBJECT}_events_auto.csv`, but only the presses of the two selected channels (see [Channel selection](#channel-selection)), instead of the channels listed in `Subjects.csv`. Read by `scoring_comparison.ipynb`. The current "Channel selection" section of the notebook no longer writes it, so the existing files come from an earlier version of that cell.

## Evaluation against the manual scoring
Two notebooks compare the automatic events with the manual scoring (`{SUBJECT}_Phi_events.csv`, the scored events only, not their mirrors). The rules are the same in both:
- An automatic and a manual event are the same press when they have the same type (Response or Reset) and their onsets are less than 1 s apart. The pairing is one-to-one and minimises the total onset difference (`linear_sum_assignment`).
- Only sessions 3 and later count.
- **TP** = found by both, **FP** = detected but not scored by hand, **FN** = scored by hand but missed. There are no true negatives (a non-event is not counted), so the bottom-right cell of the matrices is empty and **accuracy = TP / (TP + FP + FN)**. recall = TP / (TP + FN), precision = TP / (TP + FP), F1 = 2 TP / (2 TP + FP + FN). Accuracy and F1 always rank parameter sets the same way.

### [scoring_comparison.ipynb](scoring_comparison.ipynb)
Two 2 × 2 matrices (Response, Reset) for the offline detection (`{SUBJECT}_events_auto.csv`, channels of `Subjects.csv`) and for the live pipeline (`{SUBJECT}_events_auto_selected.csv`, channels selected after Nap 1), plus a per-subject table of the channel chosen by hand against the channel selected. Pooled over the subjects, the channel selection changes recall and precision very little. TT010 is included, but its marker file lacks Wake1 and Nap1, so its selection is not valid; the notebook has a version without it.

### [parameter_grid_search.ipynb](parameter_grid_search.ipynb)
Runs the offline detector on the Response and Reset channel of every subject for every combination of a parameter grid (`PARAM_GRID`, 324 sets: `k_high`, `k_low`, `floor_max`, `min_duration_s`, `max_duration_s`; the other parameters stay at their initial value in the table above). The Reset channel uses `floor_min + 100`.
- `parameter_grid_search.csv`: one row per parameter set and event type, with the parameters, accuracy, recall, precision, F1, TP, FP, FN (pooled over the subjects).
- The confusion matrices of the best accuracy, best recall and best F1 per event type (`parameter_grid_search_confusion.png`).
- **Live version**: with the best-accuracy parameters of each event type, all five channels are detected, the channels are selected as live (`select_channels`), and only they are compared with the manual scoring, next to the channels of `Subjects.csv` for the same subjects (`parameter_grid_search_live.csv`, `parameter_grid_search_confusion_live.png`). TT010 is left out, for the reason above.

The code is in [grid_search.py](grid_search.py). Its detector is `_step_detector` over whole arrays, compiled with numba when it is installed: the full grid takes about 7 minutes instead of about 1.7 hours, and the presses are identical to `detect_presses` (`check_fast_detector`). numba is optional; without it the notebook uses `detect_presses` and is slow. `pip install numba` in the notebook environment enables it.

Results (all subjects, TT010 included):

| Event | Parameters | Recall | F1 | TP / FP / FN |
|---|---|---|---|---|
| Response | initial (table above) | – | 0.968 | – |
| Response | best accuracy and F1: `k_high` 21, `k_low` 3, `floor_max` 100, `min_duration_s` 0.10, `max_duration_s` 3.5 | 0.983 | 0.979 | 1628 / 41 / 29 |
| Reset | initial (table above, `floor_min` 110) | – | 0.926 | – |
| Reset | best accuracy and F1: `k_high` 28, `k_low` 3, `floor_max` 100, `min_duration_s` 0.10, `max_duration_s` 2.5 | 0.920 | 0.932 | 700 / 41 / 61 |

- The best sets have the smallest value of the grid for `k_low`, `floor_max` and `min_duration_s`, so the grid could be extended toward smaller values. The gain over the initial parameters is small (about 0.01 of F1 for Response, 0.006 for Reset). The best-accuracy sets were adopted as the current parameters (live detection, `detection_phileine.py` and the notebook's channel selection); the notebook globals still hold the initial ones.
- With the best parameters, the live channel selection costs about 0.003 of F1 for Response (0.979 → 0.976) and 0.004 for Reset (0.931 → 0.927), on the subjects without TT010.
- The saved `TT001_events_auto.csv` contains 4 Reset events that the initial parameters do not reproduce, so it was probably exported with older settings.

## Live detection
```text
BrainVision Recorder --RDA (TCP 51244)--> live_detection.py --flag files in live_detect/sub<ID>/--> script_TickToz_Eva_new_GUI.m
        ^                                                                                                         |
        +--------------------- trigger box (COM3): S10 / S11 for every Response / Reset ------------------------+
```

[live_detection.py](live_detection.py) runs on the recording PC next to Recorder and MATLAB:

1. **Reading the stream** ([rda_client.py](rda_client.py)): it connects to Recorder's RDA server (32-bit float stream, port 51244). It receives the channel list and sampling rate (START), then blocks of samples with the markers that fall inside them (DATA). 
2. **Following the session** (`SessionTracker`): it applies the rules of `load_session_starts` and `load_exclusion_intervals` to the markers as they arrive. For each sample it knows whether a new session starts there and whether detection is suppressed.
3. **Detecting** (`ChannelDetector`, one per channel; all five force channels until Nap 1 ends, then the two selected ones):
   - `RollingBaseline` ([online_baseline.py](online_baseline.py)) computes the same rolling median and MAD as `rolling_baseline`, one sample at a time.
   - `_step_detector` is then called with the same parameters as offline.
   - A candidate that falls below `lo` before `MIN_DURATION` is printed as `Flagged: TOO SHORT` (console only, nothing is counted or sent). A press longer than `MAX_DURATION` is printed as `Flagged: TOO LONG` and saved in `live_presses_*.csv` with `rejected=True`. The too-short event is carried by `DetectorState.discard`, which never influences the detection, so offline and live results stay identical.
4. **Merging**: a confirmed press whose onset is at most 5 s after the previous confirmed press on the same channel is merged into it. It is logged but not sent again. This matches `merge_close_events` in `{SUBJECT}_events_auto.csv`.
5. **Selecting the channels** (`ChannelSelection`): until Nap 1 ends, the merged presses of every channel are only counted. When `SessionTracker` reports that the 3rd real session has ended, `select_channels` keeps one channel per hand, the detectors of the other channels are dropped, and the table of counts is printed. See [Channel selection](#channel-selection). If a Recorder restart (STOP, then START) happens after the selection, the same channels are kept.
6. **Sending to MATLAB** (`FlagCounter`), in `<flag-dir>/sub<ID>/`. Each flag file holds one counter that MATLAB reads; MATLAB only reacts to increases:
   - `resp_flag.txt` / `reset_flag.txt`: once the channels are selected (or from the start with pinned channels), each new press that is not merged increments the counter of its event.
   - `activity_flag.txt`: before the selection, each confirmed press (not rejected, merged ones included) on any of the five channels increments it. MATLAB only restarts its no-response timer: no streak, no trigger 10/11, no data row. It is not used after the selection or with pinned channels.

   The files are written atomically (temporary file + rename), and the write is retried if MATLAB has the file open. The counters carry on from the value already in the file. The `sub<ID>` folder means a new subject starts at zero.
7. **Logging** (in `<log-dir>`, default `<flag-dir>/sub<ID>/logs`, whatever MATLAB does with the presses; every file name contains `sub<ID>`):
   - `live_markers_sub<ID>_<date_time>.csv`: every marker.
   - `live_presses_sub<ID>_<date_time>.csv`: every press (including rejected and merged ones) of the selected channels. The presses of the selected channels before the selection are added to it when the selection is made.
   - `live_presses_preselection_sub<ID>_<date_time>.csv`: every press of all five channels before the selection, written as they happen.
   - `live_selection_sub<ID>_<date_time>.csv`: the number of presses of each channel counted for the selection, and which channels were selected.

   With pinned channels (below), only the first two files are written.

On the MATLAB side, the monitoring loop reads the three flag files about every 50 ms (`live_detect\sub<ID>\`, built from the subject ID typed in MATLAB, which must be the `--subject` of the Python script):
- **Response / Reset flags**: every increase counts as one Response or Reset button press, exactly like the `R`/`E` keys: it updates the streak counters, resets the 90 s no-response timer, and sends trigger 10 or 11 to the EEG. In Nap 2 this also feeds the streak probes.
- **Activity flag**: every increase only resets the 90 s no-response timer.
- Counts that arrive before a session starts, during a pause, or during a probe are ignored.
- Each increase is also saved, one row per press, in `data/sub<ID>/<session>/auto_detections/sub<ID>_<session>_auto_<date_time>.csv`, with the same 12 columns as the data file (`EventType` is `AUTO_RESPONSE`, `AUTO_RESET` or `AUTO_ACTIVITY`, `EventN` is the value of the flag counter, `WallTime` has the date and milliseconds). The Response / Reset lines of the log and data files do not say whether they came from the keyboard or from Python, this file does. The window also shows the session time of the latest automatic Response and Reset (`Auto:` labels, not saved).

### Requirements
Python ≥ 3.7 (the code uses `dataclasses`, added in 3.7) with `numpy`, `pandas` and `matplotlib` installed under that same interpreter. The recording PC may have an older Python registered as the default `python` — check with `python --version` first; if it's below 3.7, use `py -3.11` (or whichever 3.7+ version is installed) explicitly, and install the three packages under that interpreter too. If `py` is not recognised, use the full path of a suitable `python.exe` instead (in PowerShell: `& "C:\path\to\python.exe" live_detection.py ...`).

### Usage
```text
py -3.11 live_detection.py --subject TT015 --response R                                       # Response hand: right; channels selected after Nap 1
py -3.11 live_detection.py --subject TT015 --resp-channel "Left Thumb" --reset-channel "Right Thumb"   # channels pinned, no selection
```
| Option | Default |
|---|---|
| `--subject` | Required. The subject ID exactly as typed in MATLAB (letters, digits, `_` and `-`). Flag files and logs go to `<flag-dir>/sub<ID>/` and every file name contains `sub<ID>` |
| `--response` | `R` or `L`: the Response hand (the other hand gives the Reset). Required unless the channels are pinned |
| `--resp-channel`, `--reset-channel` | Pin both channels (one per hand): no selection, and the flags are active from the start. Use this if the script or Recorder had to be restarted after Nap 1, because the selection is not saved |
| `--host`, `--port` | `localhost`, `51244` (PC running Recorder) |
| `--flag-dir` | `C:\Users\MATLAB.PSL5216024\Documents\TickToz_IloSara\live_detect`: the `live_detect` folder under `main_path` in MATLAB (the `sub<ID>` folder is added automatically) |
| `--log-dir` | `<flag-dir>/sub<ID>/logs` (if given, `sub<ID>` is added to it too) |
| `--stop-after` | `5`: the script closes its logs and stops when this real session (counted from the start of the run) ends, i.e. at the end of Wake 2. Lower it if the script was restarted mid-experiment (e.g. `4` if restarted before Nap 2); `0` never stops |

Before the experiment:
1. Enable RDA in Recorder (Configuration > Preferences > Remote Data Access).
2. Start `live_detection.py` **before the first session starts**, ideally before the trigger test. It must see every session start to reset the baseline at the same samples as the offline analysis.
3. Then start the MATLAB task and type the **same subject ID** (otherwise MATLAB reads other flag files and receives nothing). The script stops by itself at the end of Wake 2 (`--stop-after`); `Ctrl+C` stops it earlier.

### Live vs offline
From the first session start after the script connects, the live presses are identical to the offline ones computed on the same recording, and so is the channel selection. The only differences are outside the sessions, where nothing is counted anyway:
- After the last session-end marker, live detection stays off until the next session start. Offline, a gap that is never closed is not excluded.
- A probe left open by a session start or end stays excluded live until then. Offline it is dropped. This only happens during the trigger test, which is already between sessions.

### Latency
A press is only known once it has ended (the signal is back below `lo`) and has lasted at least `MIN_DURATION`. MATLAB therefore registers it about one press duration after its onset, plus up to ~50 ms of polling and the RDA block length. MATLAB's own inter-response times, and its triggers 10/11, use this registration time. The true onsets are in `live_presses_*.csv` (`onset_s`) and can be recomputed offline. The `WallTime` of the `auto_detections` file is the moment MATLAB read the flag, not the onset.

### Order of operations
1. Enable RDA in BrainVision Recorder (Configuration -> Preferences -> Remote Data Access) and start monitoring
2. Start `live_detection.py` with the command above. The terminal should confirm RDA connection and show that it detects all five force channels. When Nap 1 ends it prints the number of presses per channel and the channels that are kept.
3. Start `script_TickToz_Eva_new_GUI.m`, type the same subject ID, and run the trigger test or the session as usual. Check that `SIMULATION_MODE` is `false` (otherwise no trigger reaches the EEG).

### Output files
```text
<main_path>/
  data/sub<ID>/<session>/                 # written by MATLAB (session0_test, session1_wake, session2_nap1, session3_nap2, session4_wake)
    logs/              sub<ID>_<session>_log_<date_time>.csv    # event journal (RESPONSE and RESET include the automatic ones)
    data/              sub<ID>_<session>_data_<date_time>.csv   # one row per event, streaks, thresholds, probe count
    auto_detections/   sub<ID>_<session>_auto_<date_time>.csv   # one row per automatic detection, same columns as data/
    audio_recordings/  sub<ID>_probe<NN>_<type>.wav             # one recording per probe
  live_detect/sub<ID>/                    # written by live_detection.py
    resp_flag.txt, reset_flag.txt, activity_flag.txt
    logs/
      live_markers_sub<ID>_<date_time>.csv
      live_presses_sub<ID>_<date_time>.csv
      live_presses_preselection_sub<ID>_<date_time>.csv   # only with --response
      live_selection_sub<ID>_<date_time>.csv              # only with --response
```
