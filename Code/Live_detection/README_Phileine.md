# Automatic press detection
Here is a small list of the files that are in the folder, with explanations on how to use the ones that might be useful for you (if you need more details on the detection algorithm, have a look at `penguin_detection.md`).

## File tree
```text
Code/Live_detection/
  detection.ipynb               # offline detection: tuning, plots, CSV export
  scoring_comparison.ipynb      # confusion matrices of the automatic events against the manual scoring, can be run if you want to plot the timelines and see what both methods detected
  parameter_grid_search.ipynb   # grid search of the detector parameters, offline and with the live channel selection
  grid_search.py                # fast detector (numba) and metrics used by parameter_grid_search.ipynb
  helpers_detection.py          # BrainVision readers, baseline, detector, channel selection, export helpers, plots
  live_detection.py             # live detection over RDA, writes the flag files (live_detect/sub<ID>/) read by MATLAB
  online_baseline.py            # sample-by-sample version of rolling_baseline (used live)
  rda_client.py                 # minimal client for BrainVision Recorder's RDA stream
  script_TickToz_Eva_new_GUI.m  # MATLAB time-production task, reads the flag files of live_detect/sub<ID>/ and writes auto_detections/
  script_TickToz_Eva.m          # earlier version of the task (flag files without subject folder, not compatible with --subject)
  Scoring_Pingouin_Claude_V4.py # Ilona's GUI to visualise the channels and the events
  penguin_detection.md
```

## Run the algo a posteriori

### `detection_phileine.ipynb`
Run the automatic press detector on one subject's recording and export the results. In your terminal, you should see the 

HOW TO USE
  1. Make sure the file is in the folder of `helpers_detection.py` and numpy, pandas and matplotlib are installed in your environnment.
  2. Edit the values in the PARAMETERS block: DATA_ROOT, SUBJECT, RESPONSE_CHANNEL, RESET_CHANNEL.
  3. Run the code


  4. Open the two CSVs it prints the path of, in Scoring_Pingouin/.

REQUIREMENTS
- `helpers_detection.py`in the same folder
- Thew three BrainVision files:
  - <DATA_ROOT>\<SUBJECT>\<SUBJECT>.vhdr (channel names and sampling rate)
  - <DATA_ROOT>\<SUBJECT>\<SUBJECT>.eeg (the signal)
  - <DATA_ROOT>\<SUBJECT>\<SUBJECT>.vmrk (the trigger markers)

OUTPUTS
In <DATA_ROOT>/Scoring_Pingouin/, overwriting any previous run for this subject.
- {SUBJECT}_auto_presses.csv  -> every candidate press, confirmed and rejected. This is what draws the pink "AUTO" overlay in Scoring_Pingouin_Claude_V4.py (the rows were `rejected = True`are dropped so that it only shows the confirmed presses).
- {SUBJECT}_events_auto.csv   -> confirmed presses only, with close re-triggers merged into single events, and anything detected before the first session start already removed. This is what scoring_comparison.ipynb and the grid search compare against the manual scoring.

### `detection-ipynb`
Exploratory notebook of the automatic detection, you can have a look at it if you want to try tuning the parameters or if you want to visualize the signal and the thresholds of the algo.

The part "Create csv Subject TT001" does the same detection as in `detection_phileine.py, but it reads the response and reset channels from the file <DATA_ROOT>\Scoring_Pingouin\Subjects.csv that I wrote to store the visually selected channels of each subjects. It contains:
```
Subject,Response,Reset
TT001,Right Ring+Pinky,Left Ring+Pinky
TT002,Right Ring+Pinky,Left Ring+Pinky
TT003,Right Thumb,Left Thumb
TT004,Left Thumb,Right Thumb
TT005,Left Thumb,Right Thumb
TT006,Right Thumb,Left Thumb
TT007,Right Thumb,Left Index+Middle
TT008,Right Thumb,Left Index+Middle
TT009,Left Index+Middle,Right Ring+Pinky
TT010,Right Thumb,Left Thumb
TT011,Left Thumb,Right Thumb
TT012,Left Index+Middle,Right Thumb
```
The part "Channel selection" is a check to see if the channels selection with the live logic (channel with the most detections over Wake 1 and Nap 1), matches the visual choices of `Subjects.csv`.

### `parameter_grid_search.ipynb`
Runs the offline detector with every combinations of a grid of parameters, and compares its events with the manual scoring, to see how the parameters change the detection.
Once the best parameters are selected, there is a comparison between the channels detected in `Subjects.csv`and detected with the live logic.

### `scoring_comparison.ipynb`
Notebook comparing the presses detected manually and automatically, can be used to see where teh methodsd disagree

## Run the live version of the algo

1. Enable RDA in BrainVision Recorder (Configuration > Preferences > Remote Data Access) and start monitoring.
2. On the recording PC, start the detection **before the first session**, with the subject ID you will type in MATLAB (`R` or `L` is the Response hand):
   ```text
   python live_detection.py --subject TT015 --response R
   ```
   If `python` is not found, use the full path of a Python 3.7+ that has `numpy`, `pandas` and `matplotlib` (in PowerShell: `& "C:\path\to\python.exe" live_detection.py --subject TT015 --response R`).
3. Start `script_TickToz_Eva_new_GUI.m` in MATLAB and type the **same subject ID**. Check that `SIMULATION_MODE` is `false` for a real recording.
4. The script stops itself at the end of Wake 2 (can be modified using `--stop-after x`where x is the number of the last session that should be recorded).

Until Nap 1 ends, a press on any channel only restarts MATLAB's no-response timer. After that, the two selected channels send Responses and Resets. Everything is saved per subject (see the file tree above); the detections received by MATLAB are in `auto_detections/`. More details (options, flag files, latency, outputs) in `penguin_detection.md`.


## Troubleshooting

Here are the errors that happened during the two dry-runs and how they were solved, but they might happen again if you use another computer:

| Errors | What to do |
|---|---|
| `Python was not found`| Use the whole path to the python.exe file as written above |
| `unexpected token` when running `"C:\...\python.exe" --version` | VsCode's PowerShell needs `&`before a quoted patch |
| `ModuleNotFound` | The environment might not have all the requirements, you can use `& "C:\path\to\python.exe" -m pip install x` where x is the name of the missing package(s) |
| `Access denied: 'C:\Users\MATLAB.PSL5216024'` | Modify the path to matlab in the script file and in the live detection code |
| `RDA not available ...` (or a similar error mentioning RDA) | Check that RDA is enabled in the Recorder window (you might have to stop the recording to access the settings) |