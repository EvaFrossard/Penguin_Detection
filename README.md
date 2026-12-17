# Ilo

Analysis code for Ilo's dataset: EEG preprocessing, hidden-state models (GLHMM) and microstates of the nap recordings, the brain states in the seconds before the participants' presses, and real-time detection of those presses.

## Layout
```text
Code/
  preprocessing.ipynb            # EEG preprocessing (notch, band-pass, ICA, bad channels and spans), see helpers/preprocessing.py
  preprocessing_comparison.ipynb # same HMM with baseline / ocular ICA / autoreject / rare-state preprocessing
  hmm_physiological.ipynb        # GLHMM on physiological features of Nap 2
  ghmm_full_EEG.ipynb            # GLHMM on the full EEG
  choose_K.ipynb                 # choice of the number of states
  brain_microstates.ipynb        # microstate segmentation of the same windows (NeuroKit2)
  GAMM.ipynb                     # GAMM of the inter-response times (IRT)
  helpers/                       # preprocessing and GLHMM utilities
  state_occupancy/               # state occupancy before Resets and Responses (Nap 1)
  Live_detection/                # offline and live detection of the "penguin" force-sensor presses
  demonstrator/                  # Dash app showing hypnogram, HMM states and microstates
Data/, Outputs/                  # not tracked (see .gitignore)
```

## More detail
- Press detection: [Code/Live_detection/penguin_detection.md](Code/Live_detection/penguin_detection.md) This folder contains all the code necessary to run off- or online press detection.
- Demonstrator (install, export, run): [Code/demonstrator/README.md](Code/demonstrator/README.md) The demonstrator can be run to explore the data with an interface and see some of the results of the HMM analysis.

## Data
The recordings (`Data/`) and the results (`Outputs/`) are not in the repository. The notebooks expect them at those paths.
