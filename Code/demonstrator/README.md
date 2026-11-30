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

## 3. Run
From this folder: `python app.py`, then open http://127.0.0.1:8050

- Drag on a plot to zoom in time; drag an axis to pan it; double-click to reset.
- Untick "Link the time axes" to give each plot its own time scale. The sliders set the plot heights.
- Microstates show coverage in a 2 s window; zoom to 1 min or less to see the raw labels.

## Colours
State numbers are arbitrary, so runs of the same method are coloured by one-to-one matching to a reference run:
time overlap for the HMM (over the shared subjects), absolute template correlation for microstates.
A match is the best available pairing, not proof that two states are equivalent: check the score under the plot.
If an HMM run shares no time points with the reference (e.g. another nap), its colours carry no correspondence.

## Data
`data/` holds participant results. It is listed in `.gitignore`; check before sharing it.
