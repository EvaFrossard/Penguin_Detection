"""Parameter grid search of the offline press detector against the manual scoring (see parameter_grid_search.ipynb).

For every combination of parameters, the detector runs on the Response and Reset channel of every subject (the channels
of Subjects.csv). The automatic events (confirmed presses, those closer than MERGE_GAP_S merged) are paired with the
manual events exactly as in scoring_comparison.ipynb: same event type, onsets less than `tol_s` apart, one-to-one, and
only the sessions of the comparison counted. Per event type, the pairs are the true positives (TP), the automatic events
without partner the false positives (FP) and the manual events without partner the false negatives (FN). There are no
true negatives (a non-event is not counted).

evaluate_live repeats the comparison for the live pipeline: all five force channels are detected and, as in
live_detection.py, only the channel of each hand selected at the end of Nap 1 (helpers_detection.select_channels) is kept.

The detector is helpers_detection._step_detector over whole arrays. With numba installed it is compiled (a few
hundredths of a second per channel instead of about 12 s); without it the reference detect_presses is used, which gives
the same presses, only much slower. check_fast_detector verifies that on real data.
"""
import itertools
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from helpers_detection import (FORCE_CHANNELS, detect_presses, hand_of, load_channel, load_events,
                               load_exclusion_intervals, load_session_starts, real_session_windows, rolling_baseline,
                               select_channels)

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

EVENTS = ("Response", "Reset")
MERGE_GAP_S = 5.0  # presses closer than this are one event, as in {subject}_events_auto.csv


########################################################################################################################
# DETECTOR
########################################################################################################################

def _press_kernel(t, x, med, sigma, sess, excluded, k_high, k_low, min_dur, max_dur, refractory, floor_max, floor_min,
                  quiet_s, decay_rate, rise_frac, rise_alpha, out):
    """helpers_detection._step_detector applied to whole arrays (same operations, same order). Each press found is
    written in a row of `out`: onset, offset, peak, rejected (1.0 = too long). Returns the number of presses, or -1 if
    `out` is too small."""
    n = len(x)
    state = 0  # 0 REST, 1 CANDIDATE, 2 ACTIVE, 3 REFRACTORY
    onset_t = 0.0
    peak = 0.0
    refractory_until = -np.inf
    floor = floor_max
    last_signal_t = t[0]
    last_decay_t = t[0]
    prev_sess = sess[0]
    k = 0
    for i in range(n):
        t_i = t[i]
        x_i = x[i]
        med_i = med[i]
        if sess[i] != prev_sess:  # new session -> reset the floor
            prev_sess = sess[i]
            floor = floor_max
            last_signal_t = t_i
            last_decay_t = t_i
        if t_i - max(last_signal_t, last_decay_t) >= quiet_s:  # no confirmed press for quiet_s seconds -> decay
            floor = max(med_i + floor_min, floor * decay_rate)
            last_decay_t = t_i
        if excluded[i]:  # inside a probe or an inter-session gap
            state = 0
            continue
        hi = min(max(med_i + k_high * sigma[i], med_i + floor), med_i + 400.0)
        lo = min(med_i + k_low * sigma[i], med_i + 100.0)
        if hi != hi:
            continue
        if state == 0:
            if t_i >= refractory_until and x_i >= hi:
                state = 1
                onset_t = t_i
                peak = x_i
        elif state == 1:
            peak = max(peak, x_i)
            if x_i < lo:
                state = 0
            elif t_i - onset_t >= min_dur:
                state = 2
        elif state == 2:
            peak = max(peak, x_i)
            too_long = (t_i - onset_t) > max_dur
            if x_i < lo or too_long:
                if k >= out.shape[0]:
                    return -1
                out[k, 0] = onset_t
                out[k, 1] = t_i
                out[k, 2] = peak
                out[k, 3] = 1.0 if too_long else 0.0
                k += 1
                if not too_long:  # confirmed press -> the floor rises toward rise_frac * peak
                    floor = min(max(rise_alpha * floor + (1 - rise_alpha) * (rise_frac * peak), floor_min), floor_max)
                    last_signal_t = t_i
                state = 3
                refractory_until = t_i + refractory
        else:
            if t_i >= refractory_until:
                state = 0
    return k


_kernel = njit(cache=True)(_press_kernel) if HAS_NUMBA else None


def prepare_channel(vhdr_path, channel, baseline_window_s):
    """Everything the detector needs from one channel that does not depend on its parameters."""
    t, x, fs = load_channel(Path(vhdr_path), channel)
    starts = load_session_starts(Path(vhdr_path), fs)
    intervals = load_exclusion_intervals(Path(vhdr_path), fs)
    med, sigma = rolling_baseline(x, fs, baseline_window_s, t=t, session_starts=starts)
    excluded = np.zeros(len(t), dtype=bool)
    for a, b in intervals:
        ia, ib = np.searchsorted(t, [a, b])
        excluded[ia:ib] = True
    return {"t": t, "x": x, "med": med, "sigma": sigma, "starts": starts, "intervals": intervals,
            "sess": np.searchsorted(starts, t, side="right"), "excluded": excluded}


def detect(sig, p, fast=True):
    """Presses of a prepared channel for the parameters `p` (a dict with the names of DetectorParams): array with one
    row per press: onset, offset, peak, rejected."""
    if fast and HAS_NUMBA:
        out = np.empty((4096, 4))
        while True:
            n = _kernel(sig["t"], sig["x"], sig["med"], sig["sigma"], sig["sess"], sig["excluded"], p["k_high"],
                        p["k_low"], p["min_duration_s"], p["max_duration_s"], p["refractory_s"], p["floor_max"],
                        p["floor_min"], p["quiet_s"], p["decay_rate"], p["rise_frac"], p["rise_alpha"], out)
            if n >= 0:
                return out[:n].copy()
            out = np.empty((out.shape[0] * 4, 4))
    presses, _ = detect_presses(sig["t"], sig["x"], sig["med"], sig["sigma"], session_starts=sig["starts"],
                                exclusion_intervals=sig["intervals"], **p)
    return np.array([(q["onset_t"], q["offset_t"], q["peak_amp"], q["rejected"]) for q in presses],
                    dtype=float).reshape(-1, 4)


def check_fast_detector(vhdr_path, channel, p, baseline_window_s):
    """True if the compiled detector finds exactly the same presses as the reference detect_presses on this channel."""
    sig = prepare_channel(vhdr_path, channel, baseline_window_s)
    reference, fast = detect(sig, p, fast=False), detect(sig, p, fast=True)
    return bool(np.array_equal(reference, fast)), len(reference)


########################################################################################################################
# COMPARISON WITH THE MANUAL SCORING (same rules as scoring_comparison.ipynb)
########################################################################################################################

def match_onsets(t_manual, t_auto, tol):
    """One-to-one pairing of two onset arrays that minimises the total onset difference, within tol."""
    if len(t_manual) == 0 or len(t_auto) == 0:
        return np.empty(0, int), np.empty(0, int)
    cost = np.abs(t_manual[:, None] - t_auto[None, :])
    cost[cost > tol] = 1e6  # forbidden pairs
    i, j = linear_sum_assignment(cost)
    keep = cost[i, j] <= tol
    return i[keep], j[keep]


def _session_number(label):
    """'pre-session' -> 0, 'Session 3' -> 3."""
    if label == "pre-session":
        return 0
    m = re.fullmatch(r"Session (\d+)", str(label))
    return int(m.group(1)) if m else 99


def load_manual_events(data_dir, subject, event):
    """Onsets and session numbers of the manually scored events of one type (the scored channel, not its mirrors)."""
    df = pd.read_csv(Path(data_dir) / "Scoring_Pingouin" / f"{subject}_Phi_events.csv")
    df = df[(df.source == "manual") & ~df.is_mirror & (df.event == event)].sort_values("onset_s")
    return df.onset_s.to_numpy(), df.session.map(_session_number).to_numpy()


def auto_events(presses, starts):
    """Onsets (rounded as in {subject}_events_auto.csv) and session numbers of the automatic events: the confirmed
    presses, those less than MERGE_GAP_S after the previous one merged into it."""
    onsets = np.sort(presses[presses[:, 3] == 0, 0])
    if len(onsets):
        onsets = np.round(onsets[np.r_[True, np.diff(onsets) > MERGE_GAP_S]], 4)
    return onsets, np.searchsorted(starts, onsets, side="right")


def count_matches(manual_on, manual_sess, auto_on, auto_sess, tol_s, min_session):
    """(TP, FP, FN) of the events in the sessions >= min_session. A pair belongs to the session of its manual event."""
    i, j = match_onsets(manual_on, auto_on, tol_s)
    matched_m = np.zeros(len(manual_on), bool)
    matched_a = np.zeros(len(auto_on), bool)
    matched_m[i], matched_a[j] = True, True
    keep_m, keep_a = manual_sess >= min_session, auto_sess >= min_session
    return int(keep_m[matched_m].sum()), int(keep_a[~matched_a].sum()), int(keep_m[~matched_m].sum())


def metrics(tp, fp, fn):
    """Metrics from the counts. There are no true negatives, so the accuracy is TP / (TP + FP + FN)."""
    nan = float("nan")
    return {"accuracy": tp / (tp + fp + fn) if tp + fp + fn else nan,
            "recall": tp / (tp + fn) if tp + fn else nan,
            "precision": tp / (tp + fp) if tp + fp else nan,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else nan,
            "tp": tp, "fp": fp, "fn": fn}


########################################################################################################################
# GRID SEARCH
########################################################################################################################

def _evaluate_channel(task):
    """All the parameter sets on one channel (one subject, one event type). Returns (event, counts[n_sets, 3])."""
    sig = prepare_channel(task["vhdr"], task["channel"], task["baseline_window_s"])
    manual_on, manual_sess = load_manual_events(task["data_dir"], task["subject"], task["event"])
    counts = np.zeros((len(task["param_sets"]), 3), dtype=int)
    for n, p in enumerate(task["param_sets"]):
        presses = detect(sig, p, fast=task["fast"])
        auto_on, auto_sess = auto_events(presses, sig["starts"])
        counts[n] = count_matches(manual_on, manual_sess, auto_on, auto_sess, task["tol_s"], task["min_session"])
    return task["subject"], task["event"], counts


def run_grid(param_grid, base_params, data_dir, baseline_window_s=600.0, reset_floor_min_offset=100.0, tol_s=1.0,
             exclude_session_1_2=True, fast=True, n_workers=None):
    """Runs the detector for every combination of `param_grid` ({parameter: values}); the other parameters come from
    `base_params`. The Reset channel uses floor_min + reset_floor_min_offset (as in detection.ipynb and
    live_detection.py). Returns a DataFrame with one row per parameter set and event type: the parameters, then
    accuracy, recall, precision, f1, tp, fp, fn (pooled over the subjects of Subjects.csv)."""
    names = list(param_grid)
    param_sets = [{**base_params, **dict(zip(names, values))} for values in itertools.product(*param_grid.values())]
    data_dir = Path(data_dir)
    subjects = pd.read_csv(data_dir / "Scoring_Pingouin" / "Subjects.csv")

    tasks = []
    for row in subjects.itertuples():
        if not (data_dir / "Scoring_Pingouin" / f"{row.Subject}_Phi_events.csv").exists():
            continue
        for event, channel in (("Response", row.Response), ("Reset", row.Reset)):
            offset = reset_floor_min_offset if event == "Reset" else 0.0
            tasks.append({"subject": row.Subject, "event": event, "channel": channel,
                          "vhdr": data_dir / row.Subject / f"{row.Subject}.vhdr", "data_dir": data_dir,
                          "baseline_window_s": baseline_window_s, "tol_s": tol_s, "fast": fast,
                          "min_session": 3 if exclude_session_1_2 else 1,
                          "param_sets": [{**p, "floor_min": p["floor_min"] + offset} for p in param_sets]})
    print(f"{len(param_sets)} parameter sets x {len(tasks)} channels"
          + ("" if fast and HAS_NUMBA else "  (numba not used: this is slow)"))

    totals = {event: np.zeros((len(param_sets), 3), dtype=int) for event in EVENTS}
    with ProcessPoolExecutor(max_workers=n_workers or min(len(tasks), os.cpu_count() or 1)) as pool:
        futures = [pool.submit(_evaluate_channel, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            subject, event, counts = future.result()
            totals[event] += counts
            print(f"  {done}/{len(tasks)} channels done ({subject} {event})")

    rows = [{**{name: p[name] for name in names}, "event": event, **metrics(*map(int, totals[event][n]))}
            for event in EVENTS for n, p in enumerate(param_sets)]
    return pd.DataFrame(rows)


########################################################################################################################
# LIVE PIPELINE (channel selection)
########################################################################################################################

def _groups(presses, gap_s=MERGE_GAP_S):
    """(onset, peak) of every group of confirmed presses less than gap_s apart: helpers_detection.merged_presses for the
    arrays of detect()."""
    groups, prev = [], None
    for onset, _, peak, rejected in presses[np.argsort(presses[:, 0], kind="stable")]:
        if rejected:
            continue
        if prev is None or onset - prev > gap_s:
            groups.append((onset, peak))
        else:
            groups[-1] = (groups[-1][0], max(groups[-1][1], peak))
        prev = onset
    return groups


def _evaluate_subject_live(task):
    """One subject: the five force channels detected with the parameters of their hand, the channels selected as live,
    and the counts of the selected channels and of the channels of Subjects.csv. Returns a list of dicts, one per mode
    ('live' / 'offline') and event type."""
    vhdr = task["vhdr"]
    response_hand = hand_of(task["response"])
    presses, sig = {}, None
    for channel in FORCE_CHANNELS:
        sig = prepare_channel(vhdr, channel, task["baseline_window_s"])
        event = "Response" if hand_of(channel) == response_hand else "Reset"
        presses[channel] = detect(sig, task["params"][event], fast=task["fast"])
    _, _, fs = load_channel(vhdr, FORCE_CHANNELS[0])
    windows = real_session_windows(load_events(vhdr, fs))
    selected, counts = select_channels({ch: _groups(p) for ch, p in presses.items()}, windows)

    rows = []
    for event in EVENTS:
        manual_on, manual_sess = load_manual_events(task["data_dir"], task["subject"], event)
        by_hand = {"live": next(ch for ch in selected.values() if (hand_of(ch) == response_hand) == (event == "Response")),
                   "offline": task["response"] if event == "Response" else task["reset"]}
        for mode, channel in by_hand.items():
            auto_on, auto_sess = auto_events(presses[channel], sig["starts"])
            tp, fp, fn = count_matches(manual_on, manual_sess, auto_on, auto_sess, task["tol_s"], task["min_session"])
            rows.append({"subject": task["subject"], "event": event, "mode": mode, "channel": channel,
                         "presses Wake1+Nap1": counts[channel], "tp": tp, "fp": fp, "fn": fn})
    return rows


def evaluate_live(params, data_dir, baseline_window_s=600.0, reset_floor_min_offset=100.0, tol_s=1.0,
                  exclude_session_1_2=True, exclude_subjects=(), fast=True, n_workers=None):
    """Compares the live pipeline (channels selected at the end of Nap 1) with the channels of Subjects.csv, for one
    parameter set per event type: `params` = {'Response': {...}, 'Reset': {...}} (all the parameters of DetectorParams;
    the Reset floor_min is raised by reset_floor_min_offset, as in run_grid). A channel is detected with the parameters of
    the event type of its hand (the Response hand is the hand of the Response channel in Subjects.csv).
    Returns a DataFrame with one row per subject, event type and mode ('live' = selected channel, 'offline' = channel of
    Subjects.csv): channel, its number of presses in Wake1 + Nap1, tp, fp, fn."""
    data_dir = Path(data_dir)
    params = {"Response": dict(params["Response"]),
              "Reset": {**params["Reset"], "floor_min": params["Reset"]["floor_min"] + reset_floor_min_offset}}
    subjects = pd.read_csv(data_dir / "Scoring_Pingouin" / "Subjects.csv")
    tasks = [{"subject": row.Subject, "response": row.Response, "reset": row.Reset, "params": params,
              "vhdr": data_dir / row.Subject / f"{row.Subject}.vhdr", "data_dir": data_dir,
              "baseline_window_s": baseline_window_s, "tol_s": tol_s, "fast": fast,
              "min_session": 3 if exclude_session_1_2 else 1}
             for row in subjects.itertuples()
             if row.Subject not in exclude_subjects
             and (data_dir / "Scoring_Pingouin" / f"{row.Subject}_Phi_events.csv").exists()]
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers or min(len(tasks), os.cpu_count() or 1)) as pool:
        for future in as_completed([pool.submit(_evaluate_subject_live, task) for task in tasks]):
            rows += future.result()
    return pd.DataFrame(rows).sort_values(["event", "mode", "subject"]).reset_index(drop=True)
