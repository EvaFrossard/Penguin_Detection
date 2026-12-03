from pathlib import Path
import pandas as pd
from helpers_detection import (DetectorParams, FORCE_CHANNELS, detect_channel, label_sessions,
                               load_channel, load_exclusion_intervals, load_session_starts, merge_close_events)

########################################################################################################################
# PARAMETERS -- edit these for each subject
########################################################################################################################

DATA_ROOT = Path(r"C:\Users\eva\Documents\Master\ICM\Ilo\Data") 
SUBJECT = "TT012"

RESPONSE_CHANNEL = "Left Index+Middle"  # one of: Left Thumb, Left Index+Middle, Left Ring+Pinky, Right Thumb, Right Ring+Pinky
RESET_CHANNEL = "Right Thumb"  # one of: Left Thumb, Left Index+Middle, Left Ring+Pinky, Right Thumb, Right Ring+Pinky

BASELINE_WINDOW_S = 600.0  # trailing window (s) for the rolling baseline
MERGE_GAP_S = 5.0 # presses whose onset is less than this many seconds apart are merged into one event

# Grid-search optimum, "best accuracy" (parameter_grid_search.ipynb).
RESPONSE_PARAMS = DetectorParams(k_high=21.0, k_low=3.0, min_duration_s=0.10, max_duration_s=3.5, refractory_s=0,
                                 floor_max=100.0, floor_min=10.0, quiet_s=60.0, decay_rate=0.9,
                                 rise_frac=0.5, rise_alpha=0.7)
RESET_PARAMS = DetectorParams(k_high=28.0, k_low=3.0, min_duration_s=0.10, max_duration_s=2.5, refractory_s=0,
                              floor_max=100.0, floor_min=110.0, quiet_s=60.0, decay_rate=0.9,
                              rise_frac=0.5, rise_alpha=0.7)

########################################################################################################################
# RUN
########################################################################################################################

def main():
    # Safety checks
    if RESPONSE_CHANNEL not in FORCE_CHANNELS or RESET_CHANNEL not in FORCE_CHANNELS:
        raise ValueError(f"RESPONSE_CHANNEL and RESET_CHANNEL must each be one of {FORCE_CHANNELS}, "
                         f"got {RESPONSE_CHANNEL!r} and {RESET_CHANNEL!r}")
    if RESPONSE_CHANNEL == RESET_CHANNEL:
        raise ValueError("RESPONSE_CHANNEL and RESET_CHANNEL must be two different channels")

    # Load data and detect events
    vhdr_path = DATA_ROOT / SUBJECT / f"{SUBJECT}.vhdr"
    _, _, fs = load_channel(vhdr_path, RESPONSE_CHANNEL)
    session_starts = load_session_starts(vhdr_path, fs)
    exclusion_intervals = load_exclusion_intervals(vhdr_path, fs)
    print(f"{SUBJECT}: {len(session_starts)} session start(s), {len(exclusion_intervals)} exclusion window(s) "
          f"(probes + inter-session gaps)")

    channels = {"Response": (RESPONSE_CHANNEL, RESPONSE_PARAMS), "Reset": (RESET_CHANNEL, RESET_PARAMS)}

    auto_parts, merged_parts = [], []
    # Detect events for each channel and merge them into a single dataframe
    for event, (channel, params) in channels.items():
        presses = detect_channel(vhdr_path, channel, params, BASELINE_WINDOW_S,
                                 session_starts=session_starts, exclusion_intervals=exclusion_intervals)
        n_ok = sum(not p["rejected"] for p in presses)
        print(f"  {event:<8} ({channel:<20}): {len(presses)} candidate(s) -> {n_ok} confirmed")

        ch_df = pd.DataFrame([{"channel": channel, "onset_absolute": p["onset_t"], "offset_absolute": p["offset_t"],
                               "peak_amp": p["peak_amp"], "rejected": p["rejected"]} for p in presses])
        auto_parts.append(ch_df)

        confirmed = ch_df[~ch_df["rejected"]] if not ch_df.empty else ch_df
        merged = merge_close_events(confirmed, gap_s=MERGE_GAP_S)
        merged["event"] = event
        merged_parts.append(merged)

    # Save results
    out_dir = DATA_ROOT / "Scoring_Pingouin"
    out_dir.mkdir(exist_ok=True)

    auto_df = pd.concat(auto_parts, ignore_index=True).sort_values("onset_absolute").reset_index(drop=True)
    auto_path = out_dir / f"{SUBJECT}_auto_presses.csv"
    auto_df.to_csv(auto_path, index=False)
    print(f"\n{len(auto_df)} candidate(s), both channels -> {auto_path}")

    events_df = pd.concat(merged_parts, ignore_index=True).sort_values("onset_absolute").reset_index(drop=True)
    events_df["subject"] = SUBJECT
    events_df["session"] = label_sessions(events_df["onset_absolute"], session_starts)
    n_before = len(events_df)
    events_df = events_df[events_df["session"] != "pre-session"].reset_index(drop=True)
    events_df["onset_s"] = events_df["onset_absolute"].round(4)
    events_df["offset_s"] = events_df["offset_absolute"].round(4)
    events_df["duration_s"] = (events_df["offset_s"] - events_df["onset_s"]).round(4)
    events_df = events_df[["subject", "session", "event", "channel", "onset_s", "offset_s", "duration_s"]]

    events_path = out_dir / f"{SUBJECT}_events_auto.csv"
    events_df.to_csv(events_path, index=False)
    print(f"{len(events_df)} event(s) ({n_before - len(events_df)} pre-session event(s) already removed) "
          f"-> {events_path}")


if __name__ == "__main__":
    main()