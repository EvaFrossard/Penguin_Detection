"""Live squeeze detection for the TickToz experiment.

Reads the force channels from BrainVision Recorder over RDA, runs the same detector as detection.ipynb one sample at
a time, and signals every detected press to script_TickToz.m by incrementing a counter in a flag file:
    <flag-dir>/resp_flag.txt   (Response channel)
    <flag-dir>/reset_flag.txt  (Reset channel)
MATLAB polls these files and treats each increment as a button press. Every press (and every trigger marker) is also
written to timestamped CSV logs in <log-dir>, independent of what MATLAB does with it.

Matching the offline analysis (detection.ipynb, "Create csv" section):
  - baseline: 10 min trailing median / MAD, restarted at every session start (S1)      -> online_baseline.py
  - detector: helpers_detection._step_detector, the exact code detect_presses runs     -> same parameters below
  - exclusions: probes, pauses and inter-session gaps, built live from the trigger markers with the same rules as
    load_exclusion_intervals
  - presses whose onset is < MERGE_GAP_S after the previous confirmed press on the same channel are merged into it
    (merge_close_events): they are logged but do not bump the flag again
Results are identical to the offline ones on the same samples, from the first session start after this script is
connected. Start it before the first session starts (e.g. before the calibration triggers).

Channel selection: the script is told which hand gives the Response (--response); the other hand gives the Reset. Until
Nap 1 ends, all five force channels are detected but nothing is sent to MATLAB. When Nap 1 ends (the 3rd session
lasting at least a minute: test, Wake1, Nap1), the channel of each hand with the most presses in Wake1 + Nap1 is kept
(helpers_detection.select_channels). From then on only those two channels are detected, and each of their presses
increments the flag file. Only the presses of the selected channels are saved to live_presses_*.csv; the presses of all
channels before the selection are kept in live_presses_preselection_*.csv, and the counts in live_selection_*.csv.
If the script is restarted after Nap 1, or Recorder is restarted before it ends, the selection is lost: pin the
channels with --resp-channel / --reset-channel (flags active from the start, no selection).

Before the channel selection (test, Wake1, Nap1), a press on ANY of the five channels also increments
<flag-dir>/sub<ID>/activity_flag.txt: MATLAB only restarts its no-response timer on it (no Response/Reset, no streak,
no trigger 10/11). From the selection on, only the Response / Reset flags are used.

The script stops by itself when the 5th real session (test, Wake1, Nap1, Nap2, Wake2) ends, i.e. at the end of Wake 2
(--stop-after N changes the session, 0 never stops). The logs are closed first.

Everything is saved per subject: <flag-dir>/sub<ID>/ holds the flag files and logs/, and every file name contains
sub<ID>. The subject ID must be the one typed in MATLAB (MATLAB reads <main_path>/live_detect/sub<ID>/...).

Usage (on the recording PC, with RDA enabled in Recorder):
    python live_detection.py --subject TT015 --response R
    python live_detection.py --subject TT015 --resp-channel "Left Thumb" --reset-channel "Right Thumb"
"""
import argparse
import csv
import os
import re
import time
from datetime import datetime
from pathlib import Path

from helpers_detection import (DetectorParams, DetectorState, _step_detector, PROBE_START_CODES, PROBE_END_CODE,
                               SESSION_START_CODE, SESSION_END_CODE, FORCE_CHANNELS, SELECT_AFTER_SESSION,
                               RealSessions, hand_of, select_channels)
from online_baseline import RollingBaseline
from rda_client import RDAClient, StartInfo, DataBlock, RDA_PORT_32BIT

########################################################################################################################
# PARAMETERS 
########################################################################################################################

BASELINE_WINDOW_S = 600.0
SESSION_START_MIN_GAP_S = 5.0 # load_session_starts(min_gap_s): repeated S1 closer than this are one session start
MERGE_GAP_S = 5.0 # merge_close_events(gap_s) used for {SUBJECT}_events_auto.csv

# Grid-search optimum, "best accuracy" (parameter_grid_search.ipynb). Response and Reset no longer share k_high /
# max_duration_s, so Reset is built independently rather than via replace(RESPONSE_PARAMS, floor_min=+100).
# floor_min/quiet_s/decay_rate/rise_frac/rise_alpha were not swept by the grid, kept at their previous values.
RESPONSE_PARAMS = DetectorParams(k_high=21.0, k_low=3.0, min_duration_s=0.10, max_duration_s=3.5, refractory_s=0,
                                 floor_max=100.0, floor_min=10.0, quiet_s=60.0, decay_rate=0.9,
                                 rise_frac=0.5, rise_alpha=0.7)
RESET_PARAMS = DetectorParams(k_high=28.0, k_low=3.0, min_duration_s=0.10, max_duration_s=2.5, refractory_s=0,
                              floor_max=100.0, floor_min=110.0, quiet_s=60.0, decay_rate=0.9,
                              rise_frac=0.5, rise_alpha=0.7)

DEFAULT_STOP_AFTER = 5  # real sessions (>= 60 s) counted from the start of this run: test, Wake1, Nap1, Nap2, Wake2 -> stop

DEFAULT_FLAG_DIR = Path(r"C:\Users\MATLAB.PSL5216024\Documents\TickToz_IloSara\live_detect")  # main_path in MATLAB


########################################################################################################################
# BUILDING BLOCKS
########################################################################################################################

class SessionTracker:
    """Live version of load_session_starts + load_exclusion_intervals: follows the trigger markers and says, for
    each sample, whether a new session starts there and whether detection is suppressed.

    Differences from the offline intervals (they cannot matter inside a session): after the last session-end marker,
    detection stays off until the next S1 (offline, a gap that never closes is not excluded), and a probe that is
    abandoned by a session start/end is excluded until then (offline it is dropped entirely -- this only happens in
    the calibration burst, which lies inside a session gap anyway)."""

    def __init__(self):
        self.open_probe = False
        self.open_gap = False
        self.last_start_t = None
        self.session = 0
        self.real_sessions = RealSessions(min_gap_s=SESSION_START_MIN_GAP_S)  # sessions of at least a minute
        self.ended_real = None  # number of the real session the last marker ended, if any

    @property
    def excluded(self):
        return self.open_probe or self.open_gap

    def on_marker(self, code, t):
        """Returns True if this marker starts a new session (baseline and floor must be reset)."""
        self.ended_real = self.real_sessions.on_marker(code, t)
        if code == SESSION_END_CODE:
            self.open_probe = False
            self.open_gap = True
        elif code == SESSION_START_CODE:
            self.open_gap = False
            self.open_probe = False
            if self.last_start_t is None or t - self.last_start_t >= SESSION_START_MIN_GAP_S:
                self.last_start_t = t
                self.session += 1
                return True
        elif code in PROBE_START_CODES:
            self.open_probe = True
        elif code in PROBE_END_CODE:
            self.open_probe = False
        return False

    @property
    def label(self):
        return f"Session {self.session}" if self.session else "pre-session"  # same labels as label_sessions


class ChannelDetector:
    def __init__(self, event, channel, params, fs, t0):
        self.event, self.channel, self.params = event, channel, params
        self.baseline = RollingBaseline(fs, BASELINE_WINDOW_S)
        self.state = DetectorState(params, t0)
        self.last_confirmed_onset = None

    def step(self, t, x, new_session, excluded):
        if new_session:
            self.baseline.reset()
        med, sigma = self.baseline.update(x)
        _, press = _step_detector(self.state, t, x, med, sigma, self.params,
                                  new_session=new_session, excluded=excluded)
        return press


class ChannelSelection:
    """Which channels are scored. `selected` ({hand: channel}) is None until Nap 1 ends, or from the start when the
    channels are pinned. Before that, every press is only counted (`groups`, for select_channels) and kept in `pending`
    until we know whether its channel is kept."""

    def __init__(self, response_hand, pinned=None):
        self.response_hand = response_hand
        self.selected = pinned
        self.groups = {}      # channel -> [onset, peak] of each group of merged presses (as merged_presses)
        self.pending = {}     # channel -> press rows not saved yet

    def event_of(self, channel):
        return "Response" if hand_of(channel) == self.response_hand else "Reset"

    def start(self, candidates):
        """(Re)start of the stream: counts restart from zero, as the session numbering does."""
        self.groups = {ch: [] for ch in candidates}
        self.pending = {ch: [] for ch in candidates}


class FlagCounter:
    """Monotonic press counter shared with MATLAB through a one-line text file. Continues from the value already in
    the file (MATLAB only reacts to increases). Written atomically; retried if MATLAB is reading it at that moment."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.count = int(float(self.path.read_text().strip() or 0))
        except (OSError, ValueError):
            self.count = 0
        self.pending = True
        self.flush()

    def bump(self):
        self.count += 1
        self.pending = True
        self.flush()

    def flush(self):
        if not self.pending:
            return
        tmp = self.path.with_suffix(".tmp")
        try:
            tmp.write_text(f"{self.count}\n")
            for _ in range(20):
                try:
                    os.replace(tmp, self.path)
                    self.pending = False
                    return
                except PermissionError:  # MATLAB has the file open for reading
                    time.sleep(0.005)
        except OSError as e:
            print(f"  ! could not write {self.path.name}: {e}")
        # still pending: retried on the next data block


class CsvLog:
    def __init__(self, path: Path, columns):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=columns)
        self.w.writeheader()
        self.f.flush()

    def write(self, row):
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()


PRESS_COLUMNS = ["wall_time", "stream_t", "session", "event", "channel", "onset_s", "offset_s", "duration_s",
                 "peak_amp", "rejected", "merged", "flag_count"]
MARKER_COLUMNS = ["wall_time", "stream_t", "code", "type", "description", "session", "excluded_after"]
SELECTION_COLUMNS = ["wall_time", "stream_t", "hand", "channel", "event", "n_presses", "selected"]


########################################################################################################################
# MAIN LOOP
########################################################################################################################

class SessionLimitReached(Exception):
    """The last real session we were asked to follow has ended."""


def run(host, port, selection, subject, flag_root, log_root=None, stop_after=DEFAULT_STOP_AFTER):
    tag = f"sub{subject}"  # same naming as MATLAB's subFolder
    flag_dir = flag_root / tag
    log_dir = (log_root / tag) if log_root else flag_dir / "logs"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logs = {"press": CsvLog(log_dir / f"live_presses_{tag}_{stamp}.csv", PRESS_COLUMNS),
            "marker": CsvLog(log_dir / f"live_markers_{tag}_{stamp}.csv", MARKER_COLUMNS)}
    if selection.selected is None:  # pinned channels need neither
        logs["pre"] = CsvLog(log_dir / f"live_presses_preselection_{tag}_{stamp}.csv", PRESS_COLUMNS)
        logs["selection"] = CsvLog(log_dir / f"live_selection_{tag}_{stamp}.csv", SELECTION_COLUMNS)
    flags = {"Response": FlagCounter(flag_dir / "resp_flag.txt"),
             "Reset": FlagCounter(flag_dir / "reset_flag.txt"),
             "Activity": FlagCounter(flag_dir / "activity_flag.txt")}  # any-channel press before the selection
    print(f"Subject {subject}")
    print("Logs  -> " + "\n         ".join(log.f.name for log in logs.values()))
    print(f"Flags -> {flag_dir} (resp={flags['Response'].count}, reset={flags['Reset'].count}, "
          f"activity={flags['Activity'].count})")

    try:
        while True:
            try:
                with RDAClient(host, port) as client:
                    print(f"Connected to RDA at {host}:{port}, waiting for START...")
                    _stream(client, selection, flags, logs, stop_after)
            except (ConnectionError, OSError) as e:
                print(f"[{datetime.now():%H:%M:%S}] RDA not available ({e}). Retrying in 2 s...")
                time.sleep(2)
    except SessionLimitReached:
        print(f"[{datetime.now():%H:%M:%S}] Real session {stop_after} (Wake 2 by default) has ended: detection "
              f"stopped, logs saved.")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        for log in logs.values():
            log.close()


def _stream(client, selection, flags, logs, stop_after=DEFAULT_STOP_AFTER):
    detectors, tracker, fs = [], None, None
    col_idx = {}
    n_samples, last_block = 0, None

    for msg in client.messages():
        if isinstance(msg, StartInfo):
            if selection.selected:  # pinned, or already chosen before a Recorder restart
                wanted = list(selection.selected.values())
                missing = [ch for ch in wanted if ch not in msg.channel_names]
                if missing:
                    raise SystemExit(f"Channel(s) {missing} not in the RDA stream. Available: {msg.channel_names}")
            else:
                wanted = [ch for ch in FORCE_CHANNELS if ch in msg.channel_names]
                for hand in ("Left", "Right"):
                    if not any(hand_of(ch) == hand for ch in wanted):
                        raise SystemExit(f"No {hand} force channel in the RDA stream. Available: {msg.channel_names}")
                absent = [ch for ch in FORCE_CHANNELS if ch not in wanted]
                if absent:
                    print(f"  ! force channel(s) {absent} not in the RDA stream, they cannot be selected")
                selection.start(wanted)
            fs = msg.fs
            detectors = [ChannelDetector(selection.event_of(ch), ch,
                                         RESET_PARAMS if selection.event_of(ch) == "Reset" else RESPONSE_PARAMS,
                                         fs, 0.0) for ch in wanted]
            col_idx = {ch: msg.channel_names.index(ch) for ch in wanted}
            tracker = SessionTracker()
            n_samples, last_block = 0, None
            print(f"[{datetime.now():%H:%M:%S}] START: {len(msg.channel_names)} channels at {fs:g} Hz. "
                  + (f"Detecting {', '.join(f'{d.event}={d.channel}' for d in detectors)}" if selection.selected else
                     f"Detecting all {len(wanted)} force channels, nothing is sent to MATLAB until Nap 1 ends "
                     f"(Response hand: {selection.response_hand})"))
            continue

        if msg is None:
            print(f"[{datetime.now():%H:%M:%S}] STOP received from Recorder. Waiting for the next START...")
            detectors = []
            continue

        if not detectors:
            continue

        # Dropped blocks: keep the stream clock aligned with the recording
        if last_block is not None and msg.block != last_block + 1:
            lost = msg.block - last_block - 1
            n_samples += max(lost, 0) * len(msg.data)
            print(f"  ! {lost} RDA block(s) dropped (~{max(lost, 0) * len(msg.data) / fs:.2f} s of signal lost)")
        last_block = msg.block

        markers = sorted(msg.markers, key=lambda m: m.position)
        columns = {d.channel: msg.data[:, col_idx[d.channel]].tolist() for d in detectors}
        mk = 0
        for j in range(len(msg.data)):
            t = (n_samples + j) / fs
            new_session = False
            while mk < len(markers) and markers[mk].position <= j:
                m = markers[mk]
                mk += 1
                if m.code is None:
                    continue
                if tracker.on_marker(m.code, t):
                    new_session = True
                    print(f"[{datetime.now():%H:%M:%S}] === {tracker.label} starts (t={t:.1f}s) ===")
                logs["marker"].write({"wall_time": datetime.now().isoformat(timespec="milliseconds"),
                                      "stream_t": round(t, 4), "code": m.code, "type": m.type,
                                      "description": m.description, "session": tracker.label,
                                      "excluded_after": tracker.excluded})
                if selection.selected is None and tracker.ended_real == SELECT_AFTER_SESSION:
                    detectors = _select_channels(selection, detectors, tracker, t, logs)
                if stop_after and tracker.ended_real == stop_after:
                    raise SessionLimitReached

            for d in detectors:
                press = d.step(t, columns[d.channel][j], new_session, tracker.excluded)
                if d.state.discard is not None:
                    _on_discard(d, tracker)
                if press is not None:
                    _on_press(d, press, t, tracker, flags, logs, selection)

        n_samples += len(msg.data)
        for f in flags.values():
            f.flush()  # retry any write MATLAB blocked


def _select_channels(selection, detectors, tracker, t, logs):
    """Nap 1 just ended: keep, for each hand, the channel with the most presses in Wake1 + Nap1. Saves their press rows
    (so far kept back), and returns the detectors that go on running."""
    selection.selected, counts = select_channels(selection.groups, tracker.real_sessions.windows)
    keep = set(selection.selected.values())
    wall = datetime.now().isoformat(timespec="milliseconds")
    print(f"[{datetime.now():%H:%M:%S}] === Nap 1 ended (t={t:.1f}s): channel selection, presses in Wake1 + Nap1 ===")
    for ch in FORCE_CHANNELS:
        if ch in counts:
            print(f"    {ch:<18} {counts[ch]:>4}" + (f"   <- {selection.event_of(ch)}" if ch in keep else ""))
            logs["selection"].write({"wall_time": wall, "stream_t": round(t, 4), "hand": hand_of(ch),
                                     "channel": ch, "event": selection.event_of(ch), "n_presses": counts[ch],
                                     "selected": ch in keep})
    for ch in keep:
        if counts[ch] == 0:
            print(f"  ! no press at all on {hand_of(ch)} hand in Wake1 + Nap1: {ch} is the default, check the sensors")
    for row in sorted((r for ch in keep for r in selection.pending[ch]), key=lambda r: r["onset_s"]):
        logs["press"].write(row)
    selection.pending = {}
    return [d for d in detectors if d.channel in keep]


def _on_press(d, press, t, tracker, flags, logs, selection):
    selecting = selection.selected is None  # Nap 1 not over yet: count the press, but no flag and not saved yet
    merged = False
    if not press["rejected"]:
        merged = d.last_confirmed_onset is not None and press["onset_t"] - d.last_confirmed_onset <= MERGE_GAP_S
        d.last_confirmed_onset = press["onset_t"]
        if selecting:
            groups = selection.groups[d.channel]
            if merged:
                groups[-1][1] = max(groups[-1][1], press["peak_amp"])
            else:
                groups.append([press["onset_t"], press["peak_amp"]])
            flags["Activity"].bump()  # any channel: MATLAB only restarts its no-response timer
        elif not merged:
            flags[d.event].bump()

    row = {"wall_time": datetime.now().isoformat(timespec="milliseconds"), "stream_t": round(t, 4),
           "session": tracker.label, "event": d.event, "channel": d.channel,
           "onset_s": round(press["onset_t"], 4), "offset_s": round(press["offset_t"], 4),
           "duration_s": round(press["offset_t"] - press["onset_t"], 4),
           "peak_amp": round(press["peak_amp"], 3), "rejected": press["rejected"], "merged": merged,
           "flag_count": flags[d.event].count}
    if selecting:
        selection.pending[d.channel].append(row)
        logs["pre"].write(row)
    else:
        logs["press"].write(row)

    if press["rejected"]:
        what = "Flagged: TOO LONG"
    elif selecting:
        what = ("merged, " if merged else "") + f"counted for the selection, activity flag = {flags['Activity'].count}"
    elif merged:
        what = "merged, no flag"
    else:
        what = f"-> {d.event.lower()} flag = {flags[d.event].count}"
    print(f"[{datetime.now():%H:%M:%S}] {tracker.label:<11} {d.event:<8} ({d.channel}) "
          f"onset {press['onset_t']:.2f}s dur {press['offset_t'] - press['onset_t']:.2f}s "
          f"peak {press['peak_amp']:.0f}  {what}")


def _on_discard(d, tracker):
    """A candidate fell below the low threshold before min_duration_s: print it (nothing is counted or sent)."""
    reason, onset_t, offset_t, peak = d.state.discard
    d.state.discard = None
    print(f"[{datetime.now():%H:%M:%S}] {tracker.label:<11} {d.event:<8} ({d.channel}) "
          f"onset {onset_t:.2f}s dur {offset_t - onset_t:.2f}s peak {peak:.0f}  Flagged: {reason}")


def _hand(text):
    hand = {"r": "Right", "right": "Right", "l": "Left", "left": "Left"}.get(text.strip().lower())
    if hand is None:
        raise argparse.ArgumentTypeError(f"'{text}': use R or L")
    return hand


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", required=True, help="subject ID exactly as typed in MATLAB (e.g. TT015): outputs go "
                    "to <flag-dir>/sub<ID>/ and every file name contains sub<ID>")
    ap.add_argument("--response", type=_hand, help="Response hand, R or L (the other hand gives the Reset). The channel "
                    "of each hand is selected after Nap 1")
    ap.add_argument("--resp-channel", help="pin the Response channel (with --reset-channel): no selection, flags are "
                    "active from the start")
    ap.add_argument("--reset-channel", help="pin the Reset channel (with --resp-channel)")
    ap.add_argument("--stop-after", type=int, default=DEFAULT_STOP_AFTER, metavar="N",
                    help="stop when the N-th real session (>= 60 s) seen by this run ends; default 5 = end of Wake 2 "
                    "when the script was started before the test session. After a restart, count again from 1 "
                    "(e.g. restarted before Nap 2: --stop-after 4). 0 = never stop")
    ap.add_argument("--host", default="localhost", help="PC running BrainVision Recorder")
    ap.add_argument("--port", type=int, default=RDA_PORT_32BIT)
    ap.add_argument("--flag-dir", type=Path, default=DEFAULT_FLAG_DIR, help="<main_path>\\live_detect in MATLAB (the sub<ID> folder is "
                    "added automatically)")
    ap.add_argument("--log-dir", type=Path, help="default: <flag-dir>/sub<ID>/logs (sub<ID> is added here too)")
    args = ap.parse_args()

    args.subject = args.subject.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.subject):
        ap.error("--subject: letters, digits, '_' and '-' only (it becomes part of folder and file names)")

    resp, reset = args.resp_channel, args.reset_channel
    if bool(resp) != bool(reset):
        ap.error("--resp-channel and --reset-channel go together")
    if resp:
        if {hand_of(resp), hand_of(reset)} != {"Left", "Right"}:
            ap.error("pin one channel per hand, e.g. 'Left Thumb' and 'Right Thumb'")
        if args.response and args.response != hand_of(resp):
            ap.error(f"--response {args.response} does not match --resp-channel '{resp}'")
        selection = ChannelSelection(hand_of(resp), pinned={hand_of(resp): resp, hand_of(reset): reset})
    elif args.response:
        selection = ChannelSelection(args.response)
    else:
        ap.error("give --response R|L, or pin both channels with --resp-channel and --reset-channel")

    run(args.host, args.port, selection, args.subject, args.flag_dir, args.log_dir, args.stop_after)


if __name__ == "__main__":
    main()
