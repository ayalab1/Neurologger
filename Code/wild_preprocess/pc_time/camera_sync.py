"""Align a saved Camera1 recording to WILD samples, retaining original GPIO row identity."""

from __future__ import annotations

import csv
import json
import re
import subprocess
import tempfile
from operator import index
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .canonical import map_camera_timestamps_to_canonical
from .decode import DAY_MS

if TYPE_CHECKING:
    import pandas as pd

# Fractions of the nominal period. Validated at 40 Hz (4 ms and 3 ms).
_INTERVAL = 0.16
_NEAREST = 0.12


def _metadata(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return dict(csv.reader(stream))


def _inputs(folder, qc):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    # In dated exports a copied behavior folder may belong to another day.
    day = re.search(r"_day\d+_(\d{6})$", folder.parent.name, re.IGNORECASE)
    stamp = re.search(r"_(\d{6})$", folder.name)
    if day and stamp and stamp[1] != day[1]:
        qc.update(status="excluded", error_code="recording_date_mismatch")
        raise ValueError("Day and recording dates disagree")
    if not (folder / "pc_time.dat").is_file():
        qc.update(status="excluded", error_code="missing_pc_time")
        raise FileNotFoundError(folder / "pc_time.dat")
    logs = sorted(
        p for p in folder.iterdir() if "GPIO" in p.name.upper() and p.suffix.lower() == ".txt" and p.is_file()
    )
    if not logs:
        qc.update(status="held", error_code="missing_gpio_log")
        raise FileNotFoundError(f"No GPIO log in {folder}")
    cameras = [p for p in folder.iterdir() if p.name.lower() in {"camera1", "cam1", "1b"} and p.is_dir()]
    if len(cameras) != 1:
        raise ValueError("Expected exactly one Camera1, cam1 or 1b folder")
    return cameras[0], logs


def _read_camera(camera, qc):
    import pandas as pd

    meta = _metadata(camera / "metadata.csv")
    fps = float(meta["frameRate"])
    video = camera / meta["videoFilename"]
    if (
        not np.isfinite(fps)
        or fps <= 0
        or meta["cameraNames"].lower() != camera.name.lower()
        or video.name != meta["videoFilename"]
    ):
        raise ValueError("Invalid Camera1 metadata")
    if not video.is_file():
        raise FileNotFoundError(video)
    columns = ["savedFrameNumber", "cameraFrameID", "cameraTimeStampSec", "hostDateTimeIso"]
    frames = pd.read_csv(camera / "frame_metadata.csv", usecols=columns)
    n = len(frames)
    written = int(_metadata(camera / "writer_stats.csv")["framesWritten"])
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
            str(video),
        ],
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    qc.update(
        camera=str(camera),
        fps=fps,
        frames=n,
        video=video.name,
        frames_written=written,
        video_frames=probe.stdout.strip(),
        serial=meta.get("cameraSerialNo"),
    )
    if n < 3 or written != n or probe.stdout.strip() != str(n):
        raise ValueError("Camera1 movie, writer statistics and metadata counts disagree")
    if not np.array_equal(frames.savedFrameNumber, np.arange(1, n + 1)):
        raise ValueError("Invalid saved frame sequence")

    period = 1000 / fps
    clock = frames.cameraTimeStampSec.to_numpy(dtype=float) * 1000
    host = pd.to_datetime(frames.hostDateTimeIso, format="ISO8601")
    if not np.isfinite(clock).all() or host.isna().any() or not host.is_monotonic_increasing:
        raise ValueError("Invalid Camera1 timestamps")
    slots = _cycles(clock, period)
    ids = frames.cameraFrameID.to_numpy(dtype=float)
    advance = np.diff(ids)
    # Older cameras wrap at 65535 or 65536. An exposure gap may precede ID assignment.
    if (
        not np.isfinite(ids).all()
        or np.any(ids < 0)
        or np.any(ids != np.floor(ids))
        or not np.all((advance == 1) | np.isin(np.diff(slots) - advance, [0, 65535, 65536]))
    ):
        raise ValueError("Camera frame IDs disagree with exposure intervals")
    qc.update(
        long_intervals=int(np.sum(np.diff(slots) > 1)),
        id_wraps=int(np.sum(advance < 0)),
        recording_date=host.iloc[0].date().isoformat(),
    )
    frames.insert(0, "frame_index", np.arange(n))
    return frames, clock, host.to_numpy("datetime64[us]").astype(float) / 1000, slots


def _read_gpio(logs, host, period, qc):
    import pandas as pd

    sources = []
    qc["logs"] = []
    columns = ["Time", "DeviceMs", "Sequence", "Data", "PcReceive"]
    for path in logs:
        events = pd.read_csv(
            path, header=None, skipinitialspace=True, dtype=str, encoding="utf-8-sig", skip_blank_lines=False
        )
        events.columns = columns
        for name in columns:
            prefix = name + ": "
            if not events[name].str.startswith(prefix, na=False).all():
                raise ValueError(f"Invalid {name} in {path.name}")
            events[name] = events[name].str.slice(len(prefix))
        for name in ("DeviceMs", "Sequence", "Data"):
            events[name] = events[name].astype("int64")
        synced = events.Time != "UNSYNCED"
        stamp = pd.to_datetime(events.Time.where(synced), format="%Y-%m-%d %H:%M:%S.%f")
        if stamp[synced].isna().any():
            raise ValueError(f"Invalid timestamp in {path.name}")
        events["time_ms"] = stamp.to_numpy("datetime64[ms]").astype(float)
        events.loc[~synced, "time_ms"] = np.nan
        events["source"] = path.name
        events["line"] = np.arange(1, len(events) + 1)
        overlap = events.time_ms.between(host[0] - 4 * period, host[-1] + 4 * period)
        diff = np.diff(events.Sequence)
        qc["logs"].append(
            {
                "file": path.name,
                "rows": len(events),
                "overlap": int(overlap.sum()),
                "unsynced": int((~synced).sum()),
                "sequence_breaks": int((diff != 1).sum()),
            }
        )
        if overlap.any() and np.any(diff <= 0):
            raise ValueError(f"GPIO sequence reset or duplicate in {path.name}")
        reason = "unselected" if overlap.any() else "outside_recording"
        events["reason"] = np.where(synced, reason, "unsynced")
        sources.append(events)
    if sum(log["overlap"] > 0 for log in qc["logs"]) != 1:
        raise ValueError("Expected exactly one GPIO log overlapping Camera1")
    return pd.concat(sources, ignore_index=True)


def _clock(source, period):
    """Accept a single whole-second glitch only with independent receive and device evidence."""
    import pandas as pd

    times = source.time_ms.to_numpy(copy=True)
    device = source.DeviceMs.to_numpy()
    reverse = np.flatnonzero(np.diff(times) < 0)
    resets = np.flatnonzero(np.diff(device) < 0)
    if not len(reverse) and not len(resets):
        return times, None
    if len(reverse) != 1 or (len(resets) and not np.array_equal(reverse, resets)):
        raise ValueError("Clock reversal")
    for pos, shift in ((reverse[0], -1000), (reverse[0] + 1, 1000)):
        if not 0 < pos < len(times) - 1:
            continue
        window = slice(pos - 1, pos + 2)
        rx = pd.to_datetime(source.PcReceive.iloc[window], format="ISO8601", errors="coerce")
        if rx.isna().any():
            continue
        received = rx.to_numpy("datetime64[us]").astype(float) / 1000
        if round(received[1] - times[pos]) != shift:
            continue
        corrected = times[window] + [0, shift, 0]
        local = device[window] + [0, shift if len(resets) else 0, 0]
        if all(np.all(abs(np.diff(x) - period) <= period * _INTERVAL) for x in (received, corrected, local)):
            times[pos] = corrected[1]
            row = source.iloc[pos]
            return times, {
                "sequence": int(row.Sequence),
                "shift_ms": shift,
                "raw_time": row.Time,
                "corrected_time": pd.Timestamp(int(times[pos]), unit="ms").isoformat(
                    sep=" ", timespec="milliseconds"
                ),
                "pc_receive": row.PcReceive,
                "raw_device_ms": int(device[pos]),
                "corrected_device_ms": int(local[1]),
            }
    raise ValueError("Unverified clock reversal")


def _train(times, host, period):
    # Exclude isolated edges and separate starts without joining two recordings.
    blocks = np.split(np.arange(len(times)), np.flatnonzero(np.diff(times) > 8 * period) + 1)
    candidates = [
        b
        for b in blocks
        if len(b) >= 3
        and times[b[-1]] >= host[0] - 4 * period
        and times[b[0]] <= host[-1] + 4 * period
        and np.any(abs(np.diff(times[b]) - period) <= period * _INTERVAL)
    ]
    if len(candidates) != 1:
        raise ValueError("Expected one regular GPIO train overlapping Camera1")
    return candidates[0]


def _cycles(times, period):
    delta = np.diff(times) / period
    steps = np.rint(delta)
    if len(times) < 3 or np.any(steps < 1) or np.any(abs(delta - steps) > _INTERVAL + 1e-9):
        raise ValueError("Intervals inconsistent with frame rate")
    return np.r_[0, np.cumsum(steps.astype(np.int64))]


def _clean(times, period):
    """Keep the nearest measured edge in each crowded cycle. Never synthesize a timestamp."""
    short = np.flatnonzero(np.diff(times) < (1 - _INTERVAL) * period)
    if not short.size:
        return np.arange(len(times))
    keep = np.ones(len(times), dtype=bool)
    # One ordinary interval between crowded ones has no independent support.
    for group in np.split(short, np.flatnonzero(np.diff(short) > 2) + 1):
        first, last = group[0], group[-1] + 1
        if first == 0 or last == len(times) - 1:
            raise ValueError("Crowded period lacks bracketing pulses")
        left, right = times[first - 1], times[last + 1]
        cycles = round((right - left) / period)
        if cycles < 2 or abs(right - left - cycles * period) > _INTERVAL * period:
            raise ValueError("Irregular bracket around short GPIO intervals")
        keep[first : last + 1] = False
        options = times[first : last + 1]
        targets = np.linspace(left, right, cycles + 1)[1:-1]
        after = np.searchsorted(options, targets)
        before = np.maximum(0, after - 1)
        after = np.minimum(after, len(options) - 1)
        a, b = abs(targets - options[before]), abs(targets - options[after])
        near = np.minimum(a, b) <= _NEAREST * period
        if np.any(near & (before != after) & (a == b)):
            raise ValueError("Equally close GPIO timestamps")
        keep[first + np.where(a <= b, before, after)[near]] = True
    return np.flatnonzero(keep)


def _align(clock, host, slots, ids, times, period, anchor):
    """Match cycle numbers. Auto mode requires full coverage or one supported boundary."""
    clean = _clean(times, period)
    ticks = _cycles(times[clean], period)
    if anchor is None:
        if ticks[-1] > slots[-1]:
            raise ValueError("Overhanging GPIO train requires an anchor")
        shifts = {0, slots[-1] - ticks[-1]}
    else:
        frame, row = anchor
        hits = np.flatnonzero(clean == row)
        if len(hits) != 1:
            raise ValueError("Anchor excluded by pulse cleaning")
        shifts = {slots[frame] - ticks[hits[0]]}

    matches = []
    for shift in shifts:
        tick = ticks + shift
        inside = (tick >= 0) & (tick <= slots[-1])
        # Matching by integer cycle preserves gaps in both streams.
        pulses = np.flatnonzero(inside)
        frames = np.searchsorted(slots, tick[pulses])
        matched = slots[frames] == tick[pulses]
        frames, pulses = frames[matched], pulses[matched]
        if len(frames) < 3:
            continue
        if np.any(np.diff(frames) > (1 if anchor is None else 2)):
            continue
        used = clean[pulses]
        if np.any(abs(np.diff(times[used]) - np.diff(clock[frames])) > _INTERVAL * period):
            continue

        # An unmatched interior pulse needs corroboration from a skipped camera ID
        # and a complete train between the two saved exposures.
        inside[pulses] = False
        skipped = clean[inside]
        if len(skipped):
            gaps = np.flatnonzero(np.diff(pulses) > 1)
            cycles = np.diff(slots[frames])[gaps]
            if (
                tick[inside].min() < slots[frames[0]]
                or tick[inside].max() > slots[frames[-1]]
                or not np.all(np.diff(frames)[gaps] == 1)
                or not np.array_equal(cycles, np.diff(pulses)[gaps])
                or not np.isin(cycles - np.diff(ids[frames])[gaps], [0, 65535, 65536]).all()
            ):
                continue
        if anchor is None and len(frames) != len(slots):
            lag = host[frames] - times[used]
            if not all(0 <= np.median(w) < period for w in (lag[:101], lag, lag[-101:])):
                continue
        selected = np.full(len(slots), -1, dtype=np.int64)
        selected[frames] = used
        matches.append((selected, skipped))
    if len(matches) != 1:
        raise ValueError("Unverified or ambiguous frame alignment")
    return matches[0]


def _candidate(source, clock, host, slots, ids, period, anchor, stats):
    times, fix = _clock(source, period)
    block = _train(times, host, period)
    train = times[block]
    first = np.flatnonzero(np.r_[True, np.diff(train) != 0])
    fixed = None
    if anchor is not None:
        hits = np.flatnonzero(source.Sequence.to_numpy()[block] == anchor[1])
        if len(hits) != 1:
            raise ValueError("Anchor Sequence absent from this train")
        pos = np.searchsorted(train[first], train[hits[0]])
        first[pos] = hits[0]
        fixed = (anchor[0], pos)
    selected, skipped = _align(clock, host, slots, ids, train[first], period, fixed)
    valid = selected >= 0
    covered = np.flatnonzero(valid)
    original = source.index.to_numpy()[block]
    rows = original[first]
    assigned = np.full(len(clock), -1, dtype=np.int64)
    assigned[valid] = rows[selected[valid]]
    if fix:
        hits = np.flatnonzero(source.Sequence.to_numpy() == fix["sequence"])
        frame = np.flatnonzero(assigned == source.index[hits[0]])
        if not valid.all() or len(frame) != 1:
            raise ValueError("Clock correction requires complete unique coverage")
        stats["clock_correction"] = dict(fix, frame_index=int(frame[0]))
    tail = int(len(train) - 1 - first[selected[covered[-1]]])
    last = float(train[-1] - train[-2])
    stats.update(
        outside_train=len(times) - len(block),
        duplicates=len(block) - len(first),
        matched=len(covered),
        missing_start=int(covered[0]),
        missing_end=int(len(clock) - 1 - covered[-1]),
        missing_video_frame=len(skipped),
        last_interval_ms=last,
        unmatched_tail=tail,
        normal_end=bool(valid[-1] and tail == 0 and abs(last - period) <= _INTERVAL * period),
    )
    return assigned, original, rows, rows[skipped]


def _match(events, frames, clock, host, slots, qc, channel, anchor):
    period = 1000 / qc["fps"]
    if anchor is not None and not 0 <= anchor[0] < len(clock):
        raise ValueError("Anchor frame must be a zero-based saved row")
    eligible = events[events.reason == "unselected"]
    qc["inputs"] = {}
    candidates = {}
    for number, source in eligible.groupby("Data"):
        number = int(number)
        if channel is not None and channel != number:
            continue
        stats = qc["inputs"][str(number)] = {"rows": len(source)}
        if len(source) < 3 or abs(np.median(np.diff(source.time_ms)) / period - 1) > 0.08:
            stats["error"] = "not_camera_rate"
            continue
        try:
            candidates[number] = _candidate(
                source, clock, host, slots, frames.cameraFrameID.to_numpy(), period, anchor, stats
            )
        except ValueError as exc:
            stats["error"] = str(exc)
    if not candidates:
        raise ValueError(f"No verified GPIO input for Camera1: {qc['inputs']}")
    choices = [k for k, item in candidates.items() if not len(item[3])] or list(candidates)
    qc["channel_candidates"] = choices
    selection = "specified" if channel is not None else "inferred"
    if len(choices) > 1:
        choices = [k for k in choices if qc["inputs"][str(k)]["normal_end"]]
        qc["normal_end_candidates"] = choices
        if len(choices) != 1:
            qc.update(status="held", error_code="ambiguous_channel")
            raise ValueError("Several inputs match. Specify a verified GPIO channel.")
        selection = "normal_end"

    number = choices[0]
    assigned, train, rows, skipped = candidates[number]
    valid = assigned >= 0
    used = assigned[valid]
    events.loc[eligible.index[eligible.Data == number], "reason"] = "outside_train"
    events.loc[train, "reason"] = "same_timestamp"
    events.loc[rows, "reason"] = "extra_pulse"
    events.loc[rows[rows < used[0]], "reason"] = "leading"
    events.loc[rows[rows > used[-1]], "reason"] = "trailing"
    events.loc[skipped, "reason"] = "missing_video_frame"
    events.loc[used, "reason"] = "matched"
    match = events.reindex(assigned).reset_index(drop=True)
    frames["gpio_input"] = number
    frames["gpio_file"] = match.source
    frames["gpio_line"] = match.line.astype("Int64")
    frames["gpio_sequence"] = match.Sequence.astype("Int64")
    frames["gpio_time_raw"] = match.Time
    frames["gpio_time"] = match.Time
    frames["gpio_time_correction_ms"] = 0
    fix = qc["inputs"][str(number)].get("clock_correction")
    if fix:
        frame = fix["frame_index"]
        frames.at[frame, "gpio_time"] = fix["corrected_time"]
        frames.at[frame, "gpio_time_correction_ms"] = fix["shift_ms"]
    absolute = match.time_ms.to_numpy() + frames.gpio_time_correction_ms.to_numpy()
    frames["gpio_time_ms"] = absolute % DAY_MS
    frames["interval_error_ms"] = np.diff(absolute, prepend=np.nan) - np.diff(clock, prepend=np.nan)
    lag = host[valid] - absolute[valid]
    if anchor is not None:
        alignment = "anchor"
    elif not valid.all():
        alignment = "camera_host_boundary"
    else:
        alignment = "cycle_pattern" if qc["long_intervals"] else "cleaned_count_order"
    qc.update(
        channel=number,
        selection=selection,
        alignment=alignment,
        event_summary=events.reason.value_counts().to_dict(),
        host_lag_median_ms=float(np.median(lag)),
        host_lag_change_ms=float(np.median(lag[-100:]) - np.median(lag[:100])),
        max_interval_error_ms=float(np.max(abs(np.diff(absolute[valid]) - np.diff(clock[valid])))),
    )


def _session_offset(folder, merge_path, samples):
    from scipy.io import loadmat

    if merge_path is None:
        merge_path = folder.parent / (folder.parent.name + ".MergePoints.events.mat")
        if not merge_path.exists():
            return None
    merge = loadmat(merge_path, simplify_cells=True)["MergePoints"]
    names = [str(name).strip() for name in np.atleast_1d(merge["foldernames"])]
    if names.count(folder.name) != 1:
        raise ValueError("Recording absent or ambiguous in MergePoints")
    start, stop = np.atleast_2d(merge["timestamps_samples"])[names.index(folder.name)]
    if not np.isfinite([start, stop]).all() or start < 0 or start != int(start) or stop - start != samples:
        raise ValueError("Invalid MergePoints offset or sample count")
    return int(start)


def _apply_wild_times(folder, frames, qc, merge_path):
    import pandas as pd

    manifest = json.loads((folder / "wild_preprocess_run.json").read_text(encoding="utf-8-sig"))
    qc.update(
        wild_status=manifest["overall_status"],
        pc_time_status=manifest["pc_time_status"],
        wild_run_id=manifest.get("run_id"),
    )
    if (
        manifest["overall_status"] != "COMPLETE"
        or manifest["pc_time_status"] not in ("OK", "WARN")
        or not manifest["pc_time"].get("published", True)
    ):
        raise ValueError("WILD has no usable canonical PC time")
    devices = manifest["device_order"]
    count = len(devices)
    order = [device["device_order"] for device in devices]
    if not count or order != list(range(1, count + 1)):
        raise ValueError("Invalid WILD device order")
    fs = float(manifest["merge"]["fs"])
    samples = int(manifest["merge"]["n_samples"])
    if fs <= 0 or not np.isfinite(fs) or samples <= 0 or fs != manifest["pc_time"]["sample_rate_hz"]:
        raise ValueError("Inconsistent WILD clock settings")
    if manifest["pc_time"].get("n_samples", samples) != samples:
        raise ValueError("Inconsistent WILD sample count")
    for name, size in (("pc_time.dat", 4 * samples), ("valid_samples.dat", count * samples)):
        if (folder / name).stat().st_size != size or manifest["expected_output_bytes"][name] != size:
            raise ValueError(f"Unexpected size of {name}")
    start = _session_offset(folder, merge_path, samples)
    qc.update(sampling_rate=fs, device_order=[d["device_name"] for d in devices], session_start_sample=start)
    # Reject nearest samples farther away than half a camera period.
    qc["max_distance_ms"] = 500 / qc["fps"]
    result = map_camera_timestamps_to_canonical(
        folder / "pc_time.dat",
        frames.gpio_time_ms.to_numpy(),
        valid_samples_path=folder / "valid_samples.dat",
        device_count=count,
        requested_validity_channels=range(count),
        max_distance_ms=qc["max_distance_ms"],
    )
    idx = result.canonical_sample_indices
    assigned = idx >= 0
    if not assigned.any() or np.any(np.diff(idx[assigned]) <= 0):
        raise ValueError("No monotonic WILD mapping")
    validity = np.memmap(folder / "valid_samples.dat", dtype="u1", mode="r", shape=(samples, count))
    matched = validity[idx[assigned]]
    del validity
    for j in range(count):
        column = pd.array(np.zeros(len(idx), dtype=bool), dtype="boolean")
        column[~assigned] = pd.NA
        column[assigned] = matched[:, j] == 1
        frames[f"valid_device_{j}"] = column
    frames["behavior_sample"] = pd.Series(idx).where(assigned).astype("Int64")
    frames["behavior_time_sec"] = frames.behavior_sample / fs
    frames["session_sample"] = frames.behavior_sample + start if start is not None else pd.NA
    frames["session_time_sec"] = frames.session_sample / fs if start is not None else np.nan
    frames["residual_ms"] = result.residual_ms
    frames["all_loggers_valid"] = result.selected_device_valid
    frames["mapping_status"] = np.select(
        [frames.gpio_time_ms.isna(), ~assigned, ~result.selected_device_valid],
        ["missing_gpio", "unmapped", "invalid_device"],
        default="ok",
    )
    qc.update(
        mapping_summary=frames.mapping_status.value_counts().to_dict(),
        frames_valid_on_all_devices=int(result.selected_device_valid.sum()),
        all_devices_overlap=bool(result.selected_device_valid.any()),
        time_base="behavior_only" if start is None else "behavior_and_session",
        invalid_by_device=(matched != 1).sum(axis=0).tolist(),
        max_residual_ms=float(np.nanmax(result.distance_ms)),
    )


def _publish_camera_run(output_dir, qc, frames=None, events=None):
    root = Path(output_dir)
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "staged"
        stage.mkdir()
        if frames is not None:
            frames.to_csv(stage / "frame_sync.csv", index=False)
            events[events.reason != "matched"].to_csv(stage / "unassigned_gpio.csv", index=False)
        run = root / (qc["status"] + "_" + Path(tmp).name)
        qc["output"] = str(run.resolve())
        (stage / "qc.json").write_text(
            json.dumps(qc, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        stage.rename(run)


def map_camera_frames_to_canonical(
    recording: str | Path,
    *,
    channel: int | None = None,
    anchor: tuple[int, int] | None = None,
    merge_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Match saved Camera1 frames in a WILD recording folder. Requires pandas and ffprobe.

    Pass a verified GPIO Data number or a (zero-based frame, Sequence) anchor
    to resolve ambiguity. The default uses only this recording's measured edges.
    Return one row per saved frame, with per-logger validity and QC in attrs["qc"].
    Missing times are null. If output_dir is set, publish a fresh run directory
    with frame_sync.csv, unassigned_gpio.csv and qc.json, or just QC on failure.
    """
    folder = Path(recording).resolve()
    qc = {"recording": str(folder), "merge_path": str(merge_path) if merge_path else None}
    try:
        if channel is not None:
            channel = index(channel)
        if anchor is not None:
            frame, sequence = anchor
            anchor = (index(frame), index(sequence))
        qc.update(requested_channel=channel, requested_anchor=anchor)
        camera, logs = _inputs(folder, qc)
        frames, clock, host, slots = _read_camera(camera, qc)
        events = _read_gpio(logs, host, 1000 / qc["fps"], qc)
        _match(events, frames, clock, host, slots, qc, channel, anchor)
        _apply_wild_times(folder, frames, qc, merge_path)
    except Exception as exc:
        if output_dir is not None:
            qc.setdefault("status", "error")
            qc["error"] = str(exc)
            _publish_camera_run(output_dir, qc)
        raise
    qc["status"] = "complete"
    if output_dir is not None:
        _publish_camera_run(output_dir, qc, frames, events)
    frames.attrs["qc"] = qc
    return frames
