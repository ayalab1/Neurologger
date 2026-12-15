"""Small recordings created entirely in temporary directories."""

import csv
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from wild_preprocess import map_camera_frames_to_canonical as sync
from wild_preprocess.pc_time import camera_sync


def stamp(ms):
    start = datetime(2026, 1, 1, 23, 59, 59, 900000)
    return (start + timedelta(milliseconds=int(ms))).isoformat(sep=" ", timespec="milliseconds")


def gpio(path, channels, *, glitch=None, evidence=True):
    rows = sorted((t, channel) for channel, train in channels.items() for t in train)
    with path.open("w", encoding="utf8") as stream:
        for i, (t, channel) in enumerate(rows):
            raw = t + 1000 if t == glitch else t
            received = t if evidence else raw
            stream.write(
                f"Time: {stamp(raw)}, DeviceMs: {raw + 1000}, Sequence: {123 + i}, "
                f"Data: {channel}, PcReceive: {stamp(received)}\n"
            )


@pytest.fixture
def recording(tmp_path, monkeypatch):
    pytest.importorskip("pandas", minversion="2.2")
    folder = tmp_path / "behavior"
    camera = folder / "1b"
    camera.mkdir(parents=True)
    (camera / "movie.mp4").touch()
    (camera / "metadata.csv").write_text("cameraNames,1b\nframeRate,40\nvideoFilename,movie.mp4\n")
    (camera / "writer_stats.csv").write_text("framesWritten,10\n")
    monkeypatch.setattr(camera_sync.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 0, "10"))
    with (camera / "frame_metadata.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["savedFrameNumber", "cameraFrameID", "cameraTimeStampSec", "hostDateTimeIso"])
        for i in range(10):
            writer.writerow([i + 1, (65533 + i) % 65536, i / 40, stamp(25 * i + 6)])
    gpio(folder / "GPIO.txt", {1: range(0, 250, 25)})

    pc = (np.arange(251, dtype="<u4") + 86_399_900) % 86_400_000
    mask = np.ones((len(pc), 2), dtype="u1")
    mask[25, 1] = 0
    pc.tofile(folder / "pc_time.dat")
    mask.tofile(folder / "valid_samples.dat")
    manifest = {
        "overall_status": "COMPLETE",
        "pc_time_status": "WARN",
        "pc_time": {"sample_rate_hz": 1000, "published": True},
        "merge": {"fs": 1000, "n_samples": len(pc)},
        "device_order": [{"device_order": i, "device_name": f"unit{i}"} for i in [1, 2]],
        "expected_output_bytes": {"pc_time.dat": pc.nbytes, "valid_samples.dat": mask.nbytes},
    }
    (folder / "wild_preprocess_run.json").write_text(json.dumps(manifest))
    return folder


def test_midnight_anchor_merge_and_logger_masks(recording, tmp_path):
    merge = tmp_path / "merge.mat"
    savemat(merge, {"MergePoints": {"foldernames": ["behavior"], "timestamps_samples": [[20, 271]]}})
    f = sync(recording, channel=1, anchor=(0, 123), merge_path=merge, output_dir=tmp_path / "results")
    assert f.attrs["qc"]["channel"] == 1
    assert f.attrs["qc"]["pc_time_status"] == "WARN"
    assert f.frame_index.tolist() == list(range(10))
    assert f.behavior_sample.tolist() == list(range(0, 250, 25))
    assert f.session_sample.tolist() == list(range(20, 270, 25))
    assert f.session_time_sec.iloc[1] == 0.045
    assert f.valid_device_0.all() and not f.valid_device_1.iloc[1]
    assert f.mapping_status.iloc[1] == "invalid_device"
    assert f.gpio_time_ms.iloc[4] == 0
    assert f.gpio_sequence.tolist() == list(range(123, 133))
    run = Path(f.attrs["qc"]["output"])
    assert {p.name for p in run.iterdir()} == {"frame_sync.csv", "qc.json", "unassigned_gpio.csv"}
    assert json.loads((run / "qc.json").read_text())["mapping_summary"] == {"ok": 9, "invalid_device": 1}
    with pytest.raises(ValueError, match="anchor|Anchor|alignment"):
        sync(recording, anchor=(0, 9000), output_dir=tmp_path / "results")
    assert len(list(run.parent.glob("*/qc.json"))) == 2
    assert len(list(run.parent.glob("*/frame_sync.csv"))) == 1


def test_multichannel_requires_evidence(recording):
    train = np.arange(0, 250, 25)
    path = recording / "GPIO.txt"
    gpio(path, {0: train, 1: train + 2})
    with pytest.raises(ValueError, match="Several inputs"):
        sync(recording)
    assert sync(recording, channel=1).gpio_input.eq(1).all()
    assert sync(recording, anchor=(0, 123)).gpio_input.eq(0).all()
    gpio(path, {0: np.r_[train, 233], 1: train + 2})
    assert sync(recording).gpio_input.eq(1).all()
    gpio(recording / "old_GPIO.txt", {1: train - 5000})
    assert sync(recording).attrs["qc"]["event_summary"]["outside_recording"] == 10
    gpio(recording / "other_GPIO.txt", {1: train})
    with pytest.raises(ValueError, match="exactly one GPIO log"):
        sync(recording)


def test_raw_identity_and_rejected_events(recording, tmp_path):
    # Nearest measured pulse wins. Keep the exact duplicate named by a verified anchor.
    train = [0, 25, 25, 49, 50, 58, 75, 100, 125, 150, 175, 200, 225]
    gpio(recording / "GPIO.txt", {7: train})
    f = sync(recording, anchor=(1, 125), output_dir=tmp_path / "qc")
    assert f.gpio_line.tolist()[:3] == [1, 3, 5]
    assert f.behavior_sample.iloc[2] == 50
    assert f.session_sample.isna().all()
    path = Path(f.attrs["qc"]["output"]) / "unassigned_gpio.csv"
    with path.open() as file:
        assert [int(r["Sequence"]) for r in csv.DictReader(file)] == [124, 126, 128]
    with pytest.raises(ValueError):
        sync(recording, anchor=(2, 126))


@pytest.mark.parametrize("first,last", [(3, 10), (0, 7)])
def test_missing_boundary_is_blank(recording, first, last):
    gpio(recording / "GPIO.txt", {1: np.arange(first, last) * 25})
    f = sync(recording)
    assert len(f) == 10
    assert f.gpio_sequence.notna().sum() == last - first
    assert f.behavior_sample.dropna().tolist() == list(range(first * 25, last * 25, 25))
    assert f.mapping_status.eq("missing_gpio").sum() == 3
    assert f.valid_device_0.isna().sum() == 3


def test_anchor_resolves_periodic_overhang_and_internal_gap(recording):
    gpio(recording / "GPIO.txt", {1: range(-25, 250, 25)})
    with pytest.raises(ValueError, match="anchor"):
        sync(recording)
    assert sync(recording, anchor=(0, 124)).behavior_sample.iloc[-1] == 225
    gpio(recording / "GPIO.txt", {1: np.delete(np.arange(0, 250, 25), 3)})
    with pytest.raises(ValueError, match="alignment"):
        sync(recording)
    f = sync(recording, anchor=(0, 123))
    assert f.mapping_status.iloc[3] == "missing_gpio"
    assert f.behavior_sample.iloc[4] == 100


def test_clock_correction_needs_independent_evidence(recording):
    path = recording / "GPIO.txt"
    gpio(path, {1: range(0, 250, 25)}, glitch=100, evidence=False)
    with pytest.raises(ValueError, match="clock reversal"):
        sync(recording)
    gpio(path, {1: range(0, 250, 25)}, glitch=100)
    original = path.read_bytes()
    f = sync(recording)
    assert f.gpio_time_correction_ms.iloc[4] == -1000
    assert f.gpio_time_raw.iloc[4] == stamp(1100)
    assert f.gpio_time.iloc[4] == stamp(100)
    assert path.read_bytes() == original


@pytest.mark.parametrize("filename,code", [("pc_time.dat", "missing_pc_time"), ("GPIO.txt", "missing_gpio_log")])
def test_missing_input_publishes_qc_only(recording, tmp_path, filename, code):
    (recording / filename).unlink()
    output = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        sync(recording, output_dir=output)
    [p] = output.glob("*/*")
    assert p.name == "qc.json" and json.loads(p.read_text())["error_code"] == code


def test_reject_bad_writer_or_manifest(recording):
    (recording / "1b" / "writer_stats.csv").write_text("framesWritten,11\n")
    with pytest.raises(ValueError, match="counts"):
        sync(recording)
    (recording / "1b" / "writer_stats.csv").write_text("framesWritten,10\n")
    (recording / "valid_samples.dat").write_bytes(b"")
    with pytest.raises(ValueError, match="size"):
        sync(recording)


def test_skipped_exposure_requires_consistent_ids():
    clock = np.array([0, 25, 75, 100, 125])
    slots = camera_sync._cycles(clock, 25)
    train = np.arange(0, 126, 25)
    selected, skipped = camera_sync._align(clock, clock + 6, slots, slots, train, 25, None)
    assert selected.tolist() == [0, 1, 3, 4, 5]
    assert skipped.tolist() == [2]
    with pytest.raises(ValueError):
        camera_sync._align(clock, clock + 6, slots, np.arange(5), train, 25, None)


def test_tie_and_crowded_neighbors():
    with pytest.raises(ValueError, match="Equally close"):
        camera_sync._clean(np.array([0, 25, 49, 51, 75, 100]), 25)
    times = np.array([0, 25, 49, 50, 61, 62, 75, 96, 100, 114, 125, 150])
    assert times[camera_sync._clean(times, 25)].tolist() == list(range(0, 151, 25))


def test_unsynced_edge_and_no_joint_validity(recording):
    path = recording / "GPIO.txt"
    path.write_text(path.read_text().replace(f"Time: {stamp(0)}", "Time: UNSYNCED"))
    mask = np.ones((251, 2), dtype="u1")
    mask[:, 1] = 0
    mask.tofile(recording / "valid_samples.dat")
    f = sync(recording)
    assert f.attrs["qc"]["event_summary"]["unsynced"] == 1
    assert not f.attrs["qc"]["all_devices_overlap"]
    assert f.mapping_status.tolist() == ["missing_gpio"] + ["invalid_device"] * 9
    assert f.valid_device_0.iloc[1:].all() and not f.valid_device_1.iloc[1:].any()


def test_pc_range_and_missing_merge_offset(recording, tmp_path):
    # In-range timestamps still map when the first frame falls before WILD starts.
    pc = (np.arange(251, dtype="<u4") + 86_399_920) % 86_400_000
    pc.tofile(recording / "pc_time.dat")
    f = sync(recording)
    assert f.mapping_status.iloc[0] == "unmapped"
    assert f.behavior_sample.isna().sum() == 1 and f.behavior_sample.iloc[1] == 5
    merge = tmp_path / "bad.mat"
    savemat(merge, {"MergePoints": {"foldernames": ["behavior"], "timestamps_samples": [[0, 250]]}})
    with pytest.raises(ValueError, match="sample count"):
        sync(recording, merge_path=merge)


def test_conflicting_recording_day(tmp_path):
    folder = tmp_path / "sample_day02_260102" / "activity_260101"
    folder.mkdir(parents=True)
    with pytest.raises(ValueError, match="dates disagree"):
        sync(folder)


def test_invalid_sequence_and_unpublished_pc_time(recording):
    path = recording / "GPIO.txt"
    original = path.read_text()
    path.write_text(original.replace("Sequence: 124", "Sequence: 123"))
    with pytest.raises(ValueError, match="sequence"):
        sync(recording)
    path.write_text(original)
    manifest = recording / "wild_preprocess_run.json"
    meta = json.loads(manifest.read_text())
    meta["pc_time"]["published"] = False
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="no usable"):
        sync(recording)


def test_no_rate_based_fallback(recording):
    gpio(recording / "GPIO.txt", {0: range(0, 240, 15)})
    with pytest.raises(ValueError, match="not_camera_rate"):
        sync(recording)


def test_single_train_with_long_break_requires_review(recording):
    gpio(recording / "GPIO.txt", {1: [-99, -74, -49, 175, 200, 225]})
    with pytest.raises(ValueError, match="one regular"):
        sync(recording)
