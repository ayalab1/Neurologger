# Map saved camera frames to WILD samples

Use this optional step after [multi-device preprocessing](data-processing.md). It produces one row per saved Camera1 frame, including frames with missing timestamps. It reads one recording at a time and does not change preprocessing, movies or raw logs.

## Run

Install the WILD Python dependencies and pandas in the same environment. Put `ffprobe` from FFmpeg on the executable search path. The existing timestamp API does not depend on pandas or FFmpeg.

From the repository root, run the following commands with your own input and output paths.

```shell
python -m pip install -r Code/wild_preprocess/requirements.txt "pandas>=2.2"
python Code/WILD_camera_sync.py /path/to/recording --output-dir /path/to/results
```

For Python callers, put the repository's `Code` directory on the Python import path.

```python
from wild_preprocess import map_camera_frames_to_canonical

frames = map_camera_frames_to_canonical("/path/to/recording")
print(frames.attrs["qc"]["mapping_summary"])
valid = frames.loc[frames["mapping_status"] == "ok"]
```

The function returns a pandas DataFrame. Omitting `output_dir` keeps the result in memory. If you already have aligned camera timestamps in milliseconds since midnight, continue using `map_camera_timestamps_to_canonical` directly.

## Input contract

- One `Camera1`, `cam1` or `1b` directory containing the movie named by `metadata.csv`, `writer_stats.csv` and `frame_metadata.csv`. The key/value files provide `cameraNames`, `frameRate`, `videoFilename` and `framesWritten`. The movie frame count reported by ffprobe must agree with both tables.
- Frame metadata columns `savedFrameNumber` (consecutive from 1), `cameraFrameID`, `cameraTimeStampSec` and `hostDateTimeIso`. Camera and GPIO host dates must use the same clock convention. Dated day and recording folders must agree.
- WILD GPIO text logs matching `*GPIO*.txt`. Exactly one must overlap the recording. Each line has the fields `Time`, `DeviceMs`, `Sequence`, `Data` and `PcReceive`, in that order. A synthetic example follows.

```text
Time: 2026-01-01 10:00:00.025, DeviceMs: 4125, Sequence: 17, Data: 1, PcReceive: 2026-01-01 10:00:00.026000
```

- A completed WILD run with `wild_preprocess_run.json`, `pc_time.dat` and `valid_samples.dat`. Review any PC clock `WARN` even if every frame was mapped.
- Optionally, a MATLAB MergePoints file with a unique recording folder name and a matching half-open sample interval. The default is `<parent>/<parent>.MergePoints.events.mat`. Pass `--merge-path` or `merge_path=` to override it. Without a file the session columns stay empty.

## What the mapper checks

The tested input has a periodic 40 Hz trigger and rising edges from a camera exposure output. The mapper derives the nominal period from the camera metadata. Other rates, devices and wiring need independent verification.

1. Check candidate inputs against the camera rate. Ignore unsynchronized rows. Keep one continuous train and collapse identical timestamps. An isolated one-second reversal requires supporting receive and device timings, full frame coverage and a unique corrected row. The output retains the original time.
2. Check short intervals in groups. At 40 Hz, intervals below 21 ms signal possible extra edges. Use the surrounding clean edges to locate expected cycles and retain the nearest observed pulse within 3 ms. Reject tied or unbracketed choices.
3. Compare cumulative camera and GPIO cycle numbers and check interval differences against 16% of one period. Extra interior pulses require a corresponding camera ID jump. A truncated start or end requires unique boundary evidence from the host clock. Missing timestamps stay empty.
4. Prefer an exact gap pattern. If multiple channels qualify, require a unique normal ending with no trailing edge. Unresolved ties stop the run. No channel number has precedence, and the mapper does not consult other sessions.
5. Map the selected GPIO times to canonical samples with a half-period distance limit. Check validity independently for each device.

**Limits.** Periodic data alone cannot distinguish a whole-cycle shift when a missing edge at one end is balanced by an extra edge at the other. An inferred channel does not establish wiring. A nearby noise pulse can be closer to the expected time than the exposure pulse. Use independent timing evidence when exact edge identity matters.

With verified wiring, supply `--channel N` or `channel=N`. A verified correspondence can be supplied as `--anchor FRAME SEQUENCE` or `anchor=(frame, sequence)`. The frame is the zero-based saved row, and the sequence is the original GPIO Sequence. An anchor can resolve an overhang or establish a gap without manufacturing a timestamp. It cannot override contradictory interval evidence.

## Inspect the output

Every run with an output directory writes to a new subdirectory. Check `qc.json` for selection evidence, counts, clock warnings, device order and any correction. A failed mapping raises an exception and publishes only QC. Missing PC time excludes a recording. Missing GPIO or a channel tie holds it for review.

- `frame_sync.csv` includes the zero-based `frame_index`, original frame IDs, GPIO file, one-based line, Sequence, raw and corrected times, residual and sample coordinates. `behavior_sample` and `session_sample` are zero-based. The corresponding seconds use the manifest sample rate.
- `valid_device_0`, `valid_device_1` and subsequent columns follow the manifest device order. `all_loggers_valid` requires every device. A successful time mapping can still have no jointly valid samples.
- `unassigned_gpio.csv` preserves unused log rows and their exclusion reasons.

| `mapping_status` | Meaning |
|---|---|
| `ok` | The assigned sample is valid on every logger. |
| `invalid_device` | At least one logger is invalid at the assigned sample. |
| `unmapped` | The GPIO time falls outside the PC range or distance limit. |
| `missing_gpio` | There is no accepted edge for the saved frame. |
