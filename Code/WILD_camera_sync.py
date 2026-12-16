"""Build a Camera1 frame table for a previously processed WILD recording."""

import argparse
import json
import subprocess
from pathlib import Path

from wild_preprocess import map_camera_frames_to_canonical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--channel", type=int, help="Confirmed GPIO input number")
    parser.add_argument("--anchor", type=int, nargs=2, metavar=("FRAME", "SEQUENCE"))
    parser.add_argument("--merge-path", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        frames = map_camera_frames_to_canonical(**vars(args))
    except (ValueError, OSError, KeyError, ImportError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Camera1 alignment stopped: {error}\n")
    qc = frames.attrs["qc"]
    print(json.dumps(qc, indent=2))
    if not qc["all_devices_overlap"]:
        print("WARNING: No frame is valid on all devices. Check invalid_by_device.")


if __name__ == "__main__":
    main()
