"""
Convert a THINGS-EEG2 .bdf recording into a file the NeuroVision app accepts ("Try it" tab).

The app only takes processed epochs: (63 channels, 225 samples) at 250 Hz, -0.1..0.8 s,
baseline-corrected and z-scored per trial. This script runs the project's own preprocessing
(src/data/preprocessing.py, the same code and settings as scripts/build_epochs.py) on one
recording, cuts out the epochs of ONE test image, and saves them as a single (63, 225) array
(the average of the repeats you ask for, or one single repeat).

Run it on your own computer, not on the deployed app: it needs `mne` and loads the whole
recording into memory (a typical THINGS-EEG2 session file is 200-250 MB).

    # 1. which images are in the recording, and how many repeats each has
    python scripts/bdf_to_npy.py --bdf C:/things_eeg2/sub-01/sub-01/ses-01/eeg/sub-01_ses-01_task-test_eeg.bdf --list

    # 2. average every repeat of test image number 12 -> upload sample.npy in the app
    python scripts/bdf_to_npy.py --bdf <that file> --image-number 12 --out sample.npy

    # a single repeat instead (noisier), or the average of the first 10 repeats
    python scripts/bdf_to_npy.py --bdf <that file> --image-number 12 --trial 3
    python scripts/bdf_to_npy.py --bdf <that file> --image-number 12 --average 10

The events file is found automatically next to the .bdf (…_eeg.bdf -> …_events.tsv); pass
--events to use another one. In the app, pick the matching "Whitening session" (printed below).
Do NOT whiten the output: the app does that itself.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def fail(msg: str, code: int = 2) -> None:
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(code)


def read_image_events(events_path: Path) -> pd.DataFrame:
    """Image-presentation rows of a THINGS-EEG2 events.tsv (same filter as src.data.event_parser)."""
    if not events_path.exists():
        fail(f"events file not found: {events_path}\nPass it with --events.")
    df = pd.read_csv(events_path, sep="\t")
    needed = {"onset", "trial_type", "tot_img_number"}
    if not needed <= set(df.columns):
        fail(f"{events_path.name} has no columns {sorted(needed - set(df.columns))}. "
             "Is this a THINGS-EEG2 events file for a train/test recording (not a rest recording)?")
    df = df[(df["trial_type"] == "image") & df["tot_img_number"].notna()].copy()
    if df.empty:
        fail(f"{events_path.name} contains no image trials (trial_type == 'image'). "
             "Rest recordings cannot be used; pick the task-test (or task-train) recording.")
    df["tot_img_number"] = df["tot_img_number"].astype(float).astype(int)
    return df.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bdf", required=True, help="Path to the *_eeg.bdf recording (task-test recommended).")
    ap.add_argument("--events", help="Matching *_events.tsv (default: next to the .bdf).")
    ap.add_argument("--list", action="store_true", help="List image numbers, concept names and repeat counts, then exit.")
    ap.add_argument("--image-number", type=int, help="tot_img_number of the image (1-200 in a test recording).")
    ap.add_argument("--average", type=int, help="Average the first K repeats (default: all repeats).")
    ap.add_argument("--trial", type=int, help="Use only this single repeat (1 = first). Overrides --average.")
    ap.add_argument("--out", help="Output .npy (default: image_<N>.npy).")
    ap.add_argument("--config", default=str(ROOT / "configs" / "phase1_repro.yaml"),
                    help="Preprocessing settings (default: the recipe behind artifacts/best.pt).")
    args = ap.parse_args()

    bdf = Path(args.bdf)
    if not bdf.exists():
        fail(f"BDF file not found: {bdf}")
    events_path = Path(args.events) if args.events else bdf.with_name(bdf.name.replace("_eeg.bdf", "_events.tsv"))
    events = read_image_events(events_path)

    if args.list:
        cols = ["tot_img_number"] + (["category_name"] if "category_name" in events.columns else [])
        summary = (events.groupby(cols, dropna=False).size().reset_index(name="repeats")
                   .sort_values("tot_img_number"))
        print(f"{events_path.name}: {len(events)} image trials, {len(summary)} distinct images\n")
        print(summary.to_string(index=False))
        return

    if args.image_number is None:
        fail("give --image-number N (use --list to see the available numbers).")
    sel = events[events["tot_img_number"] == args.image_number]
    if sel.empty:
        fail(f"image number {args.image_number} is not in {events_path.name} "
             f"(available: {events['tot_img_number'].min()}..{events['tot_img_number'].max()}).")
    if "task-train" in bdf.name:
        print("note: this is a TRAINING recording; the model saw these images during training, "
              "so results are not a fair test. Use the task-test recording for honest results.")
    if args.trial is not None and not 1 <= args.trial <= len(sel):
        fail(f"--trial must be between 1 and {len(sel)} for image {args.image_number}.")
    if args.average is not None and not 1 <= args.average <= len(sel):
        fail(f"--average must be between 1 and {len(sel)} for image {args.image_number}.")

    # Heavy imports only now (mne is large and not needed for --list).
    import mne
    from src.data.preprocessing import extract_epochs_from_events, preprocess_raw
    from src.inference.eeg_input import validate_eeg
    from src.utils.config import load_config

    cfg = load_config(args.config)
    p = cfg["preprocessing"]

    print(f"Reading {bdf.name} ({bdf.stat().st_size / 1e6:.0f} MB) ...")
    raw = mne.io.read_raw_bdf(bdf, preload=True, verbose=False)
    if abs(raw.info["sfreq"] - p["original_sfreq"]) > 1e-6:
        fail(f"sampling rate is {raw.info['sfreq']} Hz but the model's pipeline expects {p['original_sfreq']} Hz.")

    print("Filtering (0.5-40 Hz + 50 Hz notch) and resampling to 250 Hz ...")
    try:
        raw = preprocess_raw(raw, l_freq=p["filter_low"], h_freq=p["filter_high"], notch_freq=p["notch_freq"],
                             target_sfreq=p["target_sfreq"], copy=False)
    except ValueError as e:  # channel layout does not match the 63 THINGS-EEG2 electrodes
        fail(str(e))

    epochs, _ = extract_epochs_from_events(
        raw, sel[["onset"]], epoch_start=p["epoch_start"], epoch_end=p["epoch_end"],
        baseline_start=p["baseline_start"], baseline_end=p["baseline_end"],
        normalization=p["normalization"], expected_channels=p["expected_channels"],
    )  # (n_repeats, 63, 225), baseline-corrected and z-scored per trial, exactly like the training data

    if args.trial is not None:
        out_arr, how = epochs[args.trial - 1], f"single repeat #{args.trial}"
    else:
        k = args.average or len(epochs)
        out_arr, how = epochs[:k].mean(axis=0), f"average of {min(k, len(epochs))} repeats"
    out_arr = out_arr.astype(np.float32)

    validate_eeg(out_arr)  # the same check the app applies on upload; raises if the shape/values are unusable
    out = Path(args.out or f"image_{args.image_number}.npy")
    np.save(out, out_arr)

    ses = re.search(r"ses-\d+", bdf.name)
    concept = sel["category_name"].iloc[0] if "category_name" in sel.columns else "?"
    print(f"\nSaved {out}  shape {out_arr.shape}  ({how}) - image {args.image_number} ({concept}), "
          f"{len(epochs)} usable repeats in this recording.")
    print("Next: open the app -> 'Try it: upload EEG' -> upload this file"
          + (f" and choose Whitening session '{ses.group(0)}'." if ses else "."))


if __name__ == "__main__":
    main()
