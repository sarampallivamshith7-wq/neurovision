"""Turn a raw THINGS-EEG2 .bdf recording into model-ready epochs, using little memory.

``scripts/bdf_to_npy.py`` filters the *whole* recording (a session file is ~250 MB on disk and
needs about 1 GB of RAM once loaded and filtered). A free web host cannot afford that, so this module
filters only a short window around each requested trial instead:

    window = [trial onset - 6 s, trial onset + 0.9 s + 6 s]   (cut straight from the file on disk)

and then applies the same project functions as training (``src.data.preprocessing``): channel
check/reorder, 50 Hz notch, 0.5-40 Hz zero-phase band-pass, resample to 250 Hz, epoch -0.1..0.8 s,
baseline correction, per-trial channel z-score. Only one window is in memory at a time.

The zero-phase FIR filters (0.5 Hz high-pass ~6.6 s long, notch ~3.3 s) only disturb about half
their length at the edges of a window, and the epoch sits 6 s away from both edges, so the result
matches whole-file processing (tests/test_bdf_epochs.py checks this). Window starts are aligned to
the 250 Hz sample grid so epochs fall on exactly the same samples as in whole-file processing.

Resampling is the one deliberate difference: MNE's FFT resampling assumes a periodic signal, which a
cut-out window is not, and it distorts the whole window (measured: ~9 % of the peak on a test signal,
independent of the margin). After the 40 Hz low-pass the signal is already band-limited, so the
1000 -> 250 Hz step uses a polyphase decimation (scipy.signal.resample_poly) instead; it gives the same
samples whether it sees a window or the whole file, and agrees with MNE's whole-file result to <0.1 %.

Pure numpy / pandas at import time; ``mne`` is imported only when a recording is converted.
"""

from __future__ import annotations

import math
import re
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

# Must match configs/phase1_repro.yaml (the recipe behind artifacts/best.pt).
ORIGINAL_SFREQ = 1000.0
TARGET_SFREQ = 250.0
L_FREQ, H_FREQ, NOTCH_FREQ = 0.5, 40.0, 50.0
EPOCH_START, EPOCH_END = -0.1, 0.8
BASELINE_START, BASELINE_END = -0.1, 0.0
NORMALIZATION = "trial_zscore"
N_CHANNELS = 63
MARGIN_S = 6.0


class BDFConversionError(ValueError):
    """A user-readable reason why a recording / events file cannot be converted."""


def read_image_events(source) -> pd.DataFrame:
    """Image-presentation rows of a THINGS-EEG2 events.tsv (path or file-like), same filter as the
    training pipeline (``trial_type == 'image'`` and a ``tot_img_number``)."""
    try:
        df = pd.read_csv(source, sep="\t")
    except Exception as e:
        raise BDFConversionError(f"Could not read the events file as a tab-separated table ({type(e).__name__}: {e}).")
    missing = {"onset", "trial_type", "tot_img_number"} - set(df.columns)
    if missing:
        raise BDFConversionError(
            f"The events file has no column(s) {sorted(missing)}. Upload the *_events.tsv that belongs to the "
            "recording (a THINGS-EEG2 task-test or task-train events file).")
    df = df[(df["trial_type"] == "image") & df["tot_img_number"].notna()].copy()
    if df.empty:
        raise BDFConversionError(
            "The events file contains no image trials (trial_type == 'image'). Rest recordings cannot be used; "
            "upload the task-test (or task-train) recording and its events file.")
    df["tot_img_number"] = df["tot_img_number"].astype(float).astype(int)
    df["onset"] = df["onset"].astype(float)
    return df.reset_index(drop=True)


def pretty_concept(name) -> str:
    """'00012_beaver' -> 'beaver'."""
    return re.sub(r"^\d+_", "", str(name)).replace("_", " ")


def image_table(events: pd.DataFrame) -> pd.DataFrame:
    """One row per image: ``image`` (number), ``concept`` and ``repeats``."""
    g = events.groupby("tot_img_number")
    out = pd.DataFrame({"repeats": g.size()})
    out["concept"] = (g["category_name"].first().map(pretty_concept) if "category_name" in events.columns else "?")
    return out.reset_index().rename(columns={"tot_img_number": "image"}).sort_values("image").reset_index(drop=True)


def session_from_name(filename: str) -> Optional[str]:
    m = re.search(r"ses-\d+", filename or "")
    return m.group(0) if m else None


def extract_image_epochs(bdf_path, onsets: Sequence[float],
                         progress: Optional[Callable[[int, int], None]] = None) -> tuple[np.ndarray, int]:
    """Preprocess the epochs that start at ``onsets`` (seconds from the start of the recording).

    Returns ``(epochs, n_skipped)``: ``epochs`` is float32 ``(n, 63, 225)`` (baseline-corrected and
    z-scored per trial, exactly the layout of the training data); ``n_skipped`` counts trials that
    fell outside the recording or contained non-finite values.
    """
    try:
        import mne
        from scipy.signal import resample_poly
        from src.data.channels import EXPECTED_63_CHANNELS
        from src.data.preprocessing import extract_epochs_from_events, preprocess_raw
    except ImportError as e:  # pragma: no cover - depends on the deployment's requirements
        raise BDFConversionError(f"Reading .bdf files needs the 'mne' package, which is not installed ({e}).")

    onsets = [float(o) for o in onsets]
    if not onsets:
        raise BDFConversionError("No trials selected.")
    try:
        raw = mne.io.read_raw_bdf(bdf_path, preload=False, verbose=False)
    except Exception as e:
        raise BDFConversionError(f"Could not read the file as a BDF recording ({type(e).__name__}: {e}).")
    sf = float(raw.info["sfreq"])
    if abs(sf - ORIGINAL_SFREQ) > 1e-6:
        raise BDFConversionError(f"The recording is sampled at {sf:g} Hz, but the model's pipeline expects "
                                 f"{ORIGINAL_SFREQ:g} Hz (THINGS-EEG2).")
    n_total = int(raw.n_times)
    decim = int(round(sf / TARGET_SFREQ))

    epochs, skipped = [], 0
    for i, onset in enumerate(onsets):
        s0 = max(0, int(math.floor((onset + EPOCH_START - MARGIN_S) * sf)))
        s0 -= s0 % decim                                           # keep the 250 Hz grid of the whole recording
        s1 = min(n_total, int(math.ceil((onset + EPOCH_END + MARGIN_S) * sf)))
        s1 = s0 + ((s1 - s0) // decim) * decim                     # whole number of 250 Hz samples
        if s1 - s0 < int(round((EPOCH_END - EPOCH_START) * sf)):
            skipped += 1
            continue
        seg = raw.copy().crop(tmin=s0 / sf, tmax=(s1 - 1) / sf, include_tmax=True).load_data()
        try:   # channel check/reorder + notch + band-pass; target == input rate, so MNE does not resample
            seg = preprocess_raw(seg, l_freq=L_FREQ, h_freq=H_FREQ, notch_freq=NOTCH_FREQ,
                                 target_sfreq=ORIGINAL_SFREQ, copy=False)
        except ValueError as e:                                    # channel layout differs from THINGS-EEG2
            raise BDFConversionError(str(e))
        data = resample_poly(seg.get_data(picks="eeg"), 1, decim, axis=1)
        seg = mne.io.RawArray(data, mne.create_info(list(EXPECTED_63_CHANNELS), TARGET_SFREQ, "eeg"), verbose=False)
        try:
            ep, _ = extract_epochs_from_events(
                seg, pd.DataFrame({"onset": [onset - s0 / sf]}), epoch_start=EPOCH_START, epoch_end=EPOCH_END,
                baseline_start=BASELINE_START, baseline_end=BASELINE_END, normalization=NORMALIZATION,
                expected_channels=N_CHANNELS)
        except ValueError:                                         # trial outside the data / non-finite
            skipped += 1
            continue
        epochs.append(ep[0])
        if progress:
            progress(i + 1, len(onsets))
    if not epochs:
        raise BDFConversionError("None of the selected trials could be extracted from this recording "
                                 "(do the events file and the recording belong together?).")
    return np.stack(epochs).astype(np.float32), skipped
