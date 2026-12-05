"""src.inference.bdf_epochs: window-based conversion must equal whole-file preprocessing."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

mne = pytest.importorskip("mne")
pytest.importorskip("edfio", reason="edfio is required to write synthetic BDF files")

from src.data.channels import EXPECTED_63_CHANNELS  # noqa: E402
from src.data.preprocessing import extract_epochs_from_events, preprocess_raw  # noqa: E402
from src.inference import bdf_epochs as be  # noqa: E402
from src.inference.eeg_input import validate_eeg  # noqa: E402

N_IMG, REPS = 6, 4


def _write_bdf(path: Path, channels, onsets, numbers, sfreq=1000.0):
    rng = np.random.default_rng(0)
    n = int((onsets[-1] + 4) * sfreq)
    data = rng.normal(scale=1e-6, size=(len(channels), n))
    t = np.arange(n) / sfreq
    for o, k in zip(onsets, numbers):
        data[0] += 5e-5 * np.exp(-0.5 * ((t - (o + 0.15 + 0.02 * k)) / 0.015) ** 2)
    data += 2e-5 * np.sin(2 * np.pi * 50 * t)                     # powerline, removed by the notch
    data += 3e-5 * np.cumsum(rng.normal(size=n)) / np.sqrt(n)      # slow drift, removed by the high-pass
    raw = mne.io.RawArray(data, mne.create_info(list(channels), sfreq, "eeg"), verbose=False)
    mne.export.export_raw(str(path), raw, fmt="bdf", overwrite=True, verbose=False)


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    d = tmp_path_factory.mktemp("rec")
    numbers = [n for _ in range(REPS) for n in range(1, N_IMG + 1)]
    onsets = [2.0 + 0.9 * i for i in range(len(numbers))]          # first trial is < 6 s from the file start
    bdf = d / "sub-01_ses-03_task-test_eeg.bdf"
    _write_bdf(bdf, EXPECTED_63_CHANNELS, onsets, numbers)
    ev = pd.DataFrame({"onset": onsets, "duration": 0.1, "sample": (np.array(onsets) * 1000).astype(int),
                       "trial_type": "image", "tot_img_number": numbers,
                       "category_name": [f"{k:05d}_thing_{k}" for k in numbers]})
    ev_path = d / "sub-01_ses-03_task-test_events.tsv"
    ev.to_csv(ev_path, sep="\t", index=False)
    return bdf, ev_path


def _whole_file(bdf, onsets):
    raw = mne.io.read_raw_bdf(bdf, preload=True, verbose=False)
    raw = preprocess_raw(raw, l_freq=0.5, h_freq=40.0, notch_freq=50.0, target_sfreq=250.0, copy=False)
    ep, _ = extract_epochs_from_events(raw, pd.DataFrame({"onset": onsets}), epoch_start=-0.1, epoch_end=0.8,
                                       baseline_start=-0.1, baseline_end=0.0, normalization="trial_zscore",
                                       expected_channels=63)
    return ep


def test_window_conversion_matches_whole_file(recording):
    bdf, ev_path = recording
    ev = be.read_image_events(ev_path)
    onsets = ev.loc[ev["tot_img_number"] == 3, "onset"].tolist()
    assert len(onsets) == REPS
    got, skipped = be.extract_image_epochs(bdf, onsets)
    ref = _whole_file(bdf, onsets)
    assert skipped == 0 and got.shape == ref.shape == (REPS, 63, 225) and got.dtype == np.float32
    assert np.abs(got - ref).max() < 1e-2                          # z-scored units (peak ~5): <0.2 %


def test_first_and_last_trials_near_file_edges(recording):
    bdf, ev_path = recording
    ev = be.read_image_events(ev_path)
    onsets = [float(ev["onset"].iloc[0]), float(ev["onset"].iloc[-1])]
    got, _ = be.extract_image_epochs(bdf, onsets)
    assert np.abs(got - _whole_file(bdf, onsets)).max() < 1e-2


def test_output_is_accepted_by_the_app_validation(recording):
    bdf, ev_path = recording
    ev = be.read_image_events(ev_path)
    got, _ = be.extract_image_epochs(bdf, ev.loc[ev["tot_img_number"] == 2, "onset"].tolist())
    v = validate_eeg(got.mean(axis=0))
    assert v.data.shape == (63, 225)


def test_trial_outside_recording_is_skipped(recording):
    bdf, _ = recording
    got, skipped = be.extract_image_epochs(bdf, [2.0, 10_000.0])
    assert got.shape[0] == 1 and skipped == 1
    with pytest.raises(be.BDFConversionError):
        be.extract_image_epochs(bdf, [10_000.0])


def test_image_table_and_session(recording):
    _, ev_path = recording
    t = be.image_table(be.read_image_events(ev_path))
    assert list(t.columns) == ["image", "repeats", "concept"] or set(t.columns) == {"image", "repeats", "concept"}
    assert len(t) == N_IMG and (t["repeats"] == REPS).all() and t.loc[0, "concept"] == "thing 1"
    assert be.session_from_name("sub-01_ses-03_task-test_eeg.bdf") == "ses-03"
    assert be.session_from_name("whatever.bdf") is None


def test_events_errors():
    rest = io.StringIO("onset\tduration\tsample\tvalue\ttrial_type\ttot_img_number\n10.6\t0.0\t10658\t1\trest_marker\tn/a\n")
    with pytest.raises(be.BDFConversionError, match="no image trials"):
        be.read_image_events(rest)
    with pytest.raises(be.BDFConversionError, match="no column"):
        be.read_image_events(io.StringIO("a\tb\n1\t2\n"))


def test_wrong_channel_layout_and_sampling_rate(tmp_path):
    onsets = [2.0 + 0.9 * i for i in range(3)]
    bad = tmp_path / "bad_eeg.bdf"
    _write_bdf(bad, EXPECTED_63_CHANNELS[:62], onsets, [1, 2, 3])
    with pytest.raises(be.BDFConversionError, match="63-electrode"):
        be.extract_image_epochs(bad, onsets)
    slow = tmp_path / "slow_eeg.bdf"
    _write_bdf(slow, EXPECTED_63_CHANNELS, onsets, [1, 2, 3], sfreq=500.0)
    with pytest.raises(be.BDFConversionError, match="500"):
        be.extract_image_epochs(slow, onsets)
    with pytest.raises(be.BDFConversionError, match="BDF"):
        garbage = tmp_path / "garbage.bdf"
        garbage.write_bytes(b"not a bdf file" * 100)
        be.extract_image_epochs(garbage, onsets)
