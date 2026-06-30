"""Unit tests for size-matched control / augmented dataset construction.

All cases use tiny synthetic panels and fixed seeds; every assertion is
deterministic (no seed-dependent "very likely" checks).
"""

import pandas as pd
import pytest

from codebase.load_data.conditions import (
    added_count,
    build_augmented,
    build_control,
)


def _panel(n_series: int, length: int = 10, start: float = 0.0) -> pd.DataFrame:
    """Synthetic long panel: ``n_series`` series of ``length`` steps each.

    Values are distinct per series/step so appended copies can be traced back to
    their source.
    """
    rows = []
    base_ds = pd.Timestamp("2000-01-31")
    for s in range(n_series):
        uid = f"s{s}"
        for t in range(length):
            rows.append(
                (uid, base_ds + pd.offsets.MonthEnd(t), float(start + s * 1000 + t))
            )
    return pd.DataFrame(rows, columns=["unique_id", "ds", "y"])


def test_added_count_schedule():
    # N < 5000 -> double
    assert added_count(1) == 1
    assert added_count(100) == 100
    assert added_count(4999) == 4999
    # N >= 5000 -> 25% of original
    assert added_count(5000) == 1250
    assert added_count(8000) == 2000


def test_control_sizes_and_preserves_original():
    original = _panel(4)
    out = build_control(original, seed=0)
    # original 4 + k=4 appended -> 8 distinct series
    assert out["unique_id"].nunique() == 8
    # original rows are present unchanged (appended ids differ, so the inner
    # join on all three columns recovers exactly the original rows)
    merged = out.merge(original, on=["unique_id", "ds", "y"], how="inner")
    assert len(merged) == len(original)
    # appended ids are new and tagged
    appended = set(out["unique_id"].unique()) - set(original["unique_id"].unique())
    assert len(appended) == 4
    assert all("__ctrl" in uid for uid in appended)


def test_control_appended_match_some_original():
    original = _panel(4)
    out = build_control(original, seed=3)
    originals = {
        uid: g.reset_index(drop=True)[["ds", "y"]]
        for uid, g in original.groupby("unique_id")
    }
    appended = out[out["unique_id"].str.contains("__ctrl")]
    assert appended["unique_id"].nunique() == 4
    for _uid, g in appended.groupby("unique_id"):
        vals = g.reset_index(drop=True)[["ds", "y"]]
        # each appended series equals exactly one original series' values
        assert any(vals.equals(o) for o in originals.values())


def test_control_deterministic():
    original = _panel(5)
    a = build_control(original, seed=1)
    b = build_control(original, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_control_output_schema():
    out = build_control(_panel(3), seed=0)
    assert list(out.columns) == ["unique_id", "ds", "y"]


def _write_pool(tmp_path, data_name="DS", group="G"):
    """Write a one-file transformed pool with distinctly large values."""
    tdir = tmp_path / "transformed"
    (tdir / data_name).mkdir(parents=True)
    transformed = _panel(3, start=1_000_000)  # large values => traceable
    transformed.to_csv(tdir / data_name / f"{data_name}_{group}_jitter_v1.csv", index=False)
    return tdir


def test_augmented_sizes_and_source(tmp_path):
    original = _panel(3)
    tdir = _write_pool(tmp_path)
    out = build_augmented(
        original, "DS", "G", str(tdir), seed=0,
        transformations=("jitter",), n_versions=1,
    )
    # original 3 + k=3 appended -> 6 distinct series
    assert out["unique_id"].nunique() == 6
    appended = out[out["unique_id"].str.contains("__aug")]
    assert appended["unique_id"].nunique() == 3
    # appended values come from the transformed pool (large), not the originals
    assert (appended["y"] >= 1_000_000).all()
    # originals preserved unchanged
    merged = out.merge(original, on=["unique_id", "ds", "y"], how="inner")
    assert len(merged) == len(original)


def test_augmented_deterministic(tmp_path):
    original = _panel(3)
    tdir = _write_pool(tmp_path)
    kwargs = dict(transformations=("jitter",), n_versions=1)
    a = build_augmented(original, "DS", "G", str(tdir), seed=5, **kwargs)
    b = build_augmented(original, "DS", "G", str(tdir), seed=5, **kwargs)
    pd.testing.assert_frame_equal(a, b)


def test_augmented_missing_pool_file_raises(tmp_path):
    original = _panel(3)
    empty = tmp_path / "empty"
    (empty / "DS").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        build_augmented(
            original, "DS", "G", str(empty), seed=0,
            transformations=("jitter",), n_versions=1,
        )
