"""Build size-matched control and augmented datasets from an original panel.

For a base dataset (the original series, left untouched), two size-matched
companions are built by *appending* extra series:

* **control**   -- ``k`` series bootstrap-sampled (with replacement) from the
  original series themselves (real series, no new signal).
* **augmented** -- ``k`` series sampled (with replacement, uniformly over
  ``transform x version x series``) from the pre-computed transformed pool.

The number of series added follows a size schedule on the original series count
``N``::

    k = N               if N <  SIZE_THRESHOLD   (double the panel; 50% added)
    k = round(0.25 * N) if N >= SIZE_THRESHOLD   (25% of original added)

Appended series receive fresh ``unique_id``s so they are independent panel
members; the original rows are never modified (native lengths / counts are
preserved). All sampling is seeded via :class:`numpy.random.default_rng`, so the
output is a byte-identical function of ``(original, seed)``. The global
``numpy.random`` state is never touched.

All frames are long Nixtla format with columns ``unique_id, ds, y``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Union

import numpy as np
import pandas as pd

#: Series-count threshold separating the "double" and "25%" regimes.
SIZE_THRESHOLD = 5000

#: Transforms and versions that make up the augmentation pool (matches
#: ``experiments/run/5_transform_dataset.py``).
TRANSFORMATIONS = ("jitter", "scaling", "magnitude_warp", "time_warp")
N_VERSIONS = 6

ID_COL = "unique_id"
TIME_COL = "ds"
TARGET_COL = "y"
_LONG_COLS = [ID_COL, TIME_COL, TARGET_COL]


def added_count(n_series: int, threshold: int = SIZE_THRESHOLD) -> int:
    """Number of series to append given the original series count.

    ``N < threshold`` -> ``N`` (double the panel); ``N >= threshold`` ->
    ``round(0.25 * N)`` (a quarter of the original count).
    """
    frac = 1.0 if n_series < threshold else 0.25
    return int(round(frac * n_series))


def _append(original: pd.DataFrame, blocks: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate the untouched original panel with the appended series blocks."""
    if not blocks:
        return original[_LONG_COLS].reset_index(drop=True)
    return pd.concat([original, *blocks], ignore_index=True)[_LONG_COLS]


def build_control(
    original: pd.DataFrame, seed: int, threshold: int = SIZE_THRESHOLD
) -> pd.DataFrame:
    """Original panel + ``k`` bootstrap-resampled real series (with new ids).

    Series are drawn *with replacement* from the originals, so some may appear
    several times and some not at all. The original rows are returned unchanged.
    """
    ids = original[ID_COL].unique()
    k = added_count(len(ids), threshold)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(ids, size=k, replace=True)

    by_id = {uid: g for uid, g in original.groupby(ID_COL, sort=False)}
    blocks: List[pd.DataFrame] = []
    for i, uid in enumerate(chosen):
        series = by_id[uid].copy()
        series[ID_COL] = f"{uid}__ctrl{i}"
        blocks.append(series)
    return _append(original, blocks)


def _transformed_path(
    transformed_dir: Union[str, Path],
    data_name: str,
    group: str,
    transform: str,
    version: int,
) -> Path:
    """Path of one transformed-pool CSV (matches the 5_transform_dataset layout)."""
    return (
        Path(transformed_dir)
        / data_name
        / f"{data_name}_{group}_{transform}_v{version}.csv"
    )


def build_augmented(
    original: pd.DataFrame,
    data_name: str,
    group: str,
    transformed_dir: Union[str, Path],
    seed: int,
    transformations: Sequence[str] = TRANSFORMATIONS,
    n_versions: int = N_VERSIONS,
    threshold: int = SIZE_THRESHOLD,
) -> pd.DataFrame:
    """Original panel + ``k`` series sampled from the transformed pool (new ids).

    The pool is every ``(transform, version, series)`` triple available on disk.
    ``k`` triples are drawn with replacement, uniformly; each contributes the
    transformed series' rows under a fresh id. The original rows are unchanged.

    Transformed CSVs are loaded lazily and cached, so only the ``(transform,
    version)`` files actually sampled are read.
    """
    ids = original[ID_COL].unique()
    k = added_count(len(ids), threshold)
    combos = [(t, v) for t in transformations for v in range(1, n_versions + 1)]

    rng = np.random.default_rng(seed)
    combo_idx = rng.integers(0, len(combos), size=k)
    uid_choice = rng.choice(ids, size=k, replace=True)

    cache: dict = {}
    blocks: List[pd.DataFrame] = []
    for i in range(k):
        transform, version = combos[combo_idx[i]]
        uid = str(uid_choice[i])
        key = (transform, version)
        if key not in cache:
            path = _transformed_path(transformed_dir, data_name, group, transform, version)
            frame = pd.read_csv(
                path, dtype={ID_COL: str, TARGET_COL: float}, parse_dates=[TIME_COL]
            )
            cache[key] = {u: g for u, g in frame.groupby(ID_COL, sort=False)}
        series = cache[key][uid].copy()
        series[ID_COL] = f"{uid}__{transform}_v{version}__aug{i}"
        blocks.append(series)
    return _append(original, blocks)
