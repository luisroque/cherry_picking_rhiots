"""Run the deep-learning models on the base / control / augmented conditions.

For each ``(dataset, group)`` three size-matched conditions are built and
cross-validated independently:

* **base**      -- the original panel (unchanged).
* **control**   -- original + size-matched real series (bootstrap; no new signal).
* **augmented** -- original + size-matched series from the transformed pool.

Each condition is cross-validated (last window, ``test_size = h``) with the six
``Auto*`` models tuned at ``num_samples`` HPO trials, and the per-series forecasts
versus the test window are written to one CSV per ``(dataset, group, condition)``.
Runs are resumable: an existing output file is skipped.

Examples (run from the cherry_picking_rhiots root, inside the conda env)::

    # full run: all datasets/groups, 20 HPO samples per model
    python experiments/run/7_run_neural_conditions.py

    # fast smoke: build + wire only, no training
    python experiments/run/7_run_neural_conditions.py --datasets M3 --groups Yearly --dry-run

    # small real run to confirm end-to-end wiring
    python experiments/run/7_run_neural_conditions.py --datasets M3 --groups Monthly \
        --num-samples 1 --limit-series 8 --output-dir assets/results/conditions_smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd
from neuralforecast import NeuralForecast

from codebase.load_data.config import DATASETS, DATASETS_FREQ
from codebase.load_data.conditions import build_augmented, build_control
from codebase.modeling.neural import NUM_SAMPLES, build_auto_models

ORIGINAL_DATA_DIR = Path("assets/original_data")
TRANSFORMED_DATA_DIR = Path("assets/transformed_data")
DEFAULT_OUTPUT_DIR = Path("assets/results/conditions")
CONDITIONS = ("base", "control", "augmented")


def load_original(data_name: str, group: str) -> pd.DataFrame:
    """Read the saved original panel for ``(data_name, group)`` in long format."""
    path = ORIGINAL_DATA_DIR / data_name / f"{data_name}_{group}.csv"
    return pd.read_csv(
        path, dtype={"unique_id": str, "y": float}, parse_dates=["ds"]
    )


def build_condition(
    condition: str,
    original: pd.DataFrame,
    data_name: str,
    group: str,
    seed: int,
) -> pd.DataFrame:
    """Materialise one condition's long panel from the original.

    ``control`` and ``augmented`` use distinct sub-seeds so their stochastic
    draws are independent.
    """
    if condition == "base":
        return original[["unique_id", "ds", "y"]].copy()
    if condition == "control":
        return build_control(original, seed=seed)
    if condition == "augmented":
        return build_augmented(
            original, data_name, group, TRANSFORMED_DATA_DIR, seed=seed + 1
        )
    raise ValueError(f"unknown condition {condition!r}")


def freq_for(data_name: str, group: str) -> str:
    """pandas frequency string for the dataset/group (M4 uses the integer map)."""
    data_cls = DATASETS[data_name]
    if data_name == "M4":
        return data_cls.frequency_map.get(group)
    return data_cls.frequency_pd[group]


def run(
    datasets: Sequence[str],
    groups: Optional[Sequence[str]],
    conditions: Sequence[str],
    num_samples: int,
    limit_series: Optional[int],
    seed: int,
    output_dir: Path,
    cpus: int,
    gpus: int,
    dry_run: bool,
) -> None:
    """Build and cross-validate the requested conditions, writing one CSV each."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for data_name in datasets:
        data_cls = DATASETS[data_name]
        available = DATASETS_FREQ[data_name]
        for group in groups or available:
            if group not in available:
                print(f"[skip] {data_name} has no group {group}")
                continue

            h = data_cls.horizons_map[group]
            freq = freq_for(data_name, group)
            try:
                original = load_original(data_name, group)
            except FileNotFoundError as exc:
                print(f"[skip] no original data for {data_name}-{group}: {exc}")
                continue

            if limit_series is not None:
                keep = original["unique_id"].unique()[:limit_series]
                original = original[original["unique_id"].isin(keep)].copy()

            n_base = original["unique_id"].nunique()
            for condition in conditions:
                out_path = output_dir / f"{data_name}_{group}_{condition}_neural.csv"
                if out_path.exists():
                    print(f"[skip] exists: {out_path}")
                    continue

                df = build_condition(condition, original, data_name, group, seed)
                n_series = df["unique_id"].nunique()
                print(
                    f"[build] {data_name}-{group} {condition}: "
                    f"{n_base} base -> {n_series} series (h={h}, num_samples={num_samples})"
                )
                if dry_run:
                    continue

                models = build_auto_models(h, num_samples=num_samples, cpus=cpus, gpus=gpus)
                nf = NeuralForecast(models=models, freq=freq)
                cv = nf.cross_validation(df=df, test_size=h, n_windows=None)
                cv = cv.reset_index()
                cv.to_csv(out_path, index=False)
                print(f"[done] wrote {out_path} ({len(cv)} rows)")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DL models on base/control/augmented conditions."
    )
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS_FREQ))
    parser.add_argument(
        "--groups", nargs="+", default=None, help="default: all groups of each dataset"
    )
    parser.add_argument(
        "--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS
    )
    parser.add_argument("--num-samples", type=int, default=NUM_SAMPLES)
    parser.add_argument(
        "--limit-series", type=int, default=None, help="smoke: cap original series count"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--cpus", type=int, default=15)
    parser.add_argument("--gpus", type=int, default=0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build each condition and print sizes; do not train or write",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run(
        datasets=args.datasets,
        groups=args.groups,
        conditions=args.conditions,
        num_samples=args.num_samples,
        limit_series=args.limit_series,
        seed=args.seed,
        output_dir=Path(args.output_dir),
        cpus=args.cpus,
        gpus=args.gpus,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
