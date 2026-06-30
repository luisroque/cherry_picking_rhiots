"""Neural forecasting model factory for the cherry-picking experiments.

Single source of truth for the deep-learning models and their HPO budget, so the
base / control / augmented runs and the legacy per-dataset runs all tune with the
same settings.
"""

from __future__ import annotations

from typing import List

from neuralforecast.auto import (
    AutoDeepAR,
    AutoInformer,
    AutoNHITS,
    AutoRNN,
    AutoTCN,
    AutoTiDE,
)

#: Hyper-parameter configurations sampled per model during HPO. neuralforecast's
#: ``Auto*`` default is 10; the cherry-picking study uses 20.
NUM_SAMPLES = 20

#: The Auto* classes used across the study, in a stable order.
AUTO_MODEL_CLASSES = (
    AutoRNN,
    AutoTCN,
    AutoDeepAR,
    AutoNHITS,
    AutoTiDE,
    AutoInformer,
)


def build_auto_models(
    h: int, num_samples: int = NUM_SAMPLES, cpus: int = 15, gpus: int = 0
) -> List[object]:
    """Instantiate the six ``Auto*`` models with a shared HPO budget.

    Parameters
    ----------
    h:
        Forecast horizon (steps).
    num_samples:
        HPO trials per model (Ray Tune ``num_samples``). Defaults to
        :data:`NUM_SAMPLES` (20).
    cpus, gpus:
        Compute resources passed to each Auto model.

    Returns
    -------
    list
        One instance of each class in :data:`AUTO_MODEL_CLASSES`.
    """
    return [
        cls(h=h, num_samples=num_samples, cpus=cpus, gpus=gpus)
        for cls in AUTO_MODEL_CLASSES
    ]
