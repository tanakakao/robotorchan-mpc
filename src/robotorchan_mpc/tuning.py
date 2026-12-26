"""Offline equal-budget searches over controller settings, separate from MPC solves."""

from collections.abc import Callable
from dataclasses import dataclass
from math import log10
from typing import Literal

import numpy as np
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.optim import optimize_acqf_discrete
from robotorchan.models import SingleTaskGP

from ._validation import scalar


@dataclass(frozen=True)
class Settings:
    """Scalar Q/R, integer horizon and design disturbance radius for normalized plants."""

    ratio: float
    horizon: int
    radius: float

    def __post_init__(self) -> None:
        if not 0.1 <= scalar("ratio", self.ratio) <= 100:
            raise ValueError("ratio must be in [0.1, 100]")
        if type(self.horizon) is not int or not 2 <= self.horizon <= 6:
            raise ValueError("horizon must be an integer in [2, 6]")
        if not 0 <= scalar("radius", self.radius) <= 0.18:
            raise ValueError("radius must be in [0, 0.18]")

    def features(self) -> tuple[float, float, float]:
        """Map the mixed design to unit coordinates for the GP."""
        return ((log10(self.ratio) + 1) / 3, (self.horizon - 2) / 4, self.radius / 0.18)


@dataclass(frozen=True)
class Episode:
    """Cost incurred through the final applied action and an optional failure reason."""

    cost: float
    failure: str | None = None

    def __post_init__(self) -> None:
        if scalar("cost", self.cost) < 0:
            raise ValueError("episode cost must be nonnegative")
        if self.failure is not None and (
            not isinstance(self.failure, str) or not self.failure.strip()
        ):
            raise ValueError("failure must identify the cause")


@dataclass(frozen=True)
class Trial:
    """One candidate evaluated on the complete common scenario panel."""

    settings: Settings
    episodes: tuple[Episode, ...]
    score: float

    @property
    def failed(self) -> bool:
        return any(e.failure is not None for e in self.episodes)


@dataclass(frozen=True)
class Search:
    """Ordered evaluations including rejected trials. Lower scores are better."""

    method: Literal["manual", "random", "bo"]
    trials: tuple[Trial, ...]

    @property
    def best(self) -> Trial | None:
        """Only settings that finished every tuning episode are eligible."""
        return min((t for t in self.trials if not t.failed), key=lambda t: t.score, default=None)


def _propose(history: list[Trial], candidates: list[Settings]) -> Settings:
    """Maximize log expected improvement on untried mixed-domain choices."""
    X = torch.tensor([t.settings.features() for t in history], dtype=torch.float64, device="cpu")
    Y = X.new_tensor([[-t.score] for t in history])
    model = SingleTaskGP(X, Y, train_Yvar=torch.ones_like(Y) * 1e-5 * Y.var().clamp_min(1.0))
    model.fit()
    model.eval()
    acquisition = LogExpectedImprovement(model, best_f=Y.max())
    choices = X.new_tensor([p.features() for p in candidates])
    point, value = optimize_acqf_discrete(acquisition, q=1, choices=choices)
    if not torch.isfinite(value).all():
        raise FloatingPointError("nonfinite acquisition")
    index = torch.nonzero((choices == point).all(dim=1)).item()
    return candidates[int(index)]


def compare(
    manual: tuple[Settings, ...],
    evaluate: Callable[[Settings], tuple[Episode, ...]],
    *,
    seed: int,
    failure_penalty: float,
    pool_size: int = 128,
) -> tuple[Search, ...]:
    """Use len(manual) evaluations per method, including three shared initial random designs.

    The evaluator must reset the simulator for every scenario and return one Episode
    per tuning scenario in a fixed order. Test data belong outside this call.
    """
    budget = len(manual)
    if budget < 4 or any(not isinstance(p, Settings) for p in manual) or len(set(manual)) != budget:
        raise ValueError("provide at least four distinct manual settings")
    if type(pool_size) is not int or pool_size < budget:
        raise ValueError("pool_size must cover the budget")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("expected a nonnegative 63-bit seed")
    penalty = scalar("failure_penalty", failure_penalty)
    if penalty <= 0:
        raise ValueError("positive failure_penalty required")
    rng = np.random.default_rng(seed)
    pool = [
        Settings(10 ** rng.uniform(-1, 2), int(rng.integers(2, 7)), rng.uniform(0, 0.18))
        for _ in range(pool_size)
    ]
    count = None

    def trial(settings: Settings) -> Trial:
        nonlocal count
        episodes = tuple(evaluate(settings))
        if not episodes or any(not isinstance(e, Episode) for e in episodes):
            raise ValueError("expected nonempty episode results")
        if count is None:
            count = len(episodes)
        if len(episodes) != count:
            raise ValueError("scenario count changed")
        score = np.mean([e.cost + (penalty if e.failure is not None else 0.0) for e in episodes])
        return Trial(settings, episodes, scalar("score", score))

    baseline = Search("manual", tuple(trial(p) for p in manual))
    random = Search("random", tuple(trial(p) for p in pool[:budget]))
    history = [trial(p) for p in pool[:3]]
    remaining = pool[3:]
    while len(history) < budget:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + len(history))
            proposal = _propose(history, remaining)
        remaining.remove(proposal)
        history.append(trial(proposal))
    return baseline, random, Search("bo", tuple(history))
