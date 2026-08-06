"""Runs portfolios of shoes and collects bankroll trajectories."""

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from .betting import BettingStrategy
from .cards import Shoe
from .engine import BlackjackEngine
from .rules import RuleSet
from .strategy_play import PlayStrategy


@dataclass
class SimulationResult:
    strategy_name: str
    trajectories: np.ndarray
    hands: int
    wagered: float


def run_portfolio(rules: RuleSet, play_strategy: PlayStrategy,
                  betting: BettingStrategy, bankroll: float, shoes: int,
                  rng: np.random.Generator) -> tuple[np.ndarray, int, float]:
    """Play `shoes` shoes, returning the bankroll after each plus totals."""
    engine = BlackjackEngine(rules, play_strategy)
    shoe = Shoe(rules, rng)
    trajectory = np.empty(shoes + 1)
    trajectory[0] = bankroll
    hands = 0
    wagered = 0.0

    for i in range(1, shoes + 1):
        # A broke portfolio stops playing but stays in the sample.
        if bankroll >= rules.table_min:
            result = engine.play_shoe(shoe, betting, bankroll)
            bankroll = max(result.bankroll, 0.0)
            hands += result.hands
            wagered += result.wagered
        trajectory[i] = bankroll

    return trajectory, hands, wagered


def _run_one(args: tuple) -> tuple[np.ndarray, int, float]:
    """Worker entry point: builds its own strategy so nothing warm is pickled."""
    rules, play_factory, betting_factory, bankroll, shoes, child = args
    return run_portfolio(rules, play_factory(rules), betting_factory(rules),
                         bankroll, shoes, np.random.default_rng(child))


def run_simulation(strategy_name: str, rules: RuleSet,
                   play_factory: Callable[[RuleSet], PlayStrategy],
                   betting_factory: Callable[[RuleSet], BettingStrategy],
                   bankroll: float, portfolios: int, shoes: int,
                   seed: int, workers: int = 1) -> SimulationResult:
    """Run `portfolios` independent portfolios, optionally across processes."""
    children = np.random.SeedSequence(seed).spawn(portfolios)
    jobs = [(rules, play_factory, betting_factory, bankroll, shoes, child)
            for child in children]

    if workers < 1:
        workers = os.cpu_count() or 1
    if workers == 1:
        outcomes = [_run_one(job) for job in jobs]
    else:
        # Portfolios share no state, so this is exact — only the per-process
        # memo caches start cold, and they barely carry across portfolios.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(_run_one, jobs, chunksize=1))

    trajectories = np.empty((portfolios, shoes + 1))
    hands = 0
    wagered = 0.0
    for i, (trajectory, portfolio_hands, portfolio_wagered) in enumerate(outcomes):
        trajectories[i] = trajectory
        hands += portfolio_hands
        wagered += portfolio_wagered

    return SimulationResult(strategy_name=strategy_name,
                            trajectories=trajectories, hands=hands,
                            wagered=wagered)
