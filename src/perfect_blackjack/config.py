"""Simulation settings and the command-line interface."""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

from .rules import RuleSet


@dataclass
class SimConfig:
    portfolios: int = 100
    shoes: int = 100
    bankroll: float = 10000.0
    seed: int = 12345
    fast: bool = False
    workers: int = 1
    output_dir: Path = field(default_factory=lambda: Path("figures"))


def parse_args(argv: list[str] | None = None) -> tuple[SimConfig, RuleSet]:
    defaults = SimConfig()
    rule_defaults = RuleSet()

    parser = argparse.ArgumentParser(
        prog="perfect_blackjack",
        description="Simulate blackjack with composition-dependent optimal "
                    "play and count-driven bet sizing.")
    parser.add_argument("--portfolios", type=int, default=defaults.portfolios)
    parser.add_argument("--shoes", type=int, default=defaults.shoes)
    parser.add_argument("--bankroll", type=float, default=defaults.bankroll)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--fast", action="store_true",
                        help="use basic strategy instead of the exact solver")
    parser.add_argument("--workers", type=int, default=defaults.workers,
                        help="parallel processes; 0 uses every core")
    parser.add_argument("--decks", type=int, default=rule_defaults.decks)
    parser.add_argument("--h17", action="store_true",
                        help="dealer hits soft 17")
    parser.add_argument("--penetration", type=float,
                        default=rule_defaults.penetration)
    parser.add_argument("--table-min", type=float,
                        default=rule_defaults.table_min)
    parser.add_argument("--table-max", type=float,
                        default=rule_defaults.table_max)

    args = parser.parse_args(argv)

    config = SimConfig(portfolios=args.portfolios, shoes=args.shoes,
                       bankroll=args.bankroll, seed=args.seed, fast=args.fast,
                       workers=args.workers, output_dir=args.output_dir)
    rules = RuleSet(decks=args.decks, dealer_hits_soft_17=args.h17,
                    penetration=args.penetration, table_min=args.table_min,
                    table_max=args.table_max)
    return config, rules
