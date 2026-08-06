"""Entry point: run the three betting models and write the figures."""

import sys

from .betting import BetSpreadBetting, FractionalKellyBetting, KellyBetting
from .config import parse_args
from .plotting import plot_comparison, plot_trajectories
from .simulate import run_simulation
from .stats import format_table, summarise
from .strategy_play import basic_strategy_factory, composition_strategy_factory

_BETTING_MODELS = (
    ("Kelly", KellyBetting),
    ("Fractional Kelly", FractionalKellyBetting),
    ("Bet spread", BetSpreadBetting),
)


def main(argv: list[str] | None = None) -> int:
    config, rules = parse_args(argv)

    play_factory = (basic_strategy_factory if config.fast
                    else composition_strategy_factory)

    results = []
    for name, factory in _BETTING_MODELS:
        # Same seed per model so all three see identical shoe sequences.
        results.append(run_simulation(name, rules, play_factory, factory,
                                      config.bankroll, config.portfolios,
                                      config.shoes, config.seed,
                                      config.workers))

    print(format_table([summarise(r, config.bankroll) for r in results]))

    trajectories_path = config.output_dir / "trajectories.png"
    comparison_path = config.output_dir / "comparison.png"
    plot_trajectories(results, config.bankroll, trajectories_path)
    plot_comparison(results, config.bankroll, comparison_path)
    print(f"\nWrote {trajectories_path} and {comparison_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
