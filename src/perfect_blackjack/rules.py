"""Table rules for a blackjack game."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RuleSet:
    """Standard 6-deck, dealer stands soft 17, 3:2 blackjack."""

    decks: int = 6
    dealer_hits_soft_17: bool = False
    blackjack_payout: float = 1.5
    double_any_two: bool = True
    double_after_split: bool = True
    max_splits: int = 3
    surrender: bool = False
    penetration: float = 0.75
    table_min: float = 10.0
    table_max: float = 2000.0
