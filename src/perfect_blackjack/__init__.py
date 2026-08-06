"""Simulation of blackjack played with composition-dependent optimal strategy
and count-driven optimal bet sizing."""

from .cards import Shoe
from .hand import Hand
from .rules import RuleSet

__version__ = "0.1.0"

__all__ = ["RuleSet", "Shoe", "Hand", "__version__"]
