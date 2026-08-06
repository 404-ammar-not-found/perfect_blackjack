"""Linear Hi-Lo model of the player edge, used as the betting signal.

Play decisions use the exact shoe composition; only bet sizing needs this
approximation. Both constants are the standard published Hi-Lo results for
6-deck S17 3:2 DAS: an off-the-top edge near -0.5% and a slope of roughly
+0.5% of a unit per true count, which holds over the TC range that matters
for betting (about -5 to +10).
"""

BASE_EDGE: float = -0.005
EDGE_PER_TRUE_COUNT: float = 0.005


def betting_edge(true_count: float) -> float:
    """Expected player edge per unit wagered at the given true count."""
    return BASE_EDGE + true_count * EDGE_PER_TRUE_COUNT
