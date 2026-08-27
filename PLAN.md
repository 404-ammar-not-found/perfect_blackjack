# Perfect Blackjack Simulator — Project Plan

## Context

The repo (`perfect_blackjack`) is empty apart from a README, LICENSE, and a
Python-flavoured `.gitignore`. The goal is to build a from-scratch Python
simulation of blackjack played **mathematically perfectly** in two senses:

1. **Perfect play** — every hit/stand/double/split decision maximises expected
   value given the *exact* remaining-shoe composition (composition-dependent
   optimal, not a fixed table).
2. **Perfect betting** — each round wagers an optimal amount driven by the
   count/edge, using three betting models compared head-to-head.

The headline deliverable is a **figure of 100 portfolios each playing 100 shoes**,
per betting strategy, showing bankroll trajectories — plus edge/risk statistics
and a 3-strategy comparison (3 × 100 shoes = the "300 games").

### Confirmed decisions (from Q&A)
- **Betting models:** compare all three — Kelly, Fractional Kelly, Bet-spread ramp.
- **Play:** full composition-dependent optimal (exact EV from remaining shoe).
- **Rules:** standard 6-deck, dealer **stands soft 17**, **3:2** blackjack,
  double any two, double-after-split, ~75% penetration — all configurable.
- **Game unit:** one "game" = one full shoe (~50–80 hands). 100 games = 100 shoes.
- **Honesty:** plot the *true* distribution of all 100 trajectories. Most trend
  up; some lose. Report **% of portfolios profitable** and **risk of ruin**.
  We do NOT rig the sim to "always win" — over finite hands a ~0.5–1.5% edge
  still produces losing trajectories, and that honest result is the point.

## Architecture

Pure-Python package (NumPy + Matplotlib), pluggable strategy interfaces.

```
perfect_blackjack/
  cards.py          # Card/Rank, Shoe: multi-deck, penetration, Hi-Lo running/true count
  rules.py          # RuleSet dataclass (decks, S17/H17, BJ payout, DAS, resplits, surrender, pen)
  hand.py           # Hand: totals, soft/hard, blackjack, bust, split eligibility
  dealer.py         # dealer play + EXACT dealer final-total distribution (memoised recursion)
  strategy_play.py  # composition-dependent optimal: EV of stand/hit/double/split -> best action
  edge.py           # per-round edge/EV estimate from true count (Hi-Lo linear model) — betting signal
  betting.py        # BettingStrategy interface + Kelly, FractionalKelly, BetSpread
  engine.py         # play one round; play a full shoe; resolve payouts against bankroll
  simulate.py       # run N portfolios x M shoes per strategy; collect trajectories + raw stats
  stats.py          # edge/hand, SD, N0, risk of ruin, % profitable, final-bankroll distribution
  plotting.py       # trajectory figure (100 portfolios/strategy) + comparison figure
  config.py         # defaults + CLI args (portfolios, shoes, bankroll, rules, strategy set)
  __main__.py       # entry point: `python -m perfect_blackjack`
tests/              # correctness + statistical validation (see Verification)
requirements.txt    # numpy, matplotlib  (optional: numba for speed)
```

## Key algorithms

### Composition-dependent optimal play (`strategy_play.py`, `dealer.py`)
The core is an exact EV solver over the remaining-shoe rank-count vector
(10 buckets: 2..9, T-group, A):
- **Dealer distribution:** recursion over remaining composition giving
  P(dealer final = 17,18,19,20,21,bust) for a given upcard; memoised on
  (upcard, composition-signature). Respects S17/H17.
- **EV(stand):** dot product of dealer distribution vs player total.
- **EV(hit):** for each drawable rank (weighted by composition), recurse into
  best-of(stand, hit) on the resulting hand; bust = −1.
- **EV(double):** draw exactly one card, ×2 stake, then forced stand.
- **EV(split):** exact but bounded by configured resplit limit — the expensive
  branch; see Performance risk for the mitigation/fallback.
- Chosen action = argmax over legal actions. Off the top of a fresh 6-deck shoe
  this MUST reproduce the published basic-strategy table (a key correctness test).

### Card counting + edge signal (`cards.py`, `edge.py`)
- Hi-Lo running count updated per card dealt; **true count = running / decks
  remaining**.
- Betting edge for the next round ≈ base off-the-top edge (≈ −0.5% for these
  rules) + TC × ~0.5%/TC (standard Hi-Lo linear model). This is the signal all
  three betting models consume. (Play does not need it — play uses exact
  composition. Documented as the pragmatic, accurate betting signal.)

### Betting models (`betting.py`)
All return a bet in table units, clamped to [table_min, table_max] and to
available bankroll (Kelly compounds on current bankroll):
- **Kelly:** f* = edge / variance (blackjack per-unit variance ≈ 1.3);
  bet = f* × bankroll.
- **Fractional Kelly:** λ × f* (default λ = 0.5) — much lower risk of ruin.
- **Bet-spread ramp:** TC → units lookup (e.g. TC≤1→1u … TC≥5→12u), what real
  counters use; bounded by table limits.

### Simulation + figure (`simulate.py`, `plotting.py`)
- For each strategy: 100 portfolios, each starting at a fixed bankroll, each
  playing 100 shoes; record bankroll after every shoe (and optionally per hand).
- **Main figure:** one subplot per strategy, all 100 trajectories (x = shoes
  0–100, y = bankroll), with median + percentile bands and the break-even line.
- **Comparison figure:** the three strategies' median/mean trajectories with
  risk bands, plus a stats table.
- **Stats (`stats.py`):** EV/hand, hourly EV, SD, N0 (hands to overcome 1 SD),
  risk of ruin, % of portfolios ending profitable, final-bankroll distribution.

## Performance risk & mitigation (READ FIRST)
Full composition-dependent EV per decision across ~100 portfolios × 100 shoes ×
3 strategies (~1–2M hands, each with a multi-branch recursion) is the primary
risk — naive pure Python could take hours, and exact split EV is the heaviest
branch. Mitigations, in order:
1. Memoise dealer and player recursions on composition signatures.
2. Make the player strategy **pluggable** with a fast `basic_strategy` baseline
   used for validation and quick runs; CD-optimal is the headline path.
3. Bound/approximate split recursion (configurable resplit depth).
4. Optional NumPy-vectorised dealer distribution; optional `numba` JIT.
5. Scale is fully configurable — validate at small scale (e.g. 10×10) first,
   then run the full 100×100. Reduce counts or cache aggressively if needed.

## Verification
- **Unit correctness:**
  - Dealer bust probabilities per upcard match published values (overall bust
    ≈ 28.3%); S17 vs H17 sanity.
  - CD-optimal action off a fresh 6-deck shoe reproduces the standard
    basic-strategy table across hard/soft/pair hands (strongest single check).
  - Hi-Lo running/true-count maths on known sequences.
  - Each betting model returns expected bets for sample (edge, bankroll, TC).
- **Statistical validation:** flat-bet CD-optimal over millions of hands yields
  a house edge ≈ −0.46% for these rules — validates the whole engine end-to-end.
- **End-to-end:** `python -m perfect_blackjack` runs the sim, writes both
  figures to disk, and prints the stats table. Manually sanity-check that Kelly
  shows highest growth + highest variance, fractional Kelly is smoother, and
  bet-spread sits between — and that some trajectories honestly lose.

## Milestones
1. Scaffolding: package layout, `RuleSet`, `Card`/`Shoe`/`Hand`, `requirements.txt`.
2. Dealer distribution + CD-optimal solver + basic-strategy baseline; unit tests.
3. Hi-Lo counting + edge model; the three betting strategies; unit tests.
4. Round/shoe engine + bankroll resolution; statistical-validation test.
5. Simulation harness + stats module.
6. Plotting: trajectory figure + comparison figure.
7. CLI, README usage, small-scale validation run, then full 100×100 run.

## Dependencies
`numpy`, `matplotlib` (required); `numba` optional for speed. Python 3.10+.