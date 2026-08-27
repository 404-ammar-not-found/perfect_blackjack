# perfect_blackjack

A from-scratch simulation of blackjack played mathematically perfectly, in two
senses:

- **Perfect play** — every hit/stand/double/split decision is an exact EV argmax
  over the *actual* remaining shoe composition, not a lookup in a fixed
  basic-strategy table.
- **Perfect betting** — every wager is sized from the Hi-Lo true count, under
  three competing models compared head-to-head: Kelly, fractional Kelly, and a
  real-world bet-spread ramp.

The deliverable is 100 portfolios × 100 shoes per betting model, plotted
honestly: the true distribution of outcomes, including the portfolios that lose.

Default rules: 6 decks, dealer stands soft 17, 3:2 blackjack, double any two,
double after split, 75% penetration. All configurable.

## Install

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

The editable install matters — `python -m perfect_blackjack` will not find the
package otherwise, since the source lives under `src/`.

The install also compiles `src/perfect_blackjack/_cdsolver.cpp`, the C++26 build
of the exact solver, which makes composition-dependent play roughly 100x faster.
It is optional: without a C++26 toolchain the build is skipped with a warning and
the pure-Python solver takes over, producing identical results far more slowly.

## Usage

```bash
# Quick sanity run: basic strategy, small scale (seconds)
python -m perfect_blackjack --fast --portfolios 10 --shoes 10

# Headline figures, fast path (~seconds)
python -m perfect_blackjack --fast

# Exact composition-dependent solver, full scale (~2.5 min on 12 cores)
python -m perfect_blackjack --workers 0

# Rule variations
python -m perfect_blackjack --fast --h17 --decks 8 --penetration 0.8
python -m perfect_blackjack --fast --table-min 25 --table-max 5000
```

An installed `perfect-blackjack` console script does the same thing.

| Flag | Default | Meaning |
|---|---|---|
| `--portfolios` | 100 | Independent bankrolls per betting model |
| `--shoes` | 100 | Shoes played per portfolio |
| `--bankroll` | 10000 | Starting bankroll |
| `--seed` | 12345 | RNG seed; all three models see identical shoes |
| `--output-dir` | `figures` | Where the PNGs are written |
| `--fast` | off | Use the basic-strategy table instead of the exact solver |
| `--workers` | 1 | Parallel processes; `0` uses every core |
| `--decks` | 6 | Decks in the shoe |
| `--h17` | off | Dealer hits soft 17 |
| `--penetration` | 0.75 | Fraction dealt before reshuffle |
| `--table-min` / `--table-max` | 10 / 2000 | Bet limits |

**Performance note.** The exact solver runs in C++ (`_cdsolver.cpp`) and costs
~0.031 s/shoe single-threaded, so the full 100 × 100 × 3 run (30,000 shoes) takes
roughly **16 minutes** on one core. Portfolios share no state, so `--workers`
parallelises them exactly — measured **2.5 minutes** for the full run on 12 cores:

```bash
python -m perfect_blackjack --workers 0
```

Results are seed-identical regardless of worker count, and identical to the
pure-Python solver decision for decision.

The shape of the cost is inherent to composition-dependent play: the memo key is
the remaining-shoe composition, which changes with every card dealt, so caches hit
within a decision's recursion but essentially never across decisions. That is why
both memos are cleared per decision and keyed on cards removed since that
decision's root — a table small enough to stay in cache is worth ~6× over one that
accumulates 23M entries it will never read again. Use `--fast` to iterate in
seconds.

## Figures

Two PNGs land in `--output-dir`:

- **`trajectories.png`** — one subplot per betting model, all 100 bankroll
  trajectories drawn faintly, with the median, a 5th–95th percentile band, and
  the break-even line. The band widths tell the story at a glance: Kelly widest,
  bet-spread next, fractional Kelly tightest.
- **`comparison.png`** — the three models' median trajectories with percentile
  bands overlaid on one axis.

The stats table prints to stdout: EV/hand, EV/100 hands, SD/hand, N0, risk of
ruin, % profitable, and the median/mean/P5/P95 final bankrolls.

## Measured results

100 portfolios × 100 shoes, `--fast` path, 10,000 starting bankroll:

### Performance and risk by betting model

| Betting model | EV/hand | EV/100 hands | Mean final | Median final | SD/hand | N0 (hands) | Risk of ruin | P5 final | P95 final | Portfolios losing | Risk profile |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Kelly | **0.31** | **30.57** | **11,355** | 10,435 | **59.65** | 38,074 | 0% | 5,977 | **20,059** | 47% | High — full-Kelly swings, widest band, worst downside |
| Fractional Kelly | 0.10 | 10.44 | 10,463 | 10,353 | 29.07 | 77,513 | 0% | **7,109** | 14,856 | 46% | Low — smoothest ride, best downside, slowest growth |
| Bet spread | 0.17 | 16.86 | 10,747 | **10,563** | 38.09 | 51,065 | 0% | 6,635 | 15,336 | **43%** | Medium — real-world ramp, best median and fewest losers |

Performance is the first five columns; risk is the rest. N0 is the number of
hands needed for the edge to overtake one standard deviation of luck — the
whole run is ~4,400 hands, so every model sits well inside its noise floor.

Kelly gives the highest growth *and* the highest variance; fractional Kelly is
the smoothest with the best downside; bet-spread sits between — the ordering the
theory predicts, on every axis.

**43–47% of portfolios lose.** That is the honest result, not a bug: a ~1% edge
over ~4,400 hands is a small signal against a large variance, and every
strategy's N0 is 8–19× longer than the whole run. See EXPLANATION.md §8 for the
arithmetic.

**Engine validation:** flat-bet basic strategy over 2,000,000 rounds measures a
house edge of **−0.4271% (SE ±0.081%)** against the published −0.46% for 6-deck
S17 DAS — agreement within one standard error.

## Significance run

A 100 × 100 run cannot settle anything: every strategy's N0 is 8–19× longer than
the run, so the sign of the outcome is mostly luck. `experiments/five_minute.py`
trades the figures for statistical power — 5,000 portfolios × 100 shoes per arm,
111M hands, ~4 minutes on 12 cores, basic-strategy path:

```bash
python experiments/five_minute.py
```

**Q1 — is the counted game +EV?** Edge per unit wagered, measured with a flat
bankroll so nothing compounds and every shoe is an independent sample:

| Arm | Edge/unit | 95% CI | t |
|---|---|---|---|
| Flat bet (control) | −0.3819% ± 0.0219 | [−0.4249, −0.3389] | −17.4 |
| Bet-spread ramp | **+0.5418% ± 0.0351** | [+0.4730, +0.6107] | +15.4 |
| Paired difference | **+$7.32/shoe ± 0.30** | [+6.73, +7.91] | +24.5 |

Counting is worth ~0.92 percentage points and turns the game positive. Not luck.

**Q2 — which betting model grows fastest?** Same shoes per arm, so portfolios are
compared *paired*, which is far tighter than comparing the marginals:

| Model | Mean final | Median | Profit% | Ruin |
|---|---|---|---|---|
| Kelly | **11,028 ± 59** | 10,370 | 54.1% | 0% |
| Fractional Kelly | 10,344 ± 28 | 10,192 | 53.5% | 0% |
| Bet spread | 10,545 ± 35 | **10,550** | **59.1%** | 0% |

Every pairwise difference is significant (|t| ≥ 16): Kelly > bet spread >
fractional Kelly on the mean. But bet-spread wins both the *median* and % of
portfolios profitable — Kelly's higher mean is carried by its right tail, which
is the growth-versus-robustness trade-off stated precisely rather than by
anecdote.

**Open discrepancy.** The control arm puts the 6-deck S17 DAS house edge at
−0.3819% ± 0.0219, a CI that excludes the published −0.46%. The 2M-round
validation above (−0.4271% ± 0.081%) was too noisy to notice. About 0.06pp of
edge is unaccounted for — likely a basic-strategy table cell or a payout/DAS
detail, and it is open.

**Caveat.** These runs use the basic-strategy path. The exact solver is still
~100× slower, so five minutes of it would be *less* conclusive, not more;
CD-optimal is worth on the order of +0.1%/hand on top of these numbers.

## Tests

```bash
pytest            # 106 tests, ~31 s
```

Covers dealer bust probabilities against published values, CD-optimal play
reproducing the basic-strategy table off a fresh shoe, Hi-Lo count maths, bet
sizing per model, engine payout resolution, and the millions-of-rounds
statistical validation above (`@pytest.mark.slow`, not deselected). Every
CD assertion runs against both the C++ and pure-Python solvers, which must agree
on every decision and produce identical bankroll trajectories; the C++ cases skip
cleanly if the extension was not built.

## Layout

```
src/perfect_blackjack/
  cards.py          Shoe: multi-deck, penetration, Hi-Lo running/true count
  rules.py          RuleSet dataclass
  hand.py           Hand totals, soft/hard, blackjack, split eligibility
  dealer.py         exact dealer final-total distribution (memoised recursion)
  strategy_play.py  basic-strategy table + composition-dependent EV solver
  edge.py           linear Hi-Lo true-count -> edge model (betting signal only)
  betting.py        Kelly, FractionalKelly, BetSpread
  engine.py         round/shoe play, payout resolution
  simulate.py       N portfolios x M shoes, trajectory collection
  stats.py          EV, SD, N0, risk of ruin, % profitable
  plotting.py       trajectory + comparison figures
  config.py         defaults and CLI
tests/
```

## Further reading

- **[EXPLANATION.md](EXPLANATION.md)** — the mathematics: why the game is
  beatable at all, the dealer recursion, the CD-optimal EV equations with a
  worked decision flip, Hi-Lo derivation, the Kelly derivation and the ¾-growth
  /¼-variance result for half-Kelly, N0 and risk of ruin, and why some
  portfolios honestly lose.
- **[PLAN.md](PLAN.md)** — the approved project spec.
