# The Mathematics of Perfect Blackjack

This document derives what the code in `src/perfect_blackjack/` actually computes.
Every formula below corresponds to a specific function; every number quoted as
"measured" came out of this simulator, not a textbook.

Notation: a **composition** is the 10-vector
$c = (c_1, c_2, \dots, c_{10})$ of cards remaining in the shoe, where index 1 is
the ace and index 10 is the ten-group (T/J/Q/K). A fresh 6-deck shoe is
$c = (24, 24, \dots, 24, 96)$, $N = \sum_i c_i = 312$. This is the
`tuple[int, ...]` passed everywhere in the code (`cards.Shoe.composition`).

---

## 1. Why blackjack is beatable at all

Almost every casino game is a sequence of **independent trials**. A roulette
wheel has no memory: $P(\text{red})=18/37$ on every spin regardless of history.
Craps re-rolls the same dice. For independent trials with a fixed negative
expectation $\mu < 0$, the expected profit after $n$ bets of size $w_k$ is

$$\mathbb{E}\left[\sum_{k=1}^{n} X_k\right] = \mu \sum_{k=1}^{n} w_k < 0$$

and this holds **whatever** the $w_k$ are — including bet sizes chosen as
functions of the entire past. No staking system can turn a negative-expectation
independent-trial game positive; you can only reshape the variance. That is why
Martingale and its relatives are arithmetic, not strategy.

Blackjack breaks the independence assumption. Cards are dealt **without
replacement** from a finite shoe. Once a card is dealt it cannot come again
until the shuffle, so the composition $c$ drifts as the shoe is consumed, and
the player's expectation is a function of that composition:

$$e = e(c)$$

The drift is not symmetric in its effect. Removing a low card and removing a
ten are not equal-and-opposite in consequence, because the rules are asymmetric:

- The dealer must hit stiff totals (12–16) and has no choice; the player may
  stand. A ten-rich shoe busts the dealer's forced draws more often than it
  hurts the player, who can simply decline to draw.
- A natural pays **3:2** but is lost at only 1:1. Naturals require an ace and a
  ten, so a shoe rich in aces and tens pays the player asymmetrically more.
- Doubling is the player's option alone, and it is most profitable when tens
  are plentiful.
- Insurance and (where offered) surrender are player-side options whose value
  rises with ten density.

Every one of these asymmetries points the same way: **tens and aces favour the
player, low cards favour the dealer.** So $e(c)$ is not merely variable, it is
variable in a *predictable, observable* direction. Some compositions carry
$e(c) > 0$. The entire game is: identify those compositions, and bet more money
into them than into the others.

Two distinct exploitations follow, and this project implements both:

1. **Perfect play** — choose the action maximising EV under the *exact* $c$
   (Sections 2–3).
2. **Perfect betting** — size the wager to the edge $e(c)$ (Sections 4–6).

They are separable. Play affects the edge by roughly a tenth of a percent;
betting is where the money is. But only exact play makes the quoted edge honest.

---

## 2. The exact dealer distribution

Everything reduces to one object: the probability distribution of the dealer's
final total, given an upcard and a composition. `dealer.DealerSolver` computes
it exactly, by recursion, with no simulation and no table lookup.

### 2.1 State and recursion

The dealer's hand is summarised by two numbers — the hard total $h$ (the sum of
ranks, aces counted as 1) and a flag $s$ for whether an ace is held — plus the
remaining composition $c$. Define

$$D(h, s, c) \in \Delta(\{17, 18, 19, 20, 21, \text{bust}\})$$

as the distribution of the dealer's final total from that state. Let the
displayed total be

$$T(h, s) = \begin{cases} h + 10 & \text{if } s \text{ and } h + 10 \le 21 \\ h & \text{otherwise}\end{cases}$$

("usable ace"). Then:

**Base cases.**

$$D(h,s,c) = \delta_{\text{bust}} \quad\text{if } T(h,s) > 21$$

$$D(h,s,c) = \delta_{T(h,s)} \quad\text{if } T(h,s) > 17, \text{ or } T(h,s) = 17 \text{ and the hand is not soft-17-under-H17}$$

The soft-17 clause is the only rule dependence. Under S17 the dealer stands on
every 17. Under H17 a *soft* 17 — one where the ace is being counted as 11 —
is hit instead. In code this is exactly:

```python
stands_here = total > 17 or (
    total == 17 and not (usable_ace and self.rules.dealer_hits_soft_17))
```

**Recursive case.** Otherwise the dealer must draw, and each rank $r$ is drawn
with probability equal to its share of what remains:

$$D(h, s, c) \;=\; \sum_{r=1}^{10} \frac{c_r}{N} \; D\big(h + r,\; s \lor [r = 1],\; c - e_r\big), \qquad N = \sum_i c_i$$

where $e_r$ is the unit vector on rank $r$. Note $c - e_r$: **the drawn card is
removed from the pool before recursing.** This single subtraction is what makes
the result composition-dependent rather than a fixed table. If one instead used
a constant probability $p_r = c_r/N$ at every depth — the infinite-deck
assumption — one would get the published basic-strategy numbers, which are
correct on average and wrong for any specific shoe. Dealing a 5 to the dealer
genuinely makes the *next* 5 less likely, and over a four- or five-card draw
sequence that compounds.

### 2.2 Conditioning on "no dealer natural"

There is a subtlety the code handles explicitly. When the upcard is an ace or a
ten, the dealer might already have a natural — but the round would have ended
immediately in that case. So the distribution used for play decisions must be
conditioned on the hole card *not* completing a natural. `distribution()` does
this by dropping the partner rank and renormalising over what remains:

$$D^{*}(u, c) \;=\; \sum_{r \ne p} \frac{c_r}{N - c_p}\; D\big(u + r, \dots, c - e_r\big)$$

where $p = 10$ if the upcard is an ace, $p = 1$ if the upcard is a ten, and no
conditioning at all otherwise. Getting this wrong silently biases every EV
against a ten or ace upcard.

Measured off a fresh 6-deck S17 shoe (`DealerSolver.distribution`, probabilities
of 17/18/19/20/21/bust):

| Upcard | 17 | 18 | 19 | 20 | 21 | **bust** |
|---|---|---|---|---|---|---|
| 6 | .1655 | .1062 | .1064 | .1016 | .0974 | **.4229** |
| 2 | .1399 | .1347 | .1299 | .1239 | .1183 | **.3534** |
| 10 | .1207 | .1204 | .1207 | .3705 | .0375 | **.2301** |
| A | .1885 | .1890 | .1886 | .1891 | .0776 | **.1672** |

The classic shape is all there: the 6 is the dealer's worst card (42% bust), the
ace the best. The 10-upcard row spikes at 20 (.3705) because the ten-group is
16/52 of the deck. The ace and ten rows are conditioned on no natural, which is
why their bust rates read lower than the unconditional figures often quoted.

### 2.3 Why memoisation is required, and why it must be bounded

The recursion branches 10 ways per draw and the dealer can draw many cards, so
the naive tree is exponential. But the *state* space is small along any single
decision: many draw orders reach the same $(h, s, c)$. Memoising on
$(h, s, c)$ collapses the tree into a DAG and makes each decision tractable.
That is the `self._memo` dict keyed on exactly `(hard, soft, comp)`.

The subtlety — found by profiling, not by reading — is that this cache is
useful **within** a decision and nearly worthless **across** decisions. Because
the key embeds the whole composition, the moment one more card is dealt every
key from the previous round becomes unreachable. The memo therefore grows
without bound while its hit rate against new rounds is essentially zero. Left
unbounded it reached **17.1 M entries and multi-gigabyte RSS**, and per-shoe
solve time *degraded* from 2.34 s to 10.78 s as dict growth and GC pressure
mounted. Capping it (`MEMO_LIMIT = 200_000`, cleared wholesale on overflow)
gives **3.55 s/shoe, flat** — first-five-shoe mean 3.40 s versus last-five
3.46 s — at **0.21 GB** peak. Smaller caps beat larger ones empirically
(200 k: 66.3 s vs 3 M: 74.2 s over 20 shoes), which is the signature of a cache
whose entries never recur.

---

## 3. Composition-dependent optimal play

With $D^{*}$ in hand, the player's decision is a finite argmax.
`strategy_play.CompositionDependentStrategy` evaluates each legal action.

### 3.1 The action EVs

Write the player's state as hard total $h$, ace flag $a$, dealer upcard $u$,
composition $c$, and $T = T(h,a)$ as before.

**Stand.** The hand is final; score it against the dealer distribution.

$$\mathrm{EV}_{\text{stand}} = \underbrace{D^{*}_{\text{bust}}}_{\text{win}} + \sum_{d \in \{17..21\}} D^{*}_{d}\,\mathrm{sgn}(T - d)$$

i.e. $+1$ for each dealer total the player beats, $-1$ for each that beats the
player, $0$ on a push, and $+1$ on a dealer bust. If $T > 21$ the value is $-1$
outright.

**Hit.** Draw one card, then play on optimally:

$$\mathrm{EV}_{\text{hit}} = \sum_{r=1}^{10} \frac{c_r}{N}\; V\big(h + r,\; a \lor [r=1],\; u,\; c - e_r\big)$$

$$V(h, a, u, c) = \max\big(\mathrm{EV}_{\text{stand}},\; \mathrm{EV}_{\text{hit}}\big), \qquad V = -1 \text{ if } T > 21$$

$V$ is the recursive value function `_best()`: at every future node the player
again chooses the better of standing and drawing. This is what "optimal" means
— not a fixed policy, but a policy defined by its own optimality at every
descendant state. The composition is depleted at each step, so a hand that
draws three cards is evaluated against a shoe genuinely three cards lighter.

**Double.** Exactly one card, doubled stake, then forced to stand:

$$\mathrm{EV}_{\text{double}} = 2 \sum_{r=1}^{10} \frac{c_r}{N}\; \mathrm{EV}_{\text{stand}}\big(h + r,\; a \lor [r=1],\; u,\; c - e_r\big)$$

Note the $\mathrm{EV}_{\text{stand}}$, not $V$ — doubling forfeits the right to
draw again, and that forfeiture is precisely why doubling is not always right
even when the first card is favourable.

**Split.** Two hands, each staked at the original bet:

$$\mathrm{EV}_{\text{split}} = 2 \sum_{r=1}^{10} \frac{c_r}{N} \times \begin{cases} \mathrm{EV}_{\text{stand}}(p + r, \dots) & p = 1 \text{ (split aces get one card)} \\ \max\big(V(p+r,\dots),\, \mathrm{EV}_{\text{double}}(p+r,\dots)\big) & \text{DAS allowed} \\ V(p + r, \dots) & \text{otherwise} \end{cases}$$

for a pair of rank $p$, with resplitting handled by recursing when the drawn
card matches $p$ and depth permits. Two deliberate approximations live here and
are marked in the source: each split hand is valued **independently** against
the same composition (exact joint depletion across simultaneous hands is not
modelled), and resplit depth is bounded by `max_split_depth`. Split is by far
the most expensive branch; these bounds are the price of tractability.

**Surrender**, when the rules enable it, is the constant $-0.5$.

**The decision** is then simply

$$a^{*} = \arg\max_{a \in \mathcal{A}} \mathrm{EV}_a(h, a, u, c)$$

over the legal action set — that is `max(options, key=...)` in `decide()`.

### 3.2 Why this beats a fixed table — a worked example

A basic-strategy table is the argmax computed **once**, against the average
composition of a fresh shoe. It is a constant function of $(h, a, u)$. The
CD-optimal solver is a function of $(h, a, u, c)$. Wherever the two disagree,
the table is leaving EV on the floor.

The canonical case is **hard 16 versus a ten upcard**, the worst hand in
blackjack. Below are exact EVs from this solver, starting from a 6-deck shoe
with the player's 10 and 6 and the dealer's ten removed, then progressively
removing low cards (ranks 2–6) to simulate a ten-rich shoe:

| low cards removed | Hi-Lo TC | EV(stand) | EV(hit) | argmax |
|---|---|---|---|---|
| 0 | −0.34 | −0.5408 | **−0.5326** | HIT |
| 5 | +0.51 | −0.5462 | **−0.5443** | HIT |
| 10 | +1.40 | **−0.5522** | −0.5564 | **STAND** |
| 20 | +3.25 | **−0.5661** | −0.5819 | **STAND** |
| 40 | +7.37 | **−0.6030** | −0.6386 | **STAND** |

The decision **flips** between TC +0.5 and +1.4. The mechanism is visible in the
two columns: as tens accumulate, standing gets worse (the dealer's 20 becomes
more likely) — but hitting gets worse *faster*, because the cards that would
save a 16 are exactly the low cards being removed. The two curves cross, and a
fixed table cannot represent a crossing. A table must commit to one side; this
one commits to HIT, which is right off the top and wrong for a large fraction of
the shoe's life — precisely the fraction where the counter has the most money on
the table. That is the whole argument for composition-dependent play in one row
of numbers.

(The flip point here brackets the published Hi-Lo index of 0 for this decision.
It sits slightly high because this constructed family removes *only* ranks 2–6,
which is not how a real shoe depletes; the point is the crossing, not the index.)

Two sanity properties follow, and both are enforced by the test suite: off a
**fresh** shoe the argmax must reproduce the published 6-deck S17 DAS
basic-strategy table across hard, soft and pair hands (it does — that is the
strongest single correctness check in the project), and the dealer bust
probabilities must match published values.

---

## 4. Hi-Lo counting

The exact solver knows $c$ perfectly, so it needs no count. But a *bet* must be
sized **before** the cards are dealt, from information a human could plausibly
carry, and running the full solver over every rank to price the next round would
be both circular and slow. Hi-Lo is the compression.

### 4.1 Why the tags are what they are

Each rank $r$ gets an integer tag $\tau_r$, and `cards.HI_LO_VALUES` is:

$$\tau_r = \begin{cases} +1 & r \in \{2,3,4,5,6\} \\ 0 & r \in \{7,8,9\} \\ -1 & r \in \{10, \text{A}\}\end{cases}$$

The tag is a coarse quantisation of each rank's **effect of removal** — how much
the player's edge moves when one card of that rank leaves the shoe. Removing a
5 helps the player most (it is the card that most reliably rescues a dealer
stiff); removing a ten or ace hurts most (fewer naturals, fewer good doubles,
fewer dealer busts). The 7–8–9 group sits near zero. Hi-Lo rounds the true
effect-of-removal vector to $\{-1, 0, +1\}$, which costs a little correlation
with the real edge and buys the ability to count at table speed.

### 4.2 Balanced vs unbalanced

Hi-Lo is **balanced**: the tags sum to zero over a complete deck,

$$\sum_{r} n_r \tau_r = 4(1{+}1{+}1{+}1{+}1) + 4(0{+}0{+}0) + 16(-1) + 4(-1) = 20 - 20 = 0$$

using 16 tens and 4 of each other rank. Two consequences. First, the running
count over a *fully dealt* shoe returns to exactly 0 — a free invariant, and one
the tests assert. Second, and more importantly, a balanced count's zero point is
meaningful: RC = 0 means the remaining shoe has the same proportions as a fresh
one, so the edge is the off-the-top edge. Unbalanced counts (KO and friends)
deliberately break this so the player never has to divide — their pivot is
baked into the tags — at the cost of an offset that shifts with the number of
decks. This project uses the balanced form because it needs a calibrated,
divisible number rather than a threshold.

### 4.3 Running versus true count

The **running count** is the sum of tags over all cards seen:

$$\mathrm{RC} = \sum_{\text{dealt } j} \tau_{r_j}$$

It is maintained incrementally in `Shoe.deal`. But RC alone is not comparable
across shoe depth, and this is the crux. RC = +6 with one deck left is a very
different shoe from RC = +6 with six decks left. In the first case six surplus
high cards are concentrated in 52 cards; in the second they are diluted across
312. What matters to the edge is the *concentration* — the surplus per unit of
remaining shoe. Hence the **true count**:

$$\mathrm{TC} = \frac{\mathrm{RC}}{\text{decks remaining}}, \qquad \text{decks remaining} = \max\!\left(\frac{N}{52},\, 0.5\right)$$

Dividing by decks remaining is a *density normalisation*. Concretely: RC counts
the surplus of high cards over low; dividing by decks converts a raw surplus
into a per-deck excess, which is what actually shifts the probabilities in the
recursion of Section 2. This makes TC comparable at any penetration, which is
the only reason a single linear edge model can work across the whole shoe.

The `max(..., 0.5)` floor is a guard, not theory: as $N \to 0$ the quotient
diverges and would produce absurd bet sizes off a handful of cards. Since the
shoe reshuffles at 75% penetration (`RuleSet.penetration`), roughly 1.5 decks
always remain and the floor is never reached in practice — it exists so the
function is total.

---

## 5. The edge model

`edge.betting_edge` is the whole model:

$$e(\mathrm{TC}) = e_0 + \beta \cdot \mathrm{TC}, \qquad e_0 = -0.005,\quad \beta = +0.005$$

Read: the player is 0.5% behind off the top and gains about half a percent of a
unit per true count, so break-even is around TC +1 and each further point is
worth another +0.5%.

**Empirical basis.** Both constants are the standard published Hi-Lo results for
6-deck S17 3:2 DAS, and $e_0$ is independently confirmed by this simulator:
flat-bet basic strategy over **2,000,000 rounds** measured a house edge of
**−0.4271% (SE ±0.081%)** against the published −0.46% — agreement within one
standard error. The slope $\beta$ is the linear-regression coefficient of edge
on TC, which holds well because the effect-of-removal relationship being
approximated is itself nearly linear in the density of high cards over the TC
range that matters for betting (roughly −5 to +10).

**Its limits — honestly.** This is a fitted line, not a theorem.

- **Linearity fails at the extremes.** At very high TC the relationship bends;
  the shoe runs out of cards to be favourable with, and the model over-promises.
  Beyond about TC +10 it should not be trusted.
- **It ignores composition beyond the count.** Two shoes with identical TC can
  carry different real edges — ace density in particular, since aces drive the
  3:2 natural but are tagged identically to tens. Ace-side counts exist for
  exactly this reason.
- **It is a betting model, not a playing model.** The rule-specific corrections
  (surrender indices, insurance, S17/H17) are not in it.
- **It is calibrated for one rule set.** Change `--decks` or pass `--h17` and
  $e_0$ moves while the constants do not.

Two structural facts keep this from contaminating the results. First, play
never consults it — the CD solver uses exact composition, so the headline edge
is not an artefact of this line. Second, **outcomes are never drawn from it**:
every hand is resolved from real dealt cards through `engine.play_round`. The
edge model influences the simulation only through bet *size*. A miscalibrated
$\beta$ would make the bet ramp suboptimal; it could not manufacture a profit.

---

## 6. The Kelly criterion

### 6.1 Derivation

Kelly asks a different question from expected-profit maximisation. Bankrolls
compound multiplicatively, so what matters over many rounds is the **geometric**
growth rate, and the quantity to maximise is $\mathbb{E}[\log B]$ — equivalently
the exponential growth rate $g$ of the bankroll. (Maximising $\mathbb{E}[B]$
instead yields the absurd answer "bet everything", which has $\mathbb{E}[B]$
maximal and $\mathbb{E}[\log B] = -\infty$: certain ruin.)

Bet a fraction $f$ of bankroll on a wager returning $X$ per unit staked, with
$\mathbb{E}[X] = e$ (the edge) and $\mathrm{Var}(X) = \sigma^2$. After one round
$B_1 = B_0(1 + fX)$, so

$$g(f) = \mathbb{E}[\log(1 + fX)]$$

For $fX$ small — true here, since $f$ is a fraction of a percent — expand the
logarithm to second order, $\log(1+z) \approx z - z^2/2$:

$$g(f) \approx \mathbb{E}\!\left[fX - \tfrac{1}{2}f^2X^2\right] = f e - \tfrac{1}{2}f^2\,\mathbb{E}[X^2] \approx f e - \tfrac{1}{2}f^2\sigma^2$$

(using $\mathbb{E}[X^2] = \sigma^2 + e^2 \approx \sigma^2$, since $e \sim 0.01$
and $\sigma^2 \sim 1.3$). This is a downward parabola in $f$. Differentiate and
set to zero:

$$\frac{dg}{df} = e - f\sigma^2 = 0 \;\Longrightarrow\; \boxed{f^{*} = \frac{e}{\sigma^2}}$$

with maximal growth rate

$$g(f^{*}) = \frac{e^2}{2\sigma^2}$$

Growth is quadratic in edge and inversely proportional to variance. `betting.py`
implements exactly this:

```python
return self._clamp(max(edge, 0.0) / HAND_VARIANCE * bankroll, bankroll)
```

with `HAND_VARIANCE = 1.3`, and `bankroll` re-read every round — Kelly compounds
on the *current* bankroll, which is what makes it self-correcting after losses.

### 6.2 Why $\sigma^2 \approx 1.3$, not the coin-flip form

Kelly is often quoted as $f^{*} = 2p - 1$ or $f^* = \text{edge}/\text{odds}$.
Those are special cases of $e/\sigma^2$ for a bet that pays $\pm 1$. For such a
bet, $\mathrm{Var}(X) = \mathbb{E}[X^2] - e^2 = 1 - e^2 \approx 1$, so the
variance quietly disappears from the formula. It is legitimate to drop a
denominator of 1.

Blackjack does not pay $\pm 1$. The payoff distribution is genuinely spread:

- **Doubles** stake and resolve at $\pm 2$. A $\pm 2$ outcome contributes four
  times the squared deviation of a $\pm 1$ outcome.
- **Splits** put two (or under resplits, up to four) stakes at risk in one
  round, so the round's outcome ranges over $\pm 2$, $\pm 4$ and combinations.
- **Naturals** pay $+1.5$, an off-lattice outcome that widens the distribution
  on the win side.

Aggregating these against their frequencies gives per-unit variance around
1.25–1.35 for standard rules; 1.3 is the conventional figure and the one in
`HAND_VARIANCE`. The consequence is direct: using $\sigma^2 = 1$ would
**overbet by 30%**, and because $g(f)$ is a parabola through the origin with
root at $2f^*$, overbetting by enough eventually drives growth negative while
raising variance the whole way. The denominator is not cosmetic.

The simulation confirms the magnitude independently. Measured SD per hand for
the Kelly runs is **59.65** against a mean bet on the order of 50 units — a
per-unit standard deviation comfortably above 1, i.e. variance above 1, exactly
as the doubles-splits-naturals argument predicts.

### 6.3 Fractional Kelly: ¾ the growth at ¼ the variance

Full Kelly is growth-optimal but brutal: it maximises a long-run rate while
tolerating enormous drawdowns, and it is fragile to exactly the thing this
project has in Section 5 — an estimated, imperfect edge. Overestimate $e$ and
you overbet, and the penalty is asymmetric. So bet $f = \lambda f^{*}$ for
$\lambda < 1$. `FractionalKellyBetting` defaults to $\lambda = 0.5$.

Substitute into the growth function:

$$g(\lambda f^{*}) = \lambda f^{*}e - \tfrac{1}{2}\lambda^2 f^{*2}\sigma^2 = \lambda\frac{e^2}{\sigma^2} - \frac{\lambda^2}{2}\frac{e^2}{\sigma^2} = \frac{e^2}{\sigma^2}\left(\lambda - \frac{\lambda^2}{2}\right)$$

At $\lambda = 1$ the bracket is $\tfrac{1}{2}$, recovering $g^* = e^2/2\sigma^2$.
At $\lambda = \tfrac{1}{2}$:

$$\lambda - \frac{\lambda^2}{2} = \frac{1}{2} - \frac{1}{8} = \frac{3}{8} \;=\; \frac{3}{4}\times\frac{1}{2}$$

$$\frac{g(f^{*}/2)}{g(f^{*})} = \frac{3/8}{1/2} = \boxed{\tfrac{3}{4}}$$

Meanwhile the variance of the log-bankroll per round is
$\mathrm{Var}(fX) = f^2\sigma^2$, which under $f \to f/2$ becomes

$$\frac{(f^{*}/2)^2\sigma^2}{f^{*2}\sigma^2} = \boxed{\tfrac{1}{4}}$$

**Half-Kelly keeps three quarters of the growth for one quarter of the
variance.** That trade is why almost nobody serious plays full Kelly. The
asymmetry comes straight from the parabola: near its peak, $g$ is flat (the
derivative is zero *at* $f^*$), so moving off the optimum costs almost nothing
in growth — while variance, which is quadratic with no such flat spot, falls
immediately.

The simulator reproduces this. Measured per-hand SD: Kelly **59.65**,
fractional Kelly **29.07** — a ratio of 0.487, i.e. half the SD and a quarter
the variance, as derived. Measured EV/hand: 0.31 versus 0.10. (The realised
growth ratio is below the theoretical ¾ because the `table_min` clamp binds far
more often on the smaller half-Kelly bets, and because 100 shoes is nowhere near
long enough to measure a growth rate — see Section 8.)

### 6.4 The bet-spread ramp

`BetSpreadBetting` is neither Kelly nor an approximation to it — it is what
counters actually play. A step function of TC in table units:

$$u(\mathrm{TC}) = \begin{cases} 1 & \mathrm{TC} \le 1 \\ 2 & \mathrm{TC} \le 2 \\ 4 & \mathrm{TC} \le 3 \\ 8 & \mathrm{TC} \le 4 \\ 12 & \text{otherwise}\end{cases}$$

with a 10-unit base, capped at 12 units. It is Kelly-shaped (monotone in the
count, roughly proportional to edge over the live range) but bankroll-independent
and bounded — which is why it sits between the other two on both growth and
variance, and why it survives contact with real table maximums and pit
attention. Measured: EV/hand 0.17, SD 38.09 — between Kelly and half-Kelly on
both axes, exactly as predicted.

**All three clamp to `table_min` at the bottom.** Even at deeply negative counts
the player bets the minimum rather than sitting out. This is deliberate and it
*costs* EV — it is the honest modelling choice, since a player who only wagers
at positive counts is not playing blackjack, they are playing a game no casino
offers.

---

## 7. Risk of ruin and $N_0$

### 7.1 Risk of ruin

Classical risk of ruin for a bankroll $B$ flat-betting $w$ units with edge $e$
and per-unit variance $\sigma^2$ follows from the diffusion approximation:

$$\mathrm{RoR} \;\approx\; \exp\!\left(-\frac{2 e B}{\sigma^2 w}\right)$$

The structure is more informative than the number. RoR falls exponentially in
bankroll and in edge, and rises with bet size and variance. It depends on
bankroll only through $B/w$ — the bankroll measured **in units**. Doubling both
bankroll and bet leaves risk unchanged, which is why counters speak in units
rather than currency.

Substituting full Kelly $w/B = f^* = e/\sigma^2$ gives $\mathrm{RoR} \approx e^{-2}$
regardless of the parameters, and half-Kelly gives $e^{-4}$ — a factor of
roughly seven lower. That is the same trade as Section 6.3 seen from the risk
side.

**What the code actually does** is not this formula. `stats.summarise` measures
risk of ruin empirically:

```python
risk_of_ruin=float((trajectories.min(axis=1) < RUIN_THRESHOLD).mean())
```

— the fraction of simulated portfolios whose bankroll dipped below
`RUIN_THRESHOLD = 10.0` (the table minimum, below which no legal bet can be
made) at any point. This is a strictly better estimate than the closed form for
this simulation, because the analytic version assumes flat betting, constant
edge and unlimited horizon, and none of those hold when the bet size is itself a
function of a fluctuating count over a finite 100 shoes.

### 7.2 $N_0$: how long variance dominates skill

$N_0$ is the number of hands at which cumulative expectation equals one standard
deviation of cumulative result. Over $n$ hands, EV grows **linearly** and SD
grows as $\sqrt{n}$:

$$\mathbb{E}[\text{profit}] = n\mu, \qquad \mathrm{SD}[\text{profit}] = \sigma\sqrt{n}$$

Setting them equal:

$$n\mu = \sigma\sqrt{n} \;\Longrightarrow\; \sqrt{n} = \frac{\sigma}{\mu} \;\Longrightarrow\; \boxed{N_0 = \left(\frac{\sigma}{\mu}\right)^2}$$

which is precisely `n_zero = (sd_per_hand / ev_per_hand) ** 2`.

Interpretation: $N_0$ is where the signal-to-noise ratio of the whole record
first reaches 1. Below $N_0$, your result is mostly noise with a drift in it;
above $N_0$, it is mostly drift with noise on it. It is *not* a break-even
point and it is not where profit becomes likely — at exactly $N_0$ hands the
one-sigma band still comfortably contains zero.

From the measured numbers (100 × 100, fast path):

| Strategy | $\mu$ (EV/hand) | $\sigma$ (SD/hand) | $N_0 = (\sigma/\mu)^2$ |
|---|---|---|---|
| Kelly | 0.31 | 59.65 | **≈ 37,000 hands** |
| Fractional Kelly | 0.10 | 29.07 | **≈ 84,500 hands** |
| Bet spread | 0.17 | 38.09 | **≈ 50,200 hands** |

Note that fractional Kelly has the *worst* $N_0$ despite being the safest. $N_0$
measures how long results take to become legible, not how dangerous they are —
smaller bets mean a smaller edge relative to the same square-root noise, so the
truth takes longer to emerge. Kelly's $N_0$ is lowest because it bets the most
into the edge.

A footnote on the SD estimate: per-hand SD is not measured per hand, but
inferred from per-shoe results, since hands within a shoe are near-independent
and shoe variance is therefore about hands-per-shoe times hand variance:

```python
sd_per_hand = per_shoe.std(ddof=1) / sqrt(hands_per_shoe)
```

This slightly *understates* the true per-hand SD, because it treats within-shoe
correlation (bet sizes are serially correlated through the count) as zero.

---

## 8. Why some portfolios honestly lose

This is the part most simulators quietly launder, so it deserves the arithmetic.

A run here is 100 shoes at a measured **44.3 hands per shoe** (75% penetration
of a 6-deck shoe): about **4,400 hands** per portfolio. Compare that to the
$N_0$ table above. Every strategy's $N_0$ is **8 to 19 times longer than the
entire simulation.** The run terminates deep inside the region where variance
dominates.

Quantitatively, for Kelly over $n = 4{,}400$ hands:

$$\mathbb{E}[\text{profit}] = 4400 \times 0.31 \approx 1{,}360$$

$$\mathrm{SD}[\text{profit}] = 59.65\sqrt{4400} \approx 3{,}960$$

The standard deviation is **nearly three times the expectation**. The
signal-to-noise ratio is $1360/3960 \approx 0.34$, so under a normal
approximation about 37% of portfolios end down — and the simulation measures
more than that,
**43–47% losing across the three strategies**, because Kelly-style proportional
betting makes the terminal distribution right-skewed (multiplicative growth),
pulling the median below the mean. The measured results show exactly that
fingerprint:

| Strategy | EV/hand | SD/hand | Profit% | P5 | Mean |
|---|---|---|---|---|---|
| Kelly | **0.31** | **59.65** | 53% | 5,977 | 11,355 |
| Fractional Kelly | 0.10 | 29.07 | 54% | 7,109 | 10,463 |
| Bet spread | 0.17 | 38.09 | 57% | 6,635 | 10,747 |

Kelly's mean final bankroll is 11,355 on a 10,000 start — a healthy 13.6% —
yet only 53% of portfolios are profitable, and the 5th percentile finished at
**5,977, having lost 40% of the bankroll**. Both facts are true simultaneously;
that gap between mean and median outcome *is* what a right-skewed multiplicative
process looks like, and it is why "positive expectation" and "probably ahead"
are different claims.

The ordering is the one the theory predicts, on every axis: Kelly has the
highest growth *and* the highest variance and the worst P5; fractional Kelly is
the smoothest with the best downside (P5 7,109) and the lowest growth;
bet-spread sits between on both. Nothing was tuned to produce this.

The honest summary: a ~1% edge is a *small signal against a large variance*.
Advantage play is not a way to win money reliably over a weekend; it is a way to
make the long-run drift positive, and the long run is tens of thousands of hands
away. Any simulation showing 100 out of 100 portfolios in profit over 100 shoes
would be reporting a bug, not an edge.

---

## 9. What could make this stronger

Stated plainly, since the limits above are real:

- **Split EV is approximate.** Hands are valued independently against a shared
  composition, and resplit depth is bounded. Exact joint treatment is
  combinatorially expensive and worth a fraction of a percent.
- **The edge model is a fitted line** (Section 5), used only for bet sizing.
  A per-composition exact betting edge would remove the approximation at
  considerable cost.
- **No insurance, and surrender is off by default.** Both are player-side
  options with positive value at high counts, so the measured edge is if
  anything conservative.
- **The full CD-optimal 100 × 100 × 3 run is 30,000 shoes at 3.55 s/shoe ≈ 29.6
  hours single-threaded.** It is embarrassingly parallel across portfolios —
  `run_simulation` already spawns independent `SeedSequence` children — so a
  process pool over portfolios would bring it to roughly 3 hours on 10 cores.
  The headline figures in this document come from the `--fast` basic-strategy
  path, which is why they are labelled as such.
