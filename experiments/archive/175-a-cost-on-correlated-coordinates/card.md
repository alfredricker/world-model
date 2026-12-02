---
id: "175"
title: a cost on correlated coordinates — does it stop one variable taking several coordinates and leave the cube two, with the cube's factors pooled in the scoring
rung: 2
serves: [P7, P4, P1]
status: done
verdict: fail
arch_version: og5
date: 2026-11-28
---

# 175: a cost on correlated coordinates

OGBench `visual-scene`. Drafted 2026-11-28 from the user's proposal after [card 174](../174-do-the-five-factors-hold/card.md): (1) add a cost on correlation between coordinates, so that the drawer cannot take several and the cube can take two; (2) score the cube as a variable with two numbers to it. Approved by the user the same day ("approved"). Section 4 was measured while drafting, on fits that exist and one 17-second supervised fit.

## 1. Question

Card 174's label-free state gave each scene variable its own factor in two seeds of three; in the third the drawer took three of six coordinates and the cube none. No fit read the cube's second table axis. Does a cost on correlation between coordinates give every variable a factor in every seed, and the cube both of its axes? Rung 2; Roadmap step 2. Serves P7, P4 and P1.

## 2. What changes

One component: the loss gains a third term. Encoder, frozen pose term, moments, temperature, state size (6, card 174's choice) and factor rule are card 174's. og5 is untouched.

```
before   InfoNCE over 17 moments (temperature 0.5, pose term frozen)  +  1.0 × change between consecutive steps
after    the same  +  λ × the sum, over pairs of different coordinates, of their squared correlation across the batch's 1,824 frames
```

- **Correlation, not covariance.** The proposal allowed either. A covariance cost can be paid down by shrinking a coordinate; correlation does not depend on scale. A coordinate that has gone flat (deviation under 0.02, the factor rule's "unused" line) costs nothing. This is Barlow Twins' redundancy term on one view (LITERATURE).
- **λ is chosen in the gate without labels**, from 0.1, 0.3 and 1.0.

The scoring changes too; these are measurements, not the model (`tools/card175/score175.py`):

- **A variable's factors are pooled.** A factor belongs to the variable whose windows move it most, if that is at least 3 times its movement where nothing differs. Card 174 gave each variable its single best factor, so a second cube factor counted against the cube.
- **The cube's two table axes are read separately:** R² of x and of y from the cube's coordinates, with a linear and a quadratic readout, on frames with the cube on the table.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

Card 174's six assumptions stand unchanged. This card adds one.

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| The scene's variables are uncorrelated across the data | no: light, time and mobs move together | no: health, food and time | varies | no: stacked or attached objects move together | **declared.** Holds here (section 4). Where variables are correlated the cost bends the state away from them, by λ times the squared correlation |

## 3. Dependencies

- Cards 172–174: features, encoder, pose term, fit, factor rule, scoring, the 100 fresh episodes, and the seven fits in `runs/174/`.
- Barlow Twins (Zbontar et al. 2021) and VICReg (Bardes et al. 2022) for the term; Locatello et al. 2019 for judging over seeds. All in LITERATURE.

## 4. Data check

Measured 2026-11-28 on the 100 validation episodes with the fits of cards 173 and 174 (`tools/card175/premise.py`, `cube_bound.py`, `score175.py`; `runs/175/`).

**The true variables are close to uncorrelated,** so the cost does not fight them. Across 90,450 training frames no two of drawer, window, the locks and the cube's axes correlate above 0.11, except the cube's x with its y at 0.32 (0.00 with the cube on the table). The true variables would pay a cost of 0.25.

**Are a variable's extra coordinates copies? At 8 or more coordinates yes; at 6, where the cube was lost, no.**

| Fit (card 174) | Cost it would pay | The drawer's coordinates and their correlations | Flat coordinates |
|---|---:|---|---:|
| 6 coordinates, seed 0 (every bar met) | 0.93 | two, −0.65 | 0 |
| 6 coordinates, seed 1 (every bar met) | 0.95 | one; a lock's second coordinate follows it at 0.59 | 0 |
| 6 coordinates, seed 2 (**cube lost**) | 1.73 | three: −0.80, −0.44, −0.01 | 0 |
| 8 coordinates, both fits | 6.2, 6.7 | three, 0.99 to 1.00 | 1 |
| 12 coordinates | 32.2 | six, all ±1.00 | 0 |
| 16 coordinates | 37.2 | six, all ±1.00; the window three, ±0.99 | 2 |

- The proposal's premise (copies correlate near 1) holds exactly at 8 and above. There the copies were already tied into one factor and did no harm.
- In the fit that lost the cube, the drawer's three coordinates split its range between them. The cost still presses on that fit (1.73 against 0.93–0.95), by less than the proposal assumed.

**The cube's second axis is not missing for want of a coordinate.**

| Cube on the table, validation | x (R²) | y (R²) |
|---|---:|---:|
| The same encoder with 2 outputs, trained on the true x and y (bound, 17 s) | 0.994 | 0.998 |
| Label-free fits, the cube's coordinates, linear (six fits) | −0.03 to 0.03 | 0.82 to 0.90 |
| The same, quadratic readout | 0.23 to 0.65 | 0.83 to 0.91 |

- The encoder can read both axes to 0.3 cm when told to. Label-free it reads y only. The proposal's figures for card 173 (0.90 against below 0) are confirmed.
- Coordinates were free and x was not taken: one lay flat at 8, two at 16.
- At 12 and 16 two factors follow the cube, correlated at 0.18 and 0.07, as the proposal says. They are not x and y: both carry y (0.16 and 0.75; 0.68 and 0.20) and neither reads x (0.04 at most).
- My guess at the reason, not tested: a carried cube moves with the arm, which the pose term already explains, and only 50 five-step windows of the validation episodes change the cube alone while it stays on the table.

**The pooled scoring corrects card 174 on the large fits.** With the cube's two factors pooled, 93% (12 coordinates) and 90% (16) of its change is in them, read at 0.992 and 0.987, stray movement 11.1% and 9.7%. Card 174 scored 48–51% and called the cube's change "spread thin"; that was the scoring. Fits at 6 and 8 score as before.

**Memory and time.** A 60-step fit with the cost peaked at 6.70 GB on the GPU and 5.4 GB of RAM, as card 174's. A full fit takes about 4.3 minutes; scoring peaks at 0.85 GB.

## 5. Feasibility gate

- **Bound.** Criterion 3: the supervised fit above (0.994, 0.998). Criteria 1 and 2: card 174's seeds 0 and 1 met every bar on the fresh episodes with no cost.
- **Trivial baseline.** The fits without the cost (card 174's three seeds at 6 coordinates); the encoder with random weights read at 0.53–0.68.
- **Choice of λ, no labels.** Three fits at 6 coordinates, seed 2, 4,000 steps, λ = 0.1, 0.3, 1.0. λ* is the smallest for which, on the validation episodes, the state's correlation cost is under 0.5 (each pair is counted twice, so no pair is correlated at 0.5) and the held-out loss is at most 1.04 nats (0.05 above seed 2 without the cost). If none qualifies the gate fails.
- **Go or no-go.** At λ*, at least four of the five variables have a factor on the validation episodes, each read at 0.95 or more. A refit is a second draw (card 174), so the gate does not ask that seed 2 recover the cube; it asks that the cost lowers correlation without wrecking the state.

Result of the gate: **failed. Applied from the first step, the cost makes coordinates go flat, and fewer variables have a factor, not more.** The main run has not been made.

| Seed 2, 6 coordinates, validation | Live coordinates | Correlation cost | Held-out loss | Variables with a factor |
|---|---:|---:|---:|---|
| No cost (card 174) | 6 | 1.73 | 0.989 | 4: no cube |
| λ = 0.1 | 3 | 0.04 | 1.023 | 3: drawer, window, one lock (read at 0.905) |
| λ = 0.3 | 2 | 0.00 | 1.127 | 2: the two locks |
| λ = 1.0 | not run | | | λ* is 0.1 whatever it gives, and more cost left fewer coordinates |

- By the rule λ* = 0.1 (cost under 0.5, loss under 1.04). The go or no-go fails: three of five variables have a factor.
- **Why, from per-coordinate traces** (`fit175.py --trace`; probes of 1,000–2,000 steps at seed 2). Without the cost the coordinates first grow together and separate afterwards: their correlation cost is 21.6 at step 100, 6.3 at step 1,000 and 1.7 at 4,000. The cost forbids that shared start. All six shrink for 100 steps, two or three grow back, and the rest sit at exactly zero from step 300 on.
- **Not the floor I added** (a flat coordinate costs nothing): with the floor at 0.0001, three of six still go flat. **Not cured by VICReg's variance term** (a hinge at a deviation of 0.2, weight 1): three flat.
- **Cured by switching the cost on late** (none before step 800, full at 1,200; 2,000 steps): five of six coordinates live, correlation cost 0.10, held-out loss 1.010 (the no-cost probe at 1,000 steps: 1.019). The freed coordinates did not go to the cube: the drawer kept two, now uncorrelated and counted as two factors, its weak third went flat, and the cube had none. A short probe; a full fit may differ.

## 6. Success criteria and prediction

Only if the gate passes. Six seeds (0–5) at 6 coordinates with λ*; seeds 3–5 without the cost, to stand beside card 174's 0–2. Judged on the 100 fresh episodes (900–999) with the pooled scoring. Truth for scoring only.

1. **Every variable has a factor in every seed:** all six seeds with the cost. Without it: two of three so far, six reported. Six of six is asked because five of six would be met 35% of the time by a method that loses a variable in one seed of three; six of six, 9%.
2. **Card 174's bars, mean of six seeds:** each variable read through its factors at AUROC **0.95** or more; **80%** of its change in them for at least four of five; its factors' stray movement under **10%**. A variable with no factor in a seed counts 0.5, 0% and 100% there. Without the cost, three seeds: the cube 0.944, 73% and 40%; the other four pass.
3. **Both table axes of the cube:** x and y each read from the cube's coordinates at R² **0.8** or more (quadratic readout), in at least four of six seeds. Label-free so far: y 0.83–0.91, x 0.23–0.65; bound 0.99.

Reported, not judged: the state's correlation cost and held-out loss per fit, and whether the held-out loss still ranks seeds by their factoring (twelve fits); the linear readout; the number of factors per variable; one fit at 8 coordinates with the cost (do the two drawer copies go flat or move to another variable); the lock factors near a press.

Prediction. The gate finds a λ*: three in four. Criterion 1: one in three; the cost presses on the bad fit, but its drawer coordinates were not copies and six clean seeds is a high bar. Criterion 2: one in three, mostly following criterion 1. Criterion 3: one in six; free coordinates did not take the cube's x before, so freeing more should not either. All three: one in ten. If 1 and 2 pass and 3 fails, the cost cures the lost variable and the cube's second axis needs its own reason to be learned.

Budget: 12 fits of about 4.3 minutes (3 in the gate, 9 after), each its own capped run of under 10 minutes, about 55 minutes in all; 6.7 GB of the GPU while a fit runs. Eight seeds in place of six would add 4 fits.

## 7. Result

**Fail at the gate; the main run was not made.** Two fits of 4,000 steps and four probes of 1,000–2,000 steps, all at seed 2 with 6 coordinates, each under 4 minutes and 6.7 GB of the GPU. The user stopped the card here (2026-11-28) and declined a rerun with the cost switched on late. Numbers in [results.json](results.json).

| What was asked | Result | Verdict |
|---|---|---|
| Gate: a λ that lowers correlation without wrecking the state | λ* = 0.1 leaves 3 of 6 coordinates and 3 of 5 variables with a factor (4 without the cost); λ = 0.3 leaves 2 and 2 | **Fail** |
| Criteria 1–3 | not run | not judged |

What the card did establish, from section 4 and the gate's probes:

- **A cost on correlation from the first step collapses the state.** Coordinates grow together before they separate, and the cost forbids it. Neither removing the floor nor VICReg's variance term cures it; switching the cost on at step 800 does.
- **Switched on late, it decorrelates and does not hand a coordinate to the cube** (one 2,000-step probe). The drawer's two coordinates became two uncorrelated readings of the drawer, its third went flat, and the cube had none. Decorrelation removes straight-line redundancy only.
- **The extra coordinates of a larger state do no harm.** At 8, 12 and 16 coordinates the copies (correlated at 0.99–1.00) are tied into one factor. With the cube's factors pooled, all four such fits give every variable a factor, read at 0.968–0.992 on validation; the weakest lines are the second lock's share at 8 (57%) and 16 (78%) and the cube's stray movement at 12 (11.1%). All four are seed 0, so this is one seed per size.
- **The cube was lost only at 4 and 6 coordinates.** Four fits of four at 8 and above against two of three at 6 does not yet show that size is the cause.
- **The cube's second table axis is readable and not learned.** With labels the encoder reads x at R² 0.994; label-free, no fit reads it in a straight line (0.04 at most), with free coordinates at 8 and 16. On the table the cube's x varies less than its y (deviation 4.4 cm against 7.6 cm).

## 8. Decision

**Revise.** The proposal's cost fails as a remedy for the lost cube: from the first step it removes coordinates, and switched on late it did not move one to the cube in the one probe made. Its second half stands: pooling a variable's factors corrects card 174's reading of the larger fits, which keep every variable. The user's options for the next card are a test of stability at 8 or 12 coordinates with the pooled scoring and the held-out loss as a filter for bad seeds; a look at why the cube's x is not learned; and the factors in place of og5's slot rule. og5 and its rules stay.
