---
id: "176"
title: every variable in every seed — card 174's label-free fit at 8 and at 12 coordinates over six seeds, a variable's factors pooled, the held-out loss as a filter for a bad fit
rung: 2
serves: [P7, P4, P1]
status: done
verdict: pass
arch_version: og5
date: 2026-11-28
---

# 176: every variable in every seed, at 8 or 12 coordinates

OGBench `visual-scene`. Drafted 2026-11-28 at the user's direction ("let's do option 2, the quick check, then option 1"). Option 2, why the cube's x is not learned, is the first part of section 4. Approved by the user the same day ("go for it"). Section 4 and the gate used fits that exist.

## 1. Question

At 6 coordinates the label-free state lost the cube in one seed of three ([card 174](../174-do-the-five-factors-hold/card.md)). At 8, 12 and 16 every fit kept every variable once a variable's factors were pooled ([card 175](../175-a-cost-on-correlated-coordinates/card.md)), but each size had one seed. Does a state of 8 or of 12 coordinates give every variable a factor in six seeds of six, and if a fit is bad, does the held-out loss say so without labels? Rung 2; Roadmap step 2. Serves P7, P4 and P1.

## 2. What changes

One component: the state's size, 8 and 12 in place of 6. The fit is card 174's, unchanged (`tools/card174/fit174.py`); the scoring is card 175's pooled scoring, unchanged. og5 is untouched.

```
before   6 coordinates, picked by the held-out loss over one seed per size (card 174); a variable scored on its single best factor
after    8 and 12 coordinates, six seeds each; a variable's factors pooled (card 175)
```

Not in this card: any change to the loss, the cube's second axis, the 6-coordinate fits (no new seeds there, so the card does not show that size is the cause), any use by the agent.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Near moments differ in few of the scene's variables | holds, except nightfall | the same | mostly | holds | general; scene-wide change is a declared exception |
| The agent's pose is given and explains its own body in view | holds (C1) | holds | no body: the pose term is empty | holds | general (C1) |
| A fixed camera: a query can learn where to look | no: the view moves | no | yes | fixed cameras only | declared, as in cards 119–175 |
| The state has more coordinates than the scene has variables | no: open terrain needs a state per region | no | varies | a table top, yes | declared; this card's sizes are 1.6 and 2.4 times the five variables |
| Most single steps change nothing in the scene | holds while walking | holds | no | holds | declared |
| A variable the body covers cannot be read from one frame | holds | holds | no body | holds | general; holding its value is the belief's work |

## 3. Dependencies

- Cards 172–175: features, encoder, pose term, fit, factor rule, pooled scoring, the 100 fresh episodes, and the fits `k8_s0h` and `k12_s0h` in `runs/174/`, which are this card's seed 0.
- Locatello et al. 2019 (seeds matter as much as methods; no label-free choice is known to pick the factored model). In LITERATURE.

## 4. Data check

**Why the cube's x is not learned: the training objective is close to indifferent to it.** Measured on the 100 validation episodes, no training (`tools/card176/cube_x.py`, `runs/176/cube_x.json`).

| The true value of a cube axis, scaled to −1…1 and appended to a fit's state at weight 1 | Held-out loss | Cost on change | Objective (the sum) |
|---|---:|---:|---:|
| x, added to four fits that already have a cube coordinate | −0.019 to −0.025 | +0.021 | −0.004 to +0.002 |
| y, added to the same fits (their cube coordinate already reads y) | −0.016 to −0.019 | +0.014 | −0.002 to −0.005 |
| x, added to the fit that lost the cube (6 coordinates, seed 2) | −0.038 | +0.021 | −0.017 |
| y, added to that fit | −0.033 | +0.014 | −0.020 |

The held-out loss is 0.93–0.99 nats, and two fits of one size differ by 0.02.

- **A second cube axis is worth 0.005 nats at most,** at the best of five weights from 0.25 to 4. What it gains in telling moments apart is cancelled by the cost on change. The cube's first coordinate is worth only 0.02, which is why the cube is the variable a fit can lose.
- **Being carried does not set x apart from y.** 87% of the steps in which the cube moves are with it lifted, 97% of its path along x and 98% along y, and there the arm's pose explains its movement at R² 0.96 on every axis.
- **x is rarely the only cue.** Among the loss's negatives 6–20 steps away, x alone differs from the anchor in 0.8%, y alone in 1.7%; the drawer, window and each lock alone in 5.5–8.1%. x differs without y in 6.6%.
- **Not a matter of seeing it:** with labels the encoder reads x at R² 0.994 (card 175). At rest on the table x spreads 4.2 cm and y 7.6 cm.
- Caveat: the appended coordinate is a straight line in the true value and moves while the cube is carried. A learned one could be cheaper, so 0.005 is an estimate of scale, not a bound.

**Seed 0 at each size, pooled scoring, the 100 fresh episodes** (`tools/card176/score176.py`).

| Fit | Variables with a factor | Reading (AUROC), range | Share of change in own factors: cube, drawer, window, lock, lock | Stray movement, range | Held-out loss |
|---|---:|---|---|---|---:|
| 8 coordinates, seed 0 (half precision) | 5 | 0.985–0.988 | 81, 95, 93, 90, **55**% | 0.9–7.1% | 0.958 |
| 8 coordinates, seed 0 (card 173, full precision; not counted) | 5 | 0.982–0.990 | **74**, 96, 94, 92, 82% | 0.8–6.5% | 0.944 |
| 12 coordinates, seed 0 | 5 | 0.988–0.996 | 93, 96, 90, 89, 82% | 0.2–**10.2**% (cube) | 0.934 |
| 6 coordinates, seeds 0, 1, 2 (card 174) | 5, 5, **4** | 0.973–0.995; cube none in seed 2 | cube 79, 89, 0% | 0.2–13.7% | 0.931, 0.954, 0.989 |

**Memory and time.** Fits at every size from 4 to 16 peaked at 6.69–6.73 GB on the GPU (card 174), about 4.3 minutes each; scoring 0.85 GB.

## 5. Feasibility gate

- **Bound:** card 168's rule-built slots read the same pairs at 0.984–1.000 on the fresh episodes (card 174).
- **Trivial baseline:** the encoder with random weights, 0.53–0.68 (card 174).
- **Go or no-go, per size:** seed 0 gives every variable a factor read at 0.95 or more on the fresh episodes. A size that fails is dropped.

Result of the gate, before the main run: **both sizes pass** (the table above; scoring only, no fit).

## 6. Success criteria and prediction

Seeds 1–5 at 8 and at 12 coordinates, 4,000 steps, half precision: ten fits. With seed 0, six seeds per size. Judged per size on the 100 fresh episodes (900–999) with the pooled scoring. Truth for scoring only.

1. **Every variable has a factor in all six seeds.** At 6 coordinates: two seeds of three. A method that loses a variable in one seed of three gives six clean seeds 9% of the time.
2. **Card 174's bars on the six-seed mean, unchanged:** each variable read through its factors at AUROC **0.95** or more; **80%** of its change in them for at least four of five; its factors' stray movement under **10%**. A variable with no factor in a seed counts 0.5, 0% and 100% there. Seed 0 meets them at 8; at 12 the cube's stray movement is 10.2%, on the line.
3. **The held-out loss tells a bad fit from a good one,** judged only at a size where some fit is bad (a variable with no factor, or read under 0.95): every bad fit's held-out loss is above every good fit's. Where no fit is bad there is nothing to filter and the criterion is not judged.

A size passes if it meets 1 and 2, and 3 where judged. If both pass, the smaller is kept. Reported, not judged: every line per seed; factors and copies per variable; the cube's two axes; the held-out loss across all sixteen fits of cards 174 and 176; the lock factors near a press.

Prediction. Criterion 1 at 8: about even. At 12: a little better than even; the cube had two factors there. Criterion 2 where 1 holds: three in four at 8 (the second lock's share is the risk), even at 12 (the cube's stray movement is on the line). Some size passing both: about one in two. If a fit is bad, the held-out loss ranks it worst: two in three, on card 174's three seeds.

Budget: ten fits of about 4.3 minutes, each its own capped run of under 10 minutes, about 45 minutes in all; 6.7 GB of the GPU while a fit runs. One size alone would be 22 minutes.

## 7. Result

**Pass at 12 coordinates, fail at 8.** Ten fits of 4,000 steps in half precision (218–230 s each, 6.71–6.72 GB of the GPU at peak; scoring 0.85 GB). Judged on the 100 fresh episodes; the validation episodes agree on every verdict. Numbers in [results.json](results.json).

| Six seeds, fresh episodes | 8 coordinates | 12 coordinates | Bar |
|---|---:|---:|---|
| Seeds in which every variable has a factor | **4** (cube lost in seeds 1 and 3) | 6 | 6 |
| Mean reading through own factors: cube | **0.822** | 0.981 | 0.95 |
| Mean reading: drawer, window, lock, lock (range) | 0.975–0.988 | 0.977–0.993 | 0.95 |
| Mean share of change in own factors: cube, drawer, window, lock, lock | **57**, 96, 93, 88, **79**% | 82, 95, 91, 89, 82% | 80% for four of five |
| Mean stray movement: cube | **38.4%** | 8.6% | under 10% |
| Mean stray movement: the other four (range) | 2.9–5.2% | 0.8–3.9% | under 10% |
| Bad fits (a variable with no factor, or read under 0.95) | 2 | 1 (seed 3: cube read at 0.934) | |
| Held-out loss of the bad fits | 0.969, 0.977 | 0.9501 | above every good fit |
| Held-out loss of the good fits (range) | 0.921–0.958 | 0.927–0.9500 | |

Card 168's rule-built slots read the same pairs at 0.984 (cube) and 0.999–1.000; the encoder with random weights at 0.53–0.68.

| Criterion | 8 coordinates | 12 coordinates |
|---|---|---|
| 1. Every variable has a factor in all six seeds | **Fail** (4 of 6) | **Pass** |
| 2. Card 174's bars on the six-seed mean | **Fail** (cube) | **Pass** |
| 3. Every bad fit's held-out loss above every good fit's | Pass (by 0.011 nats) | Pass by the letter (by 0.0001 nats) |

- **Eight coordinates do not cure the lost cube.** It was lost in two seeds of six there, against one of three at 6. Card 175's "every fit at 8 or more keeps every variable" rested on one seed per size.
- **At 12 the cube is kept in every seed, and the bars are met on the mean, not seed by seed.** Per seed the cube is read at 0.934–0.996, has 66–96% of its change in its factors (under 80% in three seeds) and strays 6.3–10.4% (9.9–10.4% in three). One seed of six meets every bar taken alone.
- **The cube does best where it takes two factors:** four seeds of six at 12 (share 73–96%, read at 0.985–0.996) against one factor in the other two (66 and 75%; 0.934 and 0.986). The fits used 7 to 12 of the 12 coordinates; the weakest (seed 3) used 7.
- **The held-out loss ranks every bad fit worst at each of three sizes** (6, 8 and 12; fifteen fits, four bad). Were it unrelated to factoring that would happen once in 270. The gaps are 0.035, 0.011 and 0.0001 nats, so it gives no threshold, and criterion 3 at 12 is met by a margin that carries no weight alone. In practice: of several seeds, the one with the lowest held-out loss was a good fit at every size (0.931, 0.921, 0.927).
- **Seed 3 is the weak fit at both sizes.** A seed fixes the order of episodes as well as the weights, so some orders may be harder; not tested.
- **The cube's x is taken now and then,** as section 4's small gain suggests: quadratic R² from the cube's coordinates 0.11–0.82 at 12 (y 0.88–0.94). One fit of six reads both axes at 0.8 or more.
- The lock factors move 9–14% of a flip while the hand is on a button, as in card 174.

## 8. Decision

**Keep: 12 coordinates.** With card 174's fit unchanged and a variable's factors pooled, a 12-coordinate state trained with no rule, touch, label or decoder gives every scene variable a factor in six seeds of six on fresh episodes, read on average within 2 points of og5's rule-built slots. Eight coordinates fail the same test. The pass is on the six-seed mean: single fits still vary on the cube, and the label-free guard is to fit several seeds and keep the lowest held-out loss. og5 is unchanged; nothing here is used by the agent yet. The next card is the user's third option: these factors in place of the slot rule in og5's `SceneWNet`.
