---
id: "210.2"
title: passability from what moves do — the map learns which tokens stop a step from the effect of the move action
rung: 7
serves: [P12, P9, P19, P21, P2, C4]
status: done
verdict: pass
arch_version: cr5
date: 2026-12-06
---

# 210.2: passability from what moves do

Roadmap step 3 (skills in System 1), rung 7. Drafted on the user's word of 2026-12-06 ("let's implement passability in a well principled, integrated manner"). Approved and run the same day. **Result: the gate passes with arm M and all four criteria pass; keep.** It builds on [card 210.1](../210.1-closeness-carried-across-the-remembered-map/card.md), whose main run was still going when this card was drafted; sections 1 to 6 use its gate numbers.

**Where this sits in the user's picture of closeness.** Still the second piece: the spatial understanding that takes the agent to a token it sees or remembers. Card 210.1 gave the map a way to carry a goal's worth from position to position. This card gives the map what it lacks: knowledge of which tokens stop a step.

**The defect.** Card 210.1 learned "a step can be taken onto this token" from the closeness's own loss, and learned almost nothing: water 0.999, tree 0.955, stone 0.977 (1 means always). The route the map computes therefore runs through water and trees. The one-step model knows the move is blocked, so the blocked move leaves the agent where it stands, exactly as `noop`, `do` and sleep do, and all of them tie; a step around the obstacle scores lower because the map still believes the straight way is open. All 8 validation trials the gate did not reach had a tree as the target (tree 95.3% reached, water 100%); in most the agent repeated `do` or slept, and in one it pushed 36 times into a cell it could not enter.

## 1. Question

If the map's "a step can be taken onto this token" is learned from the effect of the move action, does the computed route go around obstacles, so that standing still loses to a real step and the remaining stalls go, in unmodified Crafter? Rung 7, Roadmap step 3. Serves P12, P9, P19, P21 and P2, and C4.

## 2. What changes

One component: **what teaches the map's passability.** The readout itself (a small network over a token's code, so the answer carries to similar tokens) is card 210.1's, and so is everything else: the propagation, the one-step model, the acting rule, the fits.

```
card 210.1   passable(token) fitted by the closeness's loss            -> water 0.999, tree 0.955
card 210.2   passable(token) fitted to what a move onto the token does
               arm M  the one-step model's answer, for all four moves in each recorded state
               arm E  the recorded outcome of the move that was taken (the agent's tries)
             a map position nothing is known about: the average answer over all queries
```

- **Why** (rule 0). CHARTER: "Properties are learned action effects … walkable (moving forward steps onto it without being blocked) … learned from the agent's own tries … carries over to tiles that look different but are the same kind (not a table of exact tiles)". Passability is that property; the closeness's loss was the wrong teacher for it.
- **Two arms, because the data check split them** (section 4). Arm M keeps one model of moves (CHARTER: "one transition model … every action, moves included"), but inherits the model's error on moves the recordings rarely try: a step onto stone is predicted to succeed in 25% of queries, and it never does. Arm E is the charter's wording, the agent's own tries, but has no tries at all for some tokens (coal, a furnace, lava). The gate runs both; the rule for choosing is set in section 5.
- **Doing nothing is an action** (the user, 2026-12-06). It is one of the 17, scored by the same rule, and the discount already charges it one lost step: where a way exists, the best neighbouring position is worth 1/0.9 times the agent's own. Card 210.1 hid that charge behind the tie. No separate cost term is added here; the card reports how often an action that leaves the agent in place is chosen. If such choices remain where a way exists, a cost of time or effort is the next single change (Niv et al. 2007).
- **The brain's counterpart.** Border and boundary-vector cells mark where movement is stopped (Solstad et al. 2008; Lever et al. 2009), place fields and replayed paths bend around a barrier within a session (Widloski and Foster 2022), and a forward model predicts what a motor command will do. The map knows obstacles from the experience of being stopped.
- **Not in this card.** Writing a failed step into memory at once (one bump updates the map): it would change the bank, and the data check finds the token decides the outcome in Crafter by day. Hazards: lava can be stepped onto and kills; a place's worth does not yet include dying there.
- **Known limits carried in:** the dark; a remembered token that has since gone; the map ends 12 cells from the agent; a goal nowhere in the map (exploring).

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Whether a step succeeds is decided by the token where it leads | partly: height and jumps matter | holds by day (99.98% of recorded moves) | varies by game | no: geometry and contact | declared; the readout's input can widen to the tokens around the step |
| The agent's own displacement is known after a move | given pose | given pose | where an avatar moves | odometry | general (C1: pose is given) |
| A position nothing is known about is taken as passable at the average rate | holds as a prior | holds | holds | holds | general: one prior, corrected by experience |
| Similar tokens share the property | holds | holds | holds | holds | general: the readout is over the token's code vector, not a table |

## 3. Dependencies

- Card 210.1 (main run in progress): the propagation and its three fits. Card 208.3: the one-step model. Card 209: the trials and criteria.
- Written: `tools/card210_2/passcheck.py` (the data check) and `tools/card210_2/passfit.py --signal model|tries` (refits only the readout of a card 210.1 fit).

## 4. Data check

Seed 0, 20,000 held-out daytime states, each asked about all four moves (`runs/210.2/passcheck_s0.json`, 12 seconds).

1. **The token decides.** A rule that looks only at the code of the token where the move leads agrees with the one-step model on 96.9% of 40,000 held-out queries. On the 12,735 moves the recordings took, the rule is right on 99.98% and the model on 99.97%.
2. **By kind of token** (simulator labels, scoring only): share of queries in which the model says the step succeeds, beside what the recordings show for moves taken.

   | | grass | sand | path | water | tree | stone | table | cow | zombie | lava | coal |
   |---|---|---|---|---|---|---|---|---|---|---|---|
   | Model says the step succeeds | 1.000 | 0.999 | 0.995 | 0.009 | 0.017 | **0.253** | 0.004 | 0.000 | 0.005 | 0.000 | 0.000 |
   | Recorded moves that succeeded (tries) | 1.0 (10,600) | 1.0 (678) | 1.0 (778) | 0.0 (86) | 0.0 (217) | 0.0 (110) | 0.0 (2) | 0.0 (131) | 0.0 (124) | none | none |
   | Card 210.1's learned value | 1.000 | 1.000 | 1.000 | 0.999 | 0.955 | 0.977 | 0.924 | 0.995 | 0.994 | 0.999 | 0.969 |

3. **The model's fault on stone.** Nearly all of the 3.1% disagreement in point 1 is stone. The model is right on the moves the recordings took, and wrong on a quarter of the moves onto stone they did not take (110 tries among 9,096 queries). This also affects acting directly: the agent can imagine a step into stone that will not happen.
4. **Lava** is predicted as blocking, with no try in the sample; in Crafter the step succeeds and kills. The error happens to keep the route out of lava.
5. 94.7% of recorded moves succeed; 80.4% of all queried moves would, by the model.

## 5. Feasibility gate

Seed 0. Two refits of the readout on the training recordings (about 3 minutes each), then one set of card 209's 298 validation trials for each arm (about 6 minutes each).

- **Upper bound:** the script, 100%. **Baseline:** card 210.1's fit, 97.3% reached, 7 timed out, the agent fell asleep in 9 trials, 226 choices of an action other than a move.
- **Offline go:** the readout says "blocked" (under 0.5) for water, tree, stone and table and "open" (over 0.5) for grass, sand and path, by kind; card 209's offline bars hold.
- **Live go:** at least 96% reached (no more than 4 trials under the baseline) and fewer than 7 timed-out trials.
- **Which arm goes on, set now:** the one that reaches more trials; within 3 trials of each other, arm M, because it adds no second teacher for moves.
- **Reported:** the readout by kind; moves chosen that did not move the agent; choices of an action that leaves the agent in place; timed-out trials by what the agent did.

## 6. Success criteria and prediction

Card 209's three, bars unchanged, on three seeds and 50 test worlds, with card 210.1's results on the same trials as the baseline.

1. **A seen token is reached.** Mean at least 85%, every seed at least 75%, and not more than 1 point under card 210.1.
2. **The goal decides.** The named kind is reached first in at least 80% of trials, and not more than 1 point under card 210.1.
3. **Memory is used.** With the kind out of view at least 70%, at least 20 points lower with the bank cleared, and not more than 1 point under card 210.1.
4. **Stalls go.** Timed-out trials, summed over the three seeds and the three measures with the bank in place, are fewer than card 210.1's.

**Decision rule, set now.** Keep if all four pass. Revise if the gate passes and a criterion misses. Stop if the gate misses for both arms.

**Prediction.** Both arms pass the gate at 98 to 99.5% with 1 to 4 timed-out trials; they differ by fewer than 3 trials, so arm M goes on. Choices of an action other than a move fall from 226 to under 100. The main run gains 1 to 2 points on each measure over card 210.1 and passes criterion 4. What remains will be trials in which the model imagines a step that does not happen (stone), and the dark.

**Budget.** The GPU is shared with another session, so one job at a time. Gate: two refits and two trial sets, about 20 minutes. Main run: two refits and twelve trial sets in pairs, about 50 minutes. No run passes 10 minutes.

## 7. Result

Run 2026-12-06 (`runs/210.2/`). **Gate: go with arm M. All four criteria pass on three seeds.**

**Gate, seed 0.** Each refit took about a minute.

| What the readout says of a step onto | water | tree | stone | table | grass | sand | path | unknown position | lava |
|---|---|---|---|---|---|---|---|---|---|
| Card 210.1 | 0.999 | 0.955 | 0.977 | 0.924 | 1.000 | 1.000 | 1.000 | 0.912 | 0.999 |
| Arm M (the one-step model's answer) | 0.005 | 0.025 | 0.256 | 0.000 | 1.000 | 0.998 | 0.993 | 0.802 | 0.028 |
| Arm E (recorded tries) | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.944 | 0.772 |

Arm E met only 41 of the 128 codes as the token a taken move led onto (arm M 111), and calls tokens it never tried open: lava 0.77, a skeleton 0.95.

| 298 validation trials | reached | timed out | trials in which the agent fell asleep | choices of an action other than a move | gained / lost against card 210.1 |
|---|---|---|---|---|---|
| Card 210.1 | 97.3% | 7 | 9 | 226 | |
| **Arm M** | **99.7%** | 1 | 4 | 25 | 7 / 0 |
| Arm E | 99.3% | 2 | 5 | 60 | 6 / 0 |

Both arms pass (bars: 96% and fewer than 7 timed out). Arm M reached one trial more and went on. The one trial neither arm reaches is one in which the agent chose sleep once and did not wake.

The offline measure fell while the live one rose: the preferred move "brings the token nearer" on 94.3% of steps in view and 85.5% from the bank alone (card 210.1: 97.3% and 91.9%; bars 75% and 65%). That measure counts cells in a straight line and ignores obstacles, so a correct step around one counts against the agent. This reading was not checked step by step.

**Main run, arm M, 50 test worlds, six passes a measure.**

| | seed 0 | seed 1 | seed 2 | mean | card 210.1 | bar |
|---|---|---|---|---|---|---|
| 1. A seen token is reached | 99.7% | 99.0% | 98.7% | **99.1%** | 97.9% | 85%; at most 1 point under 210.1 |
| 2. The named kind is reached first | 90.2% | 89.8% | 89.5% | **89.8%** | 88.9% | 80%; the same |
| 3. Reached with the kind out of view | 99.0% | 99.3% | 98.6% | **99.0%** | 98.0% | 70%; the same |
| The same with the bank cleared | 39.4% | 39.7% | 40.1% | 39.7% | 39.4% | at least 20 points lower |
| 4. Timed-out trials, measures 1 to 3 | 2 | 3 | 6 | **11** | 36 | fewer than 210.1 |

- **Standing still now loses.** With the bank in place the agent chose an action other than a move 278 times (card 210.1: 1,187), with no cost of time added: the discount charges the lost step once the map knows what stops one.
- **Long paths.** Pooled over the seeds, measure 1 is reached on 98.7% of paths of 10 to 20 steps (card 210.1 85.9%), 98.2% of 6 to 9 and 99.5% of 3 to 5. Median path ratio 1.0.
- **What remains with the bank in place:** 11 timed-out trials of 2,601 (in 9 the agent sleeps for more than half the trial; in 2 it pushes into a cell it cannot enter), 11 deaths, and in measure 2 the other kind met first in 9.5 to 9.8% of trials, unchanged.
- **The one-step model's fault on stone is larger in the other seeds.** The readout inherits it: a step onto stone 0.256 (seed 0), 0.447 (seed 1), 0.537 (seed 2). Seed 2's readout calls stone open, which the gate's offline bar would have refused had it been checked on that seed. Tree and water trials seldom cross stone; a stone target will.
- **The exploring case** is unchanged: with the bank cleared the agent falls asleep in 458 of 876 trials.
- 183 ms a step for 50 worlds (card 210.1: 173).

**Against the prediction.** Right: both arms pass and differ by under 3 trials; choices other than a move fall under 100 (25); the main run gains about a point a measure (1.2, 0.9, 1.0; predicted 1 to 2) and passes criterion 4. Slightly off: arm M's 99.7% is above the predicted 98 to 99.5%. Not as predicted: what remains is mostly sleep, not steps imagined into stone.

**Deviation.** Trial sets ran four at a time (a set uses 0.6 GB of the shared GPU); the budget said pairs.

## 8. Decision

**Keep.** The map's passability is read from the one-step model's own answer about moves. Together with card 210.1 this is the candidate for a new arch_version, which is the user's to sign off. Open, in the order I would take them: a goal nowhere in the map (the agent sleeps: the exploring case, the user's second situation); cr5's planner still walking by the true map; the one-step model letting untried steps onto stone succeed; one choice of sleep ending a trial.
