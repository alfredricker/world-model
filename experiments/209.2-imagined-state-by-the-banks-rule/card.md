---
id: "209.2"
title: the imagined state by the bank's rule — the imagined view is written over memory, and memory keeps every other position
rung: 7
serves: [P12, P9, P21, P6, P2, P10, C4]
status: done
verdict: gate no-go (offline bars pass; live, both arms miss 83% reached and 27 stalled trials)
arch_version: cr5
date: 2026-12-05
---

# 209.2: the imagined state by the bank's rule

Roadmap step 3 (skills in System 1), rung 7. Drafted on the user's word of 2026-12-05 ("draft") after [card 209.1](../209.1-own-play-in-training/card.md). Not approved; nothing has been fitted beyond a smoke test (section 4).

**What cards 209 and 209.1 left.** An agent that takes the action whose imagined next state is closest to its goal reached 83.7% of seen tree and water tokens (bar 85%) and stalled in the rest. Card 209.1 found a defect behind the stalls: the one-step model is trained on the 62 positions of the next view, and the agent reads its output at all 625 positions of the map. Own play in the model's training could not repair an output that no step gives a target to, and the card stopped at its gate.

## 1. Question

If the imagined next state is built as the real one is, the imagined view written over the bank and every other position kept as the bank holds it, and the closeness is refitted on such states, do the stalls go and do card 209's three criteria pass, in unmodified Crafter? Rung 7, Roadmap step 3. Serves P12, P9, P21, P2 and P10, and C4.

## 2. What changes

One component: **how the imagined next state is read.** The one-step model, the closeness's network and objective, the acting rule and the trials are card 209's.

```
card 209      imagined map = the model's most probable code at all 625 positions
              (the model has a target at 62 of them; at the agent's own cell and at positions
               held only in the bank its output is untrained, and it moves with the action)

card 209.2    imagined map = the model's most probable code at the 62 positions of the next view;
              at every other position, the code of the token the bank holds there now
              (the rule by which the real bank takes in a new view, card 201)

closeness     card 209's arm B, refitted: it is trained on imagined states, so it must see the new ones
arms          R:   over card 208.3's model (recordings only)
              RO:  over card 209.1's model (recordings and own play, 13,000 iterations, already fitted)
acting        unchanged: the action whose imagined next state is closest to the goal; one imagined step
```

- **Why this, and why the current form cannot get there** (rule 0). The junk is measured: after a failed `place table` with wood enough, the model changes the code of the agent's own cell on 95.8% of steps and of the faced cell on 4.4% (card 209.1). No training data reaches that output, and card 209.1 showed it.
- **Why the bank's rule and not a new term in the model's loss.** The bank already says what becomes of a position that is not observed: it stays. A learned copy of that rule inside the one-step model would be a second mechanism for the same thing.
- **Why the closeness is refitted.** Its propagation target is the highest closeness over the 17 imagined next states. Under card 209's reading those states differed by junk, and a maximum over junk reads high. Whether that is why the closeness is flat far from the goal (data check 5) is what the refit tests.
- **Arm RO** asks card 209.1's unanswered question: with the reading right, does own play in the model help live? Offline it halves the false effects (data check 2) and sees every blocked move.
- **The brain's counterpart.** A forward model predicts the sensory result of an action, what will be seen and felt next (Wolpert, Miall and Kawato 1998); what is out of sight is held by memory and is not re-predicted at each movement.
- **Known limits carried in:** the zombie's probability (card 208.3); the dark; a creature that moves out of view is not moved in the imagined map (nor in the bank).

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| The one-step model predicts the next observation; memory holds the rest | holds | holds | holds | holds | general |
| A position out of view does not change within one step | mostly (creatures, fluids) | mostly (creatures, plants) | mostly | mostly | declared; the bank's own assumption (card 201) |
| Which positions the next view covers is known from the imagined pose | the camera's frustum, without occlusion | a fixed 9 x 7 window | the whole grid, nothing out of view | the camera's frustum, without occlusion | the adapter's |
| The agent's own position carries no view token | the body is seen in part | holds | no body | the body is seen in part | the adapter's; the rule does not depend on it |

## 3. Dependencies

- Card 208.3: the one-step model (three seeds). Card 209.1: the model with own play (seed 0 fitted; `tools/card209_1/play.py` for seeds 1 and 2), the defect.
- Card 209: the closeness (arm B), the live trials and their bounds. Card 201: the bank and its rule.
- The reading is a switch in `tools/card209/close.py` (`--mapread view`); card 209's fits are read as they were fitted.

## 4. Data check

Seed 0, no fit; every run under 5 minutes (`runs/209.2/`). The simulator is read only to score.

1. **The defect** is card 209.1's (section 5 there).
2. **The new reading, offline, on held-out own play** (1,211 failed tries of the agent). An effect is imagined beside the agent on 21.6% of failed tries with card 208.3's model (67.5% under card 209's reading) and 9.3% with the own-play model; on failed `place table` 17.5% and 3.3% (96.4%); on failed sleeps 98.6% and 17.4%.
3. **The new reading, live, with card 209's closeness as it is** (not refitted; card 209's 298 validation trials):

   | | card 209's reading | new reading, card 208.3's model | new reading, own-play model |
   |---|---|---|---|
   | Reached | 78.9% | 81.2% | 80.5% |
   | Timed out | 57 | 48 | 49 |
   | of them asleep over half the steps / awake and stalled | 23 / 31 | 26 / 19 | 27 / 19 |
   | `place table` chosen awake, in timed-out trials | 581 | 52 | 74 |
   | Reached by path: 3–5 / 6–9 / 10–20 steps | 96.7 / 59.8 / 14.3% | 97.2 / 64.9 / 19.0% | 97.2 / 63.9 / 14.3% |
   | Moves blocked where the model said free | 7 to 14% of moves (card 209, test) | 16.1% | 6.4% |

   The table-placing loop is gone and 2 points are gained. The stalls that remain are under other actions.
4. **What the remaining stalls are.** 43 and 44 of the 48 and 49 timed-out trials had a path of 6 steps or more. Awake, the agent now repeats `do` (228 and 333 steps), where the model imagines a body token changed (99% of those steps) and a map that differs on 38% and 14%; its imagined state is closer than any move's by 0.02 or more on 4 and 6 of those steps. These are near-ties: where no move looks better than another, one of 13 non-moves wins by a hair. A `sleep` chosen so is fatal to the trial, since a sleeping agent cannot act.
5. **Where the closeness is flat** (card 209's three fits, held-out recordings, the target's kind out of view). The preferred move brings the token nearer on 82 to 89% of steps at 4 to 6 cells and on 56 to 61% at 7 to 12 cells (chance 44 to 46%). The mean closeness is 0.64 to 0.66 at 8 cells and 0.63 to 0.66 at 12, where the discount would give 0.53 and 0.35: too high and flat (over the discount's value by a tenth or more on 54 to 61% of steps). By the token's offset along its farther axis, within paths of 7 to 12 (seed 0): 82% at 4 to 5 cells, 64% at 7, 41% at 9, 23% at 12.
6. **The network can read that far.** Told from labels which moves bring the token nearer, the same network over the same imagined states is right on 97.3% of steps at 7 to 12 cells from the bank alone (card 209's upper bound). The flatness is the propagation's, not the form's.
7. **Smoke test of the whole path:** a closeness fitted under the new reading (60 iterations; 13.2 GB RAM, 6.6 GB GPU) and a live trial with it. Both run; nothing is read from them.

## 5. Feasibility gate

Seed 0. Each closeness: 4,000 iterations as in card 209 (14 to 16 minutes).

**Offline, each refit** (card 209's measure on held-out recordings).

- **Upper bound:** the label-told fit, 99.8% in view and 97.6% from the bank alone (97.3% at 7 to 12 cells). **Baseline:** card 209's fit, 96.4% and 67.0% (61.0% at 7 to 12 cells); the one-step model with no closeness 61.8% and 44.2%.
- **Go:** card 209's bars, at least 75% in view, 65% from the bank alone, rank correlation 0.5 in view. **Reported:** the share at 7 to 12 cells and the mean closeness by distance.

**Live, card 209's validation trials** (298 trials on 50 worlds, tree and water; the same trials for every agent).

- **Bounds:** the script 100%; card 209's agent choosing among the four moves only, 85.2%. **Baselines:** card 209's agent, 78.9% with 54 of 57 timed-out trials a stall; the new reading with card 209's closeness, 81.2% with 45 of 48.
- **Go, for the stronger arm:** at least 83% reached and at most 27 stalled trials (asleep over half the steps, or awake and moving on under a quarter). These are card 209.1's live bars, unchanged.

**If neither arm passes,** the card stops with what was measured.

### Gate result (2026-12-06, seed 0): no-go

**Offline: both refits pass** (held-out recordings; the preferred move brings the token nearer).

| | in view (bar 75%) | from the bank alone (bar 65%) | of that, at 7 to 12 cells | rank correlation in view (bar 0.5) | closeness too high, bank alone |
|---|---|---|---|---|---|
| Card 209's fit | 96.4% | 67.0% | 61.0% | 0.94 | 54% of steps |
| Arm R (card 208.3's model) | 97.1% | 72.5% | 67.0% | 0.94 | 63% |
| Arm RO (own-play model) | 96.0% | 68.5% | 63.5% | 0.95 | 55% |

The mean closeness from the bank alone stays flat: 0.65 at 8 cells and 0.62 at 12 in arm R (0.63 and 0.61 in arm RO; the discount gives 0.53 and 0.35).

**Live: both arms miss** (card 209's 298 validation trials; go at 83% reached and at most 27 stalled).

| | reached | timed out | stalled: asleep + awake | trials in which the agent fell asleep | reached by path: 3–5 / 6–9 / 10–20 steps |
|---|---|---|---|---|---|
| Card 209's agent | 78.9% | 57 | 23 + 31 | 41 | 96.7 / 59.8 / 14.3% |
| New reading, card 209's closeness | 81.2% | 48 | 26 + 19 | 45 | 97.2 / 64.9 / 19.0% |
| **Arm R** | **76.8%** | 58 | 31 + 27 | 74 | 94.4 / 57.7 / 14.3% |
| **Arm RO** | **80.2%** | 52 | 27 + 22 | 45 | 95.6 / 64.9 / 19.0% |
| Diagnosis, the four moves only: card 209's closeness / arm R / arm RO | 85.2 / 87.6 / 86.6% | 40 / 35 / 38 | none | none | arm R: 98.9 / 77.3 / 38.1% |

One set of 298 trials carries about 5 points either way (95% interval of arm R: 72.0 to 81.6%), so the three agents with every action are not told apart; none nears the bar. On the same trials arm R loses 24 that the unrefitted closeness reached and gains 11.

**After the miss, one diagnosis** (no fit; held-out recordings, tree and water goals, 12,000 steps a kind, seed 0): how often the closeness rates the imagined state of an action other than a move above every move's.

| Path to the token | card 209's fit, new reading | arm R | arm RO | most often (arm R) |
|---|---|---|---|---|
| In view, 4 to 6 cells | 5.9% | 15.9% | 6.3% | sleep 9%, `do` 4% |
| Bank alone, 4 to 6 | 11.0% | 16.4% | 8.6% | sleep 7%, `do` 7% |
| Bank alone, 7 to 9 | 25.6% | 34.2% | 26.1% | sleep 10%, `place table` 10%, `do` 10% |
| Bank alone, 10 to 12 | 56.2% | 56.8% | 56.7% | `place table` 21%, `do` 18%, sleep 11% |

At 10 to 12 cells the best move is rated above doing nothing by a median of 0.011 to 0.015, where the discount would give about 0.05, and it is rated 0.002 to 0.003 below the best other action. The best move itself brings the token nearer on 77% of steps at 7 to 9 cells and on 47 to 50% at 10 to 12 (chance about 44%).

## 6. Success criteria and prediction

Card 209's three, bars unchanged. Three seeds, the stronger arm, 50 test worlds, six passes a measure, tree and water targets. If arm RO is the stronger, seeds 1 and 2 collect own play and fit the model as in card 209.1 (4 and 7 minutes a seed).

1. **A seen token is reached (P9, P12).** Mean success at least 85%, every seed at least 75%; median path at most 1.5 times the shortest. Card 209: 83.7%.
2. **The goal decides (C4, P12).** With two seen tokens of different kinds 4 to 12 cells away, the named kind is reached first in at least 80% of trials. Card 209: 76.9%.
3. **Memory is used (P2, P10).** With the target's kind out of view, success at least 70%, and at least 20 points lower with the bank cleared. Card 209: 77.0% and 38 points.

**Decision rule, set now.** Keep if all three pass. A keep makes this agent the candidate for a new arch_version, which is the user's to sign off.

**Reported, no bar:** trials by path length; timed-out trials by cause and by the action repeated; moves blocked where the model said free; the offline share at 7 to 12 cells; ms a step.

**Prediction.** The offline bars pass. The live gate is uncertain, and a miss is the likelier outcome. The junk is out of the acting already in data check 3, and that gained 2 points; the refit adds something only if the closeness becomes less flat beyond 7 cells. If the share at 7 to 12 cells rises above 70% (61% now), the stalls fall with it and the gate passes at 84 to 87%, with criterion 1 at 86 to 90% on test. If it stays near 61%, the result is 81 to 83% with about 40 stalled trials and the card stops at the gate. In that case the cause is the propagation far from the goal, and it is the next card's, with data checks 5 and 6 as its evidence. Arm RO: the same reach within 2 points, with fewer blocked moves unseen.

**Budget.** Gate: two closeness fits of 14 to 16 minutes, two sets of trials side by side, about 40 minutes. Main run: two closeness fits (seeds 1 and 2), twelve sets of trials two at a time, about 65 minutes; 20 more if arm RO is the stronger. No run passes 30 minutes; every run capped.

## 7. Result

**Stopped at the feasibility gate (seed 0); the three criteria were not run.** Section 5 holds the tables.

- **The reading is repaired and the gate is missed.** With the imagined map read by the bank's rule and the closeness refitted on such states, 76.8% of validation trials are reached over card 208.3's model and 80.2% over the own-play model (bar 83%; 81.2% with the reading changed and no refit; 78.9% in card 209). Stalled trials: 58 and 49 (bar 27).
- **The refit improved what it was fitted to do.** The preferred move brings a remembered token nearer on 72.5% of steps from the bank alone (67.0% in card 209), 67.0% at 7 to 12 cells (61.0%), and an agent limited to the four moves reaches 87.6% (85.2% with card 209's closeness; a diagnosis, not the card's agent).
- **The loss is in the other thirteen actions.** Between the agent with moves only and the agent with every action lie 11 points in arm R and 6 in arm RO. The agent falls asleep in 74 and 45 trials and reaches the token in 17 and 0 of them; awake and stalled it repeats `do`, a placing or a making. On recordings a non-move is rated above every move on 26 to 34% of steps at 7 to 9 cells from the bank and on 57% at 10 to 12.
- **Why, as far as this card shows.** The propagation's target takes the best of the 17 imagined next states, and the closeness is only ever fitted on the imagined state of the action the recordings took. The recording script sleeps at night, places a table where it can and uses `do` at a target, so the imagined state after a try that fails, or after a sleep by day, is rated without ever having been a training input, and it enters every target's maximum. The closeness is too high on 54 to 63% of steps from the bank alone, and at 10 to 12 cells the best move is worth about a quarter of what the discount gives it over doing nothing. This is the known weakness of a maximum over actions absent from recorded data (offline Q-learning).
- **Not confirmed by [card 209.3](../209.3-closeness-target-from-the-datas-own-actions/card.md), 2026-12-06.** With the maximum taken out of the target the closeness stays flat from memory and the agent is worse (66.1% against 76.8%); with each action's real next state in place of the imagined one the agent gains 2 points. The closeness from memory is the limit, not the unchecked actions.
- **The prediction held in part.** The offline bars pass, as predicted, and the gate is missed, as called likelier. The live figures (76.8 and 80.2%, 58 and 49 stalled) are below the predicted 81 to 83% with about 40 stalled: I had put the remaining stalls down to the flatness alone and not to the refit raising sleep (rated best on 7 to 12% of steps beyond 3 cells in arm R, 0.4 to 7% before).
- **A measure corrected.** "Moves blocked where the model said free" counted moves chosen while asleep, which the simulator ignores: 348 of 349 in arm R, 247 of 256 in data check 3, and in card 209's own agent 227 of 257 (seed 0) and 213 of 213 (seed 1) fall in trials with sleep. In trials with no sleep the figures are 1 of 960 moves (arm R), 22 of 1,166 (arm RO) and 30 of 1,129 (card 209, seed 0). Unseen obstacles are a few percent of moves at most, and the own-play model does not lower them (the prediction for arm RO was wrong).
- **Not measured:** seeds 1 and 2, the test worlds, the named kind of two, the bank cleared live.
- **Time:** about 50 minutes of runs (two fits of 15 minutes, four sets of trials of 4 minutes side by side in pairs, a diagnosis of 3), of 105 budgeted.

## 8. Decision

**Revise.** The reading by the bank's rule stays (`--mapread view`): it removes card 209.1's defect, it is the rule the real bank follows, and the closeness fitted under it ranks moves better. As an agent it is no better than card 209's, so cr5 is unchanged and nothing is adopted.

The next card should change one thing, the data the closeness is fitted on: the agent's own play beside the recordings (the arm card 209.1 planned and its gate left unrun). In its own play the agent takes the tries that fail and the sleeps by day, and each is followed by what happened: the same state a step later. That puts those imagined states among the training inputs and gives them their real worth, a step lost. The code is there (`close.py --data learn2,own1sN --ownshare 0.25`); the own play should be collected by arm R's agent, whose stalls these are. The bars stay card 209's. If that misses too, the maximum in the target is the next suspect (a target from actions the data holds).
