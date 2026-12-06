---
id: "210"
title: hindsight only for what the state holds — an honest closeness for a goal the agent has not located
rung: 7
serves: [P12, P9, P21, P2, P10, C4]
status: done
verdict: gate no-go (offline: an unlocated goal is still valued 0.60 and 0.51, against a bar of 0.39; no live trial run)
arch_version: cr5
date: 2026-12-06
---

# 210: hindsight only for what the state holds

Roadmap step 3 (skills in System 1), rung 7. Drafted on the user's word of 2026-12-06 ("start drafting a card") after [card 209.3](../209.3-closeness-target-from-the-datas-own-actions/card.md) stopped the 209 line. Approved by the user and run on 2026-12-06.

**The user's picture of closeness** (2026-12-06), which this card works under. One closeness serves three situations. A subcondition brings the agent closer to a goal (a stone pickaxe needs wood). When the target is in view or remembered, a spatial understanding of the world says how to get nearer, and it goes on working when the target leaves the view. When no target is known, a learned intuition says how to find one. Card 209.3 measured the middle case as the gap: 90 to 94% of trials reached with the target in view, 58 to 62% with its kind out of view.

**What this card found before any fit** (section 4). The three situations are three ranges of one number, and the third is wrong. A goal the state does not locate at all is given a closeness of about 0.6, where the recordings meet such a goal at 0.01 to 0.12. A token six steps away is worth 0.59 by the discount. So a remembered token farther than about six steps is worth less than a token the agent knows nothing about, and no move toward it gains anything. That is where the agent stalls.

## 1. Question

If a goal drawn in hindsight must be a token the state already holds, so that nothing teaches the closeness that an unlocated goal arrives on schedule, does the closeness of an unlocated goal fall to its honest value, does a remembered token then draw the agent across the map, and do card 209's three criteria pass, in unmodified Crafter? Rung 7, Roadmap step 3. Serves P12, P9, P21, P2 and P10, and C4.

## 2. What changes

One component: **which goals the closeness is trained on.** The one-step model, the reading of its output, the closeness's network and target, the acting rule and the trials are card 209.2's arm R.

```
card 209.2   a training goal is a token at a view position, taken from
               the next state (20%), a later state of the same episode (50%), or any recorded step (30%)
             the first two are hindsight: the goal is one the recording went on to meet

card 210     the same, and a hindsight goal is kept only if the bank already holds that token:
               at the map position where it is later met, the bank's token has the goal's code
             a goal the state does not locate is then drawn only from "any recorded step",
               with no knowledge of what the episode goes on to do
```

- **Why this, and why the current form cannot get there** (rule 0). Hindsight picks goals by their outcome. For a token the state holds, that is sound: the way to it follows from the state, and the recording shows one. For a token the state does not hold, it says "this arrives in about ten steps", because only goals that arrived are drawn; here the recording script also reads the true map and walks straight to trees the agent has never seen. The network cannot tell such a goal from one drawn at random, and the target, which leans to the better outcome, takes the hopeful reading. Measured: 0.59 to 0.69 against 0.01 to 0.12 (data checks 1 and 2). More training repeats it. This is the known bias of hindsight relabelling where outcomes are not decided by the state and actions (Lanka and Wu 2018; Schramm et al. 2022).
- **Why the target is card 209.2's and not card 209.3's.** The best of the imagined moves is what builds a way to a remembered token a step at a time; card 209.3 showed the recordings themselves hold none.
- **Why not the agent's own play first.** Own play would give the honest rate at which the agent itself comes across things, and it is the later step. With hindsight unrestricted it would carry the same selection: only what was met is drawn.
- **One closeness, three situations.** No part is added and no mode. The rule changes what the same number learns for a goal that is not located; the located cases keep their hindsight.
- **What it does not give.** A way to explore. With an honest value an unlocated goal is rated low under every action; which way to walk to find one is the next question and is only reported here.
- **The brain's counterpart.** For a goal whose place is known, hippocampal cells carry its direction and distance, also when it is hidden from view (Sarel et al. 2017). For food not yet located, a forager goes by the habitat's average rate of encounter, learned from its own searching (Charnov 1976). Outcomes selected afterwards belong to neither.
- **Known limits carried in:** the zombie's probability (card 208.3); the dark; card 209.3's finding that the recordings do not walk back to remembered tokens.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| A goal met later may be met by a token the state did not hold (a partial view) | holds | holds | no: the whole grid is seen, and the rule changes nothing | holds | general |
| Whether the token later met is one memory holds can be read: same place, same code | needs positions in a common frame (the pose is given) | holds | holds | needs pose and correspondence | the adapter's pose; declared |
| The data comes from something that knows more than the agent sees | human play by people who know the map | holds (the script reads the true map) | no recordings | demonstrators who see more | why the rule matters most here; it does not depend on it |

## 3. Dependencies

- Card 208.3: the one-step model. Card 209.2: the reading and arm R's closeness. Card 209: the trials, bounds and criteria. Card 209.3: `trial.py --oracle`.
- The switch, written and smoke-tested: `tools/card209/close.py --hind located` (default `any`).
- `tools/card210/drawcheck.py` (data checks 1 to 3).

## 4. Data check

Seed 0, arm R's closeness, no fit; one run of 3 minutes on held-out recordings, awake and by daylight (`runs/210/`).

1. **A goal the state does not locate** (no token with its code anywhere in the 25 x 25 map).

   | Goal drawn from | share of that source's goals | how soon the recording meets it | the closeness's value |
   |---|---|---|---|
   | Any recorded step | 16.4% | 0.013 (80% not within 100 steps) | 0.59 |
   | A later state of the episode (hindsight) | 6.5% | 0.42 (always met, by the draw) | 0.63 |

   "How soon" is 0.9 to the power of the steps less one, the closeness's own scale; 0 if not met within 100 steps.
2. **The trials' goal with none of the kind in the map.** "A tree beside me": the closeness of the best action is 0.69, and the recording stands beside a tree at 0.12 (695 steps). Water: 0.67 against 0.06 (2,654 steps).
3. **A goal whose code is only in the bank, by the path to it** (goals from any recorded step).

   | Path | 1 to 3 | 4 to 6 | 7 to 9 | 10 to 14 | 15 to 30 |
   |---|---|---|---|---|---|
   | The closeness's value | 0.72 | 0.59 | 0.54 | 0.51 | 0.49 |
   | By the shortest path | 0.86 | 0.64 | 0.48 | 0.33 | 0.18 |

   The value follows the path down to about 0.55 and stops there, at the value of knowing nothing. The live trials of cards 209.2 and 209.3 have the same shape: 94 to 97% reached at 3 to 5 steps, 58 to 60% at 6 to 9, 14 to 24% at 10 to 20.
4. **What hindsight shows for a remembered code.** Where the goal's code is only in the bank, the token the recording later meets is the one in the bank on 60% of goals: 77% at a path of 4 to 6, 37% at 10 to 14, 5% at 15 to 30. The rest are other tokens of that code, met by the script's knowledge of the map.
5. **The rule in training.** It drops 15% of candidate goals. A smoke fit of 60 iterations runs (13.2 GB RAM, 6.6 GB GPU); nothing is read from it.

## 5. Feasibility gate

Seed 0. One closeness, 4,000 iterations as in cards 209 and 209.2 (about 14 minutes).

**Offline** (held-out recordings).

- **Upper bound:** the label-told fit, 99.8% in view and 97.6% from the bank alone. **Baseline:** arm R, 97.1% and 72.5% (67.0% at 7 to 12 cells).
- **Go:** card 209's bars (at least 75% in view, 65% from the bank alone, rank correlation 0.5 in view), **and the value of an unlocated goal:** for "a tree / water token beside me" with none of the kind in the map, the closeness of the best action at most 0.39 for both kinds (0.69 and 0.67 now). 0.39 is the worth of a token ten steps away.
- **Reported:** data check 3's row for the new fit; the share at 7 to 12 cells from the bank; how often another action is rated above every move.

**Live, card 209's 298 validation trials.**

- **Bounds:** the script 100%; arm R with the four moves only, 87.6%. **Baselines:** arm R 76.8% with 58 stalled trials; card 209's closeness under this reading, 81.2%; random moves 25.5%.
- **Go:** at least 83% reached and at most 27 stalled trials (card 209.1's bars, unchanged).
- **Only on a live miss:** the same closeness with real next states (`--oracle`, 6 minutes), to say whether the one-step model or the closeness loses the trials.

### Gate result (2026-12-06, seed 0): no-go, offline

| | value of an unlocated goal: tree / water (bar 0.39) | in view (bar 75%) | from the bank alone (bar 65%) | of that, at 7 to 12 cells | closeness from the bank alone at 6 / 8 / 12 cells |
|---|---|---|---|---|---|
| Arm R (card 209.2) | 0.69 / 0.67 | 97.1% | 72.5% | 67.0% | 0.69 / 0.65 / 0.62 |
| **Hindsight only for what the state holds** | **0.60 / 0.51** | 96.9% | 71.0% | 65.8% | 0.68 / 0.63 / 0.61 |
| The recording stands beside one | 0.12 / 0.06 | | | | |
| Following the recording until one is in the map, then walking to it | 0.19 / 0.12 | | | | |

The rule lowers the value of an unlocated goal by 0.09 and 0.16 and leaves the choice of move where it was. The bar is missed, so no live trial was run. For a goal drawn from any recorded step with its code nowhere in the map the value fell from 0.59 to 0.45 (met at 0.013).

**After the miss: what holds the value up** (two fits of 5 to 6 minutes, each with the rule on and card 209.3's target, which reads the action the data took next and takes no maximum).

| Target | value of an unlocated goal: tree / water | in view | from the bank alone | closeness in view at 3 / 4 / 6 cells | from the bank alone at 6 / 8 / 12 cells |
|---|---|---|---|---|---|
| The maximum over 17 imagined states (the card's fit) | 0.60 / 0.51 | 96.9% | 71.0% | 0.88 / 0.80 / 0.69 | 0.68 / 0.63 / 0.61 |
| The data's next action, at the 0.9 expectile | 0.79 / 0.73 | 94.9% | 60.3% | 0.88 / 0.79 / 0.67 | 0.62 / 0.60 / 0.60 |
| The data's next action, at the mean (no lean to the better outcome) | 0.27 / 0.20 | 95.9% | 64.2% | 0.75 / 0.56 / 0.32 | 0.24 / 0.18 / 0.18 |
| By the discount | | | | 0.90 / 0.81 / 0.66 | 0.66 / 0.53 / 0.35 |

With no lean to the better outcome the value of an unlocated goal is honest (0.27 and 0.20) and so is nothing else: a token in view is rated by what the script did about it, not by how soon it can be reached, and from the bank the value is at its floor by 8 cells. With the lean, by a maximum or by an upper expectile, the unlocated value floats at 0.5 to 0.8. In the card's fit the best of the 17 imagined states is rated 8.5% above doing nothing for an unlocated tree and 11% for water (0.603 against 0.556; 0.513 against 0.461). A value copied forward at a discount of 0.9 holds itself up at exactly an 11% lift.

## 6. Success criteria and prediction

Card 209's three, bars unchanged. Three seeds, 50 test worlds, six passes a measure, tree and water targets.

1. **A seen token is reached (P9, P12).** Mean success at least 85%, every seed at least 75%; median path at most 1.5 times the shortest. Card 209: 83.7%.
2. **The goal decides (C4, P12).** With two seen tokens of different kinds 4 to 12 cells away, the named kind is reached first in at least 80% of trials. Card 209: 76.9%.
3. **Memory is used (P2, P10).** With the target's kind out of view, success at least 70%, and at least 20 points lower with the bank cleared. Card 209: 77.0% and 38 points.

**Decision rule, set now.** Keep if all three pass; a keep makes this agent the candidate for a new arch_version, the user's to sign off. If the offline value of an unlocated goal stays above 0.39, the card stops at the gate: the draw was not what holds it up, and the target's lean to the better outcome is next. If that bar passes and the live gate misses, the real-next-state arm names the part, and the decision is revise.

**Reported, no bar:** trials by path length; timed-out trials by cause; with nothing of the kind in the map, whether any move is rated above doing nothing (the exploring case, for a later card); ms a step.

**Prediction.** The value of an unlocated goal falls, to between 0.2 and 0.4; clearing 0.39 for both kinds is about an even chance, because the target's maximum over 17 imagined states also lifts a value that nothing anchors. If it clears, the share at 7 to 12 cells from the bank rises above 75% (67.0% now), trials of 6 to 9 steps are reached at over 75% (58%), and the live gate passes at 84 to 89%. If the value stays above 0.5, nothing else moves and the card stops.

**Budget.** Gate: one fit of about 14 minutes, the offline checks 5 minutes, one set of trials 5 minutes (6 more on a miss): 25 to 30 minutes. Main run, only on a go: two fits and twelve sets of trials two at a time, about 65 minutes. No run passes 30 minutes; every run capped.

## 7. Result

**Stopped at the feasibility gate (seed 0), offline; no live trial and no criterion was run.** Section 5 holds the tables.

- **The cause of the stall from memory is measured.** A goal the state does not locate is valued 0.59 to 0.69, where the recordings meet it at 0.01 to 0.12 and following the recording until one shows gives 0.12 to 0.19 (data checks 1 and 2, and the gate's table). A token six steps away is worth 0.59, so a remembered token beyond that is worth less than knowing nothing. In every fit so far the value from the bank alone follows the path down to that floor and stops.
- **The change does a part of the repair.** With hindsight kept only for tokens the state holds, the unlocated value falls to 0.60 and 0.51 (bar 0.39). The choice of move is unchanged (97% in view, 71% from the bank alone).
- **What holds the rest up is the target's lean to the better outcome, applied where nothing anchors it.** A goal that is never met has no target of its own: its value is copied from the next state's, times 0.9. A maximum over 17 imagined states, or an upper expectile over what the data did, lifts each copy by about a tenth, and the value stays where it started. With no lean it falls to 0.27 and 0.20.
- **The lean cannot simply be dropped.** It is what makes the closeness of a located token say how soon it can be reached, not how soon the script reached it. Without it a token 4 cells away in view is worth 0.56 (0.81 by the discount), and from the bank the floor is reached by 8 cells.
- **What a repair has to do:** lean to the better action, which the agent controls, without leaning to the luckier estimate. The maximum is the right form; its fault is that it picks the highest of 17 noisy readings and reports that reading.
- **The prediction held in part.** The unlocated value was predicted to fall to 0.2 to 0.4, with an even chance of clearing 0.39; it fell less (0.51 to 0.60) and did not clear. The stated reason for a miss, the maximum lifting a value nothing anchors, is what the diagnosis found.
- **Added 2026-12-06, after a review the user passed on: the network can read the far map; propagation does not teach it to** (`tools/card210/reach.py`; held-out recordings, the kind out of view, the share of steps on which the preferred move brings the nearest remembered token nearer, by that token's offset along its farther axis; chance 45 to 46%). The convolutions reach 9 cells from the agent; beyond that only a position-free maximum over the map carries the token.

  | Offset along the farther axis | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
  |---|---|---|---|---|---|---|---|---|---|
  | Told from labels (card 209's upper bound) | 97.0% | 97.6% | 97.7% | 97.9% | 97.8% | 97.8% | 97.9% | 98.1% | 95.2% |
  | Arm R (propagation) | 90.7% | 88.8% | 83.2% | 67.4% | 58.6% | 52.2% | 48.1% | 40.0% | 39.8% |
  | This card's fit | 89.1% | 87.9% | 81.6% | 68.4% | 58.1% | 47.8% | 42.3% | 40.3% | 35.5% |

  The label-told fit holds at every offset, and at paths of 13 to 24 (97.5 to 98.1%), beyond the paths it was trained on: the form is not what stops at 9 cells. Propagation falls steadily from 6 cells and is below chance at 11 and 12, where a move away drops the token off the map and the state is then rated as one that locates nothing. Nothing in the network carries a value from one map position to the next; each distance has to be learned by its own chain of copies through time, which is where the floor takes over.
- **Not measured:** the rule's effect live; seeds 1 and 2; the three criteria.
- **Time:** the gate's fit 15 minutes and its checks 7; the two diagnosis fits and their checks 18. About 40 minutes of runs, of 25 to 30 budgeted for the gate; the overrun is the diagnosis, every run under 10 minutes but the card's fit.

## 8. Decision

**Revise.**

The rule is right in kind and too small alone; cr5 is unchanged and nothing is adopted. `--hind located` is kept as a switch and carried into the next card as its base, not as a standing default: it has no live result.

The next card should change one thing, how the target takes the best of the imagined states: the action is chosen by one closeness and its value is read from a second, fitted apart (the double estimator of van Hasselt 2010), so that the best action is still sought and the highest noise is not reported. Its gate is this card's: an unlocated goal at most 0.39, then the live bars. If that misses too, three target changes will have failed on these recordings, and the line should go to the agent's own play with the goals it was given, where a value that is too high is corrected by acting on it (draft card 207).
