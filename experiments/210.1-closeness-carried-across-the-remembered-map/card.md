---
id: "210.1"
title: closeness carried across the remembered map — a goal token's closeness spreads from position to neighbouring position
rung: 7
serves: [P12, P9, P21, P2, P10, C4]
status: done
verdict: pass
arch_version: cr5
date: 2026-12-06
---

# 210.1: closeness carried across the remembered map

Roadmap step 3 (skills in System 1), rung 7. Drafted on the user's word of 2026-12-06 ("draft") after [card 210](../210-hindsight-only-for-what-the-state-holds/card.md) and a review the user passed on; approved and run the same day. **Result: all three criteria pass; keep.**

**Where this sits in the user's picture of closeness** (2026-12-06). cr5's planner (card 184) chooses the subgoal: for a stone pickaxe, wood. This card is the next piece, the spatial understanding that takes the agent to a token it sees or remembers, also when the token leaves the view. It replaces the planner's walking, which reads the true map. Finding a token that is nowhere in memory is the third piece and is left for its own card.

**What cards 209 to 210 left.** The closeness learned by propagation through time is right in view (97% of steps) and fails from memory: it falls from 83% at 6 cells to 40% at 11 to 12, and a goal that is not located is valued 0.6. Told from labels, the same network is right on 95 to 98% of steps at every offset. The form can read the far map; nothing in it carries a value from one map position to the next, so each distance has to be learned by its own chain of copies through time.

## 1. Question

If the closeness of a world-token goal is computed over the remembered map, each position worth the discount times its best neighbour where a step can be taken, does the agent reach remembered tokens across the map, and do card 209's three criteria pass, in unmodified Crafter? Rung 7, Roadmap step 3. Serves P12, P9, P21, P2 and P10, and C4.

## 2. What changes

One component: **the form of the closeness for a goal that has a place.** The one-step model, the reading of its output, the acting rule (the action whose imagined next state is closest, over all 17 actions) and the trials are card 209.2's; the training goals are card 210's.

```
cards 209–210   closeness(state, goal) = a network's read of the 25 x 25 map and the body tokens;
                what a distance is worth is learned, one distance at a time

card 210.1      for a goal "this token at this view position":
                  a map position is worth 1 if, standing there, the token would be at the goal's position
                  any other position is worth 0.9 x its best neighbour, if a step can be taken onto it
                  repeated 30 times; the closeness is the worth of the agent's own position
                learned:  whether a step can be taken onto a position, from the token it holds
                          (one small network over the token's code, fitted by the closeness's own loss)
                fixed:    the four neighbours, the discount 0.9, the 30 repeats
                a goal in a body slot (an item held) has no place and keeps card 209's read
```

The imagined next state of each action is scored this way, as before. A move toward the goal scores one neighbour better; an action that changes nothing scores the agent's own position; an action that makes the token (placing a table) scores 1.

- **Why this, and why the current form cannot get there** (rule 0). Card 210 measured both faults of learning distance through time: an unlocated goal floats at 0.6, and beyond 6 cells the chain of copies does not teach the network what the labels show it can read. Here distance is computed, not learned: what holds one step from the goal holds everywhere on the map, and a goal with no source on the map is worth nothing.
- **The clauses this touches** (CHARTER, Roadmap step 3: "a goal-conditioned policy and a learned closeness"; "one transition model … every action, moves included"). The policy stays one: one closeness, over every action, moves and others alike. The transition model is untouched. What changes is that the closeness of a located goal is computed from a learned local quantity (can a step be taken here) and is no longer a learned global one. This is the form the user set on 2026-10-05: only the next step and whether it brings the agent closer, built locally on the believed map.
- **Why not a second closeness for the target** (card 210's proposal). It would lower the floor and leave each distance to be learned by its own chain.
- **The brain's counterpart.** Place cells replay a path backward from a reward, carrying its value to the places that lead there (Foster and Wilson 2006), and hippocampal activity sweeps ahead to a remembered goal before the animal moves (Pfeiffer and Foster 2013). The engineering form is the value iteration network (Tamar et al. 2016).
- **What it does not give.** A value for a goal nowhere in the map: every action then scores nothing, and the agent has no reason to walk anywhere. That is the exploring case, reported here and left for the next card.
- **Known limits carried in:** the zombie's probability (card 208.3); the dark; a remembered token that has since gone is walked to; the map ends 12 cells from the agent.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Memory holds places, and places have neighbours a step apart | positions in 3D; neighbours by the adapter's layout | a 25 x 25 map, four neighbours | the grid | a graph of remembered places, edges from the agent's own steps | the layout and the neighbours are the adapter's; the rule, a place is worth the discount times its best neighbour, is general |
| One action moves the agent to a neighbouring place | walking; jumps and falls differ | holds | only where an avatar moves | a mobile base | declared |
| Whether a step can be taken depends on the token at the place stepped onto | mostly; height differences too | holds | varies by game | geometry and contact | learned per token; declared limit |
| The goal has a place | world tokens | world tokens | world tokens | objects | a body-token goal has none and keeps card 209's read |

## 3. Dependencies

- Card 208.3: the one-step model. Card 209.2: the reading. Card 210: the training goals (`--hind located`) and its fit as baseline. Card 209: the trials, bounds and criteria.
- The switch, written: `tools/card209/close.py --form prop --kiter 30` (default `read`). `tools/card210/reach.py`.

## 4. Data check

Seed 0, every run under 6 minutes (`runs/210.1/`).

1. **The network can read the far map; propagation through time does not teach it to** (card 210, added table). By the remembered token's offset along its farther axis: told from labels 95 to 98% at every offset from 4 to 12; arm R 91% at 4, 83% at 6, 59% at 8, 40% at 12.
2. **The new form with nothing fitted** (a step counted as possible onto every token, at 0.88), offline on held-out recordings: the preferred move brings the token nearer on 97.9% of steps in view and **92.4% from the bank alone** (arm R 97.1% and 72.5%; told from labels 99.8% and 97.6%), and on 91.9% at 7 to 12 cells from the bank (67.0%). With the bank cleared, 46.5% (chance 44%).
3. **The same, live, on card 209's 298 validation trials.**

   | | reached | stalled: asleep + awake | trials in which the agent fell asleep | reached by path: 3–5 / 6–9 / 10–20 steps | kind out of view |
   |---|---|---|---|---|---|
   | Arm R (card 209.2) | 76.8% | 31 + 27 | 74 | 94.4 / 57.7 / 14.3% | 57.9% |
   | **The new form, nothing fitted** | **91.3%** | 8 + 8 | 21 | 96.1 / 84.5 / 81.0% | 88.3% |

   The 95% interval is 88.1 to 94.5%; the bars of cards 209.1 to 210 were 83% and 27 stalled trials. Paths are the shortest (median ratio 1.0). 175 ms a step for 50 worlds (62 before).
4. **What remains: 21 timed-out trials,** at paths of 3 to 12. Every token is counted as one the agent can step onto, so the way often leads through a tree or water. The one-step model sees that such a move is blocked, and the blocked move then scores the same as doing nothing and as sleep; awake, the agent's most frequent actions in these trials are sleep (79 steps) and `do` (58).
5. This run is also the smoke test of the fitting and trial paths.

## 5. Feasibility gate

Seed 0. One fit of 4,000 iterations (the same loss as cards 209 to 210; it now fits only whether a step can be taken, and the read for body goals).

- **Upper bound:** the script, 100% live; told from labels, 97.6% from the bank alone. **Baselines:** arm R (76.8%, 58 stalled); the new form with nothing fitted (91.3%, 16 stalled).
- **Offline go:** card 209's bars (75% in view, 65% from the bank alone), and from the bank alone no more than 2 points under the unfitted form's 92.4%.
- **Live go:** at least 83% reached and at most 27 stalled trials, unchanged.
- **Which form goes on, set now:** the fitted one, unless on the same trials it reaches 9 fewer (3 points) than the unfitted form; then the unfitted form goes on and the fitting is reported as not working.
- **Reported:** what the fit learned a step can be taken onto, by the kind of token (scoring only); timed-out trials by cause.

## 6. Success criteria and prediction

Card 209's three, bars unchanged. Three seeds, 50 test worlds, six passes a measure, tree and water targets.

1. **A seen token is reached (P9, P12).** Mean success at least 85%, every seed at least 75%; median path at most 1.5 times the shortest. Card 209: 83.7%.
2. **The goal decides (C4, P12).** With two seen tokens of different kinds 4 to 12 cells away, the named kind is reached first in at least 80% of trials. Card 209: 76.9%.
3. **Memory is used (P2, P10).** With the target's kind out of view, success at least 70%, and at least 20 points lower with the bank cleared. Card 209: 77.0% and 38 points.

**Decision rule, set now.** Keep if all three pass; a keep makes this agent the candidate for a new arch_version, the user's to sign off. Revise if the gate passes and a criterion misses. Stop if the gate misses.

**Reported, no bar:** trials by path length; what the agent does when nothing of the kind is in the map (the exploring case); ms a step.

**Prediction.** The gate passes. Fitting teaches that water, trees, stone and tables cannot be stepped onto, and the timed-out trials fall from 21 to under 12: 93 to 96% reached. Criterion 1 passes at 90 to 95%, criterion 3 at 85% or more out of view with a drop of 35 points or more. Criterion 2 is the least sure, at 80 to 90%: with two kinds in the map the agent goes to the named one, but a path that passes beside the other kind ends the trial. If the fit goes wrong, the likeliest way is that a step onto grass is learned as less than sure, which shortens how far a value carries.

**Budget.** Gate: one fit of up to 20 minutes and one set of trials of 6: under 30 minutes. Main run: two fits and twelve sets of trials two at a time, 60 to 80 minutes (40 if the unfitted form goes on). No run passes 30 minutes; every run capped.

## 7. Result

Run 2026-12-06 (`runs/210.1/`). **Gate: go. All three criteria pass on three seeds.**

**Gate, seed 0.** Offline, the preferred move brings the token nearer on 97.3% of steps in view and 91.9% from the bank alone (bars 75% and 65%; nothing fitted, 97.9% and 92.4%). Live, on card 209's 298 validation trials:

| | reached | timed out | trials in which the agent fell asleep | reached by path: 3–5 / 6–9 / 10–20 steps |
|---|---|---|---|---|
| Arm R (card 209.2) | 76.8% | 58 | 74 | 94.4 / 57.7 / 14.3% |
| Nothing fitted | 91.3% | 21 | 21 | 96.1 / 84.5 / 81.0% |
| **Fitted** | **97.3%** | **7** | 9 | 98.9 / 95.9 / 90.5% |

The bars were 83% and 27 stalled trials. Against the unfitted form the fit gains 21 trials and loses 3, so the fitted form went on.

**Main run, 50 test worlds, six passes a measure, tree and water targets.**

| | seed 0 | seed 1 | seed 2 | mean | bar | card 209 |
|---|---|---|---|---|---|---|
| 1. A seen token is reached | 98.7% | 97.7% | 97.3% | **97.9%** | 85%, each seed 75% | 83.7% |
| 2. The named kind is reached first | 89.5% | 89.5% | 87.6% | **88.9%** | 80% | 76.9% |
| 3. Reached with the kind out of view | 97.9% | 98.3% | 97.9% | **98.0%** | 70% | 77.0% |
| The same with the bank cleared | 40.1% | 39.0% | 39.0% | 39.4% | at least 20 points lower | 38.8% |

- The median path is the shortest one in every set (ratio 1.0; bar 1.5). Pooled over the seeds, measure 1 is reached on 99.7% of paths of 3 to 5 steps, 97.3% of 6 to 9 and 85.9% of 10 to 20 (card 209: 0 to 15% at 10 to 20).
- **Measure 2:** the other kind is met first in 9.8, 9.8 and 10.2% of trials (card 209: 5.1 to 6.5%). The shortest way to the named kind sometimes passes beside the other one, and that ends the trial.
- **What fails with the bank in place:** 36 timed-out trials of 2,601 (in 21 the agent sleeps for more than half the trial), 10 deaths.
- **What the fit learned a step can be taken onto** (seed 0; 1 means always): water 0.999, tree 0.955, stone 0.977, table 0.924. It did not learn what stops a step. A blocked best move then leaves the agent in place exactly as `noop`, `do` and sleep do, and they tie; [card 210.2](../210.2-passability-from-what-moves-do/card.md) takes this up.
- **The exploring case (no bar):** with the bank cleared the goal is nowhere in the map, every action scores the same, and the agent falls asleep in 461 of 876 trials.
- 173 ms a step for 50 worlds (card 209: about 65).

**Against the prediction.** Right: the gate passed; criterion 3 (98.0% and a drop of 59 points; predicted 85% or more and 35 points or more); criterion 2 in range, with the predicted cause. Too low: criterion 1 (predicted 90 to 95%, got 97.9%) and the gate (93 to 96%, got 97.3%). Wrong: the fit was predicted to learn that water, trees, stone and tables stop a step, and did not.

**Deviations.** The GPU was shared with another session of the user's from the main run on, so runs went one fit at a time and the fit's 1,300-second budget stopped seed 1's at 2,378 of 4,000 iterations (seeds 0 and 2 ran all 4,000); its results do not differ from the others'. A fault in my run script (a shell function named after the command it called) lost 10 minutes before any trial started. The three seeds differ little because a located goal's closeness is computed: they share the test worlds and differ in the one-step model and the weak fit.

## 8. Decision

**Keep.** All three criteria pass on every seed. The closeness of a goal that has a place is computed over the remembered map and no longer learned one distance at a time; with [card 210.2](../210.2-passability-from-what-moves-do/card.md), kept the same day, it is the candidate for a new arch_version, which is the user's to sign off. Not yet done: cr5's planner still walks by the true map, and a goal nowhere in the map gives the agent nothing to follow.
