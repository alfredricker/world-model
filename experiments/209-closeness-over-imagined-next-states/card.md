---
id: "209"
title: closeness over imagined next states — an action is as close to a goal as the state the one-step model says it leads to
rung: 7
serves: [P12, P9, P21, P6, P2, P10, C1, C2, C4, P17]
status: done
verdict: fail (criteria 1 and 2 of 3, narrowly; criterion 3 passes)
arch_version: cr5
date: 2026-12-04
---

# 209: closeness over imagined next states

Roadmap step 3 (skills in System 1), rung 7. Drafted on the user's ruling of 2026-12-04 on [card 208.3](../208.3-one-step-effect-every-term-a-likelihood/card.md): "move forward to the closeness card (Roadmap step 3) and record the zombie-code leak as a known limit". Approved by the user 2026-12-04 and run 2026-12-05.

**What the series left.** A closeness learned from an action's name could not say what the action does: [card 202.2](../202.2-closeness-by-propagation/card.md)'s preferred move brought a seen token nearer on 47 to 57% of held-out steps (chance 46%), and the step it failed on was the first, whether a move puts a token two cells off beside the agent (AUROC 0.69). Card 208.3 built that step apart: a one-step model that sees 99.4% of blocked moves and answers the same question at AUROC 0.999, on three seeds. Card 202.2's decision named what comes next: the closeness as a property of states, with an action scored by the closeness of the state the model says it leads to.

## 1. Question

If the closeness reads the state the one-step model imagines for an action, and is learned by propagation over recorded steps, does it point the way to a seen token, and does System 1 choosing by it reach that token and go to the goal it is told, in unmodified Crafter? Rung 7, Roadmap step 3. Serves P12 (a learned sense of closeness), P9, P21 ("one imagined effect at a time"), P2 and P10 (the target may be out of view), C4.

## 2. What changes

One component: **what the closeness reads.** The objective is card 202.2's propagation; the goals, their draw, the offline measure and the live trials are cards 202.1's and 202.2's; the one-step model is card 208.3's, frozen.

```
before (card 202.2)
  closeness  c(h, a, g): the state and the action's name. What the action does had to be learned inside the value,
             from one outcome a step.

after (card 209)
  imagine    s' = T(s, a), card 208.3's model: at every map position the most probable next token, placed by the
             imagined shift; the imagined body tokens and facing.
  closeness  c(s', g), between 0 and 1: one network reads an imagined state and a goal.
  target     c(T(s_t, a_t), g) -> 1                                          if g is observed in the recorded s_t+1
                                  gamma * max over a' of c(T(s_t+1, a'), g)    otherwise     (0 after the last step of a life)
             gamma 0.9; the maximum runs over all 17 actions and is read by a slowly following copy of c.
  acting     the action whose imagined next state is closest to the goal.
  arms       A: the goal enters after the read, beside the state (cards 202.1, 202.2).
             B: A, and the goal is first matched against the imagined map: one channel marks the positions whose
                token matches the goal's, one marks where the goal asks for it (for a body goal: its slot, and
                whether the slot matches). The match is the rule that reads "holds" (cosine above 0.995).
```

- **Why this, and why the current form cannot get there** (rule 0). Card 202.2 measured it: propagation orders states by distance (rank correlation 0.41) and cannot separate the moves of one state, because a recorded step shows one action's outcome for one goal. The one-step model has that outcome for every action from 80 targets a step. Scoring an action by the closeness of its imagined effect is QRL's form (LITERATURE: "actions scored by d(T(z, a), g)") and GOAL P21's.
- **One imagined step, never a chain** (LESSONS: "query a network only in the form it was trained on"; the user, 2026-09-30: no search over imagined action sequences). The closeness reads imagined states in training and in use, and each is one step from a recorded or observed state. No imagined state is fed back to the model.
- **Not a walking component** (the user, 2026-12-03). One closeness for any token goal, a world token at an offset or a body token in its slot, trained together. A walk is that closeness given a world token.
- **Why arm B.** In cards 202.1 and 202.2 memory gave nothing: with the token only in the bank every fit was at chance. In arm A the read must carry where every token lies before it knows which is asked for. Arm B recalls first: the goal is a cue, memory answers with where it matches, and the read works on that.
- **The brain's counterpart.** At a choice point a rat's hippocampus sweeps a short way down each option in turn before it commits, and the options are valued one at a time (Johnson and Redish 2007; vicarious trial and error). Arm B is recall by cue: a goal reactivates the places stored with it.
- **Known limit carried in** (the user's ruling). Card 208.3's probability at a zombie is 13 points high. This card reads the most probable token and the pose, not the probability.
- **Watched** (the user, 2026-12-04). The model sees 83.8% of blocked moves on the agent's own play against 99.6% on recordings. Timed-out trials are reported by whether a move the model said was free did not shift the agent. The known repair is own-play transitions in the model's training; it is not in this card.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| A one-step model gives a next state the closeness can read | holds once built there | holds (card 208.3) | holds | holds | general |
| A goal's holding is read by matching a token at the goal's offset | holds, with a tolerance on the offset | holds | holds | holds, with a tolerance | general; tolerances are the adapter's |
| The best next closeness is a maximum over a fixed list of actions | holds | holds | holds | continuous | adapter; an actor replaces the maximum |
| Matching the goal against memory marks positions on a 25 × 25 grid | no | holds | holds | no | the matching is general (attention of the goal over entries); the grid is the map-shaped read's, declared in card 202.1 |
| The first experience is recorded play | human play | the script | replays | demonstrations | declared (C3) |

## 3. Dependencies

- Card 208.3: the one-step model (`runs/208.3/t_tok_plain_code_mask_bal_plik_s{0,1,2}`), passed on moves and interactions on three seeds.
- Card 202.2: the objective, the goal draw as built there, the reading of "holds" (matches the simulator on 25,047 of 25,047 held-out steps). Card 202.1: the offline measure with its bounds, the live trials with theirs (script 100%, random moves 22%).
- Card 181's encoder, card 201's bank, card 202's live harness and cloned policy.

## 4. Data check

Seed 0, no closeness trained (`runs/209/datacheck_s0.json`, `baseline_holds_s0.json`).

1. **Is a goal's holding read from the imagined state?** For goals drawn as in training on 25,549 held-out daylight steps: where a world goal is observed in the recorded next state, it holds in the imagined one on 93.6% of 3,150; where it is not, on 0.9%. Body goals: 95.8% and 0.2%.
2. **The one-step model alone, with no closeness** (a move is preferred only if its imagined state shows the token beside the agent; card 202.1's measure and rows): 61.8% of 34,936 steps with the token in view, 95.7% at two cells and chance beyond; 44.2% of 27,538 with it only in the bank (chance 44.3%). The closeness has to supply everything past two cells.
3. **Time.** A fit runs at 0.2 seconds an iteration (17 imagined states a sample), so fits are 4,000 iterations: 13 minutes, 26 if the machine runs at half speed.
4. **Smoke test, seen before the bars below were confirmed** (arm B, 400 iterations, 79 seconds): 92.3% in view, 50.1% from the bank alone, rank correlation 0.91 and 0.10. The bars are card 202.1's and were not moved.
5. **The trial can be met without walking.** In a smoke test of the live trials (a 300-iteration closeness, 16 validation worlds) 6 trials were reached, 5 of them in one step by placing a table or a stone beside the agent. That meets the goal as given ("this token beside me") and tests no walk. *Changed before the run:* the evaluator picks targets from the kinds the agent cannot place, tree and water; card 202.1's four kinds are reported for seed 0 with the share met by placing. With tree and water alone the same closeness reached 3 of 16.

## 5. Feasibility gate

Seed 0; 4,000 iterations a fit; recordings only.

**Offline: card 202.1's measure, unchanged**, on the same held-out steps: the share where the preferred move brings the remembered token nearer, and the rank correlation of the closeness with the distance in cells.

- **Upper bound:** the same imagined states and read, told from labels which moves bring the token nearer (`--arm sup`). **Baselines:** chance 46.0% and 44.3%; the one-step model with no closeness, 61.8% and 44.2% (data check 2); card 202.2's best, 56.9% and 43.0%.
- **Go, for the stronger arm:** at least 75% in view and 65% from the bank alone, and rank correlation at least 0.5 in view.
- **Reported:** the same with the bank cleared; how often the closeness exceeds what the distance allows (0.9 to the power of that distance less two).

**Live: card 202.1's trials with tree and water targets** (data check 5), 50 validation worlds, six passes, the stronger arm. **Bounds, measured here on the same trials:** the script walking there; random moves; card 202's cloned policy given the same goal. **Go:** at least 60% reached, and 20 points above random moves and above the cloned policy. How greedily to act (the best action, or drawn in proportion) is chosen here, on validation worlds only.

**If the offline gate fails in both arms,** the card stops.

**Result of the gate: go, with arm B** (seed 0; `runs/209/cl_*_s0.json`, `trial_*_val_tree-water.json`).

| Offline, held-out steps | token in view (34,936) | bank only (27,538) | rank correlation in view |
|---|---|---|---|
| Bar | 75% | 65% | 0.5 |
| Upper bound, told from labels | 99.8% | 97.6% | 0.57 |
| **Arm B, goal matched against the imagined map** | **96.4%** | **67.0%** | **0.94** |
| Arm A, goal after the read | 65.6% | 47.1% | 0.18 |
| The model with no closeness | 61.8% | 44.2% | |
| Card 202.2's best | 56.9% | 43.0% | 0.41 |
| Chance | 46.0% | 44.3% | |

Arm B with the bank cleared scores 44.1% on the bank-only steps (chance), so the 67.0% comes from memory; it is 86.7% at 4 to 6 cells and 61.0% at 7 to 12. Its closeness exceeds what the distance allows on 7% of steps in view.

| Live, 298 trials on 50 validation worlds, tree and water | reached | median path / shortest |
|---|---|---|
| The script walking there (bound) | 100% | 1.0 |
| **Arm B, best action** | **78.9%** | **1.0** |
| Arm B, drawn in proportion (temperature 0.03; 0.1) | 72.8%; 33.6% | 1.25; 3.5 |
| Card 202's cloned policy, same goal | 56.4% | 2.0 |
| Random moves | 25.5% | 3.4 |

78.9% is over the bar of 60%, 53 points above random moves and 22 above the cloned policy. The agent takes the best action.

## 6. Success criteria and prediction

Card 202.1's three, never yet measured. Three seeds (encoder, one-step model and closeness), the stronger arm, 50 fresh test worlds, six passes a measure, tree and water targets (data check 5). **Changed from card 202.1:** fits use the recordings alone, with no rounds of own play; that is the next card's, with the model's own-play gap.

1. **A seen token is reached (P9, P12).** Mean success at least 85%, every seed at least 75%; median path at most 1.5 times the shortest.
2. **The goal decides (C4, P12).** With two seen tokens of different kinds 4 to 12 cells away, the named kind is reached first in at least 80% of trials.
3. **Memory is used (P2, P10).** With the target's kind out of view, success at least 70%, and at least 20 points lower with the bank cleared at every step.

**Decision rule, set now.** Keep if all three pass. Criteria 1 and 2 passing with 3 missing is a revise that keeps the closeness and names memory as the part to repair.

**Reported, no bar:** timed-out trials by cause (the watched item above); card 202.1's four kinds on seed 0, with the share met by placing; the other arm offline on seed 0; ms a step of acting.

**Prediction.** Offline in view 90 to 97%, well past the bar. From the bank alone I do not know: 50% after 400 iterations is 6 points over chance, and nothing in this series has yet used memory. That bar and criterion 3 are the likeliest misses. Live, 60 to 85% on criterion 1; trials that fail will mostly be stalls at a blocker the model did not see, since on its own play it misses one blocked move in six. Night survival is not tested: it needs the chain (card 204).

**Budget.** Gate: three fits (8, 13 and 13 minutes) and four sets of live trials, about 50 minutes. Main run: two more fits and thirteen sets of trials, about 65 minutes. No run passes 30 minutes; every run capped (13 GB RAM and 7 GB GPU in the smoke test).

## 7. Result

Arm B, three seeds, 50 test worlds, six passes, tree and water targets, the best action at each step (`results.json`; `runs/209/trial_cl_td_before_s{0,1,2}_*.json`).

| Criterion | Bar | Seed 0 | Seed 1 | Seed 2 | Mean | Verdict |
|---|---|---|---|---|---|---|
| 1. A seen token is reached (300 trials a seed) | mean 85%, each 75% | 81.7% | 81.7% | 87.7% | **83.7%** | **fail**, by 1.3 points |
| &nbsp;&nbsp;&nbsp;median path over shortest | at most 1.5 | 1.0 | 1.0 | 1.0 | 1.0 | pass |
| 2. The named kind is reached first (275 trials) | 80% | 76.4% | 74.2% | 80.0% | **76.9%** | **fail**, by 3.1 points |
| 3. Kind out of view, reached (292 trials) | 70% | 76.7% | 72.9% | 81.5% | **77.0%** | **pass** |
| &nbsp;&nbsp;&nbsp;drop with the bank cleared | 20 points | 39.7 | 27.7 | 47.3 | 38.2 | **pass** |

**Verdict: fail on criteria 1 and 2, both narrowly; criterion 3 passes on every seed.**

What the numbers say:

- **The closeness points the way.** Offline, on the three seeds, the preferred move brings a token in view nearer on 96.4, 97.5 and 96.8% of held-out steps (card 202.2's best: 56.9%; the model alone: 61.8%), and its rank correlation with the distance is 0.94 to 0.95. Live, a reached target is reached by the shortest path (median ratio 1.0; the cloned policy 2.0).
- **Memory is used, for the first time in this series.** With the target's kind out of view 77.0% of targets are reached, and 38.8% with the bank cleared at every step. Offline from the bank alone: 67.0, 63.6 and 65.0% (chance 44%); on seed 0 that is 87% at 4 to 6 cells and 61% at 7 to 12.
- **Criterion 2 misses on unfinished trials, not on wrong goals.** The other kind is reached first in 5.1, 5.1 and 6.5% of trials; 14% time out.
- **The misses are stalls on an action that does nothing** (seeds 1 and 2; the count was added after seed 0's trials). In 82 to 90% of timed-out trials the agent moves on fewer than a quarter of its steps. It repeats `place table` (44 to 54% of the steps of timed-out trials, about 20 times a trial) or `sleep` (7 to 27%). A table costs wood, so most of those tries cannot have worked; when nothing changes, the same choice is made again. Trials of 3 to 5 steps are reached at 97 to 99%, of 6 to 9 steps at 68 to 84%, of 10 to 20 steps at 0 to 15%.
- **The one-step model imagines an effect for those actions that does not happen.** On validation worlds (seed 1), over 1,881 non-moves chosen in timed-out trials, the imagined state differs from the one imagined for doing nothing on the map in 81% (beside the agent in 63%) and in the body tokens in 82%. Card 208.3 had found the same offline and left it undiagnosed: a table placed on grass is predicted to work on about half of the 35 failed tries in the held-out recordings. Failed tries are that rare in recorded play.
- **Measured after this write-up, 2026-12-05** ([card 209.1](../209.1-own-play-in-training/card.md), data check; validation worlds, seeds 0 and 1). The stalls are of two kinds. In 23 of 57 and 33 of 63 timed-out trials the agent is asleep for over half the steps: it chose a `sleep` that worked. In 31 and 28 it is awake and repeats a try that fails: 91% of its awake non-moves change nothing, which confirms the inference above for `place table` and corrects it for `sleep`.
- **Found in [card 209.1](../209.1-own-play-in-training/card.md), 2026-12-05.** The false effect behind the awake stall is mostly not a table imagined at the faced cell. The one-step model's loss covers the 62 positions of the next view only; this card's agent reads the imagined code at all 625 map positions, the agent's own cell among them, where the model has no target. After a failed `place table` with wood enough, the model changes the code of the own cell on 95.8% of steps and of the faced cell on 4.4%. The reading of the imagined state is the defect, and the next card's change.
- **Corrected in [card 209.2](../209.2-imagined-state-by-the-banks-rule/card.md), 2026-12-06.** "Moves blocked where the model said free" counted moves chosen while the agent was asleep, which the simulator ignores: on the validation trials 227 of 257 such moves (seed 0) and 213 of 213 (seed 1) fall in trials with sleep. In trials with no sleep they are 30 of 1,129 moves and 0 of 972. Unseen obstacles were a smaller cause than the 7 to 14% above says, and sleep a larger one.
- **The watched item is a lesser cause.** Over all trials 7 to 14% of moves were blocked where the model said free; in reached trials at most 1.0%; in timed-out trials 48 to 58%, but those trials hold few moves. With the choice limited to the four moves as a diagnosis (validation worlds, seed 0; not the card's agent) 85.2% are reached against 78.9%, and 4% of moves in its timed-out trials are unseen blocks: what is left there is wandering on long paths.
- **Reported:** with card 202.1's four kinds (seed 0) 80.9% of 299 are reached, 104 of the 242 by placing a table or stone. Acting takes 66 ms for a batch of up to 50 worlds (17 imagined states each). Fits took 751 to 868 seconds.

**Against the prediction.** In view 96 to 98% (predicted 90 to 97%). The bank-only bar and criterion 3, named the likeliest misses, both passed. Live 83.7% (predicted 60 to 85%). The predicted cause of failures, a blocker the model did not see, is the lesser one; the larger is a non-move the model wrongly imagines to work.

## 8. Decision

**Revise.** By the rule set in section 6, a keep needs all three criteria, and criteria 1 and 2 miss by 1.3 and 3.1 points. The closeness over imagined next states, with the goal matched against the imagined map (arm B), is kept as built: it passes both gates, uses memory, and its misses trace to the one-step model, not to the closeness.

**The part to repair is the one-step model on the agent's own play:** it imagines effects for actions that fail (a table placed with no wood, a sleep) and misses one blocked move in six. Both are gaps between recorded play and the agent's own, and the repair is the one the user named on 2026-12-04: the agent's own transitions in the model's training. The next card is that one change, with the closeness refitted on the new model and these trials rerun unchanged against the bars above. ARCHITECTURE is not changed by this card; cr5 stands.
