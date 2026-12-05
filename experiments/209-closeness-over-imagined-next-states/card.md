---
id: "209"
title: closeness over imagined next states — an action is as close to a goal as the state the one-step model says it leads to
rung: 7
serves: [P12, P9, P21, P6, P2, P10, C1, C2, C4, P17]
status: approved
verdict:
arch_version: cr5
date: 2026-12-04
---

# 209: closeness over imagined next states

Roadmap step 3 (skills in System 1), rung 7. Drafted on the user's ruling of 2026-12-04 on [card 208.3](../208.3-one-step-effect-every-term-a-likelihood/card.md): "move forward to the closeness card (Roadmap step 3) and record the zombie-code leak as a known limit". Not approved; no fit has been run beyond a smoke test (section 4).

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

*(Not run.)*

## 8. Decision

*(Pending.)*
