---
id: "178"
title: edges between slots kept by exclusion — a slot's predicted effect may read only the slots that held-out prediction shows it depends on, to end the model-driven search's needless touches
rung: 6
serves: [P6, P3, P12, P21]
status: done
verdict: fail
arch_version: og5
date: 2026-11-28
---

# 178: edges between slots kept by exclusion

OGBench `visual-scene`. Drafted 2026-11-28 at the user's direction ("alright draft it"), after [card 171](../171-transition-head-trained-on-its-own-chains/card.md) left one open fault: the search that takes its effects from the scene model spends a seventh of its touches on parts already at the goal. Approved by the user the same day ("run dat jawn"). Section 4 was measured with card 171's model and agent as they are: two live checks on self-made problems and one on recorded touches, no training.

## 1. Question

The needless touches come from the model: its prediction for a drawer touch moves when the window or the window's lock changes state, and the search uses that. If each slot's prediction may read only the slots that held-out prediction shows it depends on, do the needless touches fall to og5's level, and does the model-driven search then come within 10 points of og5 on put-away chains? Rung 6; Roadmap steps 4 and 7 (a touch's conditions by contrast; planning forward one effect at a time). Serves P6, P3, P12 and P21.

## 2. What changes

One component: how other slots enter the transition head (`tools/card178/model178.py`, card 171's model and training with one addition). The encoder, the data, the targets, the chain training, the range and the planner (card 171's agent) are unchanged.

```
171   slot a's prediction <- its own state, the touch, and the sum of every other slot's message
178   slot a's prediction <- its own state, the touch, and the messages of the slots on a's kept edges
      an edge a<-b is kept only if leaving b out makes a's prediction worse on held-out episodes
```

- **Trained to predict with any subset.** During training each other slot's message is left out of a slot's context with probability one half, independently per example, slot and step of a chain. The same mask covers the one other place a slot reads others: the cube's "in view after" head, which reads every slot's next value.
- **Edges by exclusion** (CDL, in LITERATURE). After the fit, for each ordered pair the loss of a's predictions (changed or not, end value, and for the cube in view or not) is computed on held-out episodes with b left out and with b in, all else in. The edge is kept if leaving b out raises the loss by more than three standard errors of the paired difference. No penalty weight: LITERATURE records that a fixed penalty drops rare dependencies and that penalised soft gates sit at chance, and card 166's learned gates died at the start.
- **Used with the kept edges only**, in training's last 500 steps and in the search. A closed edge makes the prediction exactly blind to that slot.
- The edges are found once, on the gate's fit (320 training episodes, 80 held out), and fixed for the fits on all 400.

In the brain's terms: what an action's outcome depends on is learned as the contrast between the outcome with and without a factor present (Cheng 1997, causal power). An analogy, not evidence.

Declared: the dropout rate (one half) and the three standard errors; an edge is between slot indices, as card 168's slot embedding is. Unchanged exceptions from cards 170 and 171: the drawer range over remembered put-ins, the progress score for partial chains, the thresholds. **Loss accepted before the run:** up to 10 points on the five-task mean and on each task, as in cards 170 and 171.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| An effect depends on few other things | holds | holds | holds | holds | general |
| Memory holds the effect with the other thing in each of its states | rare pairs are missing | the same | holds | holds with play data | general; a pair never seen both ways stays closed and is learned by trying (P14) |
| An edge is between two fixed slots | no: things come and go | no | varies | fixtures only | declared; the general form computes the edge from the two tokens |
| Nothing but the arm changes the scene between touches | mobs, day and night | mobs | holds | holds for a still scene | declared, as in card 170 |

## 3. Dependencies

- [Card 171](../171-transition-head-trained-on-its-own-chains/card.md): model, training, agent and probe. [Card 170](../170-effects-imagined-by-the-scene-model/card.md): the search. [Cards 168](../168-consequence-trained-scene-world-model/card.md) and [169](../169-zero-heuristic-event-bfs-on-ogbench/card.md): og5.
- CDL (`2206_13452`) and FCDL (`2406_03234`): dependencies found by leaving an input out; NPS and SPARTAN: hard, sparse edges. All in LITERATURE.

## 4. Data check

**Live: what each needless touch is for.** 100 locked put-away problems, card 171's agent acting on its own plans (`tools/card178/locate.py`, `runs/178/locate_summary.json`). A touch is needless if it is on the window or its lock while both are truly at the goal: 135 of 842 touches (16.0%; og5 4.9% on card 171's logs by the same count).

| The 135 needless touches | Count |
|---|---:|
| The agent's own reading says the window or its lock is off the goal (a reading fault, not a planning one) | 38 |
| The reading agrees they are at the goal, and the plan goes there and back around other touches | 97 |
| — of these: without the detour the chain runs, but its imagined end misses the goal (the drawer's end value in 45, the cube not hidden in 31) | 63 |
| — without the detour a touch is predicted to do nothing (the drawer pull in 21; probability 0.40 against 0.99 inside the detour) | 28 |
| — without the detour the chain reaches the goal in imagination (the search's own choice) | 5 |
| — no there-and-back in the plan | 1 |

So at least 87 of the 97 are one mechanism (the 63, and 24 of the 28; in the other 4 the stopped touch is itself on the window): the model's prediction for a drawer or cube touch differs with the state of the window or its lock. Replacing the read vectors by recalled ones, values unchanged, removes the detour in 30 of 97, so the read-against-recalled difference card 171 suspected is not the main cause. With card 170's agent (card 168's weights): 104 needless of 824; of the 80 where the reading agrees, 51 end off the goal and 28 stop, 22 of those at a window pull that is itself part of the detour.

**Recorded touches: how far an unrelated slot moves a prediction.** The 400 training episodes; the other slot's vector replaced by the recalled vector of its other state (`tools/card178/cross.py`).

| Pull on | Slot put in its other state | End value moves by more than the "same reading" threshold: card 171, card 168 | Same-state control |
|---|---|---:|---:|
| drawer (1,200 pulls) | window | 26.7%, 12.9% | 1.1%, 0.2% |
| drawer | window's lock | 25.1%, 12.8% | 3.1%, 0.1% |
| window (1,101 pulls) | drawer | 9.5%, 9.1% | 0.1%, 0.0% |
| window | drawer's lock | 13.4%, 7.6% | 1.0%, 0.4% |
| drawer | its own lock (the true dependence) | pull blocked in 99.5%, 99.8% | |
| window | its own lock | pull blocked in 50.1%, 87.8% | |

- A quarter of drawer pulls change their predicted end when a part that cannot affect the drawer changes state. A search that may flip that part will find the state under which the end lands on the goal.
- Card 171's chain training doubled this (13% to 25–27%), which fits its needless touches rising from 11.8% to 15.4% (card 171's own count, a tighter tolerance).
- The window's own lock blocks only half the window pulls in card 171's model (88% in card 168's). Reported; not this card's target.
- **Not covered by this card:** the reading faults (38 of 842 touches here, 21 of 870 in a first run: 2.4–4.5%), a floor for any fix to the head.
- **Memory and time.** 100 live problems take about 90 s (0.70 GB of GPU, 2.5 GB of RAM); the recorded check 4.7 GB of GPU and 4.6 GB of RAM. Card 171's fit took 336 s.

## 5. Feasibility gate

Every agent gets the same problems: the agent draws from its own random stream, not the problem generator's (card 171's fault), and the share of identical problems is reported.

- **Upper bound:** the same model with the edges set by hand to the true ones (drawer from its lock, window from its lock, cube from drawer). It shows whether closing the wrong edges removes the needless touches live. A stand-in for passability only.
- **Trivial baseline:** card 171's model: 25–27% of drawer pulls moved by an unrelated slot; 14–17% needless touches over three runs of 100 problems.
- **Go or no-go** (fit on 320 training episodes, edges from the other 80; development problems, 30 per set, seeds 102 and 101):
  1. With the kept edges, an unrelated slot moves the end of at most **3%** of drawer and window pulls (the control's level).
  2. Each slide's own lock still blocks its pulls no less often than in card 171's model, less 5 points (99.5% and 50.1%).
  3. Needless touches on the development put-away problems at most **7%** with the hand-set edges and with the kept ones (card 171: 14–17%; og5 4.9%).

Result of the gate, before the main run: **failed on bar 2**; the main run was not made. Two fits of 122 s each (3.4 GB of GPU, 5.7 GB of RAM at peak); all 30 development problems per set were identical across the four agents.

| Bar | Kept by exclusion | Set by hand (upper bound) | Card 171 | Verdict |
|---|---:|---:|---:|---|
| 1. Pulls whose end an unrelated slot moves | 0% | 0% | 9.5–26.7% | pass |
| 2. A slide's own lock still blocks its pulls: drawer, window | **0%, 8.4%** | 99.9%, **7.0%** | 99.5%, 50.1% (bars 94.5%, 45.1%) | **fail** |
| 3. Needless touches, development put-away | 5.2% | 5.3% | 11.4% (og5 3.7%) | pass |
| Solved, development: mixed, put-away | 57%, 30% | 90%, 77% | 83%, 90% (og5 87%, 83%) | reported |

The test kept one edge of the three true ones: the window from its lock (3.3 standard errors). The drawer from its lock scored 0.0 and the cube from the drawer 0.1.

## 6. Success criteria and prediction

Fresh self-made problems, 100 per set, the same for every agent; then the benchmark, with code, weights and edges frozen first.

1. **Needless touches at most 7%** of touches in put-away episodes (card 171: 14–17%; og5 4.9%; the reading faults alone are 2.4–4.5%).
2. **Put-away within 10 points of og5** on the same problems, and mixed problems at most 5 under (card 171: 64% against 75%, and 87% against 89%, on unmatched samples).
3. **The five benchmark tasks, 50 episodes each, seed 0:** each within 10 points of og5 (100, 90, 98, 88, 76%). Run only if criteria 1 and 2 pass.

Reported, not judged: the kept edges; card 171's one-touch and three-touch measures; touches per episode and search time; how the remaining needless touches and failures divide.

Prediction. The gate's bar 1 holds by construction where an edge closes; whether the test closes the right ones: two in three (the cube's dependence on the drawer is the rare one, 121 closings that hide it). Criterion 1: three in five. Criterion 2: two in five, since 16 of card 171's 36 failures had fewer than two needless touches and og5 itself fails a quarter. All three: about one in four.

Budget: two fits at the gate and one or two after, about 6 minutes each; live sets about 90 s per 100 problems per agent; the benchmark about 3 minutes. About 40 minutes, every run its own capped run under 10 minutes (8 GB of RAM, half the GPU, `tools/card178/run.sh`).

## 7. Result

**Fail at the gate.** No criterion was run; the benchmark is untouched and og5 is unchanged. Numbers in [results.json](results.json).

**Why exclusion drops the true edges.** The scene shows a lock's state on the slide itself: the simulator paints the drawer's and the window's handle red while locked. So the lock is readable from the slide's own slot, and leaving the lock's slot out costs nothing.

| Measured on the 80 held-out training episodes | Value | Reference |
|---|---:|---|
| The drawer's lock read by a linear probe from the drawer's own slot | 93.9% | from the lock's slot 95.8%; from the window's slot 56.6% |
| The same with card 168's and card 171's weights | 82.6%, 80.0% | training with messages left out strengthened it |
| Pulls predicted with no edge into the drawer (the kept model) | 91.0% | with the hand-set edges 91.4% |

A model can predict recorded pulls without the edge, and the test rightly finds it unneeded for prediction. The search needs it all the same: an imagined press changes only the lock's slot, so without the edge no press makes a pull possible, and the kept model solves 30% of put-away problems. Edges found by what prediction needs are not the edges an imagined action needs when one slot shows another's state.

**After the verdict: the upper bound on 100 fresh problems per set,** identical for every agent (seeds 502 and 501; `runs/178/live_fresh_summary.json`). The hand-set edges are a stand-in, not a result for the method.

| 100 fresh problems per set | og5 | Card 171 | Hand-set edges |
|---|---:|---:|---:|
| Mixed locks, slides and table cube | 86% | 79% | **91%** |
| Locked put-away | 84% | 63% | **65%** |
| Needless touches, put-away | 2.8% | 16.3% | 4.6% |
| — of which the reading itself says off goal | 11 of 14 | 20 of 139 | 28 of 29 |
| Touches per put-away episode | 5.2 | 8.6 | 6.5 |
| Put-away failures that are give-ups | 13 of 16 | 10 of 37 | 24 of 35 |

- **The mechanism of section 4 is confirmed by intervention.** With the wrong edges closed the planned detours are gone: 1 needless touch in 29 is left that is not a reading fault, against 119 in 139.
- **The needless touches were not what holds put-away back.** With them gone put-away is 65%, 19 points under og5 on the same problems, and the failures turn from wandering into giving up. Criterion 2 would have failed with perfect edges.
- **Mixed problems gain:** 91% against card 171's 79% and og5's 86%, 5 points being about what 100 paired problems can tell apart.
- On card 171's recorded measures the two fits are level with or above it: whole state after one touch 81.4% and 81.9% (78.4%), after three 72.8% and 75.0% (69.9%). "Hidden after an imagined put-in" is 57.7% and 74.7% (84.0%) on 19–20 cases.
- Caveats: the upper-bound model was fitted on 320 episodes and card 171's on 400; one model seed; the reading faults (2–5% of touches) are untouched.

## 8. Decision

**Stop.** The line "cure the needless touches to reach og5 with learned effects" ends here. The cause was located and is real: the transition head lets a part that cannot matter move a prediction, and closing those edges removes the detours. But the label-free way to find the edges fails in this scene for a reason that will recur, a lock painted on the thing it locks; and even the hand-set edges leave put-away 19 points under og5. og5 keeps its written effects and guards as a declared limit. What remains open for whoever returns to it: the put-away chain in imagination (the agent now gives up, 24 of 35 failures), and edges tested under the state the search actually carries, a slot's value with its vector recalled, where the painted lock is averaged away.
