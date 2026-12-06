---
id: "209.3"
title: the closeness's target from the data's own actions — and, with real next states in place of imagined ones, whether the t+1 prediction is the cause
rung: 7
serves: [P12, P9, P21, P6, P2, P10, C4, C6]
status: done
verdict: gate no-go (from the bank alone 58.6% against 65% offline; live 66.1%, and 68.1% with real next states, against 83%)
arch_version: cr5
date: 2026-12-06
---

# 209.3: the closeness's target from the data's own actions

Roadmap step 3 (skills in System 1), rung 7. Drafted on the user's word of 2026-12-06: see the 209 line to its end and find out whether the problem lies with the prediction of the next step's tokens (the "t+1 target"). Approved by the user on 2026-12-06 and run that day. **Planned as the last card of the line:** it ends in keep, or in stop with one of two named causes (section 6).

**What card 209.2 left.** The agent takes the action whose imagined next state is closest to its goal. It reached 76.8% of seen tree and water tokens (bar 83%) and stalled in 58 trials (bar 27). Restricted to the four moves it reached 87.6%. So about 11 points are lost to the other thirteen actions (sleep, `do`, placing, making), and the rest to paths of 10 steps or more, where the closeness is flat. Two parts could be at fault: the one-step model, which imagines the next state of an action the recordings never took in such a state, and the closeness, whose training target takes the best of those 17 imagined states without any of them being checked.

## 1. Question

Two questions, answered on the same trials.

1. **Diagnosis.** If each action's imagined next state is replaced by its real next state, does the agent reach its goals? If so, the one-step model's imagined states are what is lost; if not, the closeness is.
2. **One change.** If the closeness's target reads only the action the data took next, and no imagined action the data never took, do the flatness and the stalls go, and do card 209's three criteria pass, in unmodified Crafter?

Rung 7, Roadmap step 3. Serves P12, P9, P21, P2 and P10, C4, and C6 (what is scored is the consequence, a goal reached, not the next frame).

## 2. What changes

One component: **the target the closeness is fitted to.** The one-step model, the reading of its output, the closeness's network, the goals, the acting rule and the trials are card 209.2's arm R.

```
card 209.2   c(T(s_t, a_t), g)  is fitted to   1                                         if g is observed at t+1
                                               0.9 x the highest of c(T(s_t+1, a'), g)   otherwise,
                                                     over all 17 actions a'
card 209.3   c(T(s_t, a_t), g)  is fitted to   1                                         if g is observed at t+1
                                               0.9 x c(T(s_t+1, a_t+1), g)               otherwise,
                                                     a_t+1 the action the data took next
             and an error counts 0.9 where the target lies above the estimate, 0.1 where it lies below:
             of what the data did next from like states, the fit follows the better outcomes (the 0.9 expectile)

measured     the same agent with each action's real next state in place of the imagined one, for the old
(no change)  closeness and the new: a copy of the simulator is stepped with each of the 17 actions and its
             frame is read as the bank would hold it
```

T is card 208.3's one-step model, c the closeness, g a goal token. Nothing imagined is chained in either form.

- **Why this, and why the current form cannot get there** (rule 0). A maximum over 17 imagined states is only as good as the worst-checked of them. The closeness is fitted on the imagined state of the action the recordings took; the other sixteen enter the target unrated, and an over-rated one is copied into the target and spreads backward. That is the over-estimation of learning values from fixed data (Kumar et al. 2019). Card 209.2 measured its mark: the closeness is 0.65 at 8 cells and 0.62 at 12 where the discount gives 0.53 and 0.35, and the best move is worth 0.011 to 0.015 over doing nothing where it should be worth 0.05. Reading only the data's next action removes every unchecked state from the target; the expectile recovers "the best action" from among those the data took (implicit Q-learning, Kostrikov, Nair and Levine 2021; the goal-conditioned form holds up on noisy and pixel data in OGBench).
- **Why not the agent's own play first** (the proposal in card 209.2). Own play gives a real worth to the tries the agent happens to make; the maximum goes on reading every action it has not yet tried in each state, and data check 2 shows the false effects are spread over all thirteen. It also needs a new collection each time the agent changes. Own play remains the way to learn beyond the script (draft card 207).
- **Why the one-step model stays in the acting.** It is the part under test. The agent still compares 17 imagined states, thirteen of them for actions the recordings rarely took in such states, and nothing in training rates those. Whether that still decides is what the real-next-state arms measure.
- **Why the real-next-state arms.** They are the upper bound for any repair of the one-step model, and they split the loss in two. This is a measurement: the simulator's copy knows the world's own next changes, which no model could.
- **The brain's counterpart.** Midbrain dopamine neurons signal the error of a prediction for the action the animal went on to take, not for the best action it could have taken (Morris et al. 2006). And they differ in how they weigh good surprises against bad ones, so that some learn an optimistic value, an upper expectile of what followed (Dabney et al. 2020).
- **Known limits carried in:** the zombie's probability (card 208.3); the dark; a creature that moves out of view is not moved in the imagined map.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| The data is sequences: each state comes with the action taken next | holds | holds | holds (own play) | holds | general |
| The data holds approaches to the goals asked for; a target read from what the data did finds a way only there | needs play or own play | holds (the script walks to trees and water) | no recordings, own play only | demonstrations or play | declared: the limit of learning from recordings; own play lifts it (draft card 207) |
| What follows a state and action is mostly decided by them; an upper expectile reads luck as skill | mostly | mostly (creatures move at random) | holds | sensor and motor noise | declared; the known bias of expectile targets |
| The simulator can be copied, to give each action's real next state | possible | used | possible | no | measurement only; no part of the agent |

## 3. Dependencies

- Card 208.3: the one-step model. Card 209.2: the reading (`--mapread view`), arm R's closeness and its trials. Card 209: the trials, their bounds and the three criteria.
- Two switches, written and smoke-tested: `tools/card209/close.py --boot data --expectile 0.9` (default `max`, card 209's target) and `tools/card209/trial.py --oracle`.
- `tools/card209_3/swap.py` (data check 2).

## 4. Data check

Seed 0, no fit; every run under 5 minutes (`runs/209.3/`, and card 209.2's trial files). The simulator is read only to score.

1. **In the stalls, the chosen action's imagined state is not the state of doing nothing.** Card 209.2's timed-out trials, the agent awake and choosing an action other than a move: 921 choices in arm R, 892 in arm RO. The imagined body tokens differ from those imagined for doing nothing on 92% and 81% of them, the imagined map on 41% and 24%. In the simulator 88% and 84% of those actions changed nothing (the faced cell and the items held are the same after).
2. **Which part of the imagined state lifts those actions, on recordings** (arm R; 18,649 pairs of a held-out daylight step and a tree or water goal; `swap.py`). Every action other than a move is scored three ways. On recordings some of these actions would work (a `do` at a tree, a sleep when tired), so doing nothing's state is not the truth on every step; the live arms are the proper test.

   | Path to the token | one of them is rated above every move | with doing nothing's body tokens | with doing nothing's map |
   |---|---|---|---|
   | In view, 4 to 6 cells | 15.9% | 7.1% | 12.6% |
   | Bank alone, 4 to 6 | 16.4% | 10.1% | 12.0% |
   | Bank alone, 7 to 9 | 34.2% | 28.0% | 18.6% |
   | Bank alone, 10 to 12 | 56.7% | 53.2% | 26.2% |

   Far from the goal the imagined map does it: with doing nothing's map the share at 10 to 12 cells halves. The one-step model gives a map that differs from doing nothing's on 76% of steps for sleep, 69% for `place table`, 58% for `place stone`, 37% for `do`, 34% for `place furnace` and 24 to 25% for each making and for `place plant`; most of these actions could not work on most of these steps. What remains with the map made equal (26%) is the closeness rating a state that stays put above every state a step on: the flatness.
3. **So both parts carry a share,** as far as recordings can show: false effects in the imagined states of actions the recordings seldom took, and a closeness too flat to outvote them. The gate measures each share live.
4. **The real-next-state arm is exact and cheap.** Copying a world and stepping it takes 1.4 ms, and the copy's next frame equals the world's own. In a smoke run of 8 trials the state it gave for the action taken matched the bank's state a step later at 100.0% of codes, 99.98% of known positions and 100% of body tokens (152 steps). A set of 298 trials needs about 62,000 copies, a minute and a half.
5. **Smoke test of the new target:** 60 iterations with `--boot data` run (13.2 GB RAM, 6.6 GB GPU); nothing is read from them. One imagined state enters each target, not 17, so a fit is several times quicker than card 209.2's 13 minutes.

## 5. Feasibility gate

Seed 0, card 209's 298 validation trials (50 worlds, tree and water; the same trials for every agent). A trial is stalled when it times out with the agent asleep over half the steps, or awake and moving on under a quarter.

**Step 1, no fit: real next states with arm R's closeness (O1).** Against arm R's agent (76.8%, 58 stalled) and its four moves only (87.6%, 35 timed out). No bar: this is half of the diagnosis.

**Step 2, the new closeness, offline** (4,000 iterations as in cards 209 and 209.2; held-out recordings).

- **Upper bound:** the label-told fit, 99.8% in view and 97.6% from the bank alone. **Baselines:** arm R, 97.1% and 72.5% (67.0% at 7 to 12 cells); the one-step model with no closeness, 61.8% and 44.2%.
- **Go:** card 209's bars, at least 75% in view, 65% from the bank alone, rank correlation 0.5 in view. **Reported:** the mean closeness by distance against the discount's value; data check 2's first column for the new fit (`tools/card209_2/nonmove.py`).

**Step 3, the new closeness, live:** its agent (N) and the same closeness with real next states (O2).

- **Upper bound:** O2. If O2 misses the bars below, no one-step model could make this closeness pass, and the card stops. **Bounds and baselines:** the script 100%; arm R 76.8% with 58 stalled; random moves 25.5%.
- **Go, for N:** at least 83% reached and at most 27 stalled trials (card 209.1's live bars, unchanged). One set of trials carries about 5 points either way; N and O2 run on the same trials and are also compared trial by trial.

### Gate result (2026-12-06, seed 0): no-go

**Offline: the new fit misses from the bank alone** (held-out recordings; the preferred move brings the token nearer).

| | in view (bar 75%) | from the bank alone (bar 65%) | of that, at 7 to 12 cells | rank correlation in view (bar 0.5) | mean closeness from the bank alone at 6 / 8 / 12 cells |
|---|---|---|---|---|---|
| Arm R (the maximum over 17) | 97.1% | 72.5% | 67.0% | 0.94 | 0.69 / 0.65 / 0.62 |
| The new target | 94.8% | **58.6%** | 52.2% | 0.93 | 0.62 / 0.61 / 0.62 |
| By the discount | | | | | 0.66 / 0.53 / 0.35 |

In view the new fit follows the discount: 0.99, 0.88, 0.79 and 0.67 at 2, 3, 4 and 6 cells (1, 0.90, 0.81, 0.66). From the bank alone it is as flat as arm R and points the way less often. An action other than a move is rated above every move on 48.9% of steps at 7 to 9 cells from the bank and on 58.6% at 10 to 12 (arm R: 34.2% and 56.7%).

By the card's rule the gate stopped here. The two live sets of step 3 were started in the same command that printed this result; they took 6 minutes and are reported because they complete the square.

**Live: the square** (298 validation trials; go at 83% reached and at most 27 stalled).

| | reached | stalled: asleep + awake | trials in which the agent fell asleep | reached by path: 3–5 / 6–9 / 10–20 steps | kind out of view |
|---|---|---|---|---|---|
| Arm R, imagined next states (card 209.2) | 76.8% | 31 + 27 | 74 | 94.4 / 57.7 / 14.3% | 57.9% |
| Arm R, real next states (O1) | 78.5% | 32 + 17 | 65 | 95.6 / 58.8 / 23.8% | 62.1% |
| New target, imagined next states (N) | 66.1% | 40 + 42 | 78 | 90.6 / 32.0 / 14.3% | 39.3% |
| New target, real next states (O2) | 68.1% | 48 + 27 | 95 | 92.8 / 34.0 / 14.3% | 42.1% |
| Arm R, the four moves only (card 209.2) | 87.6% | none | none | 98.9 / 77.3 / 38.1% | 78.6% |

One set carries about 5 points either way. Trial by trial, real next states lose 9 trials and gain 14 under arm R's closeness, and lose 5 and gain 11 under the new one. The new target loses 38 and gains 6 with imagined states, 39 and 8 with real ones. The check of the real-next-state arm held throughout: the state given for the action taken matched the bank a step later at 100.0% of codes, 99.95% of known positions and 100% of body tokens (3,060 and 3,850 steps).

**After the miss, one diagnosis** (`tools/card209_3/datarate.py`; held-out recordings, awake, daylight): what the recordings hold about a token that is remembered and out of view.

| Path to the remembered token | the recorded move lowers the path: tree / water | a token of the kind is beside the agent within the path plus 2 steps: tree / water |
|---|---|---|
| 4 to 6 cells | 43.7 / 34.1% | 16.7 / 13.4% |
| 7 to 9 | 47.6 / 42.9% | 12.2 / 8.7% |
| 10 to 12 | 47.4 / 44.4% | 9.3 / 8.0% |
| 13 to 24 | 49.6 / 46.7% | 7.4 / 11.8% |

A move chosen at random lowers the path on about 44% of steps. The script does not walk back to what it remembers: it reads the true map and heads for the nearest target, seen or not.

## 6. Success criteria and prediction

Card 209's three, bars unchanged. Three seeds, 50 test worlds, six passes a measure, tree and water targets.

1. **A seen token is reached (P9, P12).** Mean success at least 85%, every seed at least 75%; median path at most 1.5 times the shortest. Card 209: 83.7%.
2. **The goal decides (C4, P12).** With two seen tokens of different kinds 4 to 12 cells away, the named kind is reached first in at least 80% of trials. Card 209: 76.9%.
3. **Memory is used (P2, P10).** With the target's kind out of view, success at least 70%, and at least 20 points lower with the bank cleared. Card 209: 77.0% and 38 points.

**Decision rule, set now.** The four gate results form a square, old and new target by imagined and real next states, and each outcome has its reading:

| Outcome | Reading | Decision |
|---|---|---|
| N passes the gate and the three criteria pass | The target was the fault and is repaired | **Keep.** The agent is the candidate for a new arch_version, the user's to sign off |
| N misses, O2 passes | The closeness is sound on real states. What is lost is lost in the imagined states of actions the recordings never took: **the t+1 prediction, as the thing the acting runs over, is the cause** | **Stop the line.** The user chooses what replaces it: own play in the model and the closeness (draft card 207), or a policy read from the closeness with no one-step model in the acting |
| O2 misses | Closeness by propagation over the recordings is the limit even with perfect next states: **the t+1 prediction is cleared** | **Stop the line,** with what the closeness lacks by path length |
| N passes the gate, a criterion misses on three seeds | Reported with the square | **Revise,** once, only if the miss is inside one set's noise; else stop |

**Reported, no bar:** O1 against arm R, and O2 against N (what the imagined states cost under each target); trials by path length; timed-out trials by cause and by the action repeated; the offline share at 7 to 12 cells; ms a step.

**Prediction.** O1 lands near the four-moves result, 84 to 89% with 30 to 40 trials timed out: real next states remove the false effects, and long paths still fail on the flat closeness. Offline the new fit passes, the mean closeness falls toward the discount's value (below 0.58 at 8 cells and 0.50 at 12; now 0.65 and 0.62), and an action other than a move is rated highest on under 35% of steps at 10 to 12 cells (57% now). Live, N reaches 82 to 88%; passing both bars is about an even chance, and the stalled-trial bar is the harder one. O2 is at or above N. The likeliest miss is the second row: a sharper closeness that still loses trials to imagined effects, most of them sleeps.

**Budget.** Gate: O1 about 7 minutes; one fit of at most 16 minutes; the offline diagnosis 2 minutes; N and O2 side by side about 8 minutes: 35 minutes. Main run, only on a go: two fits (seeds 1 and 2) and twelve sets of trials two at a time, about 60 minutes. No run passes 30 minutes; every run capped.

## 7. Result

**Stopped at the feasibility gate (seed 0); the three criteria were not run.** Section 5 holds the tables.

- **The t+1 prediction is not what loses the trials.** With each action's real next state in place of the imagined one, the agent reaches 78.5% against 76.8% under arm R's closeness, and 68.1% against 66.1% under the new one (bar 83%). That is 2 points, inside one set's 5, and the same in both rows. With real next states the agent still falls asleep in 65 trials, and awake it repeats `place table`, sleep, `do` and doing nothing. Of its 730 such choices in timed-out trials 604 changed nothing, so the state they led to was the state of staying put, and the closeness rated it at least as high as any step.
- **The closeness is what fails, and it fails from memory.** In view both fits point the way (95 to 97% offline) and trials with the target in view are reached at 90 to 94%. With the target's kind out of view 58 to 62% are reached under arm R and 39 to 42% under the new target. From the bank alone the closeness is 0.61 to 0.65 at 8 cells and 0.62 at 12 under either target, where the discount gives 0.53 and 0.35.
- **The change made the agent worse.** A target from the data's own next action reaches 66.1% against 76.8%, and from the bank alone it prefers the right move on 58.6% of steps against 72.5% (bar 65%). In view it is the better calibrated of the two. Card 209.2 named the target's maximum over unchecked actions as the cause of the flatness. Taking the maximum away leaves the flatness, and removes what the maximum did supply: a way toward a remembered token that the recordings never took.
- **Why, as far as this card shows.** The recordings do not go back to remembered tokens: with the kind out of view the recorded move lowers the path on 34 to 50% of steps (chance 44%). What the data did next cannot teach a return the data never made. The maximum over imagined moves builds one a step at a time, and reached 72.5%.
- **Data check 2 against the live result.** On recordings the one-step model's false maps accounted for half of the steps where another action outranks every move. Live, removing every false effect gains 2 points: the closeness's own rating of staying put takes their place.
- **The predictions were wrong on three counts.** O1 was predicted at 84 to 89% (78.5%), the offline bars were predicted to pass (the bank alone missed), and N at 82 to 88% (66.1%). The outcome predicted likeliest, a sound closeness losing to imagined effects, did not happen.
- **Not measured:** seeds 1 and 2; the three criteria; real next states in the closeness's training (the swap was made at acting only; the closeness is fitted on the imagined states of recorded actions, which card 208.3 found close to the real ones on recordings).
- **Time:** about 20 minutes of runs, of 35 budgeted for the gate. Peak 13.2 GB RAM and 6.6 GB GPU.

## 8. Decision

**Stop.**

This is the third row of the decision table: the closeness misses with real next states, so the prediction of the next step's tokens is cleared, and the 209 line ends here. cr5 is unchanged and nothing is adopted. Card 209.2's reading stays the standing one. The best agent of the line is card 209's closeness (83.7% of seen tokens on test, three seeds; 81.2% on validation under card 209.2's reading): sound in view and to about 5 steps, weak from memory beyond that.

What the line leaves for a later card: a closeness from memory needs data in which something walks back to what it remembers, and the recordings hold none. The agent's own goal-directed play would, each trial kept with the goal it was given and what it reached (draft card 207, learning beyond the script). Which component comes next is the user's choice; STATUS lists them.

Kept as tools: `trial.py --oracle` (real next states under any closeness), `close.py --boot data`, `tools/card209_3/swap.py` and `datarate.py`.
