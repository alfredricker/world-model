---
id: "209.1"
title: the agent's own play in training — the one-step model and the closeness learn from what the agent's own choices led to
rung: 7
serves: [P12, P9, P21, P6, P2, P10, C3, C4]
status: done
verdict: gate no-go (the one-step model misses its offline bars at 13,000 and at 26,000 iterations; the cause found is outside this card's component)
arch_version: cr5
date: 2026-12-05
---

# 209.1: the agent's own play in training

Roadmap step 3 (skills in System 1), rung 7. Drafted on the user's word of 2026-12-05 ("draft") after [card 209](../209-closeness-over-imagined-next-states/card.md). Approved by the user 2026-12-05 ("approved").

**What card 209 left.** An agent that takes the action whose imagined next state is closest to its goal reached 83.7% of seen tree and water tokens (bar 85%), went to the named kind first in 76.9% (bar 80%) and used memory (77.0% out of view, 38.8% with it cleared). Its misses were stalls. Card 209 deferred own play to this card ("fits use the recordings alone, with no rounds of own play; that is the next card's") and named the repair: the agent's own transitions in the one-step model's training.

## 1. Question

If the transitions of the agent's own play are added to the training data, of the one-step model and of the closeness, do the stalls go, and do card 209's three criteria pass, in unmodified Crafter? Rung 7, Roadmap step 3. Serves P12, P9, P21, P2 and P10, C4, and C3 ("own play once acting begins", CHARTER's Current world).

## 2. What changes

One component: **the training data.** The one-step model's form and loss are card 208.3's, the closeness and its objective card 209's (arm B), the trials card 209's.

```
before (cards 208.3, 209)
  data       469,000 recorded steps of a script that reads the true map. It places a table when it holds the wood
             and sleeps when it is tired, so the recordings hold few tries that fail.

after (card 209.1)
  own play   in 240 new worlds a seed the script plays the first 20 to 140 steps (as before a trial); from there
             card 209's agent acts, to step 190. It keeps one goal at a time, a world token drawn from its own bank
             2 to 15 cells away, rarer tokens more often, until that token is observed beside it or 40 steps pass.
             It reads tokens, pose and bank only. 200 worlds to learn from, 40 held out.
  model      card 208.3's fit, on the recordings and the own play together. No labels are needed: the next frame's
             tokens are the target, as for a recorded step.
  arms       M:  the closeness is refitted as in card 209, on the recordings alone, over the new model.
             MC: M, and the closeness learns from the own play too: a quarter of each batch is drawn from it.
  acting     unchanged: the action whose imagined next state is closest to the goal. One imagined step, never a chain.
```

- **Why this, and why the current form cannot get there** (rule 0). Section 4 measured what a stall is. Awake, the agent repeats a try that fails (91% of its non-moves change nothing) because the model imagines the try working: a table placed, in 96% of failed placings. That is the model's error, and only tries that fail can correct it. Asleep, the agent has chosen a sleep that worked; the closeness, which never saw where a daytime sleep leads, scored the imagined sleeping state above every move. That is the closeness's error, and arm MC is there for it.
- **One round, the agent of card 209 as the player.** The agent is drawn to the actions whose imagined effects are wrongly good, so its own play holds exactly those tries. A second round, with the repaired agent as the player, is the next card's if new false effects show.
- **Not DAgger.** Card 202 asked the script what it would have done in the learner's states, and it did not help. Here nobody is asked: the world answers each action with the next frame.
- **A quarter of each batch** for the closeness in arm MC, because the own play is 7% of the steps and each recorded step would otherwise outweigh it 14 to 1 (Ball et al. 2023 draw half of each batch from the agent's own experience; a quarter keeps the recorded walks in the majority). The model needs no such share: half of each of its batches is already drawn evenly over the 17 actions.
- **The brain's counterpart.** A forward model of one's own actions is corrected by the difference between the predicted and the felt result of each movement the animal itself makes (Wolpert, Miall and Kawato 1998, the cerebellum). The value of a choice that led nowhere falls by the same kind of error (Schultz, Dayan and Montague 1997).
- **Known limits carried in:** the zombie's probability (card 208.3); the dark (no night test here).
- **Watched** (the user, 2026-12-04): moves blocked where the model said free. The own play holds too few for a bar on one seed (37 held out); they are reported over three seeds.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| The agent can act in the world and store its own transitions | holds | holds | holds | holds | general |
| A failed try costs nothing that cannot be undone | mostly | holds by day; a sleep in the open at dusk can kill | a level may end | no: a failed try can break things | declared; safe exploration is not in this card |
| The next frame's tokens are a target for any action taken | holds | holds | holds | holds | general |
| Goals for own play are tokens drawn from the agent's own bank | holds | holds | holds | holds | general |
| The first steps of a world of own play are the script's | human play | the script | replays | demonstrations | declared (C3) |
| A fixed share of each batch comes from own play | holds | holds | holds | holds | general; the share is a setting |

## 3. Dependencies

- Card 208.3: the one-step model's form, loss and codebooks (three seeds pass on moves and interactions).
- Card 209: the closeness (arm B), its fits `runs/209/cl_td_before_s{0,1,2}` as the players, the live trials and their bounds.
- Card 202's live harness; card 202.1's own-play collector, rewritten for this agent (`tools/card209_1/play.py`).
- Learning a model from the agent's own experience: Sutton 1991 (Dyna); sampling own and prior data side by side: Ball et al. 2023 (LITERATURE).

## 4. Data check

Seed 0 unless said (`runs/209/trial_*_diag2.json`, `*_diag3.json`; `runs/209.1/play_own1s0.json`, `own_208.3_*_own1hs0.json`). The simulator is read only to score.

1. **What a stall is** (card 209's agent, validation worlds, seeds 0 and 1). Of 57 and 63 timed-out trials, the agent is asleep for over half the steps in 23 and 33; awake and moving on under a quarter of its steps in 31 and 28; neither in 3 and 2. Awake, 91% of its 1,120 and 1,110 non-moves change nothing (the faced material and the items held are the same after). *This corrects card 209's reading, which had inferred the first and not seen the sleep.*
2. **Why those actions are chosen** (the same trials, awake). `place table` is 52 and 65% of the non-moves, and the imagined map differs from the one imagined for doing nothing in 100% of them. `sleep` is chosen 154 and 95 times, and its imagined state is closer than any move's by 0.02 or more in 41 and 43%.
3. **The own play, collected** (240 worlds, 3.4 minutes): 40,195 steps, 20,621 of them the agent's (14,900 by day). Of the agent's steps 24 to 27% are moves, 37 to 40% a `place`, 9 to 14% a `sleep`; it is asleep on 23 to 26%. It reaches 72% of the 1,951 goals it draws.
4. **Card 208.3's model on the held-out own play** (40 worlds, 2,684 of the agent's daylight steps):

   | The agent's step | steps | an effect is imagined beside the agent |
   |---|---|---|
   | A `do`, `place` or `make` that changed nothing | 1,211 | 67.5% |
   | &nbsp;&nbsp;&nbsp;of them `place table` | 582 | 96.4% |
   | &nbsp;&nbsp;&nbsp;`do` / other `place` / `make` | 280 / 265 / 84 | 38.2% / 47.5% / 27.4% |
   | One that did change something | 91 | 76.9% |
   | A `sleep` that did not work (energy full) | 144 | 99.3% (anywhere on the map) |
   | A `sleep` that worked | 34 | 100% |

   Blocked moves are seen on 83.8% of 37 and free moves on 100% of 571. Whether a try works is decided by tokens the model reads (the items held, the faced token), so the first rows can fall.
5. **A sleeping view is readable:** 7.4% of its tokens have no code within tolerance. An idea that sleep's effect cannot be written in codes was checked here and dropped.
6. **Smoke test of the whole path:** the model fitted on recordings and own play together (150 iterations), the closeness over it with a quarter of each batch from own play (60 iterations), a live trial with both. All run; nothing is read from them.

## 5. Feasibility gate

Seed 0, on the own play of data check 3. The model: 13,000 iterations as in card 208.3. Each closeness: 4,000 iterations as in card 209.

**Offline, the model on the held-out own play.**

- **Upper bound:** the same form where its data is plentiful, card 208.3 on held-out recordings: a change imagined where none happened on 4.3% of steps the state decides. **Baseline:** card 208.3's model on the held-out own play, the table above.
- **Go:** an effect imagined beside the agent on at most 15% of failed tries (67.5% now) and 10% of failed `place table` (96.4%); on at most 15% of failed sleeps (99.3%); on at least 70% of tries that worked (76.9%). **And nothing lost on the recordings:** card 208.3's bars on held-out recorded steps by day (blocked moves 95%, changed targets where the state decides 80%, false change at most 5%, arrival AUROC 0.985).

**Live, card 209's validation trials** (298 trials on 50 worlds, tree and water; the same trials for every agent).

- **Bounds:** the script 100%; card 209's agent choosing among the four moves only, 85.2% (a diagnosis: what is left when no non-move can be chosen). **Baseline:** card 209's agent, 78.9%, with 54 of its 57 timed-out trials a stall (asleep over half the steps, or awake and moving on under a quarter).
- **Go, for the stronger arm:** at least 83% reached, and at most 27 stalled trials (half of 54).
- **Reported:** both arms; card 209's offline measure for each closeness (bars there 75% in view, 65% from the bank alone).

**If the model misses its offline bars, or neither arm passes live,** the card stops with what was measured.

### Gate result, offline: the model misses three of its four bars (2026-12-05)

The model was fitted on the recordings and seed 0's own play together (502,199 steps, 13,000 iterations, 385 seconds). On the agent's daylight steps of the 40 held-out worlds, and on the own play it was fitted on:

| An effect is imagined on | bar | card 208.3's model | new model, held out | new model, the own play it learned from |
|---|---|---|---|---|
| failed tries (beside the agent) | at most 15% | 67.5% | **21.2%** of 1,211 | 12.0% of 4,908 |
| failed `place table` | at most 10% | 96.4% | **26.1%** of 582 | 15.2% of 1,824 |
| failed sleeps (anywhere) | at most 15% | 99.3% | **36.8%** of 144 | 31.5% of 949 |
| tries that worked | at least 70% | 76.9% | 72.5% of 91 | 81.9% of 386 |

- **The own play helps, and not enough.** False effects on failed tries fall to a third (67.5% to 21.2%), against a bar of 15%. Blocked moves are now seen on 100% of 37 (83.8% before), the watched item.
- **Two causes show.** The model does not yet fit the own play it was given (15.2% of failed `place table` there, bar 10%; its loss was still falling when the fit ended), and it is worse again on new worlds (26.1%).
- **Where the false effects remain** (held out): a failed `place table` with a table already faced (43.6% of 181) or grass faced (27.8% of 79), and a failed `do` at stone (62.5% of 96; 99.0% before). With no wood held, 2.9% of 68.
- **The recordings' four bars hold:** blocked moves 99.9% (bar 95%), changed targets where the state decides 96.7% (bar 80%), a change imagined where none happened 4.2% (bar 5%; card 208.3's model 3.5%), arrival AUROC 1.000 (bar 0.985).
- **One loss on the recordings that had no bar here:** the imagined body token is exact on 78.0% of changed counts where the state decides (card 208.3's model 97.3%; its bar there 75%), and on 49.2% for `place` (95.0%). The model now often imagines a placing that changes the map and leaves the items held as they were.

By the rule above the card stops here. The two closeness fits and the live trials were not run.

### Amendment (the user, 2026-12-05: "let's do it a")

Set after the result above and before the refit: the model is fitted for 26,000 iterations instead of 13,000 (about 13 minutes), on the same data, and measured against the same offline bars. If they pass, the card runs as drafted with that model (for seeds 1 and 2 too). If they miss again, the card stops. The imagined body token on changed counts is reported beside them (no bar here; card 208.3's bar 75%).

### Result of the amendment: the bars are missed again

26,000 iterations, 759 seconds, the same data.

| An effect is imagined on (held-out own play) | bar | 13,000 iterations | 26,000 iterations | 26,000, the own play it learned from |
|---|---|---|---|---|
| failed tries (beside the agent) | at most 15% | 21.2% | **22.9%** | 13.2% |
| failed `place table` | at most 10% | 26.1% | **33.2%** | 16.7% |
| failed sleeps (anywhere) | at most 15% | 36.8% | **34.0%** | 35.2% |
| tries that worked | at least 70% | 72.5% | 71.4% | 83.4% |

On the recordings, a change imagined where none happened rises to 5.3% (bar 5%); blocked moves 99.8%, changed targets 97.1%, arrival AUROC 1.000; the imagined body token on changed counts 78.4% (card 208.3's model 97.3%). A longer fit is not the repair, and the card stops by the amendment's rule.

### Why: most of the false effect sits at a map position the model was never trained on

Measured after the miss, with no fit (seed 0, the same held-out own play; under five minutes).

- **The one-step model's loss covers the 62 positions of the next view and nothing else** (`tools/card208/step.py`, `next_targets`). The cell the agent stands on has no view token, and positions held only in the bank have none either. The model's output there has no target in any data.
- **Card 209's agent reads those positions all the same** (`tools/card209/close.py`, `imagine`): the imagined map is the model's most probable code at all 625 positions.
- **That is where the false effect is.** After a failed `place table` with wood enough (428 steps), card 208.3's model imagines a change at the agent's own cell on 95.8% and at the faced cell on 4.4%; the model with own play on 28.5% and 0%. Own play cannot repair an output that no step gives a target to.
- **Counted only where the model is trained** (the 62 view positions), the same bars read:

  | An effect is imagined on | bar | card 208.3's model | own play, 13,000 | own play, 26,000 |
  |---|---|---|---|---|
  | failed tries (beside the agent, in view) | at most 15% | 21.6% | 9.3% | 9.5% |
  | failed `place table` | at most 10% | 17.5% | 3.3% | 8.6% |
  | failed sleeps (anywhere in view) | at most 15% | 98.6% | 17.4% | 28.5% |
  | tries that worked | at least 70% | 70.3% | 67.0% | 67.0% |

  These are not the gate's measures and do not change its result. They say what own play does where it can act: failed placings are learned (17.5% to 3.3%), failed sleeps mostly (98.6% to 17.4%), and a failed `do` at stone only in part (99.0% to 62.5%, then 42.7%).
- **What this corrects.** Card 209 read its awake stall as the model imagining a table placed. On most of those steps the model imagined no table at the faced cell; it changed the code of the agent's own cell, and the closeness, which reads that cell, followed it. The data check of this card (row 4, 96.4%) measured the same thing without telling the two cells apart.

## 6. Success criteria and prediction

Card 209's three, bars unchanged. Three seeds (encoder, own play, model and closeness), the stronger arm, 50 test worlds, six passes a measure, tree and water targets.

1. **A seen token is reached (P9, P12).** Mean success at least 85%, every seed at least 75%; median path at most 1.5 times the shortest. Card 209: 83.7%.
2. **The goal decides (C4, P12).** With two seen tokens of different kinds 4 to 12 cells away, the named kind is reached first in at least 80% of trials. Card 209: 76.9%.
3. **Memory is used (P2, P10).** With the target's kind out of view, success at least 70%, and at least 20 points lower with the bank cleared. Card 209: 77.0% and 38 points.

**Decision rule, set now.** Keep if all three pass. A keep makes this agent the candidate for a new arch_version, which is the user's to sign off.

**Reported, no bar:** timed-out trials by cause (asleep, awake and stalled, moving); moves blocked where the model said free, over three seeds; trials by path length; ms a step.

**Prediction.** The model's bars pass: failed tries fall under 10%, since what decides them is in the tokens. Live, arm MC is the stronger. Arm M removes the awake stalls and leaves the sleep (about 82% on validation). Arm MC removes both where the closeness has a slope to follow: 84 to 88% on validation, criterion 1 at 86 to 90% on test, criterion 3 passes. Criterion 2 is the likeliest miss (79 to 84%). Two things can hold the result down. Where the closeness is flat, doing nothing may still score above every move, and the stall would stay under another action. And paths of 10 to 20 steps, 9% of trials, were reached at 0 to 15% in card 209; nothing here lengthens the closeness's reach, so criterion 1 is capped near 92%.

**Budget.** Gate: the model 9 minutes, two closeness fits of 14, two sets of trials, about 45 minutes. Main run: for seeds 1 and 2 own play 4 minutes, the model 9, the closeness 14, then twelve sets of trials: about 70 minutes. No run passes 30 minutes; every run capped (13 GB RAM and 7 GB GPU in the smoke tests).

## 7. Result

**Stopped at the feasibility gate (seed 0); the criteria were not run.** Section 5 holds the numbers.

- **The gate's offline bars are missed twice.** With the agent's own play in its training the one-step model imagines an effect on 21.2% of failed tries in held-out own play (bar 15%; card 208.3's model 67.5%), on 26.1% of failed `place table` (bar 10%; 96.4%) and on 36.8% of failed sleeps (bar 15%; 99.3%). Twice the iterations, the user's amendment, give 22.9%, 33.2% and 34.0%.
- **The prediction was wrong** ("failed tries fall under 10%, since what decides them is in the tokens"), and the reason was not in the data. Most of the false effect is the code of the agent's own cell, a position the model's loss never covers and card 209's agent reads. Counted where the model is trained, own play brings failed tries to 9.3% and failed placings to 3.3%.
- **What own play did repair:** blocked moves are seen on 100% of 37 in held-out own play (83.8% before), the item the user asked to watch.
- **What it cost on the recordings:** the imagined body token is exact on 78.0% of changed counts where the state decides (97.3% before; 49.2% against 95.0% for `place`). Not explained here.
- **Not measured:** whether the stalls go live. The two closeness fits and every live trial were left unrun, by the gate's rule.
- **Time:** about 35 minutes of runs (two model fits of 6.4 and 12.7 minutes, the checks under 5 each), of 115 budgeted.

## 8. Decision

**Revise.** The agent's own play in the model's training is kept as a direction (it repairs what it can reach), but it was the wrong first repair: the larger defect is that the imagined state is read at positions the one-step model has no say over. The next card changes that one thing, the reading of the imagined state: a position outside the next view keeps the code the bank holds for it. The closeness is refitted on such states (it is trained on imagined states), once over card 208.3's model and once over this card's 13,000-iteration model, which is already fitted, and card 209's live trials decide between them. The body-token loss on the recordings is carried there as a measure with a bar.
