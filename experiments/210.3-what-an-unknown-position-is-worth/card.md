---
id: "210.3"
title: what an unknown position is worth — exploring for a goal that is nowhere in the map
rung: 7
serves: [P12, P9, P15, P21, P2, C4]
status: draft
verdict:
arch_version: cr5
date: 2026-12-06
---

# 210.3: what an unknown position is worth

Roadmap step 3 (skills in System 1), rung 7, using the last clause of step 6 ("seen now, else remembered and carried forward, else a prior") in its smallest form. Drafted on the user's word of 2026-12-06 ("draft") after cards [210.1](../210.1-closeness-carried-across-the-remembered-map/card.md) and [210.2](../210.2-passability-from-what-moves-do/card.md). Not approved; section 4 holds short checks only.

**Where this sits in the user's picture of closeness** (2026-12-06). The second situation: "If I don't see a tree, I know to explore until I find one, and I have a learned intuition of how to navigate to find a tree." Cards 210.1 and 210.2 built the third (a token seen or remembered is reached in 99% of trials). When the goal is nowhere in the map, every action scores the same and the agent falls asleep in 458 of 876 trials.

## 1. Question

If a map position the agent knows nothing about counts, for a goal, as the tokens experience says it may hold, does the same closeness lead the agent to find a kind it cannot locate, without losing what cards 210.1 and 210.2 reach, in unmodified Crafter? Rung 7, Roadmap step 3 with step 6's prior. Serves P12, P9, P15, P21 and P2, and C4.

## 2. What changes

One component: **what an unknown map position is worth.** The propagation, the passability, the one-step model, the acting rule and the fits are card 210.2's.

```
card 210.2   a position is a source of worth 1 if a token of the goal's code is known there
             an unknown position is worth nothing; a step onto it is possible at the average rate
card 210.3   an unknown position is a source worth P(the goal's code is there)
             a step onto it is possible with the passability expected under the same P
             imagining a move does not make unseen positions known
               arm F  P = how often each code turned up at positions first seen later (every unknown position alike)
               arm N  P = a small network's reading of the known map around the position
             learned from the agent's own experience: the known map at step t -> the token found, at a later step
             of the same life, at each position unknown at t. No simulator read.
```

- **One closeness, no exploring mode** (the user, 2026-11-24 and 2026-12-06). A located token is a source worth 1 and an unknown position a source worth its probability; the same propagation carries both, and each action is scored as before. A token known nearby outweighs a guess; with none known, the nearest likely place draws the agent.
- **Why** (rule 0). Card 210 showed that a learned value for an unlocated goal floats (0.6) because nothing anchors it. Here it is anchored: it is the chance, measured on held-out recordings, that the token is found at a position.
- **Why two arms.** Arm F knows only how often a kind turns up and explores toward the nearest unknown position. Arm N is the "learned intuition": where a kind is likely, given what is around. Section 4 finds arm F already strong on this test, so arm N has to earn its place.
- **The third change in the list is not a choice.** Without it the first wiring failed (section 4, point 4): the newly visible cells of an imagined move were counted as known, so the unknown never came nearer.
- **The brain's counterpart.** People search a scene where its context says the object should be, before seeing it (Torralba et al. 2006; Võ and Wolfe 2013), remember a scene as extending past its edges (Intraub and Richardson 1989), and learn where food lies faster once a schema of the place exists (Tse et al. 2007).
- **Engineering precedent.** Exploring toward the frontier of the known map (Yamauchi 1997), and frontiers weighted by a learned guess of where the object is (Chaplot et al. 2020; Ramakrishnan et al. 2022).
- **Not in this card.** A learned routine of search (which way to turn after a dead end) beyond what the prior gives; cr5's planner; the dark.
- **Declared limit.** The recordings come from a script that walks toward what it needs, so positions "first seen later" over-represent the surroundings of resources: water is 16% of them. The agent's own play will have to correct this (one prior, corrected by experience).

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Memory has places the agent knows nothing about, beside known ones | holds | holds | holds for a hidden part of the board | holds: unvisited space | general |
| What is found at an unseen place can be guessed from what is known around it | biomes: yes | water strongly, trees weakly (section 4) | per game | rooms and what they hold: yes | learned; arm F is the fallback where it cannot |
| Later experience shows what was there | holds | holds | holds | holds | general: the training signal is the agent's own later view |
| The 25 x 25 map and its positions | adapter's layout | adapter | adapter | a graph of places | declared, as in card 210.1 |

## 3. Dependencies

- Cards 210.1 and 210.2 (kept): the propagation and passability, and their fits. Card 208.3: the one-step model. Card 209: the trials and criteria.
- Written: `close.py --prior flat|net`; `tools/card210_3/priorfit.py` (adds the prior to a card 210.2 fit); `trial.py --since` (what was seen before the trial is forgotten; the map builds from the trial's first step).

## 4. Data check

Seed 0, every run under 7 minutes (`runs/210.3/`).

1. **The test.** Card 209's "bank cleared" control reads only the current view at every step, so it tests an agent with no memory. Exploring needs memory of where the agent has been. The new control, `--since`, forgets what was seen before the trial and remembers from then on. The target's kind is out of view at the start and its nearest token is 4 to 12 cells away; the budget is three times the shortest path plus 10 steps, as before.
2. **What turns up at unknown positions** (99,414 held-out examples): a tree 5.5%, water 16.0%; the most frequent single code 54%.
3. **Can the known map say what is there?** A network fitted for 44 seconds (arm N's form):

   | Position | examples | loss in nats, network / by frequency alone | water: AUROC | tree: AUROC |
   |---|---|---|---|---|
   | touching a known position | 37,484 | 0.79 / 1.50 | 0.976 | 0.763 |
   | 2 to 3 cells from one | 39,428 | 1.20 / 1.56 | 0.884 | 0.685 |
   | farther | 22,502 | 1.60 / 1.63 | 0.686 | 0.555 |

   The surroundings say a good deal about water and little about trees, and almost nothing beyond 3 cells.
4. **Live, 291 validation trials of the exploring test.**

   | | reached | timed out | died | trials in which the agent fell asleep |
   |---|---|---|---|---|
   | Memory of before the trial kept (card 210.2; the ceiling) | 99.0% | 3 | 0 | 3 |
   | Random moves | 15.5% | 228 | 18 | 0 |
   | Card 210.2, no prior | 36.8% | 165 | 19 | 162 |
   | Arm F, first wiring (imagined view counted as known) | 15.8% | 218 | 27 | 217 |
   | **Arm F** | **89.3%** | 24 | 7 | 18 |

   Arm F reaches a tree in 95.9% of trials and water in 82.6%; the median path is 1.33 times the shortest. In its 24 timed-out trials the agent moves (694 of 741 steps) but goes up and down (236 and 245 moves): it turns back between two equally near unknown places.
5. Arm N has not been run live. Its room is the 10 points between arm F and the ceiling, mostly water.

## 5. Feasibility gate

Seed 0. One fit of arm N's network on the training recordings (up to 5 minutes), then three sets of validation trials for each arm: the exploring test, the kind out of view with memory kept, and a seen token.

- **Upper bound:** memory kept, 99.0%. **Baselines:** random moves 15.5%; card 210.2 36.8%; arm F 89.3%.
- **Go, either arm:** the exploring test at least 85%; and nothing lost: with memory kept at least 98.0% (card 210.2: 99.0%) and a seen token reached in at least 98.7% (99.7%).
- **Which arm goes on, set now:** arm N if it reaches at least 9 more exploring trials than arm F (3 points); otherwise arm F, and the learned prior is reported as not earning its place on this test.
- **Reported:** by kind; timed-out trials by what the agent did (turning back, sleep); held-out loss of the fitted prior.

## 6. Success criteria and prediction

Three seeds, 50 test worlds, six passes a measure, tree and water targets.

1. **A kind the agent cannot locate is found (P15, P12).** The exploring test: mean at least 85%, every seed at least 75%, and at least 40 points above card 210.2 on the same trials.
2. **Nothing is lost.** Card 209's three measures (a seen token reached; the named kind first; the kind out of view with memory kept) each within 1 point of card 210.2's 99.1, 89.8 and 99.0%.
3. **Memory still matters (P2).** With memory kept, the kind out of view is reached more often than in the exploring test, and by a shorter path.

Card 209's "at least 20 points lower with the bank cleared" is not a criterion here: an agent that explores finds the token again, so that control no longer isolates memory. It is reported.

**Decision rule, set now.** Keep if all three pass. Revise if the gate passes and a criterion misses. Stop if neither arm passes the gate.

**Prediction.** Arm N reaches 91 to 95% on the exploring test, gaining on water and not on trees. I put the chance that it beats arm F by the 9 trials at about one in two; if it does not, arm F goes on. The arm that goes on passes criteria 1 and 3. Criterion 2 is the risk: unknown positions are now weak sources everywhere, and the measure for two kinds (89.8%) may move either way by a point or two. What remains will be turning back between two equally near places, which a prior over places cannot settle.

**Budget.** The GPU is shared: one fit at a time, trial sets four together. Gate: one fit and six trial sets, about 15 minutes. Main run: two fits and fifteen trial sets, about 35 minutes. No run passes 10 minutes.

## 7. Result

## 8. Decision
