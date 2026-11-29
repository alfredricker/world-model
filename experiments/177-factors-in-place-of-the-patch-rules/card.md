---
id: "177"
title: factors in place of the patch rules — og5's scene model trained on targets read from the label-free 12-coordinate state, tested on card 168's bed and on the five live tasks
rung: 4
serves: [P7, P1, P6, C4]
status: done
verdict: fail
arch_version: og5
date: 2026-11-28
---

# 177: factors in place of the patch rules

OGBench `visual-scene`. Drafted 2026-11-28 at the user's direction ("draft it": option 3 after [card 176](../176-every-variable-in-every-seed-at-8-or-12/card.md)) and approved by the user the same day. Section 4 was measured on fits that exist, with no training.

## 1. Question

og5's scene model, `SceneWNet` ([card 168](../168-consequence-trained-scene-world-model/card.md)), is trained on targets that hand-set rules over image patches produce: which touched place is a slide, how far it is open, which is a lock and what state it is in. If those targets come instead from the label-free 12-coordinate state of cards 172–176, does the model still pass card 168's test, and does the agent still solve the five tasks? Rung 4, retested at rung 6; Roadmap step 2 (an object's stable states, found without rules). Serves P7, P1, P6 and C4: this is the first use of the label-free state by the agent.

## 2. What changes

One component: `discover_slots` in `tools/card168/model.py`, the function that makes the slots and their training targets, is replaced by `factor_slots`, which returns the same structures. `SceneWNet`, its training loop, card 168's test (`ev.py`) and card 169's planner are unchanged.

```
og5   touch frames -> discover_slots: five rules over patches -> targets -> SceneWNet -> planner
177   touch frames -> frozen 12-coordinate state -> factor_slots  -> targets -> SceneWNet -> planner
```

| In `discover_slots` | In `factor_slots` |
|---|---|
| A touched place is a slide if its 48 most-changed patches change 3.8 times the usual | Every touched place is tied to the label-free factor its touches move most; no threshold |
| A slide's value: the first direction of patch change over touches chosen by an Otsu cut | The first principal direction of the tied factor's coordinates |
| "Changed across a touch": an Otsu cut on patch change, or 0.14 standard deviations | The factor's change above its change across touches at other places (card 168's form: 1.35 times the 94th percentile) |
| A lock's state: 2-means over 12 patches chosen by a Fisher contrast | 2-means over the tied factor's coordinates |
| A lock belongs to a slide if presses there flip that patch state 45% of the time | A place is the lock of a slide if its cluster before a pull tells pulls that move the slide's factor from pulls that do not (balanced accuracy 70% or more; measured 86–97%) |

The state is one fit, frozen: of card 176's six 12-coordinate fits, the one with the lowest held-out loss (seed 5, 0.927 nats), which is that card's label-free guard.

Kept, and declared: the touched places themselves (k-means on contact points, card 129); the movable group as the largest; a value read while the hand is on a part is replaced by the median over the stretch between touches of that part; the cube's position from where the hand met and released it, and the hand-written tracking of whether it was left in the drawer ("shut" is now within 22% of the drawer factor's range); the planner's written effects and guards (cards 170, 171). There are two encoders: the label-free one supplies targets and `SceneWNet`'s own still reads the frame. That is an exception to C2 for this card; reading the state directly is the next card if this one passes.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| A touch at a place moves one factor far more than the rest | holds for a block hit or placed | holds | holds for a clicked cell | holds | general; for the fixtures 5–40 times the runner-up |
| A part keeps its value while the hand covers it | no: mobs, nightfall | no | holds | mostly | declared; belief (Roadmap step 6) removes it |
| Places to touch are fixed in the room | no | no | cells, yes | fixtures only | declared since card 129 |
| A fixed camera: a query can learn where to look | no | no | yes | fixed cameras only | declared, as in cards 119–176 |
| A touch's condition shows as two clusters of another factor | holds for on/off conditions | the same | the same | the same | declared; a condition on a range (the drawer open far enough) stays with the planner |

## 3. Dependencies

- [Card 168](../168-consequence-trained-scene-world-model/card.md): `SceneWNet`, its test and its three checkpoints. [Card 169](../169-zero-heuristic-event-bfs-on-ogbench/card.md): the planner, practice on self-made problems, og5's scores per task.
- Cards 172–176: the state, the six fits, the factor rule, the held-out loss as the guard.
- Cards 132 and 141: the stored touch frames and the pair test.

## 4. Data check

Six 12-coordinate fits applied to card 168's frames (the frame before each touch; 400 training and 300 test episodes), no training (`tools/card177/premise.py`, `premise2.py`; `runs/177/`). Truth is used for scoring and for naming a factor.

| Measure | Six fits, range | The picked fit | `SceneWNet` (og5) | Other reference |
|---|---|---:|---:|---|
| Touched places whose touches move the right factor most (training episodes) | 5 of 5 in every fit | 5 of 5 | set by rules | |
| "The factor moved across the touch" against the variable having changed: drawer, window, locks | 91–94, 86–92, 86–93% | 92, 90, 93 and 87% | | chance 50% |
| The lock factor's cluster before a pull says whether the slide moves: drawer, window | 85.9–87.7, 92.8–96.6% | 87.7, 95.9% | 88.0, 96.5% | the true lock 87.7, 96.6% |
| Six fixture pair cells outside 1–4 cm, read straight from the state at a label-free cut (mean) | 81.2–85.8% | 82.9% | 95.0% | og4 88.1% |
| Pairs 4 cm or more apart against the same, best cut found with truth: drawer, window | 85.5–95.5, 91.7–95.4% | 85.5, 95.4% | 96.6, 96.0% (mean of its two cells) | |
| Lock pairs at that cut, hand away from the lock; hand on it | 94.5–100%; 72–77% | 98–99%; 74–75% | 91.9, 93.1% over all pairs | |

- **The ties and the conditions are there without the patch rules.** Each touched place picks out its factor in six fits of six, a fixture's by 5 to 40 times the runner-up. The one exception is a lock that holds two factors in one fit (1.1 times); the picked fit has one factor per variable. Its lock factors read a pull to within a point of the true lock.
- **The state read straight off is not enough,** 81–86% against og5's 95.0% and og4's 88.1%, for two reasons. An Otsu cut costs 2 to 16 points per variable. And the hand is on the part in a third of the pairs, where a lock is read at 72–77% against 94.5–100% with the hand away. Card 168's targets carry a part's value across the frames where the hand covers it, and its encoder reads past the hand. This card keeps that step, which is why the state supplies targets here and is not yet the state the agent reads.
- **The picked fit is the weakest of the six on the drawer** on these frames: AUROC 0.943 along its first principal direction against 0.948–0.991 for the others. Card 176's guard separated its fits by as little as 0.0001 nats. The pick stands as declared; the other five are reported.
- **Events** are card 168's: 7,830 training transitions; on test 12,340 pairs, 5,870 transitions and 1,678 pulls.
- **Overlap.** The fits were trained on play episodes 0–449, which include 50 of `SceneWNet`'s 400 training episodes and none of test sets `t500` and `t700`. The third test set, `val`, is the set whose held-out loss picked the fit; no weight was trained on it.
- **Memory.** The checks peaked at 0.47 GB of GPU and 1.3 GB of RAM. A `SceneWNet` fit took 88 s in card 168; its GPU peak was not recorded and the gate prints it.

## 5. Feasibility gate

- **Upper bound:** og5 as it is, on rule-built targets: 94.9% over nine pair cells, pulls 91.5%, 90.4% of live episodes at evaluation seed 0.
- **Trivial baseline:** the state read straight off, 82.9% on the six fixture cells for the picked fit; og4, 84.4% over nine cells.
- **Go or no-go,** in the form of card 168's gate (fit on 320 training episodes, score on the other 80, seed 0, no test episode read):
  1. `factor_slots` returns five slots of kinds lock, slide, movable, slide, lock, each slide with one lock, and every wrong pairing scores under 60% on the contrast.
  2. Nine-cell mean 90% or more and pulls 85% or more on the 80 held-out episodes (card 168's gate: 95.2% and 90.9%).
  3. The fit's GPU peak is under half the card.

Result of the gate, before the main run: **passed** (`runs/177/gate_k12_s5h.json`; fit 101 s, 3.1 GB of GPU and 4.6 GB of RAM at peak).

| Bar | Measured | Card 168's gate |
|---|---|---|
| 1. Kinds and pairings | lock, slide, movable, slide, lock; each slide with its own lock (contrast 83% and 94%); wrong pairings 50–54% | the same kinds and pairings, by rules |
| 2. Nine-cell mean 90% or more; pulls 85% or more | **91.2%**; **89.9%** | 95.2%; 90.9% |
| 3. GPU peak under half the card (8 GB) | 3.1 GB | not recorded |

Seen at the gate and carried into the main run as it stands: the drawer's two cells are 85.9% and 88.6% (card 168's gate 96.9% and 98.0%), and "closing the drawer hides the cube" is 59.7% on drawer touches (88.7%); both read the drawer's value, the picked fit's weak variable. One point of implementation, settled on the gate's training episodes before the fit: the cut for "changed" is measured on the carried value (two halves of a stretch against each other), since across touches elsewhere a carried value does not move at all; it changed the cuts by under 0.05 standard deviations.

## 6. Success criteria and prediction

`factor_slots` and three `SceneWNet` seeds are frozen before the 300 test episodes are scored. The planner is card 169's, unchanged; practice is rerun on 150 self-made problems with the new model, then frozen.

1. **Card 168's reading test, unchanged** (mean of three seeds): the nine pair cells outside 1–4 cm average **92.0%** or more (card 168's bar; og5 94.9%, og4 84.4%), and no cell is more than 5 points under og5's.
2. **Card 168's consequence test, unchanged:** pulls predicted at **88.0%** or more (og5 91.5%; the action alone 82.7%; the true lock 94.8%), and swapping the lock slot flips **85%** or more of the predictions (og5 97.1%).
3. **Live, the five tasks, 50 episodes each, evaluation seed 0:** five-task mean **85.4%** or more and no task more than 10 points under og5 at that seed (og5: 100, 90, 98, 88, 76%; mean 90.4%). Two such means differ by about 2.5 points by chance (one standard deviation).

The loss accepted for removing five patch rules (AGENTS, exception for general forms): up to 5 points of the five-task mean and 3 points of the nine-cell mean. Reported, not judged: the other five fits on criteria 1 and 2 (one `SceneWNet` seed each); how often the new targets agree with the rule-built ones; closing the drawer hides the cube (og5 82.2%).

Prediction. Criterion 1: three in five; the picked fit's drawer is the risk. Criterion 2: three in four. Criterion 3: a little better than even. All three: about two in five.

Budget: gate 3 minutes; three fits and the test about 7; five more fits about 9; practice 5; five live runs of about 3 minutes each. About 40 minutes, each run its own capped run under 10 minutes (8 GB of RAM, half the GPU, `tools/card177/run.sh`).

## 7. Result

**Fail (1 of 3 criteria).** `factor_slots`, three `SceneWNet` seeds and the picked fit were frozen in `runs/177/frozen.txt` before the 300 test episodes were scored, once; practice and the five live tasks followed, and the hashes verified unchanged afterwards. Numbers in [results.json](results.json). Fits took 87 s (3.5 GB of GPU, 4.6 GB of RAM at peak); a live task used 0.55 GB of GPU.

| Measure | Bar | This card (three seeds) | og5 | Other reference |
|---|---:|---:|---:|---|
| Nine pair cells outside 1–4 cm, mean | 92.0% | **90.4%** (90.7, 90.6, 89.8) | 94.9% | og4 84.4% |
| Drawer, 4–10 cm and over 10 cm | within 5 points of og5 | **84.3%, 88.3%** | 95.9%, 97.2% | og4 81.8%, 93.1% |
| Window, 4–10 cm and over 10 cm | within 5 | 90.3%, 93.2% | 94.5%, 97.5% | og4 76.6%, 96.3% |
| Locks | within 5 | 91.9%, 93.0% | 91.9%, 93.1% | og4 89.0%, 92.0% |
| Cube: table, open drawer, hidden | within 5 | 99.6%, 92.3%, **80.2%** | 99.6%, 91.9%, 92.4% | og4 99.4%, 70.6%, 61.0% |
| Does a pull move the slide | 88.0% | 89.8% (drawer 85.8, window 95.1) | 91.5% | the action alone 82.7% |
| Lock slot swapped: predictions that flip | 85% | 93.5% | 97.1% | |
| Live five-task mean, seed 0 | 85.4% | **64.8%** | 90.4% | og4 53.6% |
| Live tasks 1 to 5 | none over 10 under | 96, 86, 92, **42, 8**% | 100, 90, 98, 88, 76% | |
| Reported: an imagined press flips the pull | | 65.2% | 80.2% | |
| Reported: closing the drawer hides the cube | | 67.4% | 82.2% | |

| Criterion | Verdict |
|---|---|
| 1. Card 168's reading test | **Fail**: 90.4% against 92.0%; three cells are more than 5 points under og5 (both drawer cells and the hidden cube) |
| 2. Card 168's consequence test | **Pass**: pulls 89.8%, lock swap 93.5% |
| 3. The five live tasks | **Fail**: 64.8% against 85.4%; tasks 4 and 5 are 46 and 68 points under og5 |

- **What held.** Without the patch rules the model finds the same five slots, kinds and lock pairings, reads both locks as well as og5 does, and predicts pulls within 2 points of it. Live, the three tasks that do not put the cube away are 4 to 6 points under og5 (96, 86 and 92% against 100, 90 and 98%), about what 50 episodes can tell apart.
- **What broke is everything that reads the drawer.** Its pair cells fall 9 to 12 points, and with them the two things the put-away chain needs: whether the cube is hidden (80.2% against 92.4%) and whether closing the drawer hides it (67.4% against 82.2%). Both are trained from the drawer's value, through the kept rule that the drawer is shut within 22% of its range.
- **Live, the agent gives up on the put-away.** In task 4, 28 of the 29 failures are give-ups with no chain found, 27 with the cube still on the table, and 11 stop straight after the first press. og5 gave up 4 times. Practice on self-made put-away problems showed it before the benchmark: 28% against og5's 80%. Which prediction blocks the search was not traced.
- **No other fit would have passed criterion 1.** The five other fits score 81.7–90.9% over the nine cells (one seed each); drawer cells 84–92%, hidden cube 78–85%, in every fit. So the weak drawer is not the pick's alone, and choosing the fit with truth would not have rescued the card.
- **One fit of six does not yield the slots.** Where a lock holds two factors (seed 1), the place tied to it gets only one of them, the window is not found as a slide, and pulls are predicted at 66.9%.
- **The model reads a slide worse than the state it was taught from.** Read straight off at the best cut found with truth, the two best fits tell drawer pairs 4 cm or more apart at 93.8% and 95.5% (section 4's measure); the models trained on them score 90–92% on the drawer cells. The cut that `SceneWNet` calibrates from the change targets, and the carried targets, are where to look; not separated here.
- Caveats: one evaluation seed and one model seed live; the practice counts were made with the new model, so practice and benchmark are not independent of its reading; the third test set had picked the fit (section 4).

**After the verdict: where the drawer is lost** (the user's request, 2026-11-28; no training, existing fits and checkpoints; `tools/card177/drawer.py`, `drawer2.py`; `runs/177/drawer.json`, `drawer2.json`; the first check peaked at 7.95 GB of RAM against the 8 GB cap). Three separate faults, none of them the cube inside the drawer.

| Drawer pair cells on the test episodes (4–10 cm, over 10 cm) | The picked fit | The fit whose drawer reads best (seed 2) | og5 |
|---|---:|---:|---:|
| One frame's factor value, best cut found with truth | 80.7%, 92.6% | 92.5%, 97.1% | |
| The carried value (the target's form), same cut rule | 84.1%, 91.5% | 91.1%, 94.8% | |
| The model's reading, best cut found with truth | 83.0%, 93.0% | 92.5%, 96.2% | 96.8%, 98.9% |
| The model's reading, its own cut (the card's result) | 84.3%, 88.3% | 90.1%, 91.0% | 96.2%, 97.3% |

| "The drawer is shut" on the training frames (truth: under 3 cm) | The picked fit | Seed 2 | Card 168's value |
|---|---:|---:|---:|
| The kept rule: within 22% of the range from the shut end | **68.8%** | **77.1%** | 91.9% |
| Two clusters of the same value, no truth | 91.2% | 89.1% | 90.1% |
| Best cut found with truth | 94.3% | 93.3% | 96.3% |
| Where a shut drawer sits, 0 = open end, 1 = shut end (spread) | 0.71 (0.22) | 0.93 (0.15) | 0.96 (0.14) |
| Where a drawer 1–4 cm open sits | 0.55 | 0.63 | 0.78 |
| Frames with the cube in the drawer that get an in-view target | 76.5% | 68.3% | 92.0% |

- **The 22% rule does not fit the factor value.** The value moves a third of its range over the first 3 cm of opening, and in the picked fit a shut drawer is spread over a fifth of the range, so the rule calls 16% of frames shut where 39% are. The cube's "hidden" targets are built on it: a quarter to a third of the frames with the cube in the drawer lose their target. This is the likely cause of the hidden-cube cell (80.2%), of "closing hides the cube" (67.4%) and of tasks 4 and 5; a refit has to confirm it. Splitting the value in two clusters, with no number set by hand, reads "shut" at 89–91%, level with og5's rule on its own value (91.9%).
- **The model's own cut costs 5 points on the over-10 cm cells of both slides** (drawer 93.0% to 88.3%, window 98.5% to 93.2%; og5 loses 1.6 by the same rule). It is set from consecutive frames with nothing changed and is too low for frames of different episodes. The model itself reads the value as well as the value allows: 92.5% and 96.2% against the state's 92.5% and 97.1% in seed 2. This answers the first open question: the loss "through `SceneWNet`" is the cut.
- **The picked fit's drawer value is the weak one, and that is the state's.** Its first direction explains 78% of the opening's variance against 92% in seed 2 (the window 95%), and a shut drawer's value is noisy. Card 176's guard, the held-out loss, picked the fit with the weakest drawer. With this fit the 4–10 cm cell stays near 83% whatever the rules do, 13 points under og5.
- **Ruled out.** The cube in the drawer shifts other directions of the pick's drawer factor (a read-out fitted with the cube on the table is 7.4 cm off with the cube inside; 0.7 cm in seed 2) but not the direction used: pairs with the cube inside read at 88.9% against 87.9% without. The lock does not move the shut value (0.70 against 0.73). No saturation: steps of 4 cm stay 1.3 to 3.5 spreads apart.

## 8. Decision

**Revise.** og5 keeps its rules. The label-free state can already stand in for the patch rules on the locks and, within 5 points, on the window, and touches tie places to factors with no threshold. It cannot yet stand in for the drawer, the one variable the put-away chain reads three ways, and that fails the card on the bed and on tasks 4 and 5. The loss is larger than the 5 points accepted for removing the rules, so nothing is adopted. Two questions decide the next card, and they are the user's to order: why a slide is read 3 to 5 points worse through `SceneWNet` than the state allows at its best cut, and whether the drawer's weakness comes from the state (the cube inside it, the tanh range) or from the kept 22% rule and carried targets that sit on top of it.
