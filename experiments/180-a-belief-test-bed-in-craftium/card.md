---
id: "180"
title: a belief test bed in Craftium — what is true where the agent is not looking, with the best answer memory allows and what a frame holds
rung: 7
serves: [P2, P10, P12, P5]
status: abandoned
verdict:
arch_version: og6
date: 2026-11-29
---

# 180: a belief test bed in Craftium

**Abandoned 2026-11-29 (the user):** dropped before running in favour of building and testing the portable `(p, z, t)` token-memory, property-statement and backward-chaining architecture in Crafter first (cards 181–184), keeping Craftium's control-probe findings (`runs/180/ctl.json`) for later portability tests.

Roadmap step 6 (belief over conditions), rung 7. The first card in Craftium since the user moved the judged world there (2026-11-29). Like cards [132](../132-memory-test-bed/card.md) and [141](../141-representation-test-bed/card.md) on `visual-scene`, it changes nothing in the agent: it builds the test, its bounds, and measures what the frozen features and og6's label-free state read there. The cards after it each change one mechanism against it.

Biological counterpart: an animal keeps where things are in a frame anchored to the world and updated by its own movement, and it trusts a remembered rock longer than a remembered rabbit (object permanence; spatial updating in the hippocampus and parietal cortex).

## 1. Question

In a Craftium yard seen in first person, when a place comes back into view, how much of what the agent finds there could it have known beforehand, and how far from that are "what I last saw" and "nothing remembered"? And by day and by night, does one frame hold the answers for what is in view? P2 (belief about what is out of view), P10 (memory helps where the view cannot), P12 (beliefs calibrated against the truth), P5.

## 2. What changes

Nothing in the agent. One new world, one recorder, one test.

```
world      the yard (tools/card180/wm_yard): 21 x 21 blocks of grass inside a fence; two stone walls, 5 long and
           3 high, that hide what is behind them; 8 wool blocks of 4 colours; 4 sheep; day and night on a clock of
           5,000 game frames; the layout is drawn from the episode's seed
decision   4 game frames with the same keys held (14.5 decisions a second); the frame is 448 x 252 pixels
           (32 x 18 patches of 14), field of view 90 degrees
learner    sees the frame, its action (keys held and the turn in pixels) and its pose (position, yaw, pitch)
recorder   a script that aims with the truth, as OGBench's play was scripted (declared, C3): it walks between
           6 stations (fixed poses of the layout), looks, and at times digs a wool block by hand and collects it
facts      block j is standing        changes only when the agent digs it, which it sees
           a sheep is at place p      changes by itself: sheep wander
           it is day                  changes by itself, on a clock; at night a frame is near black
return     a fact's place is out of view for 25 decisions or more, then in view: before it, what will be found?
```

Two measurements:

- **Belief, on the true visible state** (as card 132: perception taken as perfect). Three arms answer each return. *Nothing remembered:* the base rate. *Last seen:* the fact as it was when last in view. *Carried forward:* last seen, changed by how that kind of fact drifts while unseen, fitted on the learning episodes (for a sheep, the chance it is still within 2 blocks given the decisions elapsed; for a block, no drift).
- **Reading, from one frame** (as card 141). Pairs of frames from the same station: does the set of standing blocks in view differ; does the number of sheep in view differ. A labelled probe on the frozen DINOv2 patch features is the upper bound; og6's label-free state, refitted on the yard's frames, is the reading under test.

How a later method is scored on the bed: given the frames, actions and poses up to a moment and a query pose, it gives the state it expects to see from that pose; a read-out trained with labels on the states of real frames (scoring only) turns that into the fact. No truth reaches the learner.

Not set by this card: how a goal is given (left to the first card that acts). CHARTER says "discrete actions"; the recorded action is the keys held and a turn in whole pixels, and that line would be amended on approval.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| A true state exists to score against | from the mod's log | from the engine | from the grid | needs instruments | scores only, never an input |
| The facts are known and few | no | no | no | no | declared for the test; a method under test is not told them |
| The agent's pose is given | holds | holds | no body | odometry | GOAL C1 |
| Play comes from a script that knows the layout | own play later | own play | own play | teleoperation | declared (C3); the card that first acts replaces it |
| Views are compared from the same pose (stations) | a scoring device | the same | whole grid in view | holds | declared; pairs from poses up to 2 blocks and 20 degrees apart are reported beside them |
| A built yard, not the open world | a declared curriculum | the same | n/a | a lab bench | declared (C3); removed when the open world has enough events per hour of play |

## 3. Dependencies

- Craftium in lockstep with a truth log: card 107 and the smoke tests of 2026-10-13 and 2026-11-29 (56 game frames a second).
- Frozen DINOv2 patch features and a labelled probe on them: cards 114.1 and 141; LITERATURE.
- The label-free state: cards 173–176 (`tools/card172/factors.py`), adopted in og6 (card 179). Here its patch grid becomes 32 x 18 and its pose input the agent's position, yaw and pitch; nothing else changes.

## 4. Data check

Done 2026-11-29 with two capped probes of under a minute each (`tools/card180/ctl.py`, `ctl2.py`; `runs/180/ctl.json`).

| What the recorder needs | Measured |
|---|---|
| Speed with 4 game frames per decision, at 448 x 252 | 14.5 decisions a second; reset 9 s |
| Turning | 1.08 degrees per decision for each pixel of mouse per frame; under one pixel nothing turns |
| Aiming at a block 2 blocks away | one decision, to within 0.5 degrees |
| Digging a wool block by hand | 19 decisions (1.3 s), 7 of 7 |
| Collecting the dropped block | 4 of 4 when the walk is steered onto its place; 0 of 1 when walking straight past |
| Placing a carried block | **0 of 5 ways of pressing the place key reach the game** (tapped, held, after choosing the slot, with sneak, with a shorter repeat time; the block's `on_place` is never called) |
| Daylight | starts at noon; bright at 0.76 of the cycle, near black at 0.80; 1,500 decisions span 1.2 cycles |
| Other | the frame draws the hotbar, so what is carried is in view; the log also holds events from outside the yard (a mushroom), filtered by place |

- **No placing.** Craftium 0.0.1's place key does nothing here, so the bed has one change the agent makes (a block dug) and none it undoes. Fixing the key is an adapter problem, not this card's.
- **A block never changes unseen.** For blocks "last seen" is the best answer by construction; that cell tests keeping a fact, not revising it. Sheep supply the fact that drifts.
- **Not yet counted:** returns per cell. The gate counts them on two recorded episodes before the rest are recorded. Expected from the layout: about 30 station visits and 5 digs per episode.

## 5. Feasibility gate

- **The recorder and the truth agree with the frames.** On two episodes: digs succeed in at least 90% of tries; the script is stuck for under 2% of decisions; and where the truth says a wool block is in view by day, the pixel at its projected centre has its wool's colour in at least 95% of cases (this checks the projection, the walls' hiding and the one-step lag between pose and frame).
- **Upper bound:** the carried-forward arm (belief) and the labelled probe (reading). **Trivial baseline:** the base rate. As in cards 132 and 141, these bounds are the card's result; the gate only shows they can be computed.
- **Counts:** each cell of criterion 1 has at least 10 returns per episode on the two gate episodes.

Result of the gate, before the main run:

## 6. Success criteria and prediction

36 episodes of 1,500 decisions, 24 to learn from and 12 to test, layouts differing by seed. Cells: blocks and sheep, each by time out of view (25–50, 50–200, over 200 decisions). Balanced accuracy is the mean of the accuracy on each of the two outcomes; 50% is chance.

1. **The bed has the events:** every cell has at least 150 returns in the 12 test episodes.
2. **Memory has room, and the two kinds of fact separate.** On the true visible state: for blocks, last seen is at least 20 points of accuracy above the base rate in every cell. For sheep out of view over 200 decisions, carried forward is at least 15 points above last seen, and under 50 decisions the two are within 5.
3. **By day one frame holds the answers.** The labelled probe scores at least 90% balanced accuracy on both same-or-different questions over station pairs taken by day, for blocks and sheep within 12 blocks.

Reported without a bar: night frames; pairs from nearby poses that are not stations; the label-free state at 12 coordinates, three seeds, in every cell; how well the carried-forward arm's probabilities are calibrated.

**Prediction.** 1 passes if the recorder holds up. 2 passes: sheep leave a 2-block circle within some tens of decisions. 3: blocks pass; sheep are the doubt, since a sheep 12 blocks away covers about one patch. The label-free state reads blocks at stations above chance and under the probe, and is near chance from nearby poses, because each of its coordinates pools patches by their place in the image, which a moving view breaks. If so, the next card is a state that places what it sees by the pose.

**Budget.** Recording: two runs of 18 episodes, four recorders side by side, each run under 10 minutes and under one 16 GB cap (CHARTER rule 5's figure; the OGBench runs used 8). Features: one run. Probe: a few minutes. Three fits of the state at about 4.3 minutes, each its own run. About 50 minutes in all, every run capped and under 10 minutes; about 9 GB on disk under `runs/180/`, written one episode at a time.

## 7. Result

## 8. Decision
