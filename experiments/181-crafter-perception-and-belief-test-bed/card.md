---
id: "181"
title: Crafter perception and belief test bed — lighting-invariant local tokens and exact bounds for out-of-view memory
rung: 7
serves: [P2, P10, P5, P4]
status: done
verdict: pass
arch_version: og6
date: 2026-11-29
---

# 181: Crafter perception and belief test bed

Roadmap step 6 (belief over conditions), rung 7. First card of the Crafter `(p, z, t)` series (cards 181–184), replacing the abandoned Craftium draft ([card 180](../180-a-belief-test-bed-in-craftium/card.md)). Like cards [132](../132-memory-test-bed/card.md) and [141](../141-representation-test-bed/card.md), it changes nothing in the agent: it builds the Crafter belief test bed, measures exact memory bounds on the true visible state, and stress-tests label-free perception on Crafter's known bottlenecks (day/night lighting, small sprites like crafting tables, moving mobs, and HUD vs. world separation) before any brain card trusts the embeddings `z`.

## 1. Question

In Crafter's scrolling egocentric view, can a label-free lighting-invariant encoder produce per-place world embeddings `z` and body/HUD tokens that distinguish Crafter's terrain, resources, crafted structures and mobs by both day and night—and how much room does out-of-view memory have for static things (trees, stone, tables) versus wandering mobs (cows, skeletons)? Rung 7; Roadmap step 6. Serves P2, P10, P5 and P4.

## 2. What changes

Nothing in the agent. One test bed, one perception benchmark, and exact belief bounds.

```
frame (64x64 RGB) + 2D pose (x, y, facing)
  -> Crafter adapter (perception, CHARTER rule 9):
       world view  -> per-tile/region tokens (p_i, z_i, t) anchored in 2D world coords by pose
       HUD bar     -> body/inventory token(s) z_body(t) kept separate from world coords
  -> two measurements:
       (A) perception check: day and night separation of world objects & HUD (no labels in training)
       (B) belief bounds on true visible state when a world cell p returns to view after >= 20 steps
```

- **Perception arms compared (all label-free, no reconstruction decoder):**
  1. *Frozen features* (DINOv2 or raw tile stats): baseline showing where lighting and small sprites fail.
  2. *Lighting-invariant local encoder*: a small CNN/MLP mapping each local world patch to an embedding `z`, trained without labels using pose-aligned temporal positives (same world cell `p` across nearby steps and across day/night transitions, with both lighting conditions in one softmax as in card `098.2`, LESSONS) + sparse-change pressure.
- **Belief bounds on true visible state (perception taken as perfect):**
  - *Nothing remembered:* base rate per kind.
  - *Last seen:* whatever was at world cell `p` when last in view.
  - *Carried forward:* last seen adjusted by empirical persistence $P(\text{same} \mid \text{kind}, \Delta t)$ fitted on training episodes (static blocks/tables stay put; cows/zombies/skeletons drift).
- **Truth** (`env._world`, material/object IDs, inventory) is for scoring and upper bounds only, never fed to the encoder.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Perception separates world tokens `(p, z, t)` from body/HUD tokens | holds (3D view + hotbar) | holds (map + HUD) | whole screen is world | camera + proprioception | adapter-only (CHARTER rule 9) |
| 2D grid pose places world tokens | 3D pose + depth needed | holds | screen coords | 3D odometry + depth | declared in adapter; brain reads only `(p, z, t)` |
| World has static things, moving things, and lighting shifts | holds (blocks, sheep, night) | holds (trees/tables, mobs, night) | varies | holds | general |
| Play data comes from a scripted/mixed explorer | own play later | scripted + random mix | own play | play data | declared (C3); replaced once acting begins (card 184) |
| True tile/mob IDs exist for scoring | mod log | engine state | grid | instruments | scoring only |

## 3. Dependencies

- Crafter environment and truth-extraction adapter from archive series `098–112` (verified in repo).
- Card `098.2` (LESSONS): contrasting across lighting conditions in one softmax learns invariance to frame-wide day/night shifts.
- Cards 173–176: temporal contrastive + sparse-change training without a pixel decoder.

## 4. Data check

Approved to run by the user, 2026-11-29 ("get to work on the series of cards"). Done the same day on the first 50 learning episodes (`tools/card181/datacheck.py`, `runs/181/datacheck.json`), after recording all 140.

**The recorder** (`tools/card181/record.py`). A script that reads the map (declared, C3) follows wood, table, wood tools, stone, stone tools, furnace, coal, iron; drinks and eats when low; walks back to places where it gained something; and takes a random action on 15% of steps (92% of recorded actions are the script's, 8% random). With no plan for the night the script died at the first dusk (mean episode 300 of 600 steps, zombies). It now digs two cells into stone before dark, walls the entrance and sleeps; the light at which it does so is drawn per episode (0.5, 0.35 or 0.2), so some episodes stay out in the dark. Episodes are 900 steps (three days) or end at death: 61 of 100 learning episodes and 19 of 40 test episodes run the full 900; 70,323 learning and 25,000 test steps.

| What the card needs | Measured (50 learning episodes, 34,623 steps) |
|---|---|
| Light | day (light 0.8 or more) 42% of steps, night (under 0.3) 29%, asleep 23% |
| Frames with the class in view, day / night awake | tree 9,692 / 2,184; stone 7,325 / 3,254; coal 2,862 / 1,991; iron 1,333 / 1,119; table 4,898 / 386; furnace 752 / 73; cow 4,654 / 639; zombie 1,128 / 2,538; skeleton 2,570 / 1,538 |
| Test episodes, frames with a table in view at night (the card asks for 200) | 460 |
| Returns per episode by steps out of view | 333 (20–50), 327 (51–150), 370 (over 150) |
| Of those, last seen as a static kind / as a creature | 44, 87, 41 / 3.5, 4.1, 3.7 |
| A creature found on the cell where it was last seen | cow 26% after 1–2 steps, 9% after 20–50, 1.5% after 150; skeleton 77%, 14%, 12% |

- **Creatures give few returns:** about 4 per episode per gap bin, so 114 to 199 in the test episodes per bin. Static kinds give 1,539 to 3,123.
- **A creature is rarely on the same cell even two steps later** (a cow moves on half its steps). On exact cells, "last seen" is a poor answer for creatures at every gap; the card's short-gap clause is read as "carried forward is not more than 5 points under last seen".
- **Tables and furnaces do change unseen:** a skeleton's arrow turns them into path (2 of 62 tables gone after 150 steps in the test episodes).
- **This Crafter install differs from the published rules:** a table costs 2 wood, a furnace 4 stone, and a felled tree becomes grass. Coal and iron are rarely reached (5 and 0 of 100 learning episodes collect them); cards 183 and 184 inherit that.

## 5. Feasibility gate

- **Upper bound (perception):** a supervised linear/MLP probe on raw tile pixels (day and night separately, and pooled) showing the classes are distinguishable from the `64×64` frame.
- **Trivial baseline:** frozen unadapted features (or nearest raw pixel patch) evaluated across day-to-night pairs.
- **Go or no-go (on 10 episodes, under 2 minutes):**
  1. Explorer produces crafting tables, stone/coal/iron views, mobs, and night cycles, with at least 20 out-of-view returns per gap bin per episode.
  2. Supervised upper bound reads world classes at $\ge 90\%$ balanced accuracy by day and $\ge 80\%$ at night (if night is unreadable even with labels, record the exact brightness floor and score dark frames as occluded).
  3. Pose-to-world alignment matches simulator tile coordinates on `100%` of steps (zero 1-step lag bug).

Result of the gate, before the main run (`tools/card181/gate.py`, 10 learning and 10 test episodes, 5 s, `runs/181/gate.json`): **go.**

1. Returns per episode, median: 363, 328, 460 for the three gap bins. Seven of ten episodes have at least 20 in every bin; the three that die before step 240 have 0, 1 and 4 returns over 150 steps. Short of the letter of item 1, enough in total.
2. A probe trained with labels on raw tile pixels reads 100% balanced accuracy by day (16 classes) and 96.9% over all night cells. By the share of the renderer's noise in a cell: 99.5% or more up to 0.5, 94.2% from 0.5 to 0.7, **62.1% above 0.7**. Asleep: 80.9%. So a night cell with a noise share of 0.7 or more, and every frame while asleep, counts as not seen.
3. The pose places every cell: of 118,892 unchanged tiles in 2,295 steps where the agent moved, 100% show the same pixels at the cell the pose names, 80.1% at the unmoved cell. The probe scores 99.98% with the truth of the same step and 79% with the truth of the step before or after: no lag.

## 6. Success criteria and prediction

Dataset: 100 training episodes and 40 held-out test episodes (fresh seeds), capped under CHARTER rule 5 (`MemoryMax=16G`, each run under 10 minutes).

1. **Belief test bed separates static vs. drifting facts:** on the true visible state, for static objects (trees, stone, coal, iron, tables), *last seen* beats *base rate* by at least **25 points** of balanced accuracy in every gap bin. For mobs (`cow`, `zombie`, `skeleton`) out of view `>150` steps, *carried forward* beats *last seen* by at least **15 points** (and stays within **5 points** under 50 steps).
2. **Label-free world perception clears Crafter's lighting and small-sprite bottleneck:** a linear probe on the label-free encoder's `z` (frozen, trained with labels for scoring only) reaches at least **90%** balanced accuracy across key static classes (including `table` and `stone/coal/iron`) by day, and at least **80%** across **day-to-night transfer** (probe fitted on day frames, tested on night frames, or within 5 points of the supervised upper bound).
3. **Body/HUD reading is clean and decoupled:** a linear probe on `z_body` reads inventory presence (wood, stone, coal, iron, wood/stone pickaxe) at $\ge 95\%$ balanced accuracy across day and night, and world tokens `z` stay invariant to inventory changes.

**Measures pinned down after the data check and before the main run (the card's one change, 2026-11-29).** Criterion 1 is scored as accuracy on "which class is at this cell now", grouped by the class last seen there and by steps out of view; "nothing remembered" answers the commonest class (grass); "carried forward" answers the likeliest class given the class last seen and the gap bin, fitted on the learning episodes. The clause "within 5 points under 50 steps" is read as: carried forward is not more than 5 points under last seen in any bin under 50 steps. In criterion 2, day is light 0.8 or more, night is light under 0.3 with the cell readable (the gate's floor), the read-out is fitted on day tiles of the learning episodes only, and the key static classes are tree, stone, coal, iron, table, water, grass, sand and path.

Reported without a bar: mob reading accuracy (`cow`, `zombie`, `skeleton`); per-class confusion matrix (specifically `table` vs `grass/path` and `coal/iron` vs `stone`); compute and RAM per run.

**Prediction.** Criterion 1 passes easily. Criterion 2 is the real risk (the user's warning): frozen DINOv2 will likely struggle on `64×64` tiles and night tinting, whereas a small tile-aligned encoder trained with pose-aligned day/night contrastive pairs should clear 90% day / 80% day-to-night. If dark night frames are near-unreadable even for the upper bound, night becomes an occlusion event for Card 182's memory rather than a perception failure.

**Budget:** ~15 minutes total across recording, gate, and 3 encoder seeds (each run under 5 minutes, `< 4 GB` GPU, `< 8 GB` RAM).

## 7. Result

**Pass, 3 of 3.** Scripts in `tools/card181/`, numbers in `results.json`, runs under `runs/181/`. Every run was capped (8 GB of RAM, half the GPU); the longest took 57 s; peaks 3.3 GB of RAM and 5.1 GB of GPU memory.

**1. Belief on the true visible state: pass.** 81,411 returns in the 40 test episodes (`bounds.py`).

| Last seen as | Steps out of view | Returns | Nothing remembered | Last seen | Carried forward |
|---|---|---|---|---|---|
| a static kind (tree, stone, coal, iron, table) | 20–50 | 1,650 | 0.0% | 100.0% | 100.0% |
| | 51–150 | 3,123 | 0.0% | 100.0% | 100.0% |
| | over 150 | 1,539 | 0.0% | 99.9% | 99.9% |
| a creature (cow, zombie, skeleton) | 1–2 | 65 | 33.8% | 55.4% | 52.3% |
| | 20–50 | 174 | 73.6% | 7.5% | 73.6% |
| | 51–150 | 199 | 56.8% | 12.6% | 59.8% |
| | over 150 | 114 | 71.9% | 0.9% | 71.9% |

Static kinds: last seen is 99.9 to 100 points above nothing remembered (bar 25). Creatures over 150 steps: carried forward is 71.0 points above last seen (bar 15); under 50 steps it is never more than 3.1 points under it (bar 5). For a creature the best answer after 20 steps is "the ground it stood on", which is also what remembering nothing answers on grass: the bed has room for memory on static kinds and room for *forgetting* on creatures, not room for knowing where a creature went. The carried-forward arm's "still there" is calibrated to 0.003 (expected calibration error) against 0.030 for always being sure.

**2. Label-free tile tokens across light: pass in three seeds of three.** `percept.py`; balanced accuracy of a linear read-out fitted on day tiles of the learning episodes, on the test episodes.

| Tokens | Key static classes by day | The same read-out at night | Read-out fitted on day and night | Creatures at night |
|---|---|---|---|---|
| Raw tile pixels | 100.0% | 32.2% | 99.5% | 14.2% |
| Frozen DINOv2 ViT-S/14, a tile's patches averaged | 99.9% | 56.1% | – | 35.1% |
| **Label-free encoder, seeds 0, 1, 2** | 100.0, 100.0, 100.0% | **98.2, 95.9, 98.6%** | 99.5, 99.8, 99.8% | 85.2, 75.7, 85.0% |

Bars: 90% by day and 80% at night. Table at night 99.1% in every seed; coal and iron against stone 99.1 to 100%. The weakest static classes at night are stone (85 to 96%) and grass (89 to 95%). Creatures at night, read by the day read-out: zombie 95 to 99%, skeleton 82 to 99.5%, **cow 46 to 65%**; by day all three are 100%.

What was built, against the draft:
- The encoder is a three-layer network on one 7 x 7 tile, 64 numbers out, trained for 10,000 steps (54 s). For each tile, the tile at the same world cell in another frame of the episode is the positive and every other tile of both frames is a negative, in one softmax (card 098.2). 40% of pairs are 1 to 5 steps apart; of the rest (up to 200 steps), two thirds must differ in light by 0.3 or more.
- **Sparse change became a filter, not a penalty.** A tile is tied across frames only if nothing shows it changed: for near pairs its pixels, for far pairs that it was not changing against the step before or after at either end (1.8% of tiles are flagged). A penalty on the distance between a tile's tokens in two frames raised the night score of static classes to 98–99% on held-out learning episodes and **erased creatures** (cow 0% by day in five variants), because a cow's tile is tied to the grass it leaves. Without the filter the same contrastive loss read 84% at night.
- Settings were chosen on learning episodes 85–99, never on the test episodes (26 short runs of 20 to 57 s). One early setting was scored once on the test episodes (81.7% at night) before I moved selection off them.
- The read-out uses one scale for all dimensions. A scale per dimension, fitted by day, blows up directions that do not vary by day and cost 3 to 16 points at night.

**3. Body tokens: pass.** A linear read-out of the 18 inventory-slot tokens says whether each of eight items is held with at least 98.6% balanced accuracy by day and by night in every seed (bar 95%; raw pixels 100%). World tokens cannot depend on the inventory: they are computed from world tiles only.

**Limits.** One world and one scripted recorder. Cows at night are the weak reading. The bed's "seen" uses the renderer's noise share (truth); card 182 has to find what is readable from the tokens. Returns for creatures are few (114 to 199 per bin). The explorer's night shelter fills 23% of steps with sleep.

## 8. Decision

**Keep.** The bed (`runs/181/train.npz`, `test.npz`, the returns and the three arms) and the encoder (`runs/181/enc_s{0,1,2}.pt`) are what cards 182–184 build on. Not a new `arch_version`: nothing acts yet.

Carried to card 182: (a) on exact cells there is nothing to win over "nothing remembered" for creatures, so its criterion 2 ("beats naive last seen by 12 points") can pass by forgetting alone; (b) "seen" must come from the tokens, not the renderer; (c) a cow at night is read at about half.

**Correction after review (2026-11-29, [card 182.1](../182.1-a-head-trained-on-both-tokens/card.md)).** The encoder's pair sampler chose frame pairs of differing light by the simulator's daylight value, which the agent is not given. It now uses the frame's own mean pixel value (`--pair bright`; encoders `runs/181/enc_b_s{0,1,2}.pt`, which later cards use). On held-out learning episodes the two samplers do not differ (94.8, 95.6% against 95.0, 94.5%, two seeds). On the test episodes the retrained encoders read static classes at night at 94.9, 92.9, 95.6% against 98.2, 95.9, 98.6% above (raw pixels 32.2%, bar 80%), creatures at night at 81.4, 83.8, 84.0%, and the body tokens at 98.6%. The verdict stands.
