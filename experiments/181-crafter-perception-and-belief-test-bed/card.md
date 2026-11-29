---
id: "181"
title: Crafter perception and belief test bed — lighting-invariant local tokens and exact bounds for out-of-view memory
rung: 7
serves: [P2, P10, P5, P4]
status: draft
verdict:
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

To be measured by Claude before the gate (a 1-minute script on 50 episodes of mixed random + scripted Crafter play that actually places crafting tables, mines stone/coal/iron, and survives into night):
- Counts of each key class in view by day and by night: `tree`, `stone`, `coal`, `iron`, `water`, `table`, `furnace`, `cow`, `zombie`, `skeleton`, and inventory items.
- Counts of out-of-view return events per kind across three gap bins: `20–50`, `50–150`, and `>150` steps.
- Confirmation that crafting tables and night frames are common enough (at least 200 test appearances each) that perception is genuinely tested on the user's known failure modes.

## 5. Feasibility gate

- **Upper bound (perception):** a supervised linear/MLP probe on raw tile pixels (day and night separately, and pooled) showing the classes are distinguishable from the `64×64` frame.
- **Trivial baseline:** frozen unadapted features (or nearest raw pixel patch) evaluated across day-to-night pairs.
- **Go or no-go (on 10 episodes, under 2 minutes):**
  1. Explorer produces crafting tables, stone/coal/iron views, mobs, and night cycles, with at least 20 out-of-view returns per gap bin per episode.
  2. Supervised upper bound reads world classes at $\ge 90\%$ balanced accuracy by day and $\ge 80\%$ at night (if night is unreadable even with labels, record the exact brightness floor and score dark frames as occluded).
  3. Pose-to-world alignment matches simulator tile coordinates on `100%` of steps (zero 1-step lag bug).

Result of the gate, before the main run:

## 6. Success criteria and prediction

Dataset: 100 training episodes and 40 held-out test episodes (fresh seeds), capped under CHARTER rule 5 (`MemoryMax=16G`, each run under 10 minutes).

1. **Belief test bed separates static vs. drifting facts:** on the true visible state, for static objects (trees, stone, coal, iron, tables), *last seen* beats *base rate* by at least **25 points** of balanced accuracy in every gap bin. For mobs (`cow`, `zombie`, `skeleton`) out of view `>150` steps, *carried forward* beats *last seen* by at least **15 points** (and stays within **5 points** under 50 steps).
2. **Label-free world perception clears Crafter's lighting and small-sprite bottleneck:** a linear probe on the label-free encoder's `z` (frozen, trained with labels for scoring only) reaches at least **90%** balanced accuracy across key static classes (including `table` and `stone/coal/iron`) by day, and at least **80%** across **day-to-night transfer** (probe fitted on day frames, tested on night frames, or within 5 points of the supervised upper bound).
3. **Body/HUD reading is clean and decoupled:** a linear probe on `z_body` reads inventory presence (wood, stone, coal, iron, wood/stone pickaxe) at $\ge 95\%$ balanced accuracy across day and night, and world tokens `z` stay invariant to inventory changes.

Reported without a bar: mob reading accuracy (`cow`, `zombie`, `skeleton`); per-class confusion matrix (specifically `table` vs `grass/path` and `coal/iron` vs `stone`); compute and RAM per run.

**Prediction.** Criterion 1 passes easily. Criterion 2 is the real risk (the user's warning): frozen DINOv2 will likely struggle on `64×64` tiles and night tinting, whereas a small tile-aligned encoder trained with pose-aligned day/night contrastive pairs should clear 90% day / 80% day-to-night. If dark night frames are near-unreadable even for the upper bound, night becomes an occlusion event for Card 182's memory rather than a perception failure.

**Budget:** ~15 minutes total across recording, gate, and 3 encoder seeds (each run under 5 minutes, `< 4 GB` GPU, `< 8 GB` RAM).

## 7. Result

## 8. Decision
