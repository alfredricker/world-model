---
id: "198"
title: fast goal-conditioned system 1 skills and local avoidance
rung: 7
serves: [P9, P12, P21, C1, C4, P17]
status: draft
verdict:
arch_version: cr5
date: 2026-11-30
---

# 198: fast goal-conditioned system 1 skills and local avoidance

Roadmap steps 1 and 3, rung 7 (closing Rung 3's declared limit on Crafter). Second card of the zero-rollout series (197–199): replaces declared true-map walking and System 2 footstep micromanagement with a fast, learned goal-conditioned System 1 policy and proximity estimator.

**Why this card.** In `cr1`–`cr5` and Card 196, walking reads the simulator's true map (`free()`, `path()`, `path_h()`), and immediate threat responses either use a hand-coded reflex (`cr5`'s `hazard >= 0.5`) or force System 2 to compare `goal` against `away` on every single step (`u196`). Both violate [GOAL.md](../../GOAL.md) P21 ("simple decisions, and ones that need an immediate response, go through a fast System 1: the network maps state and goal straight to an action") and C1 (true-map walking is an environment-specific crutch that fails in Craftium and robotics). Under a true System 1 / System 2 split, "walk to a tree while sidestepping a zombie" and "step away from a zombie" are the **same** fast local skill—never a deliberation conflict in System 2.

## 1. Question

If declared true-map walking and System 2 retreat templates are replaced by a single learned, goal-conditioned System 1 network (mapping local `(p, z, t)` view tokens plus a target condition and standing avoidance condition straight to a primitive action and a learned proximity score, trained by hindsight from reward-free play), with System 2 woken only at event boundaries, does the agent match or beat `cr5` on chasing-zombie (`5a`, `5b`, `6b`) and crafting chains (`1–3`) without reading the simulator's map? Rung 7; serves P9, P12, P21, C1, C4 and P17.

## 2. What changes

One component—a learned System 1 skill & proximity network—replaces `agent.py`'s `free()`/`path()`/`path_h()`/`nav()` and `cr5`'s hand-coded retreat reflex, sitting beneath [Card 197](../197-unified-condition-change-events-no-rollouts/card.md)'s zero-rollout System 2:

```
before (card 197 / cr5)
  Every step:  System 2 runs full chain evaluation; walking calls path()/path_h() on the TRUE MAP.
               Immediate threat avoidance is either a hand-coded threshold (cr5) or a System 2 template.

after (card 198, true System 1 / System 2 split)
  System 2 (event-level, runs ONLY on boundaries):
    - Picks the next unmet subgoal condition c_target from Card 197's unified event chain
      (e.g. a linear token property to bring in front, a relative target waypoint from memory,
      or "negate adjacent spoiler condition").
    - Hands (c_target, c_avoid) to System 1, where c_avoid is the learned pain-precondition
      predicate from Card 197.
    - Sleeps until one of three event triggers fires:
        (a) c_target holds in the current tokens (skill succeeded);
        (b) a surprise occurs (pain fired, or a new event boundary opened);
        (c) System 1 stalls (proximity d_1 fails to improve over a learned patience window).

  System 1 (fast local controller, < 1 ms/step, NO rollouts, NO true map):
    - Reads ONLY the local encoded view tokens Z_w (card 181), body tokens Z_b, relative goal
      offset / target-condition match map over the 62 view cells, and c_avoid match map.
    - Outputs:
        1. Action logits pi_1(a | view, c_target, c_avoid) for primitive moves/turns/do.
        2. Learned proximity d_1(view, c_target) in [0, 1] (P12: graded closeness to states
           where c_target holds, used by System 2 to rank alternative chains without simulating steps).
    - Trained purely by hindsight relabelling (HER / contrastive goal-conditioned RL, LITERATURE.md)
      on reward-free play + self-collected episodes: any future state reached without triggering
      c_avoid becomes a positive (state, action, achieved_condition) training example; trajectories
      that trigger pain provide negative avoidance supervision.
```

- **Removed:** declared true-map walking (`free()`, `path()`, `path_h()`, `nav()`), per-step System 2 replanning, and all System 2 `away` templates.
- **Kept unchanged:** card 181 encoder, card 182.1 cell memory, card 185 region head, and Card 197's zero-rollout System 2 event planner.
- **General-form margin (AGENTS.md):** removing declared true-map walking replaces an oracle map with learned pixel-token navigation and may cost up to **5 points** on long-distance navigation families (`1–3`) initially; any loss is recorded in `ARCHITECTURE.md`.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| System 1 maps local tokens + `(c_target, c_avoid)` to primitive actions and proximity | holds | holds | holds | holds | general (P9, P12, P21) |
| System 2 wakes only on condition satisfaction, surprise, or proximity stall | holds | holds | holds | holds | general (P21, P17) |
| Hindsight relabelling from own/reward-free trajectories (no labels, no reward shaping) | holds | holds | holds | holds | general (C1, CHARTER Current direction) |
| True simulator map for walking | **fails** | holds | **fails** | **fails** | **removed by this card** |
| Pose with facing (proprioception) and pain signal | holds | holds | screen coords | odometry + fault | declared in adapter (C1) |

## 3. Dependencies

- Zero-rollout unified condition-change System 2 planner ([Card 197](../197-unified-condition-change-events-no-rollouts/card.md), must pass its gate first).
- Card 181 tile encoder (`enc_b_s*.pt`), card 182.1 cell memory, card 185 region head.
- Hindsight goal-conditioned RL / contrastive representations for goal proximity (Andrychowicz et al. 2017; Eysenbach et al. 2022, [LITERATURE.md](../../LITERATURE.md), CHARTER Current direction).

## 4. Data check

Before the gate, seed 0 on recorded play (`train`, `poke`, `revisit`, `neglect`, tested on `test`):
1. **Proximity monotonicity (P12):** On held-out trajectories reaching a condition `c_target` (facing wood, stone, water, table), verify that System 1's learned proximity `d_1` increases monotonically toward 1.0 along the final 10 steps (Spearman ρ ≥ 0.75) and separates reachable from blocked targets (AUROC ≥ 0.80).
2. **Avoidance calibration:** On held-out steps with a moving flagged token within 2 cells, verify that `pi_1` assigns higher probability to safe/evasive actions than pain-inducing actions (AUROC ≥ 0.85 against simulator-truth next-step hit).

## 5. Feasibility gate

Seed 0, first 16 test worlds per family (`MemoryMax=8G`, 6 CPU cores, under 3 minutes):
- **Upper bound:** Card 197 System 2 with oracle true-map walking (`--u197`).
- **Trivial baselines:** (a) `cr5` as adopted; (b) Card 197 System 2 with a greedy 1-step local heuristic (no learned `pi_1`, no true map).
- **Go:**
  1. Data checks 1–2 pass; System 1 runs at **≤ 1.0 ms/step**, and System 2 is invoked on **≤ 20% of steps** (true event-boundary wakeup).
  2. On **5a** (chasing zombie, family 10), `--u198` beats the greedy baseline by ≥ 30 points and reaches **≥ 12/16** unhurt (closing Card 196's `5a` gap without a System 2 retreat template).
  3. On **stone pickaxe** (family 3) and **6d** (dual low vitals), `--u198` stays within 2 of 16 of the true-map upper bound.

## 6. Success criteria and prediction

Three seeds (`--u198`), 50 fresh test episodes per family, capped under CHARTER rule 5 (`MemoryMax=8G`, 6 CPU cores, CPU-only):

1. **System 1 local avoidance and execution (P9, P21, C4):** On chasing-zombie and spoiler families (**4a**, **4b**, **5a**, **5b**, **6b**), `--u198` matches `cr5` within **3 points** in the 3-seed mean—and reaches **≥ 80%** unhurt on **5a**—with zero System 2 retreat rules and zero true-map walking.
2. **True dual-process compute savings (P17, P21):** System 1 takes **≤ 1.0 ms/step**, System 2 runs on **≤ 20% of steps**, and total wall-clock per step is at least **3× faster** than Card 196's `u196`.
3. **Navigation without the true map (C1, C5):** On core crafting, memory and multi-vital families (**1–3**, **6c**, **6d**, **600 daytime steps**), `--u198` stays within **5 points** of Card 197's true-map upper bound (declared general-form margin for removing true-map walking).

**Prediction.** Moving local navigation and immediate threat avoidance into a hindsight-trained System 1 will simultaneously delete the true-map crutch (`C1`) and solve Card 196's `5a` failure: the network learns directly from trajectories that walking *past* a zombie toward a tree avoids hits without stopping to oscillate between "retreat" and "goal". The main risk is getting stuck on U-shaped water/stone pockets where local view alone lacks global topology; memory-guided intermediate waypoints from System 2 will bound that risk.

**Budget:** ~40 minutes total (System 1 hindsight training ~8 min/seed on GPU, 4 GB; live 3-seed evaluations < 2 min each on 6 CPU cores, < 2 GB RAM). No single run exceeds 10 minutes.

## 7. Result

*(Pending approval and gate.)*

## 8. Decision

*(Pending.)*
