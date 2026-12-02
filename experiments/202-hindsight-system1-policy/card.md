---
id: "202"
title: hindsight goal-conditioned system 1 policy and local avoidance
rung: 7
serves: [P9, P21, C1, C4, P17]
status: draft
verdict:
arch_version: cr5
date: 2026-12-01
---

# 202: hindsight goal-conditioned system 1 policy and local avoidance

Roadmap steps 1 and 3, rung 7. Second card of the foundational gated-brain series ([Card 200](../200-post-mortem-foundational-gated-brain/card.md)): trains a fast, hindsight goal-conditioned System 1 policy over Card 201's `(p, z, t)` view, episodic memory $m_t$, and target condition state $c_{\text{subgoal}}$—eliminating declared true-map walking (`free`/`path`/`path_h`) and hand-coded retreat thresholds from card 1 of live acting.

## 1. Question

Trained purely by hindsight relabelling on reward-free Crafter trajectories segmented by [Card 201](../201-gated-events-and-memory-ablation/card.md)'s $L_0$ event gate, can one fast System 1 policy $\pi(a \mid s_t, m_t, c_{\text{subgoal}})$ reach single-segment condition targets (walk to and interact with a tree, stone, or remembered table; avoid a chasing zombie while moving) with zero access to the simulator's true map and under 1 ms per step? Rung 7; serves P9, P21, C1, C4 and P17.

## 2. What changes

One component: adds the learned System 1 skill policy (`tools/card202/`), trained on Card 201's winning gated backbone (`c_t`, `m_t`). True-map walking and `cr5`'s hand-coded retreat/clear state machine are completely removed.

```
before (cr5)
  navigation:  BFS / Dijkstra on the simulator's TRUE MAP (free(), path(), path_h())
  avoidance:   hand-coded hazard >= 0.5 -> retreat; 30/60 steps stuck -> clear

after (card 202, hindsight System 1)
  training:    For every trajectory segment between two Card 201 gate openings (t_0 -> t_1),
               relabel the segment's end condition c_{t_1} as the hindsight subgoal c_subgoal.
               Also sample short multi-segment hindsight targets (1–3 jumps ahead) that do NOT
               end in c_dead.
  policy:      pi(a_t | view_t, m_t, c_t, c_subgoal) trained via advantage-weighted / IQL-style
               hindsight behavioral cloning + value V(s_t, c_subgoal) so unsafe/stalled paths
               are down-weighted automatically.
  execution:   At runtime, System 1 runs every step until c_t matches c_subgoal, a gate opens
               unexpectedly (waking System 2), or a step cap is hit.
```

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Adapter provides `(p, z, t)` tokens and discrete/continuous action space | holds | holds | holds | holds | declared in adapter |
| Skills are learned by hindsight relabelling of gate-bracketed segments | holds | holds | holds | holds | general (HER / IQL; removes true-map walking) |
| Episode end (`c_dead`) filters out lethal hindsight trajectories | holds | holds | holds | holds | general |

## 3. Dependencies

- Winning Card 201 $L_0$-gated condition backbone and episodic memory (`runs/201/`).
- Hindsight Experience Replay (`1707_01495`) and offline goal-conditioned policy learning (`hiql`, `2509_20478`): [LITERATURE.md](../../LITERATURE.md).
- Offline recordings `runs/181/` (`train`, `poke`, `revisit`, `neglect`).

## 4. Data check

Seed 0 on `runs/181/`: measure the distribution of Card 201 segment lengths (median, p90, p99), verify that single-segment hindsight pairs cover at least 500 examples each of resource collection (wood, stone), drinking/eating, walking to a remembered table, and evading a nearby zombie without taking damage.

## 5. Feasibility gate

Seed 0, first 16 test worlds per single-segment task (`MemoryMax=8G`, 6 CPU cores, under 3 minutes):
- **Upper bound:** `cr5`'s true-map walker executing the same single-segment subgoals.
- **Trivial baselines:** (a) Unconditioned behavioral cloning (ignores $c_{\text{subgoal}}$); (b) random walk.
- **Go:** Hindsight System 1 (1) reaches single-segment crafting/collection targets (collect wood, walk to remembered table, drink water) in ≥ **12/16** worlds each (beating unconditioned BC by ≥ **40 points**), (2) completes "wood past a zombie's yard" (family `4b`) unhurt in ≥ **12/16** worlds with zero true-map walking, and (3) runs at ≤ **1.0 ms/step** on CPU.

## 6. Success criteria and prediction

Three seeds, 50 fresh test episodes per single-segment family, CPU-only (`MemoryMax=8G`, 6 cores, under 10 minutes):

1. **Zero true-map navigation (P9, C1, C4):** Reaches visible resource targets (collect wood, drink water) in ≥ **85%** of episodes and out-of-view remembered targets (walk to remembered table, family 1) in ≥ **80%** of episodes—using zero simulator map reads.
2. **Emergent local avoidance (P21, C4):** On `4b` (wood past a zombie's yard) and `5a` single-goal evasion, completes unhurt in ≥ **75%** of episodes (within 10 points of `cr5`'s true-map hazard-weighted walker, declared general-form margin).
3. **Fast System 1 compute (P17):** Mean action latency ≤ **1.0 ms/step** on CPU.

**Prediction.** Visible targets and local zombie sidestepping should be fast and clean because they live inside the 7×9 view; walking to an out-of-view remembered table (family 1) is the hardest test for a purely learned System 1 and will directly stress-test Card 201's episodic memory attention $m_t$. Budget: ~20 minutes total across 3 seeds.

## 7. Result

*(Pending.)*

## 8. Decision

*(Pending.)*
