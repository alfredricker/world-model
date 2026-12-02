---
id: "204"
title: system 2 condition chaining — event-jump graph + A27 recall vs. HIQL policy
rung: 7
serves: [P12, P21, P11, P17, C2, C4, C5]
status: draft
verdict:
arch_version: cr5
date: 2026-12-01
---

# 204: system 2 condition chaining — event-jump graph + A27 recall vs. HIQL policy

Roadmap steps 5, 7 and 8, rung 7. Fourth card of the foundational gated-brain series ([Card 200](../200-post-mortem-foundational-gated-brain/card.md)): integrates the $L_0$-gated condition backbone ([Card 201](../201-gated-events-and-memory-ablation/card.md)), hindsight System 1 policy ([Card 202](../202-hindsight-system1-policy/card.md)), and quasimetric + event-jump dynamics ([Card 203](../203-quasimetric-and-event-jump-dynamics/card.md)) into a full live Crafter agent with **zero true-map walking, zero `asleep` flag, and zero hand-tuned survival thresholds**—and runs **Core Ablation 2** head-to-head.

## 1. Question

When combining Cards 201–203 into a live Crafter agent with zero true-map walking and zero hand-coded survival rules, which System 2 planner performs better across crafting chains, out-of-view memory, multi-vital survival, and chasing zombies: **(A) sparse event-jump graph search guided by $d(c, c')$ and A27-style recall + neural prior** or **(B) a HIQL-style hierarchical quasimetric subgoal policy**? Rung 7; serves P12, P21, P11, P17, C2, C4 and C5.

## 2. What changes

One component: builds the live System 2 planner (`tools/card204/`) on top of Cards 201–203, comparing two System 2 arms head-to-head against `cr5`.

```
before (cr5)
  System 2:    counted statement table + body-risk scorer (0.05/0.17) + hard-coded if/else priority tree
  System 1:    true-map Dijkstra/BFS + hand-coded retreat/clear reflex

after (card 204, unified foundational agent — two System 2 arms)
  Shared:      Card 201 (L0-gated c_t + episodic m_t), Card 202 (hindsight System 1, no true-map walk),
               Card 203 (quasimetric d(c, c') + neural event-jump prior P_theta).
               System 2 wakes ONLY at gate openings (event boundaries) or System 1 stall/timeout.

  Arm A (Event-jump graph search + A27 recall/neural prior):
    Searches a sparse graph of condition jumps c_0 -> c_1 -> ... -> c_goal (never frame-by-frame).
    Each edge probability mixes episodic recall over stored jumps with the neural prior:
      P(jump) = (N_own + beta * P_theta) / (|N_own| + beta)   [A27 principle, CHARTER].
    Candidate chains are guided by d(c, c_goal) and checked forward one jump at a time against
    autonomous world jumps toward c_dead (where d(c_dead, c_goal) = infinity).
  Arm B (HIQL-style hierarchical quasimetric policy):
    No explicit graph search: a high-level policy selects the next condition subgoal c_sub
    minimizing d(c_t, c_sub) + d(c_sub, c_goal) while avoiding transitions that shrink d(c, c_dead).
```

- **General-form margin (AGENTS.md):** Removing true-map walking, the `asleep` flag, and hand-tuned survival/retreat thresholds may cost up to **10 points** against `cr5` initially; any loss is recorded in `ARCHITECTURE.md` to win back in online learning (Card 207).

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Adapter provides `(p, z, t)` tokens, actions, and example goal states | holds | holds | holds | holds | declared in adapter |
| System 2 plans over sparse condition jumps (Arm A) or subgoals (Arm B) | holds | holds | holds | holds | general (P12, P21) |
| Survival follows from `c_dead` being absorbing ($d(c_{\text{dead}}, c_{\text{goal}}) = \infty$) | holds | holds | holds | holds | general (no health thresholds) |
| Zero true-map walking, zero `asleep` flag, zero priority cascade | holds | holds | holds | holds | all Crafter crutches removed |

## 3. Dependencies

- Passed Cards [201](../201-gated-events-and-memory-ablation/card.md), [202](../202-hindsight-system1-policy/card.md), and [203](../203-quasimetric-and-event-jump-dynamics/card.md).
- A27 recall + neural prior ([ARCHITECTURE.md](../../ARCHITECTURE.md#L535-L549)); `HIQL` and `GAS` ([LITERATURE.md](../../LITERATURE.md)).

## 4. Data check

No new training data beyond Cards 201–203. Verify on seed 0 before live runs that example goal frames/states for every Crafter test family (`remembered table`, `wood pickaxe`, `stone pickaxe`, `two wood`, `6c`, `6d`, `600 days`, `4b`, `5a`) map cleanly into Card 201's $c_t$ space with zero label leakage.

## 5. Feasibility gate

Seed 0, first 16 test worlds per family (`MemoryMax=8G`, 6 CPU cores, under 5 minutes):
- **Upper bound:** `cr5` (with true-map walking and hand-tuned survival/retreat rules).
- **Trivial baseline:** Flat System 1 alone (Card 202 given $c_{\text{goal}}$ directly with no System 2 chaining—tests whether System 2 hierarchy is actually needed, P21).
- **Go:** At least one of Arm A or Arm B (1) beats flat System 1 by ≥ **40 points** on `stone pickaxe` (multi-jump chain), (2) reaches ≥ **11/16** on `stone pickaxe` and `remembered table`, ≥ **10/16** on `6c` and `600 daytime steps`, and ≥ **8/16** on `6d` and `5a` with zero true-map walking, and (3) keeps System 2 planning ≤ **5.0 ms/decision**.

## 6. Success criteria and prediction

Three seeds, 50 fresh test episodes per family, CPU-only (`MemoryMax=8G`, 6 cores, under 10 minutes per arm):

1. **Multi-step chaining & memory without crutches (P2, P12, P21, C4):** Winning arm beats flat System 1 by ≥ **40 points** on `stone pickaxe`, achieves ≥ **80%** on `remembered table`, `wood pickaxe`, `stone pickaxe`, and `two wood` (within 10-point general-form margin of `cr5`'s 92–100%), with zero true-map walking.
2. **Emergent survival & spoiler handling (P12, C2):** Achieves ≥ **75%** on `600 daytime steps` (`cr5` 86.7%), ≥ **65%** alive with goal made on `6c` and `6d`, and ≥ **70%** on `4b` and `5a`—with zero hand-coded maintenance rules, zero `asleep` flag, and zero health thresholds.
3. **Speed & clear ablation winner (P17):** System 2 latency ≤ **5.0 ms/decision** (and woken only at gate boundaries); report the head-to-head margin between Arm A (event-jump graph + A27 recall) and Arm B (HIQL policy) across every family.

**Prediction.** Arm A (event-jump graph search + A27 recall) should beat Arm B (HIQL) on long chains (`stone pickaxe`, `two wood`) and multi-vital conflicts (`6d`: drink before sleep), because explicit forward-checking over condition jumps catches resource consumption and sleep-thirst side effects that a greedy 1-step subgoal policy misses. Budget: ~30 minutes total across 3 seeds and both arms.

## 7. Result

*(Pending.)*

## 8. Decision

*(Pending.)*
