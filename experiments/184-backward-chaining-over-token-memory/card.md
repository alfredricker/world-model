---
id: "184"
title: backward chaining over (p, z, t) token memory and learned statements — acting on out-of-view conditions with abstract forward checks
rung: 7
serves: [P12, P21, P2, P10, C4]
status: draft
verdict:
arch_version: og6
date: 2026-11-29
---

# 184: backward chaining over `(p, z, t)` token memory and learned statements

Roadmap steps 7 and 8 (planning over statements; tests with the shape of GOAL P12's examples), rung 7 live behavioural test (C4). Fourth and culminating card of the Crafter `(p, z, t)` series: wires Card 181's perception, Card 182's open-set `(p, z, t)` belief memory, and Card 183's learned `if X then Y` statements into a portable backward-then-abstract-forward planner—replacing `og6`'s forward BFS over fixed slots.

## 1. Question

Does a planner that chains **backward** from a goal over Card 183's learned `if X then Y` statements—querying Card 182's `(p, z, t)` token memory for unmet world-token properties and checking candidate chains **forward** one abstract statement at a time for resource consumption and spoilers—solve multi-step, partially-observed Crafter goals that memoryless or greedy acting cannot? Rung 7 (and Rung 6 P21 retested without written effects or fixed slots); Roadmap steps 7–8. Serves P12, P21, P2, P10 and C4.

## 2. What changes

One component: replaces `og6`'s forward BFS over fixed slots with the **backward-forward condition planner** operating on `(p, z, t)` memory and Card 183's learned statements. Perception (Card 181), token memory (Card 182), and statements (Card 183) are frozen.

```
before (og6)   forward BFS over fixed slots 0..4 with hand-written imagined effects; stateless single frame
after  (184)   goal condition G
                 1. Backward from G over Card 183's learned statements:
                    - find statement S whose effect satisfies an unmet condition
                    - for a world-token condition q(z): query Card 182's memory M for argmax_i [q(z_i) * P(still there | z_i, dt_i) / cost(p_i)]
                    - if no token in M qualifies (or belief is too low), either backward-chain to a statement that creates q(z) (e.g. place_table) or set an explore subgoal
                 2. Forward over the candidate chain, one abstract statement at a time (never frame-by-frame):
                    - check resource consumption (e.g. spending wood on table leaves enough for pickaxe)
                    - check spoilers along remembered tokens (e.g. remembered skeleton near target p_i)
                    - rank candidate chains by belief * reliability / cost (CHARTER Roadmap)
                 3. Execute the first subgoal via a simple navigation/action controller (System 1); re-evaluate on surprise (P14)
```

- **No fixed slots, no special flags, no hand-written effects:** every precondition, effect, and spoiler comes from Card 183's learned statements; every out-of-view object comes from Card 182's `(p, z, t)` memory.
- **Goals given as target conditions** (e.g. example body/world states for `have(wood_pickaxe)`, `have(stone_pickaxe)`, `have(iron_pickaxe)`, or `reach/collect` an out-of-view resource), per GOAL C1.
- **Declared System 1 low-level controller:** navigating to a queried world coordinate `p_i` and executing a learned primitive/action uses a simple pose-guided path/action controller (declared, C3), isolating the test to **System 2 belief + backward-forward condition planning**.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Planner reads only `(p, z, t)` belief memory and learned `if X then Y` statements | holds identically | holds | holds | holds | **general (brain)** |
| Candidate chains are checked forward one abstract statement at a time | holds | holds | holds | holds | **general (GOAL P21)** |
| Low-level controller navigates to a queried pose `p_i` | 3D walk/turn skill | 2D walk/turn | click/move | arm/base motion | declared System 1 interface |
| No fixed slot count or object vocabulary | holds | holds | holds | holds | **general** |

## 3. Dependencies

- [Card 181](../181-crafter-perception-and-belief-test-bed/card.md): frozen `(p, z, t)` perception.
- [Card 182](../182-open-set-token-memory-with-learned-drift/card.md): frozen open-set `(p, z, t)` token memory with learned persistence/drift.
- [Card 183](../183-condition-statements-over-token-properties/card.md): frozen learned `if X then Y` statements and property queries `q(z)`.
- Archive card `167` (LESSONS): epistemic exploration / surprise replanning (P14) when a remembered token is gone on arrival.

## 4. Data check

Define a fixed suite of **4 evaluation task families** in Crafter (50 fresh seeds each, identical seeds across all arms):
1. **Memory-gated subgoal (P2, P10):** the agent previously saw a crafting table or stone/iron vein that is now out of view; goal requires using it (two histories with the same current view, one with a remembered table west and one east—tests GOAL P12's memory-decides-choice test directly).
2. **Multi-step backward chain (P12, P21):** from a fresh start, reach `wood_pickaxe` (2–3 steps) and `stone_pickaxe` (4–5 steps), requiring unrewarded subgoals (`wood -> table -> wood_pickaxe -> stone -> stone_pickaxe`).
3. **Resource / side-effect forward check (P21):** agent has just enough wood for a table *or* a pickaxe, not both; backward-only fails unless the abstract forward check detects wood depletion and inserts an extra `collect_wood` subgoal first.
4. **Spoiler / drift test (P12, P2, P5):** two remembered resource locations—one next to a recently seen skeleton (spoiler) or a stale wandering cow, the other safe/static; planner chooses the higher-belief, spoiler-free chain.

## 5. Feasibility gate

- **Upper bound:** the same backward-forward planner given oracle true-state tokens and oracle true statements (verifies the planner logic and System 1 navigation controller can solve all 4 task families).
- **Trivial baselines (all run on identical seeds):**
  1. *Memoryless / greedy* (same statements, but memory `M` cleared to current view only).
  2. *No-drift memory* (holds last-seen forever, ignoring Card 182's drift probabilities).
  3. *Backward-only* (no abstract forward check for resource depletion or spoilers).
- **Go or no-go (15 episodes per family, 1 seed, under 5 minutes):**
  1. Oracle upper bound solves $\ge 85\%$ on families 1–3 and $\ge 75\%$ on family 4.
  2. Learned agent's planning time is $< 20$ ms per decision (P17).

Result of the gate, before the main run:

## 6. Success criteria and prediction

50 fresh evaluation episodes per task family (200 episodes total per arm), 3 seeds of the learned stack (Cards 181–183), identical seeds across all arms.

1. **Memory decides behaviour (P2, P10, C4):** on Family 1 (memory-gated subgoal, matched current views with different pasts), the `(p, z, t)` agent solves **$\ge 80\%$** and beats the *memoryless* baseline by at least **30 points** (and chooses the remembered direction on $\ge 85\%$ of matched-history pairs).
2. **Backward chaining + forward check solves multi-step goals (P12, P21, C4):** on Families 2 and 3 (`wood_pickaxe`, `stone_pickaxe`, and resource-tight chains), the learned agent achieves **$\ge 75\%$** mean success (within 15 points of the oracle upper bound) and beats *backward-only* by at least **20 points** on Family 3 (resource depletion).
3. **Drift and spoilers change plans (P5, P12):** on Family 4, the full agent beats *no-drift* and *backward-only* by at least **15 points**, while staying within **20 ms/decision** planning compute (P17).

Reported without a bar: full autonomous Crafter score / milestone rates (P18) from ordinary starts; failure breakdown (perception vs. memory vs. statement vs. navigation); P14 recovery rate when a remembered token is gone on arrival.

**Prediction.** Criterion 1 is the cleanest win if Card 182's memory holds. Criterion 2 depends heavily on Card 183's statement precision (one noisy precondition can stall a 5-step chain) and System 1 navigation around water/obstacles. Criterion 3 is the stretch test: spoiler avoidance around moving skeletons is sensitive to how quickly skeleton beliefs decay.

**Budget:** ~25 minutes total across all 4 arms and 3 seeds (each run capped under 10 minutes, `< 4 GB` GPU, `< 8 GB` RAM).

## 7. Result

## 8. Decision
