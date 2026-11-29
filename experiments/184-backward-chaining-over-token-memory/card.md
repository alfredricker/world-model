---
id: "184"
title: backward chaining over (p, z, t) token memory and learned statements — acting on out-of-view conditions with abstract forward checks
rung: 7
serves: [P12, P21, P2, P10, C4]
status: done
verdict: fail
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

**As built (2026-11-29, `tools/card184/run.py`).** Episodes use the same Crafter seeds in every arm.

| Family | World | Start | Goal and budget | Success |
|---|---|---|---|---|
| 1. Memory | a grass field, nothing alive, a table 8 cells west or east | 1 wood (a table costs 2); a scripted walk 5 cells each way shows both sides, then control starts at the centre with no table in view | wood pickaxe in 14 steps (the shortest way is 8) | pickaxe held |
| 2. Chain | an ordinary Crafter world from its start, creatures and all | nothing | even episodes: wood pickaxe in 150 steps; odd: stone pickaxe in 350 | tool held |
| 3. Resources | a grass field, one tree 10 to 13 cells away, seen on a scripted walk | 2 wood: enough for a table or a pickaxe, not both | wood pickaxe in (distance + 6) steps; placing the table first costs about twice the distance | pickaxe held |
| 4. Spoiler | a grass field, two trees, the near one reached only past a penned skeleton | | | **not run: see the gate** |

- **Declared (C3):** walking to a chosen cell uses path-finding on the true map, as card 181's recorder does; exploring is a walk to a random cell. The goal is given as a body slot and the tokens that slot may show when the goal is met. A statement that fires twice with no change to the body is set aside for 15 steps.
- **Arms:** the full agent; *memoryless* (only the tokens in view); *no-drift* (every remembered token believed); *backward-only* (no forward check); *oracle* (true classes and counts as tokens, statements learned on them by card 183's upper-bound arm).
- **The forward check** runs the chain on the body tokens, one statement at a time, with each statement's learned token changes; if a later statement will lack a body condition, the agent first does what produces it.
- The persistence heads were refitted on 85 of the 100 learning episodes (`runs/182/head_b_s*.pt`).

## 5. Feasibility gate

- **Upper bound:** the same backward-forward planner given oracle true-state tokens and oracle true statements (verifies the planner logic and System 1 navigation controller can solve all 4 task families).
- **Trivial baselines (all run on identical seeds):**
  1. *Memoryless / greedy* (same statements, but memory `M` cleared to current view only).
  2. *No-drift memory* (holds last-seen forever, ignoring Card 182's drift probabilities).
  3. *Backward-only* (no abstract forward check for resource depletion or spoilers).
- **Go or no-go (15 episodes per family, 1 seed, under 5 minutes):**
  1. Oracle upper bound solves $\ge 85\%$ on families 1–3 and $\ge 75\%$ on family 4.
  2. Learned agent's planning time is $< 20$ ms per decision (P17).

Result of the gate, before the main run (15 episodes a family, seed 0): **go for families 1 to 3; family 4 is dropped.**

1. **Oracle:** 100%, 93% and 100% on families 1, 2 and 3 (bar 85%). One fault was found and fixed here: the chain was checked forward only when the next move was a statement's action, so the agent walked between the tree and a free cell; it is now checked on every move.
2. **Planning time:** 0.11 ms a decision for the oracle and 0.10 ms for the learned agent (bar 20 ms).
3. **Family 4 cannot be passed or failed as built, so it is not an experiment (AGENTS).** Three things in Crafter stand in the way. A zombie chases from 8 cells and the view reaches 4, so a hazard that is remembered and has not already attacked does not exist. A skeleton penned on one path tile does shoot, but its arrow needs two steps to arrive and the agent collects the wood in one: 0 of 16 oracle episodes were hurt at the near tree. And card 182's belief that a creature's token is still on its cell is near 0.5 at every gap (card 181: a cow is on the same cell 26% of the time two steps later), so "stale" and "fresh" creatures cannot change a plan differently. Criterion 3 is therefore untested.

## 6. Success criteria and prediction

50 fresh evaluation episodes per task family (200 episodes total per arm), 3 seeds of the learned stack (Cards 181–183), identical seeds across all arms.

1. **Memory decides behaviour (P2, P10, C4):** on Family 1 (memory-gated subgoal, matched current views with different pasts), the `(p, z, t)` agent solves **$\ge 80\%$** and beats the *memoryless* baseline by at least **30 points** (and chooses the remembered direction on $\ge 85\%$ of matched-history pairs).
2. **Backward chaining + forward check solves multi-step goals (P12, P21, C4):** on Families 2 and 3 (`wood_pickaxe`, `stone_pickaxe`, and resource-tight chains), the learned agent achieves **$\ge 75\%$** mean success (within 15 points of the oracle upper bound) and beats *backward-only* by at least **20 points** on Family 3 (resource depletion).
3. **Drift and spoilers change plans (P5, P12):** on Family 4, the full agent beats *no-drift* and *backward-only* by at least **15 points**, while staying within **20 ms/decision** planning compute (P17).

Reported without a bar: full autonomous Crafter score / milestone rates (P18) from ordinary starts; failure breakdown (perception vs. memory vs. statement vs. navigation); P14 recovery rate when a remembered token is gone on arrival.

**Prediction.** Criterion 1 is the cleanest win if Card 182's memory holds. Criterion 2 depends heavily on Card 183's statement precision (one noisy precondition can stall a 5-step chain) and System 1 navigation around water/obstacles. Criterion 3 is the stretch test: spoiler avoidance around moving skeletons is sensitive to how quickly skeleton beliefs decay.

**Budget:** ~25 minutes total across all 4 arms and 3 seeds (each run capped under 10 minutes, `< 4 GB` GPU, `< 8 GB` RAM).

## 7. Result

**Fail: 1 of 3 criteria passes, one fails on the statements of two seeds, one is untested.** 50 episodes a family, three seeds of the learned stack (encoder, head and statements of that seed); `runs/184/<arm>_s<seed>.json`. Each run 13–14 s on 8 workers, 1.0 GB of RAM, no GPU.

| Success (%) | Oracle | **Full**, seeds 0, 1, 2 | Memoryless | No-drift | Backward-only |
|---|---|---|---|---|---|
| 1. Memory: pickaxe at a remembered table | 100 | **100, 100, 100** | 56, 56, 56 | 100, 100, 100 | 100, 100, 100 |
| first sideways move toward the table | 100 | **100, 100, 100** | 54, 54, 54 | | |
| 2. Chain: wood pickaxe from a fresh start | 96 | **96, 96, 96** | 96, 96, 96 | 96, 96, 96 | 96, 96, 96 |
| stone pickaxe from a fresh start | 100 | **0, 0, 100** | 0, 0, 96 | 0, 0, 100 | 0, 0, 96 |
| 3. Resources: two wood, a far tree | 100 | **100, 100, 100** | 72, 72, 72 | 100, 100, 100 | 0, 0, 100 |
| Planning time, ms a decision (worst) | 0.11 (2.3) | 0.10–0.12 (2.6) | | | 0.07 |

1. **Memory decides behaviour: pass.** 100% against 56% for the same agent without memory (bar: 80%, and 30 points above); the first sideways move goes toward the remembered table in 150 of 150 episodes against 54% (bar 85%). The memoryless agent's 56% is exploring in a small field: it walks to a random cell and finds the table on the way.
2. **Chains: fail.** The mean over families 2 and 3 is 74, 74 and 99% (bar 75%) against 99% for the oracle (bar: within 15 points). Wood pickaxes are made from a fresh start in 96% of episodes with every seed, in about 15 steps. Stone pickaxes are made in 0% with seeds 0 and 1 and 100% with seed 2, and the cause is one statement of card 183: in seeds 0 and 1 `make_stone_pickaxe` reads "a table near, and a wood pickaxe held", so the agent stands at its table pressing the action and never mines. With a right statement the learned agent equals the oracle (25 of 25, 47 steps a goal on average).
   The forward check is worth 100 points on family 3 in seeds 0 and 1 (backward-only places the table, then has no wood left and too far to walk). In seed 2 backward-only also scores 100%, for a wrong reason: that seed's property for `place_table` is false at two wood (it learned "three or more"), so the chain collects first by accident. Card 183's scorer passed that property, because few test tries hold exactly two wood.
3. **Drift and spoilers: untested** (section 5). No-drift equals the full agent on every family, as it must when every remembered thing a goal needs is static.

Planning takes 0.1 ms a decision, 200 times under the bar.

What was not tested: survival (episodes are short and by day), walking (declared), and exploring (random). Family 2's worlds have creatures; the one wood-pickaxe failure in 25 is the same episode in every arm.

## 8. Decision

**Revise.** The planner is kept as built: backward over learned statements, places from the token memory, a forward pass on body tokens. On true tokens it solves 98–100% of every family, and with learned tokens and statements it equals that wherever the statements are right. Two things are revised, each its own card and neither the planner:
- **Statements for rare interactions.** A proxy condition (card 183) stalls the chain for good. The agent's own tries are the remedy: after a statement fires twice with no effect, test the conditions one at a time instead of setting the statement aside (P14, P15).
- **A test of drift and spoilers that Crafter allows.** It needs belief about a creature at the scale of a region, not a cell; card 182's memory does not hold that.
