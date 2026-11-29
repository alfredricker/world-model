---
id: "183"
title: learned if-X-then-Y condition statements over token properties — existential queries on (p, z, t) memory replacing fixed slots
rung: 4
serves: [P12, P3, P19, P6]
status: draft
verdict:
arch_version: og6
date: 2026-11-29
---

# 183: learned if-X-then-Y condition statements over token properties

Roadmap steps 4 and 5 (conditions of skills; statements over skills), rung 4 retested without fixed slots (moving toward rung 8 / P3). Third card of the Crafter `(p, z, t)` series. Instead of fixed slot-to-slot edges (`slot 0 -> slot 3`), conditions are discovered as **learned properties over embeddings `z`** evaluated as existential queries over the open token set (`∃ token near agent with property q(z)`).

## 1. Question

From reward-free Crafter experience encoded as Card 181–182's `(p, z, t)` world and body tokens, can contrastive memory over successes and failures discover reusable `if X then Y` statements—naming both required body/inventory conditions and required nearby world-token properties (e.g., `make_wood_pickaxe` needs `wood` and a nearby `table`-like token, `collect_stone` needs a `wood_pickaxe` and a `stone`-like token in front)—with precision and recall $\ge 0.90$, without fixed slots or class labels? Rung 4 (and P3 role/property binding); Roadmap steps 4–5. Serves P12, P3, P19 and P6.

## 2. What changes

One component: adds the **statement learner** over `(p, z, t)` experience. Perception (Card 181) and token memory (Card 182) are frozen. No live planner yet (that is Card 184).

```
before (og6)   fixed slot graph: slot 0 locks slot 3 (cannot generalize to "any tree" or "any table")
after  (183)   for each discovered effect E (a recurring change in body token z_body or local world token z):
                 contrast remembered successes of (action/skill, E) vs. failed tries of the same action
                 -> statement: <action, effect E, body_cond(z_body), world_query: exists i in rel_region with q(z_i), spoilers, reliability>
```

- **Effects without a supplied vocabulary:** an effect `E` is a recurring cluster of state changes across an action (e.g. a jump in `z_body` or a world token disappearing/appearing at the facing cell).
- **Conditions by contrast (Cheng 1997 / cards 111–111.3, LITERATURE):** for each `(action, E)`, contrast the tokens present at successes against the tokens present at failed attempts of the same action (focal-set contrast in log space):
  - **Body conditions:** which dimensions/clusters of `z_body` separate successes from failures (e.g., holding wood, holding a wood pickaxe).
  - **World-token property queries (P3):** a learned linear/prototype scorer `q(z)` over nearby world tokens (e.g., in front of the agent or within 1–2 tiles) such that $\max_{i \in \text{region}} q(z_i)$ separates successes from failures. This is the exact mechanism behind *"any object with property X"* (any tree, any stone, any crafting table)—no fixed slot IDs.
  - **Spoilers:** recurring negative effects (health drop / damage events) learned by the same contrast (e.g. a `skeleton`/`zombie`-like token in range).
- **No fixed slots:** statements bind to *any* token in the open memory `M` that satisfies `q(z_i)`.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Effects appear as recurring changes in body or local world tokens | holds (digging, pickup, crafting) | holds | holds | holds (grasp, move, unlock) | general |
| Preconditions separate successes from failed tries of an action | holds | holds | holds | holds | general (P12, Cheng 1997) |
| World conditions are existential queries `∃ token near agent with q(z)` | holds (nearby block/bench/tool) | holds (facing/adjacent tile) | holds (object on grid) | holds (tool/object in reach) | general (replaces fixed slots) |
| Experience contains both successes and failed attempts per action | needs exploration | holds in mixed play | holds | holds (`visual-scene-play`) | declared (C3); informative exploration (P15) supplies missing contrasts later |

## 3. Dependencies

- [Card 181](../181-crafter-perception-and-belief-test-bed/card.md) and [Card 182](../182-open-set-token-memory-with-learned-drift/card.md): frozen `(p, z, t)` tokens and belief memory.
- Cards `111–111.3` (archive) and Cheng 1997 / focal-set causal power (LITERATURE): contrastive condition discovery from memory.
- Card `168` / `178` (LESSONS): observational correlation alone can miss causal edges when one cue paints another; contrasting *failed attempts* against *successes* of the same action directly tests interventional necessity.

## 4. Data check

Done 2026-11-29 on card 181's 100 learning episodes (`tools/card183/datacheck.py`, `runs/183/datacheck.json`). A try is the action taken (for collecting: `do` while facing that material); it succeeded if the game's own counter rose on that step. The gate has not been run.

| Interaction | Tries | Successes | Failed tries | 30 of each? |
|---|---|---|---|---|
| place_table | 440 | 304 | 136 | yes |
| place_furnace | 353 | 75 | 278 | yes |
| place_stone | 589 | 410 | 179 | yes |
| make_wood_pickaxe | 442 | 107 | 335 | yes |
| make_wood_sword | 382 | 110 | 272 | yes |
| make_stone_pickaxe | 384 | 46 | 338 | yes |
| make_stone_sword | 387 | 39 | 348 | yes |
| collect_wood (`do` facing a tree) | 1,185 | 1,185 | 0 | no failed try; none is possible (no requirement) |
| **collect_stone (`do` facing stone)** | 1,081 | 1,081 | **0** | **no** |
| collect_coal, collect_iron | 5, 1 | 5, 0 | 0, 1 | no |
| make_iron_pickaxe, make_iron_sword | 349, 358 | 0, 0 | all | no success |
| place_plant | 327 | 12 | 315 | no |
| health drops | 785 | 320 with a zombie within one cell (13,292 steps have one there); 381 with a skeleton or arrow in view | | |

- **Seven interactions meet the count bar** (the card asks for six): the two placements and four makes above, and place_stone. They cover a body condition alone (place_table: wood), a body condition with a nearby table (the four makes) and two body conditions with a table (the stone tools).
- **The card's own example cannot be tested on this data: "collect_stone needs a wood pickaxe".** The script never faces stone without a pickaxe and the random 15% of actions did not either: 0 failed tries in 1,081. A contrast over memory can find "`do` gives stone only when a stone-like token is in front" (there are thousands of `do` on other things) and must leave the pickaxe as untested, which the card's last paragraph already expects. Finding it needs tries the script does not make: either a supplementary recording that walks to stone before the tools are made, or the learner's own experiments (P15, card 184).
- **Iron is out of reach** in 900 steps: 0 iron pickaxes in 100 learning episodes, 1 in 40 test episodes.
- This install's rules differ from the published ones (card 181): a table costs 2 wood, a furnace 4 stone, and neither furnace nor iron tools need what the card's title examples assume. The truth the statements are scored against is `crafter/data.yaml` as installed.

## 5. Feasibility gate

- **Upper bound:** the same contrastive statement learner run on simulator ground-truth token IDs (as in archive card 111, which reached `0.97–1.0` precision/recall).
- **Trivial baseline:** action-only success rate (predicts effect from action alone, ignoring token conditions).
- **Go or no-go (on 3 core interactions: `collect_wood`, `make_wood_pickaxe`, `collect_stone`, 1 seed, under 2 minutes):**
  1. Upper bound on true IDs achieves $\ge 0.95$ precision and recall on the 3 core statements.
  2. On Card 181's label-free `z` tokens, the learned property queries `q(z)` retrieve the true required object class (`tree`, `table`, `stone`) at $\ge 0.85$ AUROC on held-out episodes, beating the action-only baseline by at least 20 points on predicting whether the action succeeds.

Result of the gate, before the main run:

## 6. Success criteria and prediction

Three seeds on Card 181's 100 train / 40 held-out test episodes, evaluated across all Crafter interactions meeting the Section 4 count bar (at least 6 distinct skills/effects, including multi-condition crafting and at least 1 spoiler).

1. **Statement accuracy without fixed slots (P12, Rung 4):** learned statements recover the true required body conditions and nearby world-token properties at **$\ge 0.90$ precision and $\ge 0.90$ recall** against Crafter's rules on held-out episodes (compared against the true-ID upper bound).
2. **Role/property generalization (P3):** when evaluated on held-out test episodes with **new layouts and unseen object instances** (different positions, lighting, and surrounding terrain), the learned property queries `q(z)` predict action success/failure at **$\ge 90\%$ balanced accuracy** (at least 15 points above action-only baseline) and retrieve matching tokens from Card 182's `(p, z, t)` memory at $\ge 0.90$ AUROC.
3. **Few-shot learning curve (P19):** report accuracy and precision/recall at **10, 30, 100, and 300** distinct occurrences in training; at **30 occurrences**, core single- and two-condition statements already reach **$\ge 0.80$** F1.

Reported without a bar: discovered spoilers (mob damage conditions) and their false-alarm rate; statement extraction time and memory footprint (P17).

**Prediction.** Criteria 1 and 2 should pass on common interactions (`wood`, `table`, `wood_pickaxe`, `stone`, `coal`); the tightest risk is distinguishing two-condition recipes (e.g., `table` + `wood` vs. `table` + `stone` + `wood`) at 10–30 occurrences if failures don't vary each condition independently—which focal-set contrast is specifically designed to flag as "open/untested" rather than mislabel.

**Budget:** ~15 minutes total across 3 seeds and P19 subsamples (each run `< 3` minutes, `< 2 GB` GPU, `< 8 GB` RAM).

## 7. Result

## 8. Decision
