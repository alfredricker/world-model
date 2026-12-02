---
id: "183"
title: learned if-X-then-Y condition statements over token properties — existential queries on (p, z, t) memory replacing fixed slots
rung: 4
serves: [P12, P3, P19, P6]
status: done
verdict: fail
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
- **Supplementary recording (the user's choice, 2026-11-29, after a review recommended it over scoring the condition "untested").** `runs/181/poke.npz` (24 learning episodes, 7,699 steps) and `poke_test.npz` (12 test episodes, 3,345 steps): the same script, but before it holds a wood pickaxe it walks to stone and presses `do` up to 8 times, and up to 4 times each on coal and on iron (`record.py --poke 8`). In the learning episodes that gives 269 tries on stone (75 successes, 194 failed), 96 failed tries on coal and 97 on iron. Cards 181 and 182 do not use these files.
- This install's rules differ from the published ones (card 181): a table costs 2 wood, a furnace 4 stone, and neither furnace nor iron tools need what the card's title examples assume. The truth the statements are scored against is `crafter/data.yaml` as installed.

## 5. Feasibility gate

- **Upper bound:** the same contrastive statement learner run on simulator ground-truth token IDs (as in archive card 111, which reached `0.97–1.0` precision/recall).
- **Trivial baseline:** action-only success rate (predicts effect from action alone, ignoring token conditions).
- **Go or no-go (on 3 core interactions: `collect_wood`, `make_wood_pickaxe`, `collect_stone`, 1 seed, under 2 minutes):**
  1. Upper bound on true IDs achieves $\ge 0.95$ precision and recall on the 3 core statements.
  2. On Card 181's label-free `z` tokens, the learned property queries `q(z)` retrieve the true required object class (`tree`, `table`, `stone`) at $\ge 0.85$ AUROC on held-out episodes, beating the action-only baseline by at least 20 points on predicting whether the action succeeds.

Result of the gate, before the main run (2026-11-29, seed 0, `tools/card183/learn.py`): **go.**

1. **Upper bound, true classes and counts as tokens:** on the three core statements all 5 conditions are found and all are right (precision 1.0, recall 1.0; bar 0.95): `collect_wood` needs a tree in front; `collect_stone` needs stone in front and a wood pickaxe; `make_wood_pickaxe` needs a table within one cell and wood.
2. **Label-free tokens:** the same 5 of 5. The property found for tree, stone and table retrieves that class among the tokens card 182's memory holds at 1.00 AUROC (bar 0.85), and the three statements predict success on the test tries at 1.00 balanced accuracy against 0.50 for the action alone (bar: 20 points above).

The learner's form was debugged with the test episodes in view (the upper-bound arm and seed 0): two earlier forms were dropped because they missed conditions that the true-token arm should find. No threshold was tuned on a test score.

## 6. Success criteria and prediction

**Pinned after the data check and the gate (the one change this card allows), before the three-seed run.**
- *An effect* is a set of token changes (a body slot's token, or the token of the cell in front) that one action makes at least five times as often as the other actions do, grouped when they happen together; it needs 30 occurrences. The scorer names an effect by the Crafter counter it overlaps (0.7 or more).
- *Declared, given to the learner:* the facing direction (part of the pose), which token is which body slot, "asleep", and for the spoiler a pain signal (the health count falling).
- *A condition is right* if, on the test tries of its action, it agrees at 0.9 balanced accuracy with one of Crafter's conditions for that interaction (read from the installed `data.yaml`, plus "a count stops at 9").
- *Recall is over conditions the data can show:* those for which at least 5 learning tries lack the condition while Crafter's others hold. A condition with no such tries cannot be found by contrast and must be left out, not guessed.
- *Criterion 3's core statements* are the seven with 100 or more successes (`collect_wood`, `collect_drink`, `collect_stone`, `place_stone`, `place_table`, `make_wood_pickaxe`, `make_wood_sword`); the effects themselves are found on all the data, and the tries are then cut down.

Three seeds on Card 181's 100 train / 40 held-out test episodes, evaluated across all Crafter interactions meeting the Section 4 count bar (at least 6 distinct skills/effects, including multi-condition crafting and at least 1 spoiler).

1. **Statement accuracy without fixed slots (P12, Rung 4):** learned statements recover the true required body conditions and nearby world-token properties at **$\ge 0.90$ precision and $\ge 0.90$ recall** against Crafter's rules on held-out episodes (compared against the true-ID upper bound).
2. **Role/property generalization (P3):** when evaluated on held-out test episodes with **new layouts and unseen object instances** (different positions, lighting, and surrounding terrain), the learned property queries `q(z)` predict action success/failure at **$\ge 90\%$ balanced accuracy** (at least 15 points above action-only baseline) and retrieve matching tokens from Card 182's `(p, z, t)` memory at $\ge 0.90$ AUROC.
3. **Few-shot learning curve (P19):** report accuracy and precision/recall at **10, 30, 100, and 300** distinct occurrences in training; at **30 occurrences**, core single- and two-condition statements already reach **$\ge 0.80$** F1.

Reported without a bar: discovered spoilers (mob damage conditions) and their false-alarm rate; statement extraction time and memory footprint (P17).

**Prediction.** Criteria 1 and 2 should pass on common interactions (`wood`, `table`, `wood_pickaxe`, `stone`, `coal`); the tightest risk is distinguishing two-condition recipes (e.g., `table` + `wood` vs. `table` + `stone` + `wood`) at 10–30 occurrences if failures don't vary each condition independently—which focal-set contrast is specifically designed to flag as "open/untested" rather than mislabel.

**Budget:** ~15 minutes total across 3 seeds and P19 subsamples (each run `< 3` minutes, `< 2 GB` GPU, `< 8 GB` RAM).

## 7. Result

**Fail: 1 of 3 criteria passes; the other two miss in one seed of three.** Three seeds (card 181's encoders, retrained without the simulator's daylight), learning on 124 episodes (78,022 steps), scored on 52 test episodes (28,345 steps); `runs/183/learn_z_full_s*.json`. Each run 150–165 s, peaks 5.9 GB of RAM and 4.2 GB of GPU memory, capped at 8 GB and half the GPU.

The learner finds 11 statements that match one of Crafter's interactions (the seven of section 4, and `collect_wood`, `collect_stone`, `collect_drink`, `eat_cow`).

| Measure | Seeds 0, 1, 2 | Upper bound (true tokens) | Bar |
|---|---|---|---|
| Conditions learned that are right (precision) | 19 of 20, 20 of 21, 20 of 21: **0.95, 0.95, 0.95** | 19 of 21: 0.90 | 0.90 |
| Crafter's conditions found, of 22 the data can show (recall) | 19, 20, 20: **0.86, 0.91, 0.91** | 19: 0.86 | 0.90 |
| Predicting success on test tries, balanced, mean over statements | **0.988, 0.996, 0.986** (lowest statement 0.90) | 0.996 | 0.90; action alone 0.50 |
| Retrieving the right class among the memory's tokens, AUROC | lowest **0.96, 0.98, 0.97** | | 0.90 |
| F1 on the seven core statements at 10 successes | 0.79, 0.80, 0.80 | | |
| at 30 successes | **0.95, 0.82, 0.63** | | 0.80 |
| at 100 successes | 0.96, 0.86, 0.91 | | |
| at 300 successes (five statements have that many) | 0.93, 1.00, 1.00 | | |

1. **Statement accuracy: fail, narrowly.** Precision passes in every seed; recall is under 0.90 in seed 0. The upper bound on true tokens does no better (0.90 and 0.86), so the limit is the learner on few tries, not the tokens. What is missed is the same in every arm: the stone tools (48 and 40 successes) and, in two seeds, the free ground in front of a furnace (77 successes).
2. **Generalisation to new layouts: pass.** Every statement predicts success on the test episodes at 0.90 or better, 40 points or more above the action alone, and every world property retrieves its class from card 182's memory at 0.96 AUROC or better.
3. **Few shots: fail in one seed.** At 30 successes the core statements reach F1 0.95, 0.82 and 0.63.

**The card's own example is found.** With the supplementary recording, `collect_stone` needs a stone-like token in front and a property of the wood-pickaxe slot's token, in every seed. Without it (seed 0), the statement is "stone in front" alone and the pickaxe is left out, as it should be: no try lacks it.

**A statement can predict well and still be wrong.** In seeds 0 and 1 `make_stone_pickaxe` is "a table within one cell, and a wood pickaxe held": on recorded tries that predicts success at 0.99, because whoever holds stone holds the pickaxe that mined it. No try in the data holds stone without the pickaxe, so contrast cannot separate the two. [Card 184](../184-backward-chaining-over-token-memory/card.md) shows the cost: an agent chaining on that statement never makes a stone pickaxe.

Reported without a bar:
- **Effects that match no interaction:** 5 or 6 a seed. Four or five are `do` changing the cell in front where a zombie is (hits that do not yet defeat it). One is spurious: waiting (`noop`) "makes" the drink count fall, because the script waits in its shelter at night, when drink is low.
- **Spoiler:** given a pain signal, the best query is "a token with property q within two cells". On the test episodes it holds on 93–95% of the 387 hurt steps and on 30% of the others; when it holds and the body is hurt, its best token is a zombie (255–267) or an arrow (90–108). A skeleton is named once: the arrow, not its source, is what is near.
- Learning takes about 60 s for all statements; a statement is one or two linear scorers.

## 8. Decision

**Keep.** The statement learner (effects from lifted token changes; conditions by contrast in focal sets, each a linear property of a token) goes to card 184 as built. Its limit is stated: with under about 50 successes, or where two conditions never vary apart in the data, it finds a proxy. The remedy is tries the script does not make, which is the learner's own experiments (P15), not a change to the contrast.
