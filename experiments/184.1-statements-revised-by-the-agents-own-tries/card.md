---
id: "184.1"
title: statements revised by the agent's own tries — a live failure with every stated condition met names a suspect slot, and the next try tests it
rung: 7
serves: [P14, P15, P12, P21]
status: done
verdict: pass
arch_version: og6
date: 2026-11-29
---

# 184.1: statements revised by the agent's own tries

Roadmap steps 5 and 8, rung 7. Revision of [card 184](../184-backward-chaining-over-token-memory/card.md), taken first of its three open problems at the user's request (2026-11-29, with a second review by Gemini that recommended it).

## 1. Question

Card 184's agent never made a stone pickaxe in two seeds of three, because card 183's statement for it named a proxy (the wood pickaxe) in place of stone and wood. When such a statement fires with every stated condition met and nothing changes, can the agent find the missing conditions from that surprise and its own next tries, with no rule of Crafter? Rung 7; serves P14 (surprise revises), P15 (informative tries), P12 and P21.

## 2. What changes

One component: what the agent does when a statement fails live. The planner, the memory and the statements it starts from are card 184's.

```
card 184   a statement fires twice with no change to the body -> set aside for 15 steps, wander
184.1      the same surprise -> suspect each body slot whose token now was never seen at the statement's
           recorded successes and that some statement can change into one that was
           -> take the suspect that most of the statement's unexplained recorded failures share
           -> add the condition "this slot shows a token seen at the successes"
           -> the planner now produces it and fires the statement again: that try is the test
```

- A statement carries, from its own recorded tries, each body slot's tokens at its successes and the failed tries its conditions do not explain (`tools/card184/support.py`).
- The added condition is a set of tokens, not a class or a count. Backward chaining treats it as any other condition.
- Revisions last one episode; every episode starts from card 183's statements. Only body slots are suspected.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| A statement keeps its recorded tries, successes and failures | holds | holds | holds | holds | general |
| A failed try can be repeated after changing one thing | holds | holds | holds unless a move is final | holds unless the failure breaks something | general, with that limit |
| The missing condition is a body token the agent can change by a statement it knows | tools, held items | holds | not always: may be a world state | gripper, tool | declared: world conditions are not revised here |
| Which token is which body slot | holds | holds | no body | joint and gripper readings | declared (card 183) |

## 3. Dependencies

- [Card 184](../184-backward-chaining-over-token-memory/card.md): the agent, families 1 to 3, and the arm it is compared with.
- [Card 183](../183-condition-statements-over-token-properties/card.md): the statements and the recorded tries.
- Cheng 1997 and cards 111–111.3 (LITERATURE): contrast in focal sets; what memory never varied is experiment's to find.

## 4. Data check

- **The surprise happens in every episode that needs it:** in seeds 0 and 1 all 25 stone-pickaxe episodes of card 184 end at a table, pressing the action.
- **The recorded tries already point at the missing conditions.** For seeds 0 and 1, `make_stone_pickaxe` has 48 recorded successes and 14 failed tries that its two conditions (a table near, a wood pickaxe held) do not explain. In 8 of the 14 the wood slot shows a token never seen at a success, in 7 the stone slot, in 4 the food slot. Card 183's learner had those tries and did not find the conditions: 14 failures are too few for its held-out fit.
- In seed 2 the statement is right and has no unexplained failure.

## 5. Feasibility gate

- **Upper bound:** the oracle (true classes and counts) with the body conditions of its stone-pickaxe statement deleted, so that it must find them.
- **Trivial baseline:** card 184's rule (set the statement aside).

Result, 16 episodes of family 2, seed 0: **go.** The damaged oracle makes a stone pickaxe in 0 of 8 episodes with card 184's rule and 8 of 8 with revision (64 steps a goal; 47 with the intact statement). The learned agent of seed 0: 0 of 8 before, 8 of 8 with revision; each episode adds two conditions, stone and wood.

## 6. Success criteria and prediction

Set before the three-seed run. 50 episodes a family, the seeds and families of card 184.

1. **Stone pickaxe from a fresh start: 85% or more in every seed** (oracle 100%; card 184: 0, 0, 100%).
2. **Nine in ten conditions added live are true requirements** of the statement they are added to, by Crafter's rules.
3. **No loss elsewhere:** families 1 and 3 and the wood pickaxe within 2 points of card 184's agent, and planning under 20 ms a decision.

Arm: the suspect chosen at random among those that qualify, to see what the ranking by recorded failures adds. Prediction: all three pass; the ranking adds little, because few slots qualify.

## 7. Result

**Pass: 3 of 3.** `tools/card184/run.py --arm full --revise contrast`, `runs/184/full_contrast_s*.json`. Each run 13 s on 8 workers, 1.0 GB of RAM, no GPU.

| Success (%), seeds 0, 1, 2 | Card 184 | **184.1** | Random suspect | Oracle |
|---|---|---|---|---|
| Stone pickaxe from a fresh start | 0, 0, 100 | **100, 100, 100** | 96, 96, 100 | 100 |
| steps when made | –, –, 47 | 54, 54, 47 | 55, 53, 47 | 47 |
| Wood pickaxe from a fresh start | 96, 96, 96 | 96, 96, 96 | 96, 96, 96 | 96 |
| 1. Remembered table | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 | 100 |
| 3. Two wood, a far tree | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 | 100 |
| Conditions added live that are true requirements | | 50 of 50, 50 of 50, none needed | 49 of 49, 49 of 49, none | |

1. **Stone pickaxe: pass.** 75 of 75 episodes. In seeds 0 and 1 every episode adds two conditions to the stone-pickaxe statement, "the stone slot shows a token seen at the successes" and the same for wood, and then mines, chops, walks back to its table and makes the tool. Finding them costs 7 steps a goal over the right statement (54 against 47).
2. **Added conditions: pass.** 100 of 100 are true requirements. Nothing is added in seed 2, where nothing fails.
3. **No loss elsewhere: pass.** Families 1 and 3 and the wood pickaxe are unchanged to the episode; planning takes 0.11 ms a decision.

**The ranking by recorded failures is not what does the work here.** With a random suspect the score is 96, 96, 100%: only stone and wood ever qualify, because a suspect must both lie outside the successes' tokens and be something a known statement can change. Food, the third slot the recorded failures name, has no statement that restores it in these episodes. The ranking is untested where many slots qualify.

What this does not do:
- **A condition that is too strict is never revised,** because it causes no surprise. Seed 2's `place_table` still asks for three wood (card 184), and backward-only still equals the full agent on family 3 there.
- **World conditions are not suspected:** card 183's missing "free ground in front" for the furnace would not be found.
- **Revisions are forgotten at the end of the episode.** Kept across episodes they would save the 7 steps; that needs a rule for when a live condition joins the stored statement.
- A condition added after a failure is necessary only as far as the tries show: wood is tested alone (a failure with stone and without wood, then a success with both); stone is not.

## 8. Decision

**Keep.** Revision by the agent's own tries replaces "set aside for 15 steps" in card 184's agent. With it the learned stack makes wood and stone pickaxes from a fresh start at the oracle's rate in every seed, which was the condition the reviews set for adopting a first Crafter version; adoption is the user's decision (CHARTER) and is not made here.
