---
id: "192"
title: unmodified Crafter benchmark — autonomous survival, multi-day crafting, and Crafter score with nothing held
rung: 7
serves: [P18, P12, P21, P2, P11, C4, C5]
status: done
verdict: fail
arch_version: cr4
date: 2026-11-29
---

# 192: unmodified Crafter benchmark

Roadmap step 8, rung 7 (serves **P18: Integrated competence** — *"Component successes eventually show up in autonomous play from ordinary starts (Crafter score)"*). Runs the complete `(p, z, t)` stack after Cards 190 (night-robust tokens) and 191 (delayed-effect `sleep` statements) on **completely unmodified Crafter**: day and night cycles, food, drink, energy, zombies, skeletons, and ordinary random starts, with nothing held or scripted.

## 1. Question

With night-robust perception (Card 190) and delayed-effect `sleep` statements (Card 191) integrated into `cr4` (forming `cr5`), can the agent survive and complete long-horizon goals in **completely unmodified Crafter**, and what autonomous **Crafter Score** (22 achievements, geometric mean) does it achieve when paired with a label-free frontier goal selector over its own learned statement graph? Rung 7; serves P18, P12, P21, P2, P11, C4 and C5.

## 2. What changes

No change to perception, memory, statements, revision, or System 1. Adds one lightweight evaluation/autonomy wrapper (`tools/card192/bench.py`):
- **Mode A (Goal-directed unmodified Crafter — Card 188's drafted 6a):** Standard `cr5` agent given a single goal (`stone pickaxe`), running 400 steps of **completely unmodified Crafter** (no daylight held, no vitals held, no despawn changed).
- **Mode B (Open-ended Crafter benchmark — P18):** Standard Crafter episodes from ordinary starts until death or 1,000 steps. Because `cr5` is goal-conditioned (C1/P12), a minimal **label-free frontier goal selector** chooses the next unachieved body-slot token reachable via the agent's learned statement graph (`producers_body()`, ordered by shortest chain depth / highest reliability, skipping goals whose chains fail repeatedly)—using zero Crafter achievement labels or rewards.

```
before (cr4)
  unmodified 400-step Crafter (Card 188 drafted 6a): 2, 2, 0% (dies at night or from empty energy)
  no open-ended Crafter benchmark score measured yet

after (192 / cr5)
  cr4 + night-robust tokens (190) + delayed-effect sleep (191)
  Mode A: 400-step unmodified Crafter, goal = stone pickaxe (same 50 test worlds as Card 188)
  Mode B: 100-episode unmodified Crafter benchmark (standard Crafter Score across 22 achievements)
          using frontier goal selection over cr5's learned statement graph (zero achievement labels)
```

- **Full transparency on declared priors (`C3`):** Benchmark tables explicitly state `cr5`'s declared priors (2D pose/facing, `asleep` flag, body-slot identity, pain signal, true-map local walkability) and that `cr5` uses **zero reward RL** (learned from reward-free play + online surprise revision).

### As built (Claude, 2026-11-29; the card above and below is Gemini's draft, approved by the user: "approve / run 190, 191, 192")

**There is no cr5.** Card 190 stopped at its gate, so this card's dependency ("cards 190 and 191 must both pass") is not met. It was run, as the user asked, on what exists: cr4 with card 191's sleep statement (`--cr4 --stm 191`), called "the agent" below. `arch_version` stays cr4.

| Draft | As built | Why |
|---|---|---|
| `tools/card192/bench.py`, a wrapper | mode A is family 17 and mode B family 22 of `tools/card184/run.py`; the selector is `plan_frontier` in `tools/card184/agent.py`; `tools/card192/score.py` reads the results | the selector calls the planner |
| The selector picks the next body-slot token not yet achieved | the goal is **the effect of one learned statement not yet brought about in this episode**, a change of a body slot or of the front cell | over body tokens alone, placing a table or stone and striking would never be goals |
| Ordered by chain depth and reliability | among the statements the planner has a way to now: the least (statements in the chain, plus 1 if the next move is a walk and 2 if it is a search) divided by the statement's reliability | one number for both |
| Goals whose chains fail repeatedly are skipped | a goal is kept until its effect is seen and dropped for the episode after 100 decisions without it | |
| Upper bound: cr5 with true-class tokens | `--arm oracle --cr4 --sleep-truth`: true classes and counts as tokens, statements learned on them, true zombie positions, true vital counts, a hand-written sleep statement | card 190's upper bound with sleep |
| Nothing held or scripted | nothing is held. One thing differs from stock Crafter: it picks the creature to remove from a set ordered by memory address, and the harness orders the set by position so that a run repeats (card 186). The rule is the same | |
| Standard Crafter score | the same formula on episodes capped at 1,000 steps, 100 an arm and seed. Published scores are over episodes of up to 10,000 steps during 1 million steps of training, so the comparison is loose | the draft's cap |
| cr4 as the baseline of mode B | cr4 with the same selector and no sleep statement | cr4 takes a goal from outside and has none of its own |

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Frontier goal selector picks unachieved reachable tokens from the learned statement graph | holds | holds | holds | holds | general (proto-P20) |
| Standard unmodified environment with no simulator holds | holds | holds | holds | holds | benchmark requirement (P18) |
| Declared priors (pose, `asleep`, body slots, pain, local walkability) | pose + raycast + health | declared (`cr1`) | screen + score/fail | odometry + occupancy + fault | declared (`cr1`–`cr5`) |

## 3. Dependencies

- **Cards 190 and 191** must both pass and be integrated into `cr5` before running Card 192.
- `cr4` (`tools/card184/agent.py`, `run.py`) as the baseline on the identical unmodified worlds.

## 4. Data check

Run before the gate (seed 0, 10 unmodified episodes):
1. Verify which Crafter tech-tree statements exist in `cr5`'s `statements_z_s*.pt` (wood, table, wood pickaxe, wood sword, stone, stone pickaxe, stone sword, coal, iron, furnace, iron pickaxe, iron sword, drink, eat cow, sleep) and which are reachable by the frontier goal selector.
2. Profile death causes in 400-step unmodified Crafter (`cr5` vs `cr4`) to confirm no unexpected failure mode (e.g. skeleton arrows in caves, lava, sleeping next to a zombie).

**Result of the data check.**

1. **Which achievements the agent's statements can reach: 13 of 22.** The statements (seed 0; named by the scorer only) are: eat a cow, drink, collect wood, collect stone, place stone, place a table, place a furnace, make a wood and a stone pickaxe, make a wood and a stone sword, sleep (card 191), four unnamed effects of "do" on the front cell (the largest overlaps defeating a zombie), and one unnamed effect of doing nothing on drink (reliability 0.05, an artefact).
   - **Nine achievements have no statement**, because recorded play barely holds them and the learner asks for 30 occurrences: coal 5, sapling 23, placing a plant 12, and none of iron, diamond, eating a plant, either iron tool, or defeating a skeleton.
   - **So the score has a ceiling of 14.3%**: 13 achievements unlocked in every episode and 9 never. The bar of criterion 2 is 15%.
2. **How the agent dies in 400 unmodified steps** is in the gate table below. No new failure mode: night, as card 190 found, and being hit while asleep.

## 5. Feasibility gate

- **Upper bound:** `cr5` with true-class oracle tokens on Mode A (16 episodes of unmodified 400-step Crafter).
- **Trivial baseline:** `cr4` (scored `2, 2, 0%` on unmodified 400-step Crafter) and random agent on Mode B (standard Crafter score `~1.6%`).
- **Go or no-go (seed 0, 16 episodes of Mode A + 20 episodes of Mode B, under 5 minutes):**
  1. On Mode A (unmodified 400-step Crafter, stone pickaxe), `cr4` scores `<= 10%` while `cr5` reaches **$\ge 60\%$**.
  2. On Mode B (unmodified open-ended Crafter), `cr5` runs cleanly to termination/1,000 steps with `< 20 ms/decision` and unlocks at least **6 distinct achievements** on average per episode.

**Result of the gate: no-go on both judged criteria; the main run was made as a measurement only.** Seed 0 (`runs/192/*_gate_s0.json`; each run under 30 s on 4 workers, 1.0 GB, no GPU).

| Arm | Mode A, 16 worlds: pickaxe made and alive at step 400 | Mean steps survived; deaths by creature, by empty vital; in the dark | Mode B, 20 episodes: Crafter score | Achievements an episode; steps survived |
|---|---|---|---|---|
| cr4 (with the selector in mode B) | 1 of 16 (6%) | 226; 9, 6; 10 | 7.9% | 9.0; 246 |
| The agent: cr4 with card 191's sleep | **0 of 16** | 203; 12, 4; 13 | **9.4%** | 9.2; 217 |
| Upper bound: true classes, zombie positions and counts, hand-written sleep | **1 of 16 (6%)** | 242; 10, 5; 13 | 10.8% | 9.1; 259 |

1. **Mode A cannot be passed.** cr4 is under the 10% the gate asks of the baseline, but the upper bound scores 6% where the gate asks 60% of the agent. Night kills it, as in card 190.
2. **Mode B runs cleanly and passes its gate condition:** every episode ends by death, planning takes 0.31 ms a decision (worst 3.6 ms; the bar is 20), and the agent unlocks 9.2 achievements an episode against the 6 asked.
- **Criterion 2 cannot be passed either.** It asks for a score of 15% and 350 steps survived; the ceiling of the statement list is 14.3%, and the upper bound scores 10.8% and survives 259 steps.
- The main run below is therefore a measurement of where the agent stands, not a test it could pass. No criterion was changed.

## 6. Success criteria and prediction

Three seeds (`cr5`, 3 encoder/statement/head seeds), capped under CHARTER rule 5 (`MemoryMax=8G`, CPU-only, each run under 10 minutes).

1. **Unmodified long-horizon goal & survival — Mode A (`P18`, `P12`, `C4`):** On Card 188's drafted 400-step **unmodified Crafter** family (50 test worlds, nothing held, goal = stone pickaxe), `cr5` makes the stone pickaxe and survives to step 400 on **$\ge 70\%$** of episodes across 3 seeds ($\ge 65\%$ in every seed), against `cr4`'s `2, 2, 0%`.
2. **Open-ended Crafter benchmark — Mode B (`P18`):** Across 100 ordinary unmodified Crafter episodes per seed (up to 1,000 steps each), `cr5` achieves a standard Crafter Score (geometric mean over 22 achievements) of **$\ge 15\%$**, beats `cr4` by at least **10 points**, and survives a mean of **$\ge 350$ steps** per episode—with full per-achievement breakdown and declared priors reported alongside published Crafter references (Random `1.6%`, PPO `4.6%`, Rainbow `4.3%`, DreamerV2 `10.0%`, DreamerV3 `14.5%`, Human `50.5%`).
3. **Retention & compute (`C5`, `P17`):** All `cr4` diagnostic families (1–3, 4a, 4b, 5a, 5b, 6b, 7a-long) stay within **3 points** of `cr4`, and planning stays under **20 ms/decision**.

Reported without a bar: full 22-achievement unlock table; death-cause breakdown (zombie, skeleton, hunger, thirst, energy, lava); mean steps to each tech tier; whether `cr5` is ready to begin the **Rung 8 Craftium portability test** or which remaining Crafter limit (e.g. skeletons/caves, true-map walkability, deeper tech tree) dominates deaths.

**Prediction.** Mode A should jump dramatically from `2%` to `70–85%` once night perception (190) and `sleep` (191) are in place. Mode B's Crafter Score depends on how far `cr5`'s learned statements reach up the tech tree (wood/stone tools + drink/eat/sleep/defeat-zombie already cover ~10–12 of the 22 achievements, which typically yields a Crafter Score around `12–20%`; reaching coal/iron/furnace pushes it higher). Either way, the per-achievement and death-cause tables will give an indisputable, unmodified benchmark before porting to Craftium.

**Budget:** ~15 minutes total across data check, gate, Mode A (3 × 50 eps), and Mode B (3 × 100 eps, CPU-only, `< 2 GB` RAM).

## 7. Result

**Fail, 1 of 3, as the gate said it would: the agent scores 11.2% on open-ended Crafter and does not survive its first night.** A measurement, not a test that could be passed (section 5). `runs/192/`; seeds 0, 1, 2; each run under 3 minutes on 4 workers, 1.0 GB, no GPU. The agent is cr4 with card 191's sleep statement; cr4 runs the same selector without it; the upper bound is run on seed 0.

| | The agent, by seed | Compared with | Bar |
|---|---|---|---|
| **1. Mode A:** 400 unmodified steps, stone pickaxe made and alive | **2, 0, 0%** | cr4 4, 2, 0%; upper bound 6% | 70%: **fail** |
| steps survived | 202, 197, 213 | cr4 222, 219, 213; upper bound 239 | |
| **2. Mode B:** Crafter score, 100 episodes of up to 1,000 steps | **9.9, 12.0, 11.8%** (mean 11.2) | cr4 with the selector 8.4, 10.4, 9.7% (mean 9.5); upper bound 11.4%; ceiling of the statement list 14.3% | 15%, and 10 points over cr4: **fail** |
| steps survived | 236, 217, 226 | cr4 248, 229, 222; upper bound 290 | 350: **fail** |
| achievements unlocked an episode | 9.7, 9.5, 10.0 of 22 | cr4 9.3, 9.9, 9.6; upper bound 9.6 | |
| **3. cr4's ten families** with the selector's code in place | every family as cr4 in every seed (card 191's run) | `runs/cr4/` | within 3 points: **pass** |
| planning in mode B | 0.33 ms a decision, worst 5.1 ms | | 20 ms |

Published scores, for scale only: random 1.6%, PPO 4.6%, Rainbow 4.3%, DreamerV2 10.0%, DreamerV3 14.5%, human 50.5%. They are over episodes of up to 10,000 steps during 1 million steps of reward-driven training; this agent has no reward, learned its statements from 78,000 recorded steps of a scripted player, and its episodes are capped at 1,000 steps.

**Share of episodes that unlock each achievement** (the agent; seeds 0, 1, 2).

| Achievement | % of episodes | | Achievement | % of episodes |
|---|---|---|---|---|
| collect wood | 100, 100, 100 | | defeat a zombie | 81, 60, 64 |
| place a table | 98, 96, 93 | | place stone | 70, 60, 87 |
| make a wood pickaxe | 95, 91, 92 | | make a stone sword | 46, 29, 69 |
| collect stone | 94, 90, 88 | | make a wood sword | 39, 29, 36 |
| wake up | 93, 92, 95 (cr4: 0) | | place a furnace | 0, 51, 0 |
| eat a cow | 91, 87, 85 | | collect a sapling | 0, 1, 41 |
| make a stone pickaxe | 84, 80, 60 | | defeat a skeleton | 0, 1, 0 |
| drink | 83, 83, 89 | | coal, iron, diamond, both iron tools, place and eat a plant | 0 |

**How it dies** (of 100 mode B episodes a seed; none reaches step 1,000).

| | The agent | cr4 with the selector | Upper bound (seed 0) |
|---|---|---|---|
| to a creature | 89, 91, 85 | 65, 84, 76 | 89 |
| to an empty vital | 11, 9, 15 | 34, 16, 24 | 10 |
| to lava | 0 | 1, 0, 0 | 0 |
| in the dark | 71, 77, 69 | 61, 72, 60 | 54 |
| asleep when the last hit came | 12, 12, 3 | 0 | 17 |
| alive at step 1,000 | 0 | 0 | 1 |

1. **Unmodified Crafter with a goal: fail.** The pickaxe is made in 96% of episodes, by step 60 on average, and the agent is dead by the darkest part of the first night. With perception, zombie positions and vital counts all true, 3 of 50 survive.
2. **Open-ended Crafter: fail on all three parts.**
   - **The selector works.** With no goal given the agent unlocks 9.7 achievements an episode in a life of about 225 steps, and 12 of the 13 its statements can reach are unlocked in at least 29% of episodes in every seed.
   - **Sleep adds 1.7 points to the score** (wake up: 93% of episodes against 0) **and costs steps.** The agent sleeps where it stands; in 3 to 12 of 100 episodes the hit that kills it comes while it is asleep, and in mode A it lives 20 steps fewer than cr4 in two seeds of three.
   - **Two things cap the score.** Nine achievements have no statement because recorded play holds under 30 of each, which caps the score at 14.3%. And a life that ends at the first night leaves the swords, which come last in the selector's order, unmade in 31 to 71% of episodes.
   - **Seeds differ in what they learned:** only seed 1's furnace statement works live, and only seed 2 has a statement that collects a sapling.
3. **Retention and speed: pass.** The selector acts only when no goal is given.

## 8. Decision

**Keep, as the standing measure, not as a version.** The card could not pass: it was written for an agent that survives the night and sleeps safely, and card 190 showed the first is not a matter of perception. What it leaves is useful and stays: mode B and the selector give the series its first number for integrated play, 11.2% against 9.5% without sleep and a ceiling of 14.3% for what recorded play taught. The same run names what stands between the agent and a higher score, in order: a night in the open kills it at about step 225 whatever it sees; it sleeps where it stands; and nine achievements were never recorded often enough to be learned. Rerun both modes when a later card changes any of the three. The ladder's rung 8 (Craftium) is not ready to start on this evidence.
