---
id: "189"
title: ending a chase by clearing spoilers — choosing between retreat and a learned clearing action when a pursuer will not break off
rung: 7
serves: [P12, P21, P6, C4, C5]
status: done
verdict: fail
arch_version: cr3
date: 2026-11-29
---

# 189: ending a chase by clearing spoilers

Roadmap step 8, rung 7 (serves **P12: Goals are re-weighed** and **P21: System 1 and System 2**). Closes Card 187's main open limit: `cr3`'s System 1 can only *retreat* from a chasing zombie (`82%` unhurt, upper bound `86%`), and relies on Crafter's daytime despawn rule to end the chase. Uses Card 183's already-learned spoiler-clearing statement (`do` with a spoiler token in front) when retreat fails to break off a pursuer, with no hardcoded combat rules.

## 1. Question

When a pursuing hazard will not break off—so retreat alone loops until timeout or cornering—can the agent use its already-learned spoiler-clearing statement (any action whose `front` condition matches `q_spoil(z) >= 0` and whose effect removes the spoiler) to end the chase and resume its goal, beating retreat-only `cr3` without Crafter combat rules? Rung 7; serves P12, P21, P6, C4 and C5.

## 2. What changes

One component: **System 1 threat resolution (retreat vs. clear)** in `tools/card184/agent.py`. Perception (Card 181), memory (Cards 182.1, 185), statements (Card 183), persistent revision (Card 186), and hazard-weighted paths (Card 187) are unchanged.

```
before (cr3 / Card 187)
  if D(pos) >= theta_int:
    always retreat toward a cell with D <= theta_res
    -> never ends a chase if the pursuer does not despawn; cornered by trees/water -> hit or timeout

after (189)
  0. Startup (label-free): find clearing statements S_clear in Card 183's bank where
       front condition matches q_spoil(z) >= 0  AND  front_after has q_spoil(z) < 0
       (Card 183 already learned "do with zombie in front -> grass", reliability ~0.30).
  1. During System 1 threat interruption (D(pos) >= theta_int):
       default: retreat (Card 187)
       switch to CLEAR (execute S_clear: face adjacent spoiler and act) when:
         (a) retreat has persisted for >= K_chase steps without shaking the hazard, OR
         (b) no safe retreat cell improves hazard (cornered), OR
         (c) agent already holds a body token associated with higher clearing reliability (e.g. sword)
       once the spoiler token is gone and D(pos) <= theta_res: resume System 2.
```

- **No Crafter combat rules in the brain:** The agent never knows what a "zombie" or "attack" is. A clearing statement is identified purely by matching Card 183's learned `front` / `front_after` tokens against Card 183's learned spoiler query `q_spoil(z)`.
- **Why retreat-first, then clear:** Retreat is zero-damage when a hazard is static or easily bypassed (Card 187's 5b and daytime 5a). Switching to `S_clear` only when retreat is failing (`K_chase` steps or cornered) preserves `cr3`'s low-damage behavior on easy encounters while actually *ending* persistent chases.

### As built (Claude, 2026-11-29; the card above and below is Gemini's draft, approved by the user)

| The draft | As built | Why |
|---|---|---|
| 7a: the worlds of 5a with the added zombie never removed; a wood pickaxe in 150 steps | Judged on a longer family, **7a-long**: the same start, a stone pickaxe in 350 steps, full daylight held, food, drink and energy held, and no zombie removed or added. The drafted family is run and reported beside it. This is the card's one change of criterion, made at the gate | On the drafted family retreat alone finishes alive in 81% of the gate's worlds (bar: at most 40%): the agent makes its pickaxe between retreats, so "30 points over cr3" could not be met. On 7a-long retreat alone finishes 19% |
| Clearing statements are those whose front condition "matches" the spoiler query | A statement clears a spoiler when at least half of the recorded-play tokens its front condition accepts are flagged by the spoiler query, and the token it leaves in front is not flagged. Of those that pass, the most reliable is used. System 1 fires it on its front condition alone | The front condition is a classifier over tokens, so "matches" needs tokens to be counted on. The statement's other conditions (one a seed, each different) are not checked |
| Switch from retreat to clearing after `K_chase` steps of retreat, when cornered, or when a sword is held | Three triggers: `K_chase` of the last `2 K_chase` steps were retreat; no step lowers the hazard; **the agent was just hurt while in retreat**. Holding a sword is not a trigger | A zombie hits the moment it is beside the agent and then waits five steps. Once hurt, the retreat has failed and the next five steps are the cheapest in which to strike. A sword condition would need the statement's reliability by body token, which is not built |
| Face the adjacent spoiler and act | The nearest token in view that is flagged and that the front condition accepts: beside the agent, turn to it and fire the statement; further off, walk to the cell in front of it. With no way to it the retreat goes on. A token already in front is struck until it is gone | Waiting for a zombie that could not reach the agent held it for 270 steps in one gate world |
| Oracle with true zombie positions and optimal strikes | The learned agent with every zombie's true position in its hazard field and as its strike target | As in card 187 |

Code: `tools/card189/datacheck.py` (the filter), `tools/card184/agent.py` (`strike`, and the choice in `act`), `tools/card184/run.py` (`--clear approach|wait`, `--kc`, `--pain`, `--clear-truth`; families 12, 13 and 10 are 7a as drafted, 7a-long and 7b). cr3 is `--cr3`.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Learned spoiler query `q_spoil(z)` flags harmful tokens | holds | holds | holds | holds | existing `cr1` interface |
| Some learned statement removes a spoiler token in front (`q_spoil >= 0` -> `< 0`) | hit / block mob | strike zombie/skeleton | clear hazard | push / remove obstacle | general (Card 183 statements) |
| Retreat-duration counter `K_chase` detects an unshakeable pursuer | holds | holds | holds | holds | general (time-in-interruption) |
| Local walkability map for `nav()` / retreat | raycast / navmesh | true map | grid | occupancy map | declared (`cr1`) |

## 3. Dependencies

- `cr3` (Cards 181–187): frozen encoders (`enc_b_s{0,1,2}.pt`), statements (`statements_z_s*.pt`), region head (`rhead_s*.pt`), and System 1 retreat + hazard-weighted paths (`tools/card184/agent.py`).
- Independent of Card 188 (can run before or after Card 188).

## 4. Data check

Run before the gate on Card 183's statements (`statements_z_s*.pt`) and `cr3` (seed 0):
1. **Verify `S_clear` across all 3 seeds:** Confirm that the label-free filter (`q_spoil(front_before) >= 0` and `q_spoil(front_after) < 0`) selects the zombie-clearing `do` statement in every seed (and no spurious statement), and report its recorded reliability and hit count to kill a zombie (unarmed vs. wood/stone sword).
2. **Pin two live evaluation families** (50 fresh episodes each, 3 seeds; separate validation worlds for setting `K_chase`):
   - **7a. Persistent pursuer (does not despawn):** Same fresh-start wood-pickaxe setup as Card 187's Family 5a (zombie spawned 5–7 cells away in view, 150-step budget), except Crafter's daytime despawn is disabled for the spawned pursuer (or the episode runs at dusk/night) so retreat alone *cannot* end the chase. Scored on: goal completion alive (`%`) and whether the pursuer was cleared.
   - **7b. Card 187's Family 5a (daytime chasing zombie):** Exact same 50 test worlds as Card 187 to verify that adding clearing when cornered/persistent does not hurt daytime unhurt or alive completion.

**Result of the data check** (`runs/189/datacheck.json`; a third of the recorded steps, 3.9 million tokens a seed).

- **The filter picks the same statement in every seed:** `do` with a token in front that the spoiler query flags, leaving an unflagged token. Reliability 0.37, 0.33, 0.32 over 384, 359, 383 recorded tries; 88, 66, 67% of the tokens its front condition accepts are flagged. By true class (scoring only) those tokens are zombies, with grass tiles seen in the dark making up the rest.
- **Spurious statements:** in seed 1 two more pass (reliability 0.13 and 0.20, 43 and 41 tries); taking the most reliable drops them. Seeds 0 and 2 pass one statement each.
- **Strikes to remove a zombie** were not measured by sword held. Crafter's rule is 5 unarmed, 3 with a wood sword, 2 with a stone sword; the recorded reliability of about one in three fits a script that often held a sword.
- **The retreat limit `K_chase`**, on validation worlds only, three seeds, with the learned agent:

| `K_chase` | 7a-long, goal reached alive | 7b, goal reached unhurt |
|---|---|---|
| 12 | 80, 80, 84% | 80, 84, 80% |
| 20 | 74, 74, 68% | 88, 90, 90% |
| **30** | 72, 72, 70% | 92, 96, 94% |
| no limit (cornered or hurt only) | 66, 66, 68% | 94, 96, 96% |
| cr3 | | 94, 96, 96% |

  The rule, fixed before the test worlds were run: the highest 7a-long score among limits that keep 7b within 3 points of cr3 in every seed. That is **30**. No limit meets both of the card's levels on validation: a short one ends more chases and costs unhurt daytime runs.

## 5. Feasibility gate

- **Upper bound:** Oracle (true zombie position + optimal face-and-strike when `K_chase` triggers or cornered).
- **Trivial baseline:** Retreat-only `cr3` (Card 187).
- **Go or no-go (16 episodes per family, seed 0, under 3 minutes):**
  1. On **7a (persistent pursuer)**, retreat-only `cr3` completes the goal alive on **$\le 40\%$** of episodes (stuck retreating or killed), while the oracle with clearing completes alive on **$\ge 80\%$**.
  2. On **7b (Card 187's 5a)**, the oracle stays within 5 points of `cr3`'s unhurt score (`82%`) and $\ge 95\%$ alive.

**Result of the gate: no-go on 7a as drafted, go on 7a-long** (seed 0, the first 16 test worlds of each family).

1. 7a as drafted: retreat-only cr3 completes alive in 81% (bar: at most 40%). **Fails.** The premise that retreat runs out the 150 steps is false; the agent makes a wood pickaxe in 44 steps while chased.
2. 7a-long: retreat-only cr3 completes alive in 19% (3 of 16); the upper bound in 88% (14 of 16) with a retreat limit of 20. **Passes.**
3. 7b: the upper bound is unhurt in 88%, the same as cr3 on these 16 worlds, and alive in 100%. **Passes.**

The gate's 16 worlds flattered both sides: on the 50 test worlds cr3 scores 38 to 58% on 7a-long and the upper bound 64 to 74% (section 7).

## 6. Success criteria and prediction

Three seeds (`enc_b_s{0,1,2}.pt`, `statements_z_s*.pt`, `rhead_s*.pt`), 50 fresh episodes per family, identical test worlds across arms, capped under CHARTER rule 5 (`MemoryMax=8G`, CPU-only, each run under 3 minutes).

1. **Ending a persistent chase (`P12`, `P21`, `C4`):** On Family **7a** (non-despawning pursuer), the agent completes the goal alive on **$\ge 80\%$** of episodes across 3 seeds ($\ge 75\%$ in every seed), beating retreat-only `cr3` by at least **30 points**, and resumes its interrupted crafting goal after clearing the pursuer.
2. **Preserving daytime evasion (`C5`):** On Family **7b** (Card 187's Family 5a), alive completion stays **$\ge 95\%$** and unhurt completion stays within **3 points** of (or above) `cr3` (`82%`) in every seed.
3. **No regression & fast System 1 (`C5`, `P17`):** On all other `cr3` families (1–3, 4a, 4b, 5b), success stays within **3 points** of `cr3`, System 1 stays under **1 ms/step**, and total planning stays under **20 ms/decision**.

Reported without a bar: mean health lost on 7a and 7b; whether crafting a wood sword first (when `S_clear` is low-reliability) is needed or if unarmed clearing suffices; clears per episode.

**Prediction.** Criterion 1 should pass cleanly—unarmed `do` kills a Crafter zombie in ~5 hits (taking 1–2 hits of 9 health in trade, leaving the agent alive to finish the wood pickaxe once the chase ends), whereas retreat-only `cr3` will run out of its 150-step budget fleeing. The main subtlety to check at the gate is turning to face an adjacent zombie without walking into it or missing when it steps sideways (using `S_clear`'s `front` condition via `nav(zombie_pos, "front")` handles facing automatically).

**Budget:** ~5 minutes total across data check, gate, and 3-seed evaluation (CPU-only, `< 1.5 GB` RAM).

## 7. Result

**Fail, 2 of 3: criterion 1 is 13 points under its level, and the level is above the upper bound.** `runs/189/`; each run under 90 s on 8 workers, 1.0 GB of RAM, no GPU. Seeds 0, 1, 2; 50 test worlds a family, the same worlds for every seed and arm. cr3 is the version adopted today (cards 186 and 187 together); its own numbers on every family are in `runs/cr3/`.

| | Result | Compared with | Bar |
|---|---|---|---|
| **1. 7a-long**, stone pickaxe made alive | **60, 70, 70%** (mean 66.7) | cr3 38, 48, 58% (mean 48.0); upper bound 64, 70, 74% (mean 69.3) | mean 80%, every seed 75%, 30 points over cr3 |
| goal reached in episodes that cleared | 55, 67, 63% of 40, 42, 41 episodes | | resumes |
| 7a as drafted, wood pickaxe made alive | 96, 94, 96% | cr3 84, 92, 90%; upper bound 98, 96, 96% | reported |
| **2. 7b**, goal reached alive | 100, 98, 100% | cr3 100, 98, 100% | 95% |
| 7b, goal reached unhurt | 84, 78, 80% | cr3 84, 80, 82% | within 3 points in every seed |
| **3. cr3's other families** | table 100; wood pickaxe 96, 96, 100; stone pickaxe 92, 96, 96; two wood 100; 4a 100; 4b 100; 5b 98, 98, 96 | cr3: the same in every cell | within 3 points |
| System 1 (field, test, retreat or strike) | 0.15 ms a step, 0.25 in the zombie families; worst step 9.6 ms | | 1 ms |
| planning | 0.27 to 0.39 ms a decision | | 20 ms |

1. **Ending a persistent chase: fail on the level.** Striking back takes alive completion from 48 to 67%, 19 points over retreat alone, and the agent is within 3 points of the same agent given every zombie's true position. The level of 80% is above that upper bound.
   - **What it does:** the pursuer is cleared in 70, 70, 56% of episodes; steps in retreat fall from 69–83 to 21–26 an episode, and the episode from 127–150 steps to 80–88.
   - **Why a third still die:** in Crafter a zombie hits for 2 of 9 health the moment it is beside the agent, so every zombie cleared costs at least one hit, and five unarmed strikes take as long as its wait before the next. These worlds hold several zombies and none is removed. The agents that died in seed 0 had cleared 0 to 3; health comes back at 1 in 26 steps.
2. **Daytime evasion kept: pass.** With the limit at 30 the agent clears in 6 to 10 of 50 daytime episodes, and unhurt completion is 0 to 2 points under cr3.
3. **No loss, and fast: pass.** No episode of the other families ever clears, so they are cr3's to the episode.

**Reported without a bar.**

| Arm, by seed | 7a-long, made alive | 7b, unhurt |
|---|---|---|
| Retreat, then clear (limit 30; the agent) | 60, 70, 70% | 84, 78, 80% |
| Limit 12 | 60, 64, 78% | 60, 56, 58% |
| No "just hurt" trigger | 52, 50, 56% | 84, 78, 80% |
| Turn and wait instead of walking up | 62, 74, 72% | 84, 78, 80% |
| Retreat only (cr3) | 38, 48, 58% | 84, 80, 82% |

- **The "just hurt" trigger is worth 14 points** on 7a-long and costs nothing by day, since it fires only in episodes already hurt.
- **A shorter limit does not help on the test worlds** (67.3% at 12 against 66.7% at 30) and costs 22 points of unhurt daytime runs. Validation had put it 10 points ahead.
- **Health at the end** of a 7a-long episode: 3.9 to 4.7 of 9 against cr3's 3.7 to 4.6. Deaths: 40, 30, 28% against 54, 50, 36%.
- **A sword first** was not built: nothing makes the agent want one.

**What this does not show.**
- **A fight without a cost.** Each cleared zombie costs health; with several pursuers the agent runs out. Whether a sword, or striking only while health is high, would change that is untested.
- **A learned choice between retreat and clearing.** The limit of 30 is set by hand on validation worlds, and validation overstated the gain of a short limit.
- **Night, skeletons and arrows.** 7a-long holds full daylight; no test episode is in the dark.
- **Reliability by body token.** The statement's reliability is one number; that a sword raises it is not represented.
- The statement's own extra conditions are ignored by System 1. Walking still reads the true map (declared, cr1).

## 8. Decision

**Keep.** A learned statement that removes a flagged token in front, found with no class or combat rule, lets System 1 end chases that retreat cannot: 67% against 48% where no zombie is ever removed, 95% against 89% on the drafted family, with daytime evasion and every other family unchanged and System 1 under 0.3 ms a step. It misses its level because the level is above what true zombie positions reach (69%): in Crafter each zombie cleared costs health, so the next gain is in what a fight costs (a sword, or health as a condition), not in where the zombie is. The code is behind `--clear approach --pain --kc 30`. Whether this becomes a new version is the user's decision; `arch_version` is unchanged.
