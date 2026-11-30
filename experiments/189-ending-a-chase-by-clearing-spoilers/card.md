---
id: "189"
title: ending a chase by clearing spoilers — choosing between retreat and a learned clearing action when a pursuer will not break off
rung: 7
serves: [P12, P21, P6, C4, C5]
status: draft
verdict:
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

## 5. Feasibility gate

- **Upper bound:** Oracle (true zombie position + optimal face-and-strike when `K_chase` triggers or cornered).
- **Trivial baseline:** Retreat-only `cr3` (Card 187).
- **Go or no-go (16 episodes per family, seed 0, under 3 minutes):**
  1. On **7a (persistent pursuer)**, retreat-only `cr3` completes the goal alive on **$\le 40\%$** of episodes (stuck retreating or killed), while the oracle with clearing completes alive on **$\ge 80\%$**.
  2. On **7b (Card 187's 5a)**, the oracle stays within 5 points of `cr3`'s unhurt score (`82%`) and $\ge 95\%$ alive.

Result of the gate, before the main run:

## 6. Success criteria and prediction

Three seeds (`enc_b_s{0,1,2}.pt`, `statements_z_s*.pt`, `rhead_s*.pt`), 50 fresh episodes per family, identical test worlds across arms, capped under CHARTER rule 5 (`MemoryMax=8G`, CPU-only, each run under 3 minutes).

1. **Ending a persistent chase (`P12`, `P21`, `C4`):** On Family **7a** (non-despawning pursuer), the agent completes the goal alive on **$\ge 80\%$** of episodes across 3 seeds ($\ge 75\%$ in every seed), beating retreat-only `cr3` by at least **30 points**, and resumes its interrupted crafting goal after clearing the pursuer.
2. **Preserving daytime evasion (`C5`):** On Family **7b** (Card 187's Family 5a), alive completion stays **$\ge 95\%$** and unhurt completion stays within **3 points** of (or above) `cr3` (`82%`) in every seed.
3. **No regression & fast System 1 (`C5`, `P17`):** On all other `cr3` families (1–3, 4a, 4b, 5b), success stays within **3 points** of `cr3`, System 1 stays under **1 ms/step**, and total planning stays under **20 ms/decision**.

Reported without a bar: mean health lost on 7a and 7b; whether crafting a wood sword first (when `S_clear` is low-reliability) is needed or if unarmed clearing suffices; clears per episode.

**Prediction.** Criterion 1 should pass cleanly—unarmed `do` kills a Crafter zombie in ~5 hits (taking 1–2 hits of 9 health in trade, leaving the agent alive to finish the wood pickaxe once the chase ends), whereas retreat-only `cr3` will run out of its 150-step budget fleeing. The main subtlety to check at the gate is turning to face an adjacent zombie without walking into it or missing when it steps sideways (using `S_clear`'s `front` condition via `nav(zombie_pos, "front")` handles facing automatically).

**Budget:** ~5 minutes total across data check, gate, and 3-seed evaluation (CPU-only, `< 1.5 GB` RAM).

## 7. Result

Appended after the run. One table; a verdict per criterion.

## 8. Decision

Exactly one: keep, revise or stop, with one paragraph of reasoning.
