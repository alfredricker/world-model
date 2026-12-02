---
id: "187"
title: threat interruption and path-aware danger — fast System 1 survival interrupts System 2 plans and resumes once safe
rung: 7
serves: [P12, P21, P6, C4, C5]
status: done
verdict: fail
arch_version: cr2
date: 2026-11-29
---

# 187: threat interruption and path-aware danger

Roadmap step 8, rung 7 (serves **P12: Goals are re-weighed as the situation changes** and **P21: System 1 and System 2**). Closes the two behavioral gaps exposed by Card 185: `cr2` checks danger only at the *target* (not along the path) and has no reactive survival response when a hazard approaches it—causing it to dither between trees while being hit.

## 1. Question

Using only learned tokens, Card 183's pain-derived spoiler query, and Card 185's region belief (with no Crafter monster rules), can a fast System 1 threat-interruption reflex combined with path-aware hazard costs let the agent evade closing hazards, detour around hazards blocking its route, and resume its interrupted System 2 crafting goal once safe? Rung 7; serves P12, P21, P6, C4 and C5.

## 2. What changes

One component: **hazard-aware action selection** in `tools/card184/agent.py` (System 1 threat interruption before System 2 planning, plus hazard-weighted pathfinding). Perception (Card 181), cell + region memory (Cards 182.1, 185), statements (Card 183), and backward-forward chaining + revision (Cards 184, 184.1 / 186) are unchanged.

```
before (cr2 / Card 185)
  target() discounts candidate targets by 1 - danger(target)
  nav() takes shortest unweighted path (walks straight past hazards)
  no threat reflex: if a zombie reaches the agent, planner dithers between trees while taking damage

after (187)
  1. Hazard field D(c) in [0, 1] over cells from in-view spoiler tokens (q_spoil(z) >= 0)
     and Card 185's region-belief sightings (same ring projection, no monster labels).
  2. System 1 threat check (P21, < 1 ms):
     if D(agent_pos) >= theta_int (a hazard is closing in):
       interrupt System 2; take the local move that minimizes D(next_pos) (retreat to safety)
     resume System 2 once D(agent_pos) <= theta_res (hysteresis prevents dithering).
  3. Path-aware navigation (System 2):
     nav() minimizes steps + lambda_h * sum(D(c)) over walkable cells (Dijkstra instead of unweighted BFS),
     avoiding hazards along the route, not just at the target.
```

- **Why System 1 + System 2 (GOAL P21):** Evading an approaching zombie or skeleton requires an immediate local reflex every step, not re-running a multi-step crafting chain. Once the local hazard drops below `theta_res`, System 2 resumes the exact goal from its unchanged memory.
- **No Crafter rules in the brain:** Both `D(c)` and the interruption reflex read only the learned spoiler query `q_spoil(z)` (from Card 183's pain contrast) and Card 185's self-supervised region head. Hyperparameters (`theta_int`, `theta_res`, `lambda_h`) are fixed on validation worlds (never test) and reported.
- **Declared limit retained:** Local walkability for `nav()` still reads the true map (`cr1` declared prior); removing that belongs to a dedicated System 1 navigation card.

### As built (Claude, 2026-11-29; the card above and below is Gemini's draft, approved by the user)

| The draft | As built | Why |
|---|---|---|
| 5a is scored on completing the goal without dying | 5a is scored on completing the goal **with no health lost**. Completing alive is reported beside it. This is the card's one change of criterion, made at the data check | cr2 completes alive in 96% of validation worlds, so "25 points over cr2" could not be met by any agent. A zombie does 2 of 9 health a hit |
| Hazard field `D(c)` from flagged tokens | For a flagged token in view: how often health fell with the nearest flagged token at that distance in recorded play, relative to distance 1 (1, 0.63 to 0.70, 0.10, 0.02 to 0.06 at 1 to 4 cells; nothing beyond). For a sighting of card 185: the same, averaged over the cells where the token is believed to be | Learned from the declared pain signal, with no rule about zombies |
| System 1 takes the neighbouring cell with the least hazard | System 1 takes the first step of the cheapest way (steps plus `lambda_h` times hazard) to a cell where the hazard is at most `theta_res`, looked for within 10 steps. The draft's rule is the fall-back | With the draft's rule the agent waited in the nook beside a tree until the zombie closed it in: 64 to 84% on validation worlds against 72 to 94% |
| 5b: a path that passes a penned hazard | The only tree stands behind a zombie's yard (a water ring with two gates). Through the yard is 18 steps, round the water 24. The zombie can leave by a gate | In Crafter a zombie hits only from the next cell and can stand wherever the agent can, so no pen holds one beside a path |
| 5a: a zombie 5 to 7 cells away | An ordinary world from its start; a zombie is added in view on a cell 5 to 7 steps away from which it can walk to the agent. Goal: a wood pickaxe in 150 steps. Crafter's own rule removes zombies by day (4 in 10 every tenth step), which ends the chase after 17 to 25 steps on average | Nothing else about the world is changed |
| Oracle with true zombie positions | The learned agent with every zombie's true position, seen or not, added to its field | There is no region head on true classes |

Code: `tools/card187/field.py` (the kernel), `tools/card184/agent.py` (`field`, `retreat`, `path_h`), `tools/card184/run.py` (`--s1`, `--ti`, `--tr`, `--lam`, `--haz-truth`; families 10 and 11 are 5a and 5b).

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Learned spoiler query `q_spoil(z)` flags harmful tokens from a pain/damage signal | holds (health drop) | holds (health drop) | holds (failure/damage) | holds (collision/force) | existing `cr1` interface |
| Spatial hazard field `D(c)` from in-view + region-belief sightings | 3D pose neighborhood | 2D grid neighborhood | 2D screen neighborhood | 3D workspace costmap | general (`cr2` region belief) |
| Local retreat action reduces immediate hazard `D(pos)` | move away | 4-way move away | move away | retract / back off | general (System 1 reflex) |
| Local walkability map for `nav()` | raycast / navmesh | true map | grid | occupancy map | declared (`cr1`, future card) |

## 3. Dependencies

- `cr2` (Cards 181–185): frozen encoders (`enc_b_s{0,1,2}.pt`), spoiler scorer (`statements_z_s*.pt`), region head (`rhead_s*.pt`), and planner (`tools/card184/agent.py`).
- Independent of Card 186 (can run on `cr2` before or after Card 186).

## 4. Data check

Run before the gate on `cr2` (seed 0) to pin the hazard field and two new live families:
1. Measure `D(agent_pos)` on `cr2`'s existing fresh-start episodes (including Card 185's failing stone-pickaxe world where a zombie reached the agent at step 9) to confirm that `D(agent_pos)` spikes *before* the first hit and stays low during normal safe crafting (false-interrupt rate `< 1%`).
2. Pin two live evaluation families (50 fresh episodes each, plus separate validation seeds for setting `theta_int`, `theta_res`, `lambda_h`):
   - **5a. Chasing hazard & resume (P12's exact test):** A fresh crafting/collection world (e.g., collect 3 wood or craft wood pickaxe) where a free zombie spawns 5–7 cells away in view and pursues the agent (generalizing Card 185's failing world). Scored on: safe goal completion (`%` completing the goal without dying, and `%` completely unhurt), plus resume rate after an interruption.
   - **5b. Hazard on the path, safe target:** A layout with one resource target (safe itself, no hazard within 4 cells of the target) reachable via a short path (12–16 steps) that passes within 1–2 cells of a penned/visible or recently seen hazard, or a slightly longer safe detour (20–24 steps). Tests path-aware danger where target-only `cr2` walks straight into the hazard.

**Result of the data check** (`runs/187/field_*.json`; cr2 with the field logged, validation worlds).

- **The kernel.** With a flagged token one cell away health falls on 5.9 to 6.3% of steps; with none in view on 0.1%. 92 to 93% of all hurt steps have a flagged token within two cells (97% by true classes).
- **The hazard rises before the hit.** On 5a, at 28 of cr2's 32 first hits the hazard at the agent's cell was 0.63 or more on the step of the hit; at the other 4 it was 0.23 to 0.26 (a zombie three cells off, and the agent stepped toward it). On 5b, 39 of 39.
- **False alarms.** In families 1 to 3, on 2,652 steps with no zombie or arrow within four cells, the hazard was 0.5 or more on 3 (0.1%, bar 1%) and 0.1 or more on 48 (1.8%).
- **cr2 on the two families** (seed 0): 5a hurt in 64%, goal reached unhurt 36%, reached alive 96%. 5b hurt in 78%, through the yard in every episode.
- **Settings**, on validation worlds only. 18 settings on seed 0 gave 72 to 94% on 5a and 96 to 100% on 5b. Five tied at 190 points of 200; on seeds 1 and 2 two still tied, and the one with fewer steps was taken: **`theta_int` 0.5, `theta_res` 0.15, `lambda_h` 10**. In words: interrupt when a flagged token is within two cells, resume when none is within three, and a cell of full hazard costs ten steps of path.

## 5. Feasibility gate

- **Upper bound:** Oracle (true zombie positions for `D(c)`) with System 1 interruption + hazard-weighted Dijkstra.
- **Trivial baseline:** `cr2` (target-only danger, unweighted BFS, no threat interruption).
- **Go or no-go (16 episodes per family, seed 0, under 3 minutes):**
  1. On **5a (chasing hazard)**, `cr2` takes damage or dies on **$\ge 50\%$** of episodes, while the oracle with interruption completes safely on **$\ge 85\%$**.
  2. On **5b (path hazard)**, target-only `cr2` walks through the hazard and is hurt on **$\ge 70\%$** of episodes, while the oracle takes the detour and succeeds unhurt on **$\ge 85\%$**.

**Result of the gate: go** (seed 0, the first 16 test worlds of each family).

1. 5a: cr2 is hurt in 69% (bar 50%); the upper bound reaches the goal unhurt in 88% (bar 85%).
2. 5b: cr2 is hurt in 81% (bar 70%); the upper bound reaches the goal unhurt in 94% (bar 85%).

## 6. Success criteria and prediction

Three seeds (`enc_b_s{0,1,2}.pt`, `statements_z_s*.pt`, `rhead_s*.pt`), 50 fresh episodes per family, identical test seeds across arms, capped under CHARTER rule 5 (`MemoryMax=8G`, CPU-only, each run under 3 minutes).

1. **Threat interruption and resume (`P12`, `P21`):** On Family 5a (chasing hazard), the agent completes the goal without dying on **$\ge 85\%$** of episodes (mean across 3 seeds, and $\ge 80\%$ in every seed), beating `cr2` by at least **25 points**, and resumes its interrupted crafting goal after evading.
2. **Path-aware danger (`P12`, `C4`):** On Family 5b (hazard along the path, safe target), the agent takes the safe detour and completes unhurt on **$\ge 85\%$** of episodes in every seed, beating target-only `cr2` by at least **30 points**.
3. **No regression & fast System 1 (`C5`, `P17`, `P21`):** On all `cr2` families (Families 1–3, 4a, 4b), success stays within **3 points** of `cr2` (and stone pickaxe remains $\ge 97\%$), System 1 interruption runs in **$< 1\text{ ms}$**, and total planning stays under **20 ms/decision**.

Reported without a bar: completely unhurt rate on 5a; false-interrupt rate on safe families 1–3; whether Card 185's thin 4a margin (`0.38–0.46` vs `0.40`) widens cleanly when `D(c)` enters path cost.

**Prediction.** Criteria 2 and 3 should pass cleanly—hazard-weighted Dijkstra directly solves path hazards and adds negligible cost (`< 0.5 ms`). Criterion 1 is the real test: a free Crafter zombie moves at nearly the agent's speed and pursues relentlessly, so simple local retreat may keep the agent alive without letting it break aggro unless the retreat steers out of the zombie's 8-cell follow range (or uses terrain/water). The gate will verify whether pure retreat breaks aggro cleanly enough to resume crafting, or whether a combat/defend statement is also needed.

**Budget:** ~5 minutes total across data check, gate, and 3-seed evaluation (CPU-only, `< 1.5 GB` RAM).

## 7. Result

**Fail, 2 of 3: criterion 1 is 3 points under its level.** `runs/187/`; each run under 25 s on 8 workers, 1.0 GB of RAM, no GPU. Seeds 0, 1, 2 throughout; 50 test worlds a family, the same worlds for every seed and arm.

| | Result | Compared with | Bar |
|---|---|---|---|
| **1. 5a**, goal reached with no health lost | **84, 80, 82%** (mean 82) | cr2 32, 32, 32%; upper bound 86% | mean 85%, every seed 80%, 25 points over cr2 |
| goal reached after an interruption | 35 of 35, 37 of 38, 35 of 35 | | resumes |
| **2. 5b**, wood with no health lost | 98, 98, 96% | cr2 12, 12, 12%; upper bound 98% | 85% in every seed, 30 points over cr2 |
| **3. cr2's families** | table 100; wood pickaxe 96, 96, 100; stone pickaxe 100, 100, 96; two wood 100; 4a 100; 4b 100 | cr2: 100; 96; 96; 100; 100, 98, 100; 100 | within 3 points; stone pickaxe 97% |
| System 1 (field, test, retreat) | 0.08 to 0.14 ms a step; one step of 2.1 ms | | 1 ms |
| planning | 0.14 to 0.22 ms a decision | | 20 ms |

1. **Interruption and resuming: fail on the level.** The agent is 50 points over cr2, at or over 80% in each seed, and takes its goal up again after all but one interruption. The mean is 82% against 85%, and the upper bound itself is 86%.
   - **The misses are the mechanism's.** In the 8 episodes of seed 0 where it is hit (7 for the upper bound), the zombie follows two or three cells behind at nine tenths of the agent's speed and catches it when a tree or water costs a step. Retreat does not end a chase; in these worlds Crafter ends it by removing the zombie.
   - **By the draft's measure** (goal reached alive): 100, 98, 100% against cr2's 90%.
   - **Validation overstated it:** 94, 96, 96% on the validation worlds with the same settings.
2. **Danger on the path: pass.** The agent goes round the yard in every episode (cr2 goes through it in every episode) at 25.8 steps against 19.2.
3. **No loss, and fast: pass.** The stone pickaxe is at 96% in seed 2, which is cr2's own score in every seed; the 97% floor was written before Crafter was made repeatable (card 186).

**Reported without a bar.**

| Arm, unhurt completion by seed | 5a | 5b |
|---|---|---|
| Retreat and hazard-weighted paths (the agent) | 84, 80, 82% | 98, 98, 96% |
| Retreat to the least-hazard neighbour (the draft's rule) | 78, 80, 76% | 98, 98, 96% |
| Retreat only, paths by steps alone | 74, 80, 80% | 8, 8, 8% |
| Hazard-weighted paths only, no retreat | 62, 56, 64% | 98, 98, 98% |
| cr2 | 32% | 12% |

- **False interrupts** in families 1 to 3: 0.1, 0.1, 0.4% of steps are retreats with no zombie or arrow within four cells (data-check bar 1%). In ordinary worlds 3.6 to 6.9% of steps are retreats, from Crafter's own zombies, and an episode takes 39 to 40 steps against 34.5 to 36.4.
- **Cost:** 5a takes 36 to 38 steps against 22; walking takes 0.32 ms a step against 0.08.
- **The 4a margin** of card 185 was not re-measured: the choice of target is unchanged. Seed 1's one lost 4a world is won back.

**What this does not show.**
- **A way to end a chase.** The agent neither fights nor loses a pursuer. A learned statement says that striking a zombie in front leaves grass (reliability 0.30); nothing in the agent wants it.
- **Where a pursuer will be.** The field is of the present; a zombie's approach is not predicted.
- **Learned settings.** The two thresholds and the path weight are set by hand on validation worlds. What being hurt costs against a step is not learned.
- **Night, skeletons and arrows.** Every test episode is by day; the view is 9 by 7 cells, so a zombie four rows above is unseen.
- 5b is one built layout. Walking still reads the true map (declared, cr1).

## 8. Decision

**Keep.** A hazard field read from the pain signal, a retreat that interrupts the plan, and paths that pay for hazard take unhurt completion from 32 to 82% under a chasing zombie and from 12 to 97% where the short way crosses a zombie's yard, with no loss elsewhere and under 0.2 ms a step. The missed level is the ceiling of retreat alone (upper bound 86%): the next gain needs a way to end a chase. Whether this becomes a new version is the user's decision; `arch_version` is unchanged.
