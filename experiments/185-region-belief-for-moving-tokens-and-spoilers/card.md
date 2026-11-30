---
id: "185"
title: region-level belief for moving tokens — learned spatial diffusion and live spoiler/drift planning
rung: 7
serves: [P2, P5, P10, P12, C4, C5]
status: done
verdict: pass
arch_version: cr1
date: 2026-11-29
---

# 185: region-level belief for moving tokens and live spoiler/drift planning

Roadmap steps 6 and 8 (belief over unseen conditions; spoiler/drift tests with the shape of GOAL P12), rung 7. Extends `cr1`'s open-set `(p, z, t)` memory from exact-cell persistence to **learned multi-radius spatial persistence**, so moving entities (creatures/hazards) diffuse over a neighborhood instead of vanishing—unlocking Card 184's untested Family 4 (spoilers and drift).

## 1. Question

Can a self-supervised multi-radius persistence head over `(p, z, t)` sightings learn—without class labels or Crafter rules—that static tokens stay at exact cell `p` while moving tokens remain within an expanding neighborhood of `p` before decaying to the base rate, and does using that region belief in `cr1`'s planner solve live spoiler-avoidance and drift-decay tasks (Family 4) without regressing on `cr1`'s Families 1–3? Rung 7; Roadmap steps 6 and 8. Serves P2, P5, P10, P12, C4 and C5.

## 2. What changes

One component: extends `cr1`'s **token belief memory** (`tools/card182/mem.py` + persistence head) with a **transient sighting buffer** and **multi-radius persistence head**, wired into `cr1`'s existing spoiler-discount hook in `tools/card184/agent.py`. Perception (Card 181), statements (Card 183), and `cr1`'s backward-forward planner + `184.1` revision are unchanged.

```
before (cr1)   cell memory M[p] (requires 2 agreeing looks) -> P(same at exact cell p | z, dt)
                 moving creature -> rarely written, or P(r=0) drops immediately -> forgotten (reverts to grass)
                 planner spoiler hook sees only static cell tokens -> cannot avoid remembered moving hazards

after  (185)   static cell memory M[p] (unchanged for static resources/structures)
               + transient sighting buffer B: logs clear sightings (p, z, t) that differ from M[p] or move step-to-step
               + multi-radius persistence head: P(exists match within radius r of p | z, dt) for r in {0, 2, 4}
                 trained self-supervised on re-observations where the radius-r disk is visible (no labels)
               -> planner's existing spoiler discount weights remembered hazard sightings by P(r<=R | z, dt)
```

- **Why a transient buffer alongside `M[p]`:** A cow, zombie, or skeleton moves on ~50% of steps, so `cr1`'s "two agreeing looks at cell `p`" rule often drops it—and even when written, writing a creature into `M[p]` overwrites the ground underneath. Logging brief/changing clear sightings into a bounded buffer `B` (e.g. last 256 sightings, evicted by age/decay) preserves `M[p]` for static terrain while remembering *where* a moving token was last seen.
- **Self-supervised spatial diffusion (no labels):** For each past sighting `(p, z, t)` when the agent later observes the neighborhood of `p` after $\Delta t$ steps (visibility-checked so out-of-view cells are not treated as absent), the target at radius $r \in \{0, 2, 4\}$ is `1` if any visible cell $q$ with $\|q - p\|_\infty \le r$ has $\|z_{\text{now}}(q) - z\| < \tau$, else `0`. A small MLP predicts $P(\text{present within } r \mid z, \Delta t)$ calibrated on held-out re-observations.
- **No Crafter rules in the brain:** The memory never labels "creatures" vs. "blocks"; static tokens naturally keep $P(r=0) \approx 1$, while moving tokens lose $P(r=0)$ quickly but retain elevated $P(r \le 4)$ for $\Delta t \approx 5\text{–}50$ before decaying to the base rate.

### As built (Claude, 2026-11-29; the card above is Gemini's draft, approved by the user)

| The draft | As built | Why |
|---|---|---|
| A buffer logs sightings that differ from `M[p]` or move from step to step | A sighting is the last look at a cell whose token the region head does not expect to stay (belief under 0.5 that it is on its cell 50 steps on). At most 256, oldest dropped first | A zombie first seen standing still on a cell never seen before neither differs from the memory nor moves, and was not logged. "A token that moves" is now what the head learned, not a rule |
| Nothing said about dropping a sighting | An earlier sighting is dropped once the view answers it: 0.6 of the 9 × 9 cells around it are in view, or a like token is in view within 4 cells | Without the second half a creature in view left a trail of old sightings (found in the first main run; section 7) |
| A target at radius r where "the disk is visible" | A target counts when 1.0, 0.8, 0.6 of the disk is in view for r = 0, 2, 4 | The view is 9 × 7, so the 9 × 9 disk of r = 4 is never whole |
| The spoiler hook weights sightings by P(r ≤ R) | The belief is spread over three rings (the cell, 1–2 away, 3–4 away) and the danger of a place is the share of each ring within 3 cells of it. cr1's rule is kept: the value of a place is multiplied by 1 − danger. No threshold was tuned | One number per place from three beliefs, with nothing fitted on the test |
| A skeleton as the hazard of family 4 | A zombie in a yard (section 4) | The spoiler query flags 93% of zombie tokens, 64% of arrows and 39% of skeletons; and skeletons stay (below), so "seen long ago, gone since" would contradict what the head learns about them |

Code: `tools/card185/region.py` (targets, head, data check), `tools/card184/agent.py` (`Mem.sightings`, `Agent.target`), `tools/card184/run.py` (families 5 and 6 are 4a and 4b), `tools/card181/record.py --revisit`.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Moving entities leave their exact pose `p` quickly but stay in a nearby neighborhood for a short $\Delta t$ | holds (sheep, mobs) | holds (cows, zombies, skeletons) | holds (moving sprites) | holds (people, moving obstacles) | general (spatial diffusion) |
| Distance $\|q - p\|$ is defined in the pose frame | 3D Euclidean | 2D Chebyshev/L2 | 2D grid | 3D odometry | general (GOAL C1) |
| Visibility check excludes unobserved cells when labelling radius-$r$ absences | frustum / raycast | 7x9 view window | full screen | camera frustum | adapter-only (CHARTER rule 9) |
| Spoiler query `q_spoil(z)` comes from Card 183's pain contrast | holds (damage signal) | holds (health drop) | holds | holds (collision/force) | existing `cr1` interface |

## 3. Dependencies

- `cr1` (`ARCHITECTURE.md`): frozen Card 181 encoders (`enc_b_s{0,1,2}.pt`), Card 182.1 cell memory, Card 183 statements + spoiler scorer `sp` (`statements_z_s*.pt`), and Card 184/184.1 planner (`tools/card184/agent.py`, which already includes the spoiler discount in `target()`).
- Card 181 dataset (`runs/181/train.npz`, `test.npz`) for fitting and evaluating multi-radius persistence offline before live play.

## 4. Data check

To be run before the gate on Card 181's 100 learning and 40 test episodes:
1. Count transient sightings and visibility-valid re-observations of moving creatures (`cow`, `zombie`, `skeleton`) vs. static kinds at radii $r \in \{0, 2, 4\}$ across gap bins (`1–5`, `6–20`, `21–50`, `51–150`, `>150`).
2. Measure the true empirical persistence curves $P(\text{same class within } r \mid \text{last class}, \Delta t)$ on the test episodes to confirm whether `r = 2` and `r = 4` retain strong signal at $\Delta t \in [6, 50]$ and decay by $\Delta t > 150$. (If visibility-valid creature returns at $r = 4$ are too few in `train.npz`—under 200 per bin—record a small supplementary set of wandering-mob episodes before running the gate.)
3. Pin the exact **Family 4 live benchmark** (two sub-tasks, 50 fresh seeds each, fixing Card 184's gate blockers):
   - **4a. Spoiler avoidance (recent sighting):** two equivalent resource clusters (e.g., two stands of 2–3 trees, or a multi-step craft/mine target requiring $\ge 3$ steps of exposure so a skeleton's arrow actually hits). One cluster is next to a penned/bounded skeleton (or hazard) shown during a brief scripted look, then out of view when control starts; the other cluster is safe. Goal: complete the multi-step collection without taking damage (or with higher survival/safe-completion rate).
   - **4b. Drift decay (fresh vs. stale sighting):** two equivalent resource sites, one nearer and one farther. A moving hazard was seen near the *near* site either recently ($\Delta t \le 15$, still likely there) or long ago ($\Delta t > 150$, wandered away/gone), with matched current views. A drift-aware agent avoids the near site when fresh and uses the near site when stale; a `no-drift` agent avoids the near site in both cases and misses the step budget when stale.

**Result of the data check** (`runs/185/check_s0.json`).

- **Supplementary recording, as the draft provides.** In the 124 learning episodes, zombie and skeleton sightings had 174 and 130 countable targets at r = 4 beyond 150 steps (the draft asks for 200). 60 more learning episodes and 24 test episodes were recorded with a script that leaves a place for 6 to 260 steps and walks back (`--revisit`). Learning now has 82,971 waking steps and 4.67 million pairs of a sighting and a later step; creature sightings at r = 4 have 23,982, 16,070, 2,711, 2,492 and 666 targets in the five delay bins. Skeletons alone still have 151 in the last bin.
- **Creatures leave their cell and stay in the region; the kinds differ.** Share of test sightings with the same class within r cells, by delay (1–5, 6–20, 21–50, 51–150, over 150 steps):

| | r = 0 | r = 4 |
|---|---|---|
| Cow | 0.36, 0.09, 0.03, 0.02, 0.01 | 0.91, 0.71, 0.63, 0.52, 0.21 |
| Zombie | 0.41, 0.27, 0.20, 0.09, 0.04 | 0.92, 0.70, 0.72, 0.44, 0.32 |
| Skeleton | 0.48, 0.26, 0.16, 0.11, 0.04 | 0.93, 0.88, 0.82, 0.87, 0.79 |
| Arrow | 0.04, 0.06, 0.02, 0.02, 0.02 | 0.71, 0.57, 0.52, 0.45, 0.53 |
| Tree, stone, coal, iron, table | 0.99, 0.97, 0.96, 0.93, 0.82 | 1.00, 1.00, 0.99, 1.00, 0.98 |

  Skeletons stay in their tunnels; cows and zombies drift off.
- **Targets by tokens run under the truth where the later look is dark:** a skeleton within 4 cells after 150 steps, 0.79 by class and 0.50 by tokens (card 182.1's open problem).
- **The spoiler query flags** 93% of zombie tokens, 64% of arrows, 39% of skeletons and no other class.
- **Family 4, pinned.** A grass field. Near the start, a yard of 5 × 5 cells inside a ring of water with one gate, three trees and a zombie in it; 19 cells the other way, three trees in the open. The script walks to see the far trees, then the yard with its first tree and the zombie, returns to the start and waits. The goal is three wood without being hurt.
  - **4a:** the wait is 4 to 12 steps, so the zombie was last seen 6 to 14 steps ago. Budget 35 steps (the far trees take 24).
  - **4b:** half the episodes as 4a; in the other half the zombie is removed out of view (as Crafter removes zombies by day) and the wait is 150 to 200 steps. Budget 21 steps there: the yard takes 18, the far trees 24.
  - Declared: the clock is held at day; food, drink and energy are held during the wait; Crafter's zombie walks straight at the player from 8 cells and cannot path around water, which is what keeps it in the yard.

## 5. Feasibility gate

- **Upper bound:** (1) Offline empirical $P(\text{class within } r \mid \text{last class}, \Delta t)$ on true IDs; (2) Live oracle planner using true region persistence on Family 4a and 4b.
- **Trivial baselines:** (1) Offline base rate per radius $r$; (2) Live `cr1` (exact-cell memory only, no region belief); (3) Live `no-drift` region memory (remembers past hazard sightings with $P = 1$ forever).
- **Go or no-go (15 episodes per sub-task, 1 seed, under 3 minutes):**
  1. Offline true-ID empirical persistence for creatures at $r = 4$ is at least **0.25 higher** at $\Delta t \le 20$ than at $\Delta t > 150$ (confirming Crafter has a real drift curve at region scale).
  2. Live Family 4a actually bites: spoiler-blind `cr1` takes damage or fails on **$\ge 50\%$** of episodes, while the oracle solves **$\ge 85\%$** safely.
  3. Live Family 4b separates drift from no-drift: oracle solves **$\ge 85\%$**, while `no-drift` fails the stale split on **$\ge 50\%$** of episodes.

**Result of the gate: go** (seed 0, 16 episodes a family; `runs/185/*_gate_s0.json`).

1. True class within 4 cells of a creature sighting: 0.84 up to 20 steps, 0.38 beyond 150. Difference 0.46 (bar 0.25).
2. **4a bites.** An agent with no spoiler check walks into the yard and is hurt in 16 of 16. cr1 fails 8 of 16 (bar: half). The oracle, which knows where the zombie is, 16 of 16.
3. **4b separates.** Oracle 16 of 16; the arm that believes a sighting for ever fails 8 of 8 where the zombie is gone.

Three things were set at the gate: the script shows both groups of trees (the first version showed neither and every arm wandered); the budget where the zombie is gone went from 25 to 21 steps (the far trees take 24, not 27); the oracle reads hazards from the true map, not from a memory with no head.

## 6. Success criteria and prediction

Three seeds of `cr1`'s learned stack (`enc_b_s{0,1,2}.pt`, `statements_z_s*.pt`), 50 fresh episodes per live task family, identical seeds across all arms, capped under CHARTER rule 5 (`MemoryMax=8G`, half GPU, each run under 10 minutes).

1. **Calibrated multi-radius belief without labels (P2, P5, P10):** on held-out test re-observations of moving creatures at $r = 4$ and $\Delta t \le 30$, the learned region head beats the base-rate baseline by at least **0.20 AUROC**, separates recent ($\Delta t \le 20$) from stale ($\Delta t > 150$) creature presence by at least **0.25** in mean predicted probability, and achieves **ECE $\le 0.06$**.
2. **Region belief and drift decide live plans — Family 4 (P12, P5, C4):** on Family 4a (spoiler avoidance), the region-belief agent achieves **$\ge 80\%$** safe completion, beating **`cr1` (exact-cell memory)** by at least **25 points**. On Family 4b (fresh vs. stale drift), it achieves **$\ge 80\%$** overall, beating **`no-drift` region memory** by at least **20 points**.
3. **No regression on `cr1` (C5, P17):** on Card 184/184.1's Families 1–3 (50 episodes each, 3 seeds), success stays within **3 points** of `cr1` (remembered table $\ge 97\%$, wood pickaxe $\ge 93\%$, stone pickaxe $\ge 97\%$, resource-tight $\ge 97\%$) and planning time stays under **20 ms/decision**.

Reported without a bar: transient buffer size and lookup cost (P17); whether moving-target retrieval (e.g., finding a remembered cow) also improves with region belief; per-creature ($r = 0, 2, 4$) persistence curves.

**Measures pinned by Claude before the main run.** Criterion 1 is scored against the true class (LESSONS: score against the simulator), on test sightings of cows, zombies and skeletons; the same against token targets is reported. A bar "beating X by N points" is read on the mean of the three seeds, and each seed is reported. Criterion 3 compares with card 184.1's runs on the same worlds. The value rule is cr1's, with no threshold.

**Prediction.** Criterion 1 should pass cleanly—moving creatures stay within 4 tiles for 10–30 steps far more often than they stay on 1 tile, and the self-supervised target needs no labels. Criterion 3 should pass easily since static `M[p]` is untouched. Criterion 2 is the real test: Card 183's spoiler query `q_spoil(z)` had a `30%` false-alarm rate on non-hurt steps (mostly when a zombie/arrow was near without hurting yet), so tuning the spoiler-discount threshold on validation (never test) will matter to avoid false avoidance of safe trees.

**Budget:** ~15 minutes total across data check, gate, 3 region-head seeds, and 3-seed live evaluation (each run `< 3` minutes, `< 2 GB` GPU, `< 8 GB` RAM).

## 7. Result

**Pass, 3 of 3, with two things to know first.** Criterion 3 failed its first run by one episode a seed and passed after one change to the mechanism. On 4a the margin over cr1 is 51 points on the mean and 10 in seed 2. `runs/185/`; every run under 25 s, 1.0 GB of RAM (the head's fit: 15 s, 7.0 GB of RAM, 5.6 GB of GPU).

**1. A calibrated belief at three radii, with no labels: pass.** Test sightings of creatures, r = 4, seeds 0, 1, 2:

| | Result | Bar |
|---|---|---|
| AUROC, delays up to 30 steps (a constant: 0.50) | 0.770, 0.765, 0.762 | 0.70 |
| Mean belief up to 20 steps minus beyond 150 | 0.62, 0.63, 0.58 | 0.25 |
| Calibration error | 0.048, 0.049, 0.051 | 0.06 |

- The head tells what stays from what moves by the token alone (seed 0). On its own cell beyond 150 steps it gives a cow 0.02, a zombie 0.04 and ground 0.92. Within 4 cells at 6 to 20 steps it gives a cow 0.71 and a zombie 0.68 (true rates 0.71 and 0.69).
- **It is 20 points low on creatures beyond 150 steps** (belief 0.19, 0.18, 0.22; true rate 0.38, 0.40, 0.40). Almost all of it is skeletons: belief 0.25 to 0.32, true rate 0.77 to 0.81. The head learns token targets, and a skeleton seen again in the dark does not match.
- Against token targets: AUROC 0.776, 0.773, 0.773; calibration error 0.023, 0.021, 0.017.

**2. The belief decides live plans: pass.** Safe completion (%), seeds 0, 1, 2, 50 episodes each:

| | Region belief | cr1 (exact cell) | Believed for ever | No spoiler check | Oracle |
|---|---|---|---|---|---|
| 4a: zombie seen 6–14 steps ago | **100, 98, 100** | 56, 0, 90 | 100, 100, 100 | 0, 0, 0 (hurt in all) | 100 |
| 4b: half recent, half long ago and gone | **100, 100, 100** | 80, 50, 92 | 50, 50, 50 | 50, 50, 50 | 100 |
| Danger believed at the yard's tree: recent, long ago | 0.45, 0.38, 0.46; 0.02, 0.01, 0.04 | 0.39, 0.29, 0.40; 0.01 | 1; 1 | | 1; 0 |

- **4a:** mean 99.3% against cr1's 48.7% (bar: 80%, and 25 points over cr1). By seed the margin is 44, 98 and 10 points.
- **4b:** 100% against 50% for the arm without drift, in every seed (bar: 80%, and 20 points).
- **Why cr1 is erratic.** With the far trees 20 steps away and the yard's 12, a place is avoided when its danger passes 0.40. cr1's belief that the zombie is still on its exact cell sits at 0.29 to 0.40, on either side of that. When cr1 does walk to the yard it turns back once the zombie is in view, forgets it once it is out of view, and turns again until the budget ends; it is never hurt.
- **The margin is thin for the region belief too:** 0.38 to 0.46 against 0.40. In seed 1 the agent sets off for the yard in 70% of episodes, turns when the zombie comes into view, and this time remembers it: 98% in 27 steps against 24.
- On 150 other worlds a seed (validation seeds): 4a 100, 98, 100 (cr1 60, 2, 98); 4b 100, 100, 100 (cr1 76, 50, 92).

**3. No loss on cr1's families: pass on the second run.**

| Success (%), seeds 0, 1, 2 | First run | After the change | cr1 (card 184.1) | Bar |
|---|---|---|---|---|
| Remembered table | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 | 97 |
| Wood pickaxe from a fresh start | 96, 96, 96 | 96, 96, 96 | 96, 96, 96 | 93 |
| Stone pickaxe from a fresh start | **96, 96, 96** | 100, 100, 100 | 100, 100, 100 | 97 |
| Two wood, a far tree | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 | 97 |

- **The first run lost one world in each seed.** A zombie reaches the agent at step 9. Each of its past positions was a sighting with high belief, so every tree near the agent looked dangerous in turn; the agent walked between trees for 40 steps and was killed. cr1 walks between trees for 15 steps in the same world and gets away.
- **The change:** a sighting is dropped when a like token is in view within 4 cells of it. This is the head's own target observed, and the newer look has its own sighting. It was made knowing the failing episode. On the validation worlds the changed agent makes a stone pickaxe in 100, 100, 100% (cr1 100), and families 4a and 4b are unchanged to the episode.
- Planning takes 0.15 ms a decision (cr1 0.11; bar 20). At most 3 sightings were held in a yard episode.

**Not done:** finding a remembered cow by its region (reported without a bar in the draft); a family with a skeleton and arrows.

**What this does not show.**
- **The yard is built for the test.** A free zombie in Crafter follows the player, so it is not the hazard of a place. In 4b the script removes it.
- **Avoiding a place is not dealing with a hazard that comes to the agent.** In the lost world both agents dither while being hit; no statement makes the agent flee or fight.
- **Danger is checked at the target, not on the way to it.**
- **The trade between danger and distance is cr1's product rule.** With the far trees at three times the distance, a danger of 0.45 would not turn the agent away. What being hurt costs is nowhere learned.
- **Creatures that stay are underestimated at long delays** (skeletons, above).
- Episodes are by day with the clock held; at night noise tokens would fill the 256 sightings.

## 8. Decision

**Keep.** Sightings with a learned belief at three radii join cr1's memory, and the spoiler check reads them. Whether this becomes a new version (cr2) is the user's decision; `arch_version` is unchanged.
