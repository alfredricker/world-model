---
id: "182"
title: open-set (p, z, t) token memory with learned persistence and drift — belief over unseen world state without fixed slots or special flags
rung: 7
serves: [P2, P10, P5, C2]
status: done
verdict: fail
arch_version: og6
date: 2026-11-29
---

# 182: open-set (p, z, t) token memory with learned persistence and drift

Roadmap step 6 (belief over conditions), rung 7. Second card of the Crafter `(p, z, t)` series. Replaces fixed slots and stateless single-frame reading with an open-set, pose-anchored token memory and a learned persistence/drift model—with zero Crafter-specific code in the brain.

## 1. Question

Given unlabelled `(p, z, t)` world tokens from Card 181's perception (no fixed slots, no class labels, no special occlusion flags), can an open-set token memory with a self-supervised persistence/drift model predict what will be found when a world place returns to view—keeping static things (trees, tables, ores) with high confidence, decaying wandering mobs (cows, skeletons) over time, and carrying beliefs through nightfall? Rung 7; Roadmap step 6. Serves P2, P10, P5 and C2.

## 2. What changes

One component: adds the portable **token belief store** and its **learned persistence/drift head** on top of Card 181's frozen `(p, z, t)` encoder. No planner or actions yet.

```
before (og6)   single frame -> 12 fixed coordinates -> stateless reading (special flag for hidden cube)
after  (182)   stream of visible tokens {(p_i, z_i, t)}
                 -> open-set memory M keyed by world pose p (overwrite when p is in view & lit)
                 -> query at unseen (p, t_now): retrieve (z_last, dt = t_now - t_last)
                 -> learned persistence head: P(unchanged | z_last, dt) + prior distribution over z
                 -> calibrated belief over what is at p now
```

- **Open-set memory `M`:** stores the latest reliably observed `(p, z_last, t_last)` per visited world location `p` (bounded capacity with oldest/least-certain eviction for P17 scalability, reported). When `p` is visible (and above visibility/lighting confidence), `M[p]` updates to the new observation.
- **Self-supervised drift learning (no labels):** whenever a previously visited location `p` re-enters view after $\Delta t$ steps, the memory compares `z_new` against `z_last` in the encoder's own space (`same` if $\|z_{\text{new}} - z_{\text{last}}\| < \tau$, calibrated from consecutive unchanged steps). A small MLP learns $P(\text{still same} \mid z_{\text{last}}, \Delta t)$ directly from these re-observation pairs.
- **No special flags:** nightfall (low visibility confidence) simply pauses overwrites so the memory carries forward what was last seen by day.
- **Strictly portable brain:** the memory and drift head see only continuous `(p, z, t)` tuples—no tile IDs, no fixed slot count, no Crafter rules.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| World tokens carry a pose `p` in a consistent frame | holds (3D pose + depth) | holds (2D pose) | screen coords | 3D odometry | general (GOAL C1) |
| Persistence depends on `z` and elapsed time `dt` | holds (blocks vs sheep) | holds (trees/tables vs mobs) | holds | holds (fixtures vs moving objects) | general |
| Memory is keyed by discrete/binned location `p` | 3D voxel/spatial hash | 2D grid cell | cell | 3D spatial hash / k-NN | general spatial index |
| Unseen changes are independent across locations | mostly (except nightfall) | mostly | holds | mostly | declared first approximation; agent-caused changes update `M` directly when seen |

## 3. Dependencies

- [Card 181](../181-crafter-perception-and-belief-test-bed/card.md): frozen lighting-invariant encoder `z`, Crafter dataset (100 train / 40 test episodes), and exact belief upper bounds.
- Guo et al. 2017 (temperature scaling / ECE calibration, in LITERATURE) for P5 probability calibration.

## 4. Data check

Done 2026-11-29 on the learning episodes (`tools/card182/datacheck.py` and the first lines of `belief.py`).

| Check | Measured |
|---|---|
| A cell's token against the same cell one step earlier, class unchanged, by day | distance 0.004 (median); every one under the cut |
| The same at night, awake | 0.23 to 0.33 by the share of noise; asleep 0.36 |
| The same when the class changed | 0.89 |
| The cut for "same token" | the draft's cut, from step-to-step distances, lands at 0.25 and calls 33% of unchanged cells changed (they were last written by day and seen again at night). The cut between the two clusters of distance between two cells of one frame is **0.60** |
| "Same by tokens" against "same class" on re-observation pairs, one slot per cell | 83.1% balanced accuracy at 0.25; 97.1% at 0.60 (bar 90%) |
| The same with the memory as built (below) | **99.5%** on 204,301 pairs |

- **The tokens of a cell seen at night sit 0.2 to 0.5 from its day token**, far enough to break a distance test, near enough for a linear read-out (card 181). So what the memory writes at night decides its score.
- **Heavy night noise is not strange to the encoder:** tokens of cells that are mostly noise agree with each other from step to step and are no farther from familiar tokens than readable night cells, so neither "two looks agree" nor "unfamiliar token" rejects them. What does separate them, with no labels, is the pixels: a noisy cell's picture changes by 9 to 13 grey levels a step, a day cell's by 0.3.

**The memory as built** (one component, as the card says; settings chosen on learning episodes 85–99, ten short runs of 8 to 14 s):
- Per world cell, **two tokens**: the last *calm* look and the last look of any clarity. A look is written when two looks in a row agree (distance under 0.60). It is calm when the cell's picture changes by under 1.15 grey levels from the step before (the cut between the two clusters of log change; 60% of looks). A query reads the calm token, or the other where no calm look exists. Nothing is written while the agent is asleep (declared: it knows it is asleep, as it knows its pose).
- **The persistence head** sees the token and the steps since it was written, and is trained on the memory's own re-observations of calm tokens: is the new token within 0.60 of the old (no labels), and if not, what the new token is. The belief is the old token if "same" is likelier than not, else the predicted replacement.
- Tried and dropped on the held-out episodes: one slot (below); trusting only calm looks (cells first seen at dusk get no entry: 71 to 79% on static kinds after a dark interval); a learned table from clusters of boiling tokens to calm ones (13 of 113 clusters reliable); a frame-brightness gate (the cut follows terrain, not light).

## 5. Feasibility gate

- **Upper bound:** Card 181's oracle *carried-forward* belief on true visible state (per-kind empirical drift).
- **Trivial baseline:** (1) *Nothing remembered* (base rate); (2) *Naive last-seen* (always assumes `P(same) = 1.0`, no drift head).
- **Go or no-go (10 training episodes, 10 test episodes, 1 seed, under 2 minutes):**
  1. Self-supervised `same` target agrees with true persistence at $\ge 85\%$ balanced accuracy.
  2. Learned $P(\text{same} \mid z, \Delta t)$ separates static objects (`tree`, `table`, `stone`) from wandering mobs (`cow`, `skeleton`) at $\Delta t > 100$ by at least **0.30** in mean predicted probability, with zero class labels.

Result of the gate, before the main run (10 learning and 10 test episodes, seed 0, 7 s): **go.** (1) "Same by tokens" agrees with "same class" at 99.6% balanced accuracy (bar 85%). (2) Mean predicted "still the same" after more than 100 steps unseen: 0.94 for static kinds against 0.54 for creatures, 0.40 apart (bar 0.30), on only 11 creature returns.

## 6. Success criteria and prediction

Three seeds on Card 181's 100 train / 40 held-out test episodes, evaluated on all out-of-view returns (`20–50`, `50–150`, `>150` steps). Scoring readout maps believed `z` + persistence probability to class probabilities using Card 181's frozen linear probe (labels for scoring only).

1. **Matches oracle belief on static objects (P2, P10):** on static resources and structures (`tree`, `stone`, `coal`, `iron`, `table`), token memory beats *nothing remembered* by at least **25 points** and stays within **5 points** of Card 181's true-state *carried-forward* upper bound across all gap bins.
2. **Learns per-kind drift without labels (P2, P5):** on wandering mobs (`cow`, `zombie`, `skeleton`) out of view `>150` steps, the drift-weighted belief beats *naive last-seen* by at least **12 points** of balanced accuracy (and stays within **5 points** of the oracle carried-forward bound), without hurting `<50`-step returns by more than 3 points.
3. **Calibrated uncertainty (P5):** Expected Calibration Error (ECE) of predicted persistence probabilities $P(\text{still same} \mid z, \Delta t)$ on held-out returns is **$\le 0.06$** (against naive last-seen's miscalibration), and belief survives nightfall (returns after a dark interval stay within 5 points of daytime returns of the same $\Delta t$).

**Measures, as in card 181 (pinned before the main run).** Accuracy on "which class is at this cell now" at each of the bed's returns, grouped by the class last seen there (truth) and the steps out of view; the memory's belief is read by card 181's read-out, fitted on day tiles. "Nothing remembered" answers the commonest class. The upper bound is card 181's carried-forward arm. "After a dark interval" means the light was under 0.3 at some step while the cell was out of view.

Reported without a bar: memory size and lookup latency per step (P17); performance when a remembered static object was removed by the agent vs. unseen.

**Prediction.** All three criteria should pass if Card 181's `z` cleanly separates static things from mobs. The main risk is subtle drift errors on `cow`/`skeleton` when `z` has noise from partial occlusion or night transitions; keeping visibility gating clean prevents corrupting `M[p]` in the dark.

**Budget:** ~10 minutes total (3 seeds, each `< 2` minutes, `< 2 GB` GPU, `< 8 GB` RAM).

## 7. Result

**Fail: 1 of 3 criteria passes.** Three seeds (encoder seed and head seed together) on card 181's 40 test episodes; `tools/card182/belief.py`, `runs/182/belief_main_agree_two_s*.json`. Each run 14 s, peaks 6.4 GB of RAM and 3.7 GB of GPU memory, capped at 8 GB and half the GPU.

| Last seen as | Steps out of view | Returns | Nothing remembered | Naive last seen | **Memory** (seeds 0, 1, 2) | Card 181's bound |
|---|---|---|---|---|---|---|
| static kind | 20–50 | 1,650 | 0.0% | 98.1, 98.0, 98.2 | **98.1, 94.7, 98.2** | 100.0% |
| | 51–150 | 3,123 | 0.0% | 91.2, 89.8, 94.0 | **91.4, 85.6, 93.1** | 100.0% |
| | over 150 | 1,539 | 0.0% | 96.6, 96.6, 96.7 | **96.5, 96.3, 96.6** | 99.9% |
| creature | 1–2 | 65 | 33.8% | 50.8, 53.8, 53.8 | 46.2, 47.7, 46.2 | 52.3% |
| | 20–50 | 174 | 73.6% | 50.6, 50.6, 50.6 | 89.1, 89.7, 89.7 | 73.6% |
| | 51–150 | 199 | 56.8% | 55.8, 53.8, 52.8 | 77.4, 76.9, 76.9 | 59.8% |
| | over 150 | 114 | 71.9% | 48.2, 48.2, 49.1 | **96.5, 96.5, 96.5** | 71.9% |

1. **Static kinds within 5 points of the bound in every gap bin: fail.** Far above nothing remembered (bar 25 points) everywhere. Within 5 points over 150 steps (3.3 to 3.6 under) and, in two seeds of three, at 20–50. **At 51–150 steps the memory is 6.9, 14.4 and 8.6 points under**: that bin is where most returns cross a night.
2. **Creatures: pass.** Over 150 steps the memory scores 96.5% in every seed, 47 to 48 points above naive last seen (bar 12) and 24.6 points *above* card 181's bound. The bound knows only the class last seen and answers "grass". The memory wins in two ways (corrected after review, [card 182.1](../182.1-a-head-trained-on-both-tokens/card.md)): in half of these returns the stored token is not a creature at all, because a creature that does not stay for two looks is never written; in the rest the head overrules the creature's token (54% of returns) and answers the token it expects instead. There is no separate "ground" token to fall back to. At 20–50 steps it is 39 points above naive (the card's "under 50 steps" clause: not hurt). In the 1–2 step bin, which the card did not ask for, it is 5 to 8 points under naive on 65 returns.
3. **Calibration passes, nightfall fails.** Expected calibration error of "the class of the remembered token is still there" on returns of 20 steps or more: 0.023, 0.022, 0.024 (bar 0.06; always sure: 0.030). Static kinds after a dark interval against daylight only: at 20–50 steps 95.6, 71.4, 96.9% against 98.5%; at 51–150 steps **88.5, 80.1, 91.0% against 97.8%** (bar: within 5 points).

**Where the night loss comes from** (held-out learning episodes, seed 0: 177 wrong answers on 3,062 returns of static kinds after 20 steps or more). 89 are the right class misread, 36 are a token that went stale because the change was seen only in boiling looks (17 of them the script's own stone wall at dusk), and 52 have no entry. Of the 125 with a token, 118 were written under light below 0.5: dark stone is read as zombie, arrow or cow by the day read-out. **In daylight the memory is 1.5 to 2.2 points under the bound.** So the loss is card 181's tokens in the dark more than the memory's rule: seed 1, whose encoder read worst at night in card 181, is worst here. **Corrected after review:** this missed a fault of the head. After dark the memory scores *below* naive last seen (seed 1, 20–50 steps: 71.4% against 95.2%), because the head was trained on calm tokens only and overrules the dark tokens it is asked about. [Card 182.1](../182.1-a-head-trained-on-both-tokens/card.md) fixes that (up to 18 points on those tokens) and finds the rest of the loss is, as said here, tokens misread in the dark.

**One slot against two** (seed 0): "same by tokens" agrees with "same class" at 97.1% against 99.5%; static kinds at 51–150 steps 89.8% against 91.4%; calibration 0.035 against 0.023.

Reported without a bar: 624 cells held per episode on average (of 4,096); a lookup is an array read. No class label, slot count or rule of Crafter is in the memory or the head; what is declared is the pose, "asleep", and the two cuts (each a split between two clusters).

## 8. Decision

**Revise.** The memory's mechanism is kept as built (two tokens per cell, a head trained on its own re-observations): by day it is within 2.2 points of the bound, it is calibrated, and it forgets creatures correctly while keeping the ground under them. What fails is reading at night, and that is perception's: the revision is to card 181's encoder (tokens under light below 0.3, where the day read-out is 95% and creatures are read at half), after which this card's test is rerun unchanged. Whether to do that before card 183 is the user's call; card 183's events are mostly by day.
