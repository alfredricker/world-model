---
id: "182"
title: open-set (p, z, t) token memory with learned persistence and drift — belief over unseen world state without fixed slots or special flags
rung: 7
serves: [P2, P10, P5, C2]
status: draft
verdict:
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

Taken directly from Card 181's test bed: counts of re-observation pairs `(z_last, dt, same_or_changed)` across static objects, dug/collected objects, and wandering mobs in the 100 training episodes and 40 test episodes. Verify that the self-supervised `same` threshold $\tau$ agrees with true class persistence at $\ge 90\%$ balanced accuracy on training episodes before fitting the drift head.

## 5. Feasibility gate

- **Upper bound:** Card 181's oracle *carried-forward* belief on true visible state (per-kind empirical drift).
- **Trivial baseline:** (1) *Nothing remembered* (base rate); (2) *Naive last-seen* (always assumes `P(same) = 1.0`, no drift head).
- **Go or no-go (10 training episodes, 10 test episodes, 1 seed, under 2 minutes):**
  1. Self-supervised `same` target agrees with true persistence at $\ge 85\%$ balanced accuracy.
  2. Learned $P(\text{same} \mid z, \Delta t)$ separates static objects (`tree`, `table`, `stone`) from wandering mobs (`cow`, `skeleton`) at $\Delta t > 100$ by at least **0.30** in mean predicted probability, with zero class labels.

Result of the gate, before the main run:

## 6. Success criteria and prediction

Three seeds on Card 181's 100 train / 40 held-out test episodes, evaluated on all out-of-view returns (`20–50`, `50–150`, `>150` steps). Scoring readout maps believed `z` + persistence probability to class probabilities using Card 181's frozen linear probe (labels for scoring only).

1. **Matches oracle belief on static objects (P2, P10):** on static resources and structures (`tree`, `stone`, `coal`, `iron`, `table`), token memory beats *nothing remembered* by at least **25 points** and stays within **5 points** of Card 181's true-state *carried-forward* upper bound across all gap bins.
2. **Learns per-kind drift without labels (P2, P5):** on wandering mobs (`cow`, `zombie`, `skeleton`) out of view `>150` steps, the drift-weighted belief beats *naive last-seen* by at least **12 points** of balanced accuracy (and stays within **5 points** of the oracle carried-forward bound), without hurting `<50`-step returns by more than 3 points.
3. **Calibrated uncertainty (P5):** Expected Calibration Error (ECE) of predicted persistence probabilities $P(\text{still same} \mid z, \Delta t)$ on held-out returns is **$\le 0.06$** (against naive last-seen's miscalibration), and belief survives nightfall (returns after a dark interval stay within 5 points of daytime returns of the same $\Delta t$).

Reported without a bar: memory size and lookup latency per step (P17); performance when a remembered static object was removed by the agent vs. unseen.

**Prediction.** All three criteria should pass if Card 181's `z` cleanly separates static things from mobs. The main risk is subtle drift errors on `cow`/`skeleton` when `z` has noise from partial occlusion or night transitions; keeping visibility gating clean prevents corrupting `M[p]` in the dark.

**Budget:** ~10 minutes total (3 seeds, each `< 2` minutes, `< 2 GB` GPU, `< 8 GB` RAM).

## 7. Result

## 8. Decision
