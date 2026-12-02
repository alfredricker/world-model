---
id: "205"
title: live rule revision and few-shot adaptation via A27 recall + neural prior
rung: 7
serves: [P11, P14, P19, C5]
status: draft
verdict:
arch_version: cr5
date: 2026-12-01
---

# 205: live rule revision and few-shot adaptation via A27 recall + neural prior

Roadmap steps 5 and 7, rung 7. Fifth card of the foundational gated-brain series ([Card 200](../200-post-mortem-foundational-gated-brain/card.md)): verifies that the winning architecture from [Card 204](../204-system2-chaining-ablation/card.md) adapts to **changed world rules** and **rare interactions** in a handful of live tries without erasing other skills—replacing card 186's hand-written suspect-ranking heuristic with A27-style episodic recall over event jumps (`own tries first`).

## 1. Question

When a world rule changes at test time or an interaction has only been seen a few times, does episodic recall mixed with the neural event-jump prior (`P = (N_own + β P_θ) / (|N_own| + β)`) let the [Card 204](../204-system2-chaining-ablation/card.md) agent detect failed jumps, recover missing conditions, and consolidate the revision across episodes without erasing unrelated capabilities? Rung 7; serves P11, P14, P19 and C5.

## 2. What changes

One component: adds persistent cross-episode episodic jump recall (`tools/card205/`) on top of Card 204's winning System 2 planner (updating `N_own` and storing surprising failed/succeeded jumps as exemplars keyed in $c_t$/$m_t$ space).

```
before (card 186 in cr5)
  revision:    hard-coded suspect list (body slots outside recorded successes, nearby tokens at 90% of
               successes), ranked by failure similarity, tested one at a time; never removes a strict rule

after (card 205, A27 recall + neural prior over event jumps)
  live update: Every executed jump (c_start, m_ctx, u -> c_end) is stored in episodic jump memory.
               When querying P(c_next | c_t, m_t, u), local exemplar votes N_own override the neural
               prior P_theta with weight beta (learned on held-out transitions, never hand-tuned):
                 P = (N_own + beta * P_theta) / (|N_own| + beta).
  two-way:     Works in BOTH directions—a jump that unexpectedly fails drops in probability in 1–2 tries
               (triggering alternative chains or exploration); a newly working jump rises in 1–2 tries.
               Unrelated regions of (c_t, m_t) space stay untouched (no weight overwriting -> no erasure).
```

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Episodic jump exemplars live in the same gated $(c_t, m_t)$ space as $P_\theta$ | holds | holds | holds | holds | general (C2, A27 principle) |
| Local exemplar votes override the prior only near visited $(c_t, m_t, u)$ | holds | holds | holds | holds | general (P11: revise without erasing) |

## 3. Dependencies

- Passed [Card 204](../204-system2-chaining-ablation/card.md) winning architecture.
- A27 `own tries first` and Hintzman exemplar recall ([ARCHITECTURE.md](../../ARCHITECTURE.md#L535-L552)); Card 186's rule-change test families (`R1`, `R3`).

## 4. Data check

Verify on seed 0 that Card 186's rule-change test harnesses (`R1`: deleted world prerequisite; `R3`: changed crafting rule across sequential episodes) run cleanly on the Card 204 agent, and prepare four training subsets of `runs/181/` with **10, 30, 100, and 300** distinct occurrences of a held-out interaction (stone mining / tool making) for the P19 few-shot curve.

## 5. Feasibility gate

Seed 0, first 16 test episodes (`MemoryMax=8G`, 6 CPU cores, under 3 minutes):
- **Upper bound:** Card 204 agent retrained from scratch on the new rule.
- **Trivial baseline:** Card 204 agent with `N_own` disabled ($\beta \to \infty$, frozen neural prior only).
- **Go:** Episodic jump recall beats the frozen-prior baseline by ≥ **40 points** on `R3` (changed rule across episodes) while staying within **2/16** of Card 204 on unchanged crafting chains (no erasure).

## 6. Success criteria and prediction

Three seeds, 50 episodes per family (`MemoryMax=8G`, 6 CPU cores, under 10 minutes):

1. **Revise without erasing (P11, P14):** On Card 186's `R1` (missing condition) and `R3` (changed rule) families, achieves ≥ **85%** recovery (`cr5` 94–100%), beating the frozen-prior baseline by ≥ **40 points**, while all unchanged Card 204 crafting and survival families stay within **3 points** (C5).
2. **Few-shot learning curve (P19):** Report accuracy and live task success at **10, 30, 100, and 300** distinct occurrences of a target interaction; at **10** occurrences, recall + neural prior beats the neural prior alone by ≥ **15 points**.
3. **Scalability (P17):** Episodic jump lookup stays ≤ **1.0 ms/query** after 50 sequential episodes of accumulated experience.

**Prediction.** Because episodic exemplars are local in $(c_t, m_t)$ space, adapting to a changed crafting rule in 1–3 tries should leave unrelated skills completely intact, and unlike Card 186 it will also relax overly strict conditions when a previously blocked jump succeeds. Budget: ~15 minutes total across 3 seeds.

## 7. Result

*(Pending.)*

## 8. Decision

*(Pending.)*
