---
id: "207"
title: online self-play, informative exploration and night survival in unmodified crafter
rung: 7
serves: [P5, P15, P18, P20, C4, C5]
status: draft
verdict:
arch_version: cr5
date: 2026-12-01
---

# 207: online self-play, informative exploration and night survival in unmodified crafter

Roadmap step 8, rung 7. Seventh and capstone card of the foundational gated-brain series ([Card 200](../200-post-mortem-foundational-gated-brain/card.md)): transitions the winning portable architecture ([Cards 201–206](../206-breaking-world-portability-smoke-tests/card.md)) from frozen offline recordings (`runs/181/`) to **online autonomous play** in **unmodified Crafter** (day and night)—using epistemic uncertainty over event jumps to drive informative exploration (P15) and self-set subgoals (P20).

## 1. Question

When the portable gated brain of [Cards 201–206](../206-breaking-world-portability-smoke-tests/card.md) trains online from its own autonomous play in unmodified Crafter—proposing uncertain or frontier condition jumps as self-set subgoals—does it break Card 192's **14.3%** offline-script ceiling on Crafter's 22 achievements and survive past the first night (≥ 400 steps) while learning rare interactions faster than random exploration? Rung 7; serves P5, P15, P18, P20, C4 and C5.

## 2. What changes

One component: replaces offline-only training on `runs/181/` with an **online self-play + informative exploration loop** (`tools/card207/`). All model components ($L_0$ gate, episodic memory, quasimetric, event-jump model, recall prior, hindsight System 1) stay identical.

```
before (cards 201–206)
  data:        frozen offline scripted recordings (runs/181/); 9 of 22 Crafter achievements occur <30 times,
               capping Crafter score at 14.3% and teaching only scripted night behavior

after (card 207, online self-play + uncertainty-driven subgoals)
  exploration: When no external goal is given (or no known plan reaches the goal), System 2 proposes
               self-set subgoals (P20) from the frontier of visited condition states ranked by:
                 U(c, u) = epistemic disagreement between episodic recall and neural prior P_theta
                           (or ensemble spread), weighted by reachability exp(-d(c_t, c)) and safety
                           (avoiding jumps predicted to shrink d(c, c_dead)).
  online fit:  New autonomous episodes enter the replay buffer; periodic consolidation updates the L0
               gate, quasimetric d(c, c'), neural jump prior P_theta, and hindsight System 1 on the
               agent's OWN policy distribution (eliminating offline script bias).
```

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Epistemic uncertainty over $(c_t, m_t, u)$ jumps drives exploration | holds | holds | holds | holds | general (P15, P20) |
| Online replay updates the same unified model on the agent's own distribution | holds | holds | holds | holds (with safety filter on `c_dead`) | general (removes offline script bias) |

## 3. Dependencies

- Passed Cards [201–206](../206-breaking-world-portability-smoke-tests/card.md).
- Standing unmodified Crafter benchmark ([Card 192](../192-unmodified-crafter-standing-measure/card.md): `cr5` **9.9–12.0%**, offline ceiling **14.3%**, mean death step ~225).
- Uncertainty sampling and curiosity (`Settles 2009`, `Pathak et al. 2017`): [LITERATURE.md](../../LITERATURE.md).

## 4. Data check

Measure on seed 0 during the first 100 online episodes (zero external rewards): (a) how many of Crafter's 22 achievements are discovered at least 10 times compared to random exploration, and (b) whether the agent's own episodes produce balanced day/night and survival experience without scripted `neglect` or `poke` files.

## 5. Feasibility gate

Seed 0, 200 online training episodes + 20 unmodified evaluation episodes (`MemoryMax=16G`, 1 GPU, handed to user if >30 min; gate capped at 10 min using 50-episode fast check):
- **Upper bound:** Reference published Crafter scores (DreamerV3 ~14.5% at 1M steps; human ~50.5%).
- **Trivial baselines:** (a) Offline-only Card 205 agent (no online updates); (b) online self-play with random exploration in place of uncertainty-ranked subgoals.
- **Go:** Uncertainty-driven online self-play discovers at least **3 more** distinct Crafter achievements (≥ 10 occurrences each) than random exploration in the same step budget, and raises unmodified 400-step survival over offline-only Card 205 by ≥ **20 points**.

## 6. Success criteria and prediction

Three seeds, evaluated on 50 fresh episodes of unmodified Crafter (no goal given for Crafter score; 400-step survival) and on Card 204's supplied-goal families:

1. **Break the offline ceiling (P18, P20):** Unmodified Crafter score ≥ **18%** in the 3-seed mean (breaking Card 192's **14.3%** scripted ceiling and beating `cr5`'s **9.9–12.0%** by ≥ **6 points**), with 400-step survival ≥ **50%** (vs. `cr5`'s **0–2%**).
2. **Informative exploration beats random (P15):** Reaches at least **4 more** rare Crafter achievements (coal, iron, furnace, iron tools, sword, shelter/combat) in the same online step budget than the random-exploration arm, and improves zero-shot supplied-goal success (P20 test) by ≥ **10 points** over random practice.
3. **Retention & calibration (P5, C5):** All earlier Card 204–205 daytime crafting, memory, and rule-revision families stay within **3 points** of Card 205, with calibrated jump probabilities (ECE ≤ **0.10**).

**Prediction.** Moving onto the agent's own online distribution will fix both the 14.3% offline ceiling (by deliberately seeking uncertain tool/mineral jumps) and night survival (because `d(c, c_dead)` and hindsight System 1 will learn from the agent's actual night encounters rather than a scripted bunker). Budget: gate < 10 min; full 3-seed online runs > 30 min (commands handed to user per AGENTS.md).

## 7. Result

*(Pending.)*

## 8. Decision

*(Pending.)*
