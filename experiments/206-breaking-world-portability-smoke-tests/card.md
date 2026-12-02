---
id: "206"
title: breaking-world portability smoke tests for the gated brain
rung: 7
serves: [P2, P3, P8, C1, C5]
status: draft
verdict:
arch_version: cr5
date: 2026-12-01
---

# 206: breaking-world portability smoke tests for the gated brain

CHARTER rules 9 and 10, rung 7. Sixth card of the foundational gated-brain series ([Card 200](../200-post-mortem-foundational-gated-brain/card.md)): tests whether the brain built in Cards 201–205 is genuinely portable—carrying **zero** Crafter-specific assumptions—by running it unchanged (adapter only) on two breaking worlds from `tools/card102/worlds.py`.

## 1. Question

With zero changes to the brain code of [Cards 201–205](../205-live-revision-and-few-shot-recall/card.md) (changing only the pixel-to-token adapter, action list, and goal examples), does the $L_0$-gated brain + hindsight System 1 solve two breaking worlds designed to defeat grid/ego-centric priors—(1) a condition between tokens away from the agent and (2) a token that leaves view and returns moved in a world that changes by itself? Rung 7; serves P2, P3, P8, C1 and C5.

## 2. What changes

Zero changes to the brain (`tools/card201/`–`tools/card205/`). Only a thin adapter (`tools/card206/adapter.py`) connects `tools/card102/worlds.py` to the `(p, z, t)` token interface and trains the brain from scratch on reward-free play in each breaking world.

```
World (tools/card102/worlds.py)
  BW-A: remote condition (a switch far from a door/lamp enables the goal; no front-only prior)
  BW-B: moving unseen token + autonomous world drift (a target or hazard shifts while out of view)
        │
        ▼
  Thin adapter (pixels + pose -> (p, z, t) tokens)
        │
        ▼
  Unchanged Cards 201–205 brain (L0 gate + episodic memory + quasimetric + System 2 + hindsight System 1)
```

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Only the adapter changes between Crafter and the breaking worlds | holds | holds | holds | holds | directly tested (any brain edit is recorded as a finding) |

## 3. Dependencies

- Passed Cards [201–205](../205-live-revision-and-few-shot-recall/card.md).
- Existing breaking-world engine `tools/card102/worlds.py` (CHARTER rule 10).

## 4. Data check

Record 100 reward-free exploration episodes per breaking world (BW-A and BW-B); verify that the remote-condition interaction and unseen-motion events occur at least 100 times each in training and 50 times in held-out evaluation layouts.

## 5. Feasibility gate

Seed 0, 20 evaluation layouts per breaking world (`MemoryMax=8G`, 1 GPU for training, under 10 minutes):
- **Upper bound:** Same brain given ground-truth simulator tokens.
- **Trivial baseline:** Memoryless reactive System 1 (Card 202 with episodic memory $m_t$ zeroed out).
- **Go:** On both BW-A and BW-B, the oracle upper bound solves ≥ **16/20** layouts, and the memoryless baseline scores ≤ **8/20** (proving both worlds genuinely require remote condition binding and out-of-view memory).

## 6. Success criteria and prediction

Three seeds, 50 fresh layouts per breaking world (`MemoryMax=8G`, under 10 minutes per world):

1. **Zero brain edits (CHARTER rule 9):** Every line of brain code from Cards 201–205 runs unmodified on BW-A and BW-B; any required brain change is logged as a failure/finding.
2. **Remote condition & unseen-world competence (P2, P3, C4):** On both BW-A and BW-B, the agent beats the memoryless baseline by ≥ **30 points** and stays within **10 points** of the oracle-token upper bound.
3. **No Crafter regression (C5):** Because the brain is unchanged, all Crafter scores from Card 205 remain identical (verified by smoke check).

**Prediction.** BW-A (remote switch-and-lamp) should pass easily because $c_t$ attends over all `(p, z, t)` tokens in $m_t$ rather than a declared `front` slot; BW-B (moving unseen token) will test whether the differentiable episodic memory decays stale positions cleanly without a separate region head. Budget: ~20 minutes total.

## 7. Result

*(Pending.)*

## 8. Decision

*(Pending.)*
