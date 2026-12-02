---
id: "200"
title: "post-mortem: from heuristic event tables to a foundational sparsely-gated brain"
rung: 7
serves: [P2, P6, P7, P9, P10, P12, P15, P19, P21, C1, C2, C6]
status: done
verdict: approved (user sign-off 2026-12-01)
arch_version: cr5
date: 2026-12-01
---

# 200: post-mortem: from heuristic event tables to a foundational sparsely-gated brain

A change of direction (CHARTER rule 1), drafted after the `/grill-me` design review on 2026-12-01. It runs no code. It records why the counted statement/event-table stack (`cr1`–`cr5` and cards 193–197.1) hit a complexity wall, and specifies the unified mathematical model and two core ablations that replace it.

## 1. What was tried and what worked

- **`cr1`–`cr5` (cards 181–191)** proved that an agent can act in Crafter from label-free `(p, z, t)` tokens with no tile classes, item names, or rules: stone pickaxe crafting chains reach **92–100%** in **0.25 ms/decision**, static cell memory remembers crafting tables across a night (**87–93%**), a moving-token region head tracks wandering creatures out of view (**98–100%** safe completion vs. **0–56%** without it), live revision discovers changed rules (**94–100%**), and `cr5` survives 600 daytime steps while building a stone pickaxe in **86–88%** of episodes (vs. **0%** in `cr4`).
- **Cards 193–195** showed that survival through a night and multi-vital urgency can be pushed further, but only by bolting on six separate subsystems wired together by a hard-coded `if/else` priority tree (`flee → shelter → clear → maintain → forecast → top_up → plan`).
- **Cards 196 → 197 → 197.1** attempted to unify those subsystems into one event table without step-by-step rollouts. Card 196 removed the declared `asleep` flag (recall **1.0**, precision **0.97**), and card 197.1 showed that contrast and additive rates find `death` (needs `health = 1`, lift **39**) and its causes without labels.

## 2. Where the current approach failed

Every unification attempt exposed the same root problem: **the stack is built from separate discrete statistical heuristics, each with its own thresholds**, rather than one mathematical model trained end-to-end over tokens.

- **Hyperparameter proliferation:** Segmentation, effect clustering, AND-condition contrast, OR-spoiler rates, and planning accumulated over a dozen hand-tuned constants (`tau`, prototype radius `0.01`, `MIN_EFFECT = 30`, `5× lift`, `0.5` co-occurrence overlap, `rec ≥ 0.95`, `p_not ≤ 0.05`, `two_means` on 7-D raw RGB stats, `BIC log N`, `0.5×` mean rate, `150`-step span).
- **Brittle precondition cutoffs:** Card 197 spent four rounds tuning keep/drop rules for pain's preconditions; shifting one threshold dropped `drink = 0` and `energy = 0`, causing 0 drinks/sleeps in 48 worlds.
- **Policy-dependent survival shortcuts:** Card 197.1's learned health penalty measured the recording script's behavior (off by **0.18** on `neglect_test` and >2× off on ordinary play), had no stable reference token (health 8 and 9 alternated), and endpoint-only health prediction over 20–100 steps failed to beat "health stays" (**93.2%** vs. **94.3%**).
- **Drift from CHARTER principles:** Relying on static counted event tables regressed against [CHARTER.md](../../CHARTER.md)'s *"recall replaces counting"* principle (A27's recall + neural prior), left declared true-map walking in place (C1), and capped unmodified Crafter at **9.9–12.0%** (offline ceiling **14.3%**).

## 3. The new foundational direction

Keep perception as a declared adapter supplying open-set `(p, z, t)` tokens (CHARTER rule 9; card 181's encoder in Crafter) and replace the entire brain above it with one unified mathematical architecture, validated directly in **Crafter** (against `cr5` baselines) with 1–2 breaking worlds as portability smoke tests.

1. **Event segmentation & condition state (`GateL0RD` / `THICK` style):**
   - A compact set of **factored, sparsely-gated condition slots $c_t$** updated through an $L_0$-penalized gate, coupled with a **differentiable episodic `(p, z, t)` memory bank** $m_t$.
   - Gate openings *are* event boundaries; piecewise-constant $c_t$ between openings *are* abstract conditions. No RGB-stat heuristics, prototype radii, or `5× lift` rules.
2. **Training objective — Core Ablation 1 (tested head-to-head):**
   - **Arm A (Event-jump + change-weighted consequence loss, `THICK` + GOAL C6):** Train the $L_0$ gate and high-level dynamics jointly to predict the next event jump $(c_{\text{next}}, \Delta t)$, which tokens change, and terminal episode-end transitions, penalized by gate openings.
   - **Arm B (Multi-horizon contrastive JEPA loss, `TD-JEPA` / `TMD`):** Train the $L_0$ gate solely to predict future latent tokens $z_{t+k}$ contrastively across variable horizons $k$, with no explicit change-weighting or jump-duration head.
3. **Condition chaining, survival & adaptation — Core Ablation 2 (tested head-to-head):**
   - **Arm A (Event-jump graph search + learned quasimetric + A27 recall/neural prior):** System 2 searches over sparse condition jumps (not steps), guided by a learned quasimetric $d(c, c')$ and jump probabilities combining the trained neural prior with episodic recall (`P = (N_own + β P_θ) / (|N_own| + β)`). Survival follows from `death` being an absorbing terminal condition ($d(c_{\text{dead}}, c_{\text{goal}}) = \infty$) with no hand-crafted health penalty.
   - **Arm B (HIQL-style hierarchical quasimetric policy):** A learned high-level policy directly selects the next condition subgoal $c_{\text{sub}}$ minimizing $d(c_t, c_{\text{sub}}) + d(c_{\text{sub}}, c_{\text{goal}})$ while avoiding $c_{\text{dead}}$, with no explicit graph search.
4. **Learned System 1 from card 1:** Train a fast, hindsight goal-conditioned System 1 policy $\pi(a \mid s_t, c_{\text{subgoal}})$ simultaneously from the first experiment so there is **zero true-map walking** anywhere in the new stack (C1, P9, P21).
5. **Data and online learning:** Start on the existing offline reward-free recordings (`runs/181/`) for clean apples-to-apples comparison of Ablations 1 and 2; once the winner is chosen, move immediately to online self-play and informative exploration (P15) to break past the 14.3% offline ceiling.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Adapter supplies `(p, z, t)` tokens from pixels + proprioception | holds (pose + depth) | holds | holds (screen coords) | holds (odometry + depth) | declared in adapter (CHARTER rule 9) |
| Abstract conditions are piecewise-constant gated latents $c_t$ over episodic token memory | holds | holds | holds | holds | general (C2, P7, P10) |
| Episode end is observed as an absorbing terminal state | holds | holds | holds | holds (fault/reset) | general (P12 survival without a hand-built penalty) |
| System 1 executes between consecutive condition jumps via hindsight policy | holds | holds | holds | holds | general (removes true-map walking) |

## 4. Dependencies and next step

- **Established methods ([LITERATURE.md](../../LITERATURE.md)):** `GateL0RD` / `THICK` (sparsely-gated event latents), `TMD` / `TD-JEPA` (quasimetric closeness and contrastive multi-horizon prediction), `HIQL` / `GAS` (hierarchical subgoal baseline), and A27's recall + neural prior ([ARCHITECTURE.md](../../ARCHITECTURE.md)).
- **Existing assets:** Card 181 `(p, z, t)` encoder (`runs/181/enc_b_s*.pt`), offline recordings (`runs/181/`), `cr5` test families and baselines (`runs/191/`), and breaking worlds (`tools/card102/worlds.py`).
- **Next step (CHARTER rule 1):** User sign-off on this post-mortem card. Once approved, draft Card 201 (Ablation 1: Event-jump + change-weighted loss vs. Multi-horizon contrastive JEPA for the $L_0$-gated condition state, episodic memory, and hindsight System 1) before writing code or running experiments.
