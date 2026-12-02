---
id: "201"
title: sparsely-gated condition slots and episodic memory — event-jump vs. contrastive JEPA loss
rung: 7
serves: [P2, P4, P7, P10, C2, C6]
status: done
verdict: fail
arch_version: cr5
date: 2026-12-01
---

# 201: sparsely-gated condition slots and episodic memory — event-jump vs. contrastive JEPA loss

Roadmap steps 2 and 6, rung 7. First card of the foundational gated-brain series ([Card 200](../200-post-mortem-foundational-gated-brain/card.md)): replaces `cr5`'s separate RGB-stat boundary detector (`seg.py`), effect clusterer (`learn.py`), static cell memory (`182.1`), and moving-token region head (`185`) with one sparsely-gated condition state over a differentiable episodic `(p, z, t)` memory bank—and runs **Core Ablation 1** head-to-head.

## 1. Question

Over frozen Card 181 `(p, z, t)` tokens from reward-free Crafter play, can factored $L_0$-gated condition slots $c_t$ attending over a differentiable episodic `(p, z, t)` memory bank recover event boundaries (crafting, sleep, vital-empty, health drop, death) and out-of-view memory without labels or hand-tuned cutoffs—and which training objective works better with less engineering: **(A) event-jump + change-weighted consequence loss** or **(B) multi-horizon contrastive JEPA loss**? Rung 7; serves P2, P4, P7, P10, C2 and C6.

## 2. What changes

One component: builds the foundational state + memory backbone (`tools/card201/`). Card 181's frozen `(p, z, t)` encoder is unchanged; no planner runs yet.

```
before (cr5 + cards 196–197.1)
  boundaries:  7-D RGB stats + two_means cut (seg.py)
  effects:     body radius 0.01 + 5x lift + 0.5 overlap + MIN_EFFECT=30 (learn.py)
  memory:      static cell table (182.1) + separate moving-token region head (185)

after (card 201, one backbone, two objective arms)
  input:       open-set (p, z, t) tokens from frozen card 181 encoder + action a_{t-1}
  memory m_t:  differentiable episodic buffer of recent/salient (p, z, t) tokens queried by relative pose
  state c_t:   K factored condition slots updated via L0-penalized gate g_t in [0, 1]^K (GateL0RD / THICK):
                 c_t = (1 - g_t) * c_{t-1} + g_t * f_update(c_{t-1}, m_t, view_t, a_{t-1})
               gate openings (g_t > 0) ARE event boundaries; piecewise-constant c_t ARE conditions.

  Arm A (Event-jump + change-weighted consequence):
    Predicts (1) next jump (c_next, delta_t), (2) which tokens change across steps/jumps, and
    (3) terminal episode-end, plus L0 gate-opening penalty lambda * ||g_t||_0.
  Arm B (Multi-horizon contrastive JEPA):
    Predicts future latent tokens z_{t+k} contrastively across variable horizons k (TD-JEPA / TMD)
    from (c_t, m_t, a), plus the same L0 gate-opening penalty.
```

### As built (Claude, 2026-12-01; the card above is Gemini's draft, run at the user's request)

| The draft | As built | Why |
|---|---|---|
| "Differentiable episodic buffer of recent/salient tokens" | Per world position, the latest look and the last look of the visit before. A learned additive read sums every entry within 4 positions of a query, each with its offset, age and token | Simple, and "salient" is then what the read learns. A world token's memory is the bank; only the body's state has to live in `c_t` |
| Heads predict from `(c_t, m_t, a)` | The same, and never from the body tokens: `c_t` is the only way the body's state reaches a prediction | With the body tokens in the heads' input a shut gate costs nothing and the state stays empty |
| Body tokens as the encoder gives them | Centred and scaled per slot by the mean size of that slot's own changes | A digit's change is 0.03–0.17 of a unit-length token and vanishes in either loss. Scaling by the slot's spread made rare items 14 units long |
| GateL0RD's gate and L0 penalty | (a) Every gate held open for the first quarter of training, the L0 weight raised over the second, the gate noise lowered to 0. (b) A shut gate passes gradient with slope 1. (c) The state reaches the gate network as a value, not through gradient. (d) The cell also sees its input's change from the step before | (a) and (b): with the published form every gate shut within 100 steps and never reopened (a shut gate trains neither itself nor its candidate). (c): (b) gave non-finite gradients through 64 nested gates. (d): without it gates opened only through training noise and shut at test time |
| Arm A's losses | Next-step tokens with distance error, weighted `1 + change / mean change`; the size of the change; at the next opening: body tokens, the state, the time to it; whether the episode ends. Five terms, unit weights | |
| Arm B's loss | InfoNCE on tokens 1, 2, 4, 8, 16 or 32 steps on against the batch's other targets, temperature 0.1, every token equal. One term | |
| Held-out sets `test`, `neglect_test` | The same for boundaries and probes; `revisit_test` added for the memory measures | 294 creature sightings without it, 369 with |

`K = 8` slots of 16 numbers; 0.9 M parameters; windows of 64 steps. Code: `tools/card201/` (`prep.py`, `score.py`, `datacheck.py`, `gated.py`, `diagnose.py`, `collect.py`).

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Adapter provides `(p, z, t)` tokens with relative pose | holds (pose + depth) | holds | holds (screen coords) | holds (odometry + depth) | declared in adapter |
| Outcome-relevant conditions are piecewise-constant between sparse gate openings | holds | holds | holds | holds | general (`GateL0RD` / `THICK`) |
| Episode end is observed as a terminal transition | holds | holds | holds (game over) | holds (fault/reset) | general |
| The bank is cut to 25 × 25 whole-number positions around the agent | no | holds | holds | no | a cache for speed; the read uses only offsets and ages |
| Body tokens are a fixed set of slots, each exactly repeatable | hotbar | holds | none | proprioception, noisy | declared in the adapter; the per-slot scale assumes it |

## 3. Dependencies

- Frozen Card 181 `(p, z, t)` encoder (`runs/181/enc_b_s{0,1,2}.pt`) and offline recordings (`runs/181/`: `train`, `poke`, `revisit`, `neglect`; held out: `test`, `neglect_test`).
- `GateL0RD` / `THICK` (sparsely-gated event latents) and `TD-JEPA` / `TMD` (multi-horizon contrastive prediction): [LITERATURE.md](../../LITERATURE.md).

## 4. Data check

Before the gate, verify on `runs/181/` (seed 0): (a) count of true event boundaries in held-out `test` and `neglect_test` across five event classes (crafting/inventory gain, sleep onset/wake, vital hitting 0, health drop, death), and (b) out-of-view return counts for static tables and wandering creatures (confirming Card 181's counts match the cached token streams).

**Done** (`datacheck.py`, 9 s, `runs/201/datacheck_s0.json`). An event at step t is a change between frames t−1 and t.

| | `test` (25,000 steps) | `neglect_test` (17,098) | learning recordings (204,034) |
|---|---|---|---|
| An inventory item gained (collecting or crafting) | 965 | 779 | 8,262 |
| Sleep begins or ends | 341 | 146 | 2,199 |
| Food, drink or energy reaches 0 | 13 | 56 | 355 |
| Health drops | 332 | 269 | 2,838 |
| Death (the last recorded step of an episode that ended early) | 21 | 24 | 245 |
| Other changes of a body token (a vital's tick, eating, drinking, health regained, an item used up) | 3,998 | 2,354 | 30,241 |

- **A listed event falls on 6.8% of held-out steps; some body token changes on 21.9%.** The card's list leaves out 2.2 body-token changes for every one it names, so a detector of body changes cannot pass on precision.
- **The death frame is not in the recordings.** An episode's last frame shows health 1 to 4 and nothing else; "death" is scored at that frame.
- **Body tokens repeat exactly** (zero spread within a health level), and a digit's change moves a token by 0.03 to 0.17.
- **Returns:** 40,468 returns of a position after 50 steps or more, 178 of them a table (123 across a dark interval). Creature sightings seen again within 30 steps: 369 (cow 214, skeleton 127, zombie 28); a like creature is within 4 cells in 85%.
- **The table measure has no room.** The token last seen at the position, read by card 181's day read-out, already scores AUROC 0.99995 (0.9999 across a dark interval). Card 200's "87–93%" was accuracy over all static kinds under card 182's own rule for what counts as seen; on these returns last-seen accuracy is 99.4% (98.1% across dark).

**Measures pinned after the data check and before the gate (the card's one change).** A boundary is a step where any slot's gate is above 0. A true event is found if a boundary lies within one step. Precision is shared by the classes: the share of boundaries within one step of any listed event. Macro F1 is the mean of the five classes' F1; the gate's F1 is the mean over three groups (gain; sleep; health drop or death). The bars are read on this **strict** score. A **lenient** score, which leaves out boundaries at an unlisted body-token change, is reported beside it. Gate rate is the share of steps with any gate open. Probes: wood, stone, wood pickaxe, stone pickaxe held; a table in view; food, drink, energy empty; health 4 or less; a zombie, skeleton or arrow within 3 cells. Memory: the model is asked for the token one step ahead at a position about to return to view, and card 181's read-out reads it; a creature's belief is the largest such reading over the 9 × 9 positions around its sighting.

## 5. Feasibility gate

Seed 0, 1 GPU, under 10 minutes (`MemoryMax=16G`, `GPU_FRAC=0.5`):
- **Upper bound:** Same $L_0$-gated backbone trained with supervised event-boundary and next-condition targets (shows the architecture has the capacity to gate cleanly and hold out-of-view memory).
- **Trivial baselines:** (a) Ungated recurrent state ($\lambda = 0$, no sparsity—tests whether gating actually segments events); (b) plain token-change magnitude threshold (tests whether learned gates beat raw change).
- **Go:** At least one of Arm A or Arm B (1) achieves sparse gating (mean gate rate ≤ 15% of steps), (2) beats the plain-change baseline by ≥ 0.15 F1 on held-out event boundaries (within ±1 step) across crafting, sleep, and health/death transitions without reading `asleep`, and (3) retains static tables across ≥ 50 unseen steps at ≥ 0.85 AUROC from $m_t$/$c_t$.

**Result of the gate: no-go.** Section 7 has the table. The main run was not started.

## 6. Success criteria and prediction

Three seeds, evaluated on held-out `test` and `neglect_test` (`MemoryMax=16G`, `GPU_FRAC=0.5`, under 10 min/seed):

1. **Unsupervised event segmentation (P7, C1):** Winning arm recovers held-out event boundaries (crafting, sleep onset/wake, vital-empty, health drop, death) at macro F1 ≥ **0.75** (within ±1 step), beating the plain-change baseline by ≥ **0.20** and matching Card 196's sleep recall (≥ **0.95**) with zero RGB-stat heuristics or `asleep` flags.
2. **Task-relevant condition capture (P4, C6):** Frozen linear probes on $c_t$ alone decode inventory milestones (wood, table, pickaxes), empty vitals, health level, and nearby threats at ≥ **0.85** mean AUROC (showing rare, small-area factors are not drowned out by background tiles).
3. **Out-of-view memory & simplicity (P2, P10, P17):** Querying $(c_t, m_t)$ recalls out-of-view tables across a night at ≥ **0.85** AUROC (matching `cr5`'s 87–93%) and moving creature presence within 4 cells at ≥ **0.75** AUROC (matching `cr5`'s 0.77), with inference ≤ **1.0 ms/step**.

**Prediction.** Arm A (event-jump + change-weighted loss) should separate rare inventory and health transitions more sharply because change-weighting explicitly amplifies small-area events; Arm B (contrastive JEPA) has fewer loss terms and may generalize better to smooth drift, but risks ignoring rare 1-step crafting transitions unless horizon sampling is balanced. Budget: ~25 minutes total across 3 seeds and both arms.

## 7. Result

**No-go at the feasibility gate; the three-seed run was not started.** Seed 0, held-out `test` and `neglect_test` (42,098 steps, 2,876 listed events). Each run trains for 150 s (about 2,000–2,600 steps) and takes 154 s in all, capped at 16 GB of RAM and half the GPU (peaks 3.8 GB and 6.9 GB). Numbers in `results.json`, runs in `runs/201/`.

| | Steps with a gate open | Precision | Macro F1, five classes | F1, the gate's three groups | Lenient macro F1 | Probes on `c_t`, mean AUROC |
|---|---|---|---|---|---|---|
| Upper bound: gate and state trained on labels | 7.6% | 0.89 | **0.82** | **0.93** | 0.86 | 0.97 |
| **Arm A** (event-jump + change-weighted), L0 weight 0.03 | 79.3% | 0.19 | 0.31 | 0.31 | 0.42 | 0.92 |
| **Arm B** (multi-horizon contrastive), L0 weight 0.3 | 9.1% | 0.36 | 0.30 | 0.32 | 0.39 | 0.90 |
| Arm A with no L0 penalty | 99.8% | 0.19 | 0.32 | 0.32 | 0.43 | 0.91 |
| Arm B with no L0 penalty | 99.8% | 0.19 | 0.32 | 0.32 | 0.43 | 0.95 |
| Plain change of the body tokens, best threshold | 19.8% | 0.41 | **0.57** | **0.58** | 0.95 | – |
| Plain change of all tokens, best threshold | 69.4% | 0.21 | 0.34 | 0.34 | 0.45 | – |
| Boundaries at random on 10% of steps | 10% | 0.18 | 0.20 | 0.22 | 0.25 | – |

Against the three conditions of "go":

1. **Sparse gating (at most 15% of steps): arm B yes (9.1%), arm A no (79.3%).**
2. **0.15 F1 above plain change on the three groups: neither.** Arm B 0.32 and arm A 0.31 against 0.58 for a threshold on the change of the body tokens (0.34 for all tokens). Both arms are level with a gate that is always open (0.32).
3. **Tables after 50 steps or more out of view at AUROC 0.85: both pass (0.9999), and it shows nothing:** the token last seen there scores 0.99995 (section 4).

**The test is passable.** Told the boundaries, the same backbone opens on 7.6% of steps with precision 0.89 and finds 99–100% of every class but death (22%: the death frame is not recorded). So the tokens say which body-token change is a listed event; neither objective makes the gate learn it.

**What each arm's gates do** (`diagnose.py`, held out):

| A gate opens on … of these steps | Arm B | Arm A | Upper bound |
|---|---|---|---|
| a listed event (2,876) | 32% | 88% | 98.5% |
| another body-token change (6,352) | 24% | 80% | 3.7% |
| no body-token change within a step (20,921) | 3.9% | 81% | 0.5% |

- **Arm B has the intended behaviour, weakly.** It opens 8 times as often at a listed event as on a quiet step, in single steps (mean run 1.3), and two of its eight slots open at body-token changes while a third opens where none changes. But it finds a third of the events (gain 56%, sleep 24%, health drop 17%, death 4%) and does not tell a health drop from a thirst tick. Nothing in its loss says it should.
- **Arm A never gates.** On held-out learning episodes its gates are open on 84% of steps at an L0 weight of 0.03, 92% at 0.05, 0.3% at 0.07 and 0% at 0.1 and 0.3: all or nothing, with the switch inside a factor of 1.4. Arm B moves smoothly: 38% at 0.1, 18% at 0.2, 8% at 0.3, 2% at 1.
- **More training does not sharpen arm B.** At 400 s instead of 150 s (L0 weight 0.3, held-out learning episodes) it finds more (health drop 25 → 75%) by opening more (8 → 21% of steps), and precision falls from 0.37 to 0.29. F1 0.34 → 0.38.
- **The state holds the body's conditions in every arm, gated or not** (probes 0.90 to 0.95; arm B with no penalty is best). Wood, stone, the wood pickaxe and the empty vitals read at 0.94 to 1.00, the stone pickaxe at 0.73 to 0.95; a table in view (0.70–0.75) and a threat near (0.77–0.86) are the weak ones in every arm, the upper bound included (0.89, 0.84). The gate at 9% costs arm B 5 points, most of it on low health (0.98 → 0.71).

**Memory and cost** (not what the gate failed on):

| | Table AUROC, 50+ steps (across dark) | Static kinds right after 51–150 steps | A like creature within 4 cells, AUROC | ms a step |
|---|---|---|---|---|
| The token last seen (no model) | 0.99995 (0.9999) | 99.4% | 0.81 | – |
| Upper bound | 0.99998 (0.99996) | 99.6% | **0.91** | 0.48 |
| Arm B | 0.99996 (0.99994) | 99.5% | 0.79 | 0.47 |
| Arm A | 0.99994 (0.99991) | 97.5% | 0.53 | 0.47 |

- The learned read reproduces last-seen memory for static kinds and runs at 0.47 ms a step (bar 1.0).
- **Creatures:** arm B is level with the last-seen map (0.79 against 0.81; time since the sighting alone 0.73; `cr5`'s region head 0.77 on its own, different, sightings). The upper bound's read, trained on the next token with every token weighing the same, reaches 0.91. Arm A's change weighting makes it worse than no model (0.53). 369 sightings, 54 of them negative: a difference of 0.05 is within the noise.

### Two checks after the gate (2026-12-01, at the user's go-ahead)

On the saved arm B model with no L0 penalty, seed 0, the same held-out recordings (`statecheck.py`, `runs/201/state_B_lam0_gate_s0.json`). Both ask whether that state can carry cards 202–207 without a gate.

**1. What the state holds that the current frame does not.** Linear probes fitted the same way on three inputs: the state `c_t` (128 numbers), the frame's body tokens, and the frame's body and world tokens together.

| AUROC | State `c_t` | Body tokens of the frame | All tokens of the frame |
|---|---|---|---|
| The card's ten conditions, mean | 0.95 | 0.94 | **0.99** |
| of them: a table in view | 0.75 | 0.66 | 0.98 |
| of them: a threat within 3 cells | 0.86 | 0.78 | 0.96 |
| Food drops within 5 steps (steps since the last drop, from truth: 0.87) | **0.71** | 0.62 | 0.59 |
| Drink drops within 5 steps (from truth: 0.86) | **0.75** | 0.60 | 0.60 |
| A zombie seen in the last 10 steps, none in view | 0.89 | 0.86 | 0.84 |
| Health dropped in the last 10 steps | 0.94 | 0.93 | 0.93 |
| A table seen earlier in the episode, none in view | 1.00 | 1.00 | 1.00 |

- **The 0.95 of section 7 is not a strength of the state.** All ten conditions can be read from the frame, and a probe on the frame's own tokens reads them better (0.99). The state loses what the world tokens show (a table in view 0.75 against 0.98).
- **The state does carry something across time, and not much.** It predicts the next tick of food and drink 0.09 to 0.15 above the frame, about a third to a half of the way to a plain count of steps since the last tick. On the other three conditions it is within 0.05 of the frame, which already gives them away (health below full, a pickaxe held).

**2. Boundaries where the state changes most.** A threshold on `|c_t − c_{t−1}|`, fitted on the learning recordings as the plain-change threshold was.

| | Steps called a boundary | Precision | F1, three groups | Lenient macro F1 | AUROC, listed event against a quiet step | AUROC, listed event against another body-token change |
|---|---|---|---|---|---|---|
| Change of arm B's ungated state | 26% | 0.36 | **0.51** | 0.76 | 0.92 | **0.51** |
| The same, mean of 4 steps after against 4 before | 43% | 0.29 | 0.41 | 0.61 | 0.83 | 0.47 |
| Plain change of the body tokens | 20% | 0.41 | 0.58 | 0.95 | 0.92 | 0.61 |
| Arm B's L0 gate (section 7) | 9% | 0.36 | 0.32 | 0.39 | – | – |

- **The state's change is a far better boundary signal than the L0 gate (0.51 against 0.32) and needs none of the gate's constants,** but it is the change of the body tokens found again, a little worse (0.51 against 0.58).
- **It does not say which changes matter:** a listed event against any other body-token change is at chance (0.51). A change that lasts 4 steps is a worse signal, not a better one.
- Not tested: a learned distance between states (card 203), which is the other proposed source of "which changes matter".

**Reading.**
- **The L0 gate did not find the card's events from either objective.** What a gate opening is worth to the loss is not what the card lists. A low threshold on the change of the body tokens finds 97–100% of the listed events but death (62%), and since body tokens repeat exactly it hardly needs the threshold; it loses on precision for the reason arm B does: it fires on every tick. Finding boundaries is not the open problem here. Saying which changes matter is, and sparsity alone does not say it.
- **The L0 weight is a new constant of the kind card 200 set out to remove,** and it came with four more choices before a gate opened at all (the as-built table: holding gates open, the gradient of a shut gate, the cut through the state, the input's change). Arm A's all-or-nothing switch is the sharp form of it.
- **The card's criteria pull against each other.** A state that keeps "health level" and "threat near" must change when health comes back and when a zombie walks up, and neither is a listed event. With vital ticks unlisted, the supervised bound itself reaches precision 0.89, not 1.

**Limits.** One seed. The settings and the four training choices were found on held-out learning episodes over about 35 short runs (30 to 400 s), not on the test recordings; `results.json` keeps the 11 after the last change to the code. The gate's five runs took 13 minutes together against the 10 the card allowed. Longer training than 400 s was not tried. The upper bound has one gate for all slots; with eight separate gates it reached precision 0.59 on held-out learning episodes, because any one opening counts.

## 8. Decision

**Revise.** Kept from this card: the token bank with a learned read (last-seen memory at 0.47 ms a step, and a region belief for creatures when its loss weighs tokens evenly), the multi-horizon contrastive objective as the better of the two (a state that holds the body's conditions at 0.95 with one loss term), and the test bed (`tools/card201/`). Not kept: arm A, and "gate openings are the event boundaries" as the way to get events. `arch_version` stays `cr5`; cards 202–207 assume this card's state and wait.

For the next form, the user's choice between: (a) boundaries from the change of body tokens, which needs no learning, with the learned part moved to which changes matter (P19: what a change does to what the agent predicts and can reach afterwards); (b) boundaries read from arm B's ungated state after training, where it changes most (measured after the gate: F1 0.51, level with body-token change, and at chance on which changes matter); (c) the L0 gate again with a longer budget, which the 400 s run does not support.
