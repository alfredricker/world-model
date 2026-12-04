---
id: "203"
title: a learned distance to goals and to the episode's end, over frame tokens and the token bank
rung: 7
serves: [P2, P5, P6, P7, P10, P12, P19, C2, C6]
status: done
verdict: fail (no-go at gate)
arch_version: cr5
date: 2026-12-03
---

# 203: a learned distance to goals and to the episode's end, over frame tokens and the token bank

Roadmap steps 2, 4, 5 and 6, rung 7. Revised draft (2026-12-03) after [card 201](../201-gated-events-and-memory-ablation/card.md) failed its gate and the design review on 2026-12-03 (nothing has run). Three changes from the 2026-12-02 draft:

1. **Drop card 201's unvalidated recurrent state `c_t`.** The state is the current frame's tokens plus a learned additive read of the episodic `(p, z, t)` token bank, trained directly by the distance objective. This removes the CHARTER rule 7 exception (no building on a frozen state that failed its gate and scored below the frame's own tokens: 0.95 against 0.99).
2. **Test around the behavioural-distance trap.** Bar 1 adds a counterfactual memory-clear check so script timing cannot pass for layout memory; bar 2 splits `test` (normal play) from `neglect_test` (vital neglect) and raises the baseline from health alone to **health + vitals**.
3. **Replace bar 3 with a direct test of event importance (P19).** Card 201 found that body-token changes already catch 97–100% of listed events, but neither the $L_0$ gate nor `|c_t - c_{t-1}|` (AUROC 0.51) separated them from routine ticks. Bar 3 tests whether jumps in the learned distance across a label-free goal bank separate listed events from routine body-token changes.

## 1. Question

Trained on offline Crafter recordings with no labels, does one contrastive quasimetric distance `d(s, g)` over `(current frame tokens + learned read of the token bank)` to single-token goals (including episode end):

1. judge how close a crafting goal is using remembered out-of-view layout (verified both within an inventory stage and counterfactually by clearing the bank),
2. predict early episode end beyond what health and vitals alone say, and
3. separate important events from routine body-token ticks by how much a step shifts `d(s, g)` across goals?

Rung 7; serves P2, P5, P6, P7, P10, P12, P19, C2 and C6.

## 2. What changes

One component: a state-and-memory encoder + quasimetric distance head (`tools/card203/`) over card 181's frozen `(p, z, t)` tokens and card 201's token bank. No recurrent `c_t`, no $L_0$ gate, no planner, no policy, no transition model.

```
before (cr5; cards 197, 197.1, 201)
  closeness:   counted statements; a body-risk score with two set constants (0.05, 0.17)
  death:       P(death before recovery | token), which followed the recording script (card 197.1)
  events:      L0-gated c_t (F1 0.32) or |c_t - c_{t-1}| (0.51 AUROC on listed vs. routine changes)

after (card 203)
  state  s_t = ( frame tokens,   scaled body tokens + current view tokens from frozen card 181 encoder
                 bank read )     card 201's learned additive read over the 25 x 25 episodic token bank
                                 (relative offset, age, token), trained end-to-end by the distance loss
  goal   g   = one token with what it is:
                 (a) one body slot's token, k steps on
                 (b) one world token in view k steps on, with its offset from the agent
                 (c) "the episode has ended" (an early end; the death frame is not recorded)
  distance   d(phi(s), psi(g)) on a quasimetric head, trained as a contrastive critic: the goal that
             did follow s (k drawn geometrically) against the batch's other goals. One loss term.
```

- **Why a goal is one token.** "A stone pickaxe is held" is one body slot showing one token. It says nothing of the map or of hunger, so no example full state has to be chosen or averaged (P12: a goal is a condition in the terms of experience).
- **The end of the episode is a goal like the others, with no separate survival head.** A contrastive critic learns the log of the discounted chance that `g` follows `s` under the behaviour that made the recordings. For (c) that is the risk of dying soon if the agent carries on as recorded; the shortest possible path to death is not useful because it is short from everywhere.
- **Label-free event importance from distance jumps (P19).** Let `G` be the set of distinct body-slot tokens seen at least 30 times in training, plus `"episode ended"` (no labels). At any step where a body token changes, the step's distance jump is `J_t = max_{g in G} |d(s_t, g) - d(s_{t-1}, g)|` (with `mean` over `G` and episode-end jump alone also logged). A routine tick (food 8 → 7) should move `d(s, g)` little; a crafting gain, sleep transition, empty vital, or health drop should jump `d(s, g)` for at least one goal or for episode end.
- **Declared limit: the distance is behavioural.** It measures how soon the recordings reached `g`, not the optimal path an agent could take. TMD's invariance/stitching terms are deferred until actions/skills enter (cards 202/204). Bars 1 and 2 are designed so script timing and the `neglect` recording split cannot fake a pass.
- **Exact body-token repetition** (card 201): two goals in a batch are often the same token; any negative equal to the positive is masked in the contrastive loss.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Adapter provides `(p, z, t)` tokens with relative pose | holds (pose + depth) | holds | holds (screen coords) | holds (odometry + depth) | declared in adapter |
| A goal can be given as one token and what it is (body slot, or world token + offset) | holds | holds | world tokens only | tokens are noisy: goal matched approximately | general in form; exact repetition is Crafter's |
| The recordings reach the goals asked about | holds | holds | needs play that solves levels | holds (demonstrations) | declared: an offline distance knows only what was done |
| An early end of the episode is observed | holds | holds | holds (game over) | holds (fault/reset) | general |
| The bank is cut to 25 × 25 whole-number positions around the agent | no (3D, far sight) | holds | holds | no | cache for speed from card 201; the read uses offsets and ages only |
| Body tokens are a fixed set of slots, each exactly repeatable | hotbar | holds | none | proprioception, noisy | declared in adapter; exact-match masking and training-token `G` assume it (clustering replaces exact match in continuous domains) |

## 3. Dependencies

- Frozen Card 181 `(p, z, t)` encoder (`runs/181/enc_b_s{0,1,2}.pt`), offline recordings (`runs/181/`), and Card 201's token-bank caches (`runs/201/cache/`) and additive bank-read module (`tools/card201/`), which passed static memory (99.5%) and creature region belief (AUROC 0.91) in card 201.
- TMD (`2509_20478`) for the contrastive critic on a quasimetric head; MRN (`2208_08133`) or IQE (`2211_15120`) for the quasimetric head ([LITERATURE.md](../../LITERATURE.md)). The head and loss are verified against the papers before coding.
- No dependency on card 201's unvalidated `c_t`.

## 4. Data check

Seed 0, held-out `test` and `neglect_test`, before the gate. Each check may adjust a bar below once before any model is trained (as in card 201).

1. **Goals, stages, and out-of-view memory support (bar 1).** For each goal (wood pickaxe held, stone pickaxe held, table in view): held-out steps and episodes that reach it, grouped by inventory stage (set of items held), and the spread of recorded steps-to-goal inside each stage (drop stages with under 300 steps or 10 episodes). Also count held-out steps where a table or stone is *out of view* but present in the 25 × 25 bank, to confirm the counterfactual check has sufficient support.
2. **Is bar 1 passable?** Supervised fit of recorded steps-to-goal from frame tokens alone, from frame + bank, and from steps since the stage began. If frame + bank does not beat frame alone by at least 0.15 rank correlation, bar 1 is restated before training.
3. **Deaths by split (bar 2).** Separately on `test` (normal play) and `neglect_test` (vital neglect): count steps within 10 and 30 of an early end, and measure baseline AUROC of (a) the health digit alone and (b) health + all three vitals.
4. **Body-token changes and goal bank `G` (bar 3).** Confirm the count of distinct body-slot tokens appearing ≥ 30 times in training (the label-free goal bank `G`, plus `end`), and verify the held-out counts of listed events (2,876) vs. unlisted body-token changes (6,352) on `test` + `neglect_test`.

## 5. Feasibility gate

Seed 0, held out, under 10 minutes in all (~150 s a run, `MemoryMax=16G`, `GPU_FRAC=0.5`).

- **Upper bounds (labels):** (1) supervised steps-to-goal fit on frame + bank (data check 2); (2) supervised classifier of "ends within k" on frame + bank; (3) supervised classifier of listed event vs. unlisted body-token change on `(s_{t-1}, s_t)`.
- **Trivial baselines:** (1) the same contrastive distance trained on **frame tokens alone** (no memory bank), and steps since the stage began; (2) logistic/MLP scorer on **health + vitals** alone (health alone also reported); (3) plain body-token change magnitude (card 201: AUROC 0.61) and Arm B's ungated state change `|c_t - c_{t-1}|` (card 201: AUROC 0.51).
- **Go, all three:**
  1. **Layout and memory closeness (P2, P10, P12):**
     - Within an inventory stage, rank correlation between `d(s_t, g)` and recorded steps-to-goal (mean over stages) is at least **0.15** above the frame-only distance and above steps since the stage began; **and**
     - **Counterfactual memory check:** on held-out steps where a table or stone is out of view but present in the 25 × 25 bank, clearing the bank increases `d(s_t, g)` on at least **75%** of steps (95% episode-bootstrap CI of the median shift > 0).
  2. **Early-end risk beyond vitals (P5, C6):**
     - AUROC of `-d(s_t, end)` for "ends within 10 steps" and "within 30 steps" beats **health + vitals** alone on `test` (95% episode-bootstrap CI of the difference > 0) and is not below health + vitals on `neglect_test`.
  3. **Event importance via distance jump (P7, P19):**
     - Among all held-out steps where a body token changes, the label-free distance jump `J_t = max_{g in G} |d(s_t, g) - d(s_{t-1}, g)|` separates listed events from unlisted body-token changes at AUROC **≥ 0.70**, beating plain body-token change magnitude (0.61) by at least **0.09** (and Arm B's state change, 0.51, by at least **0.19**).
- **Diagnostics reported (not bars):**
  - Irreversibility check: `d(s_{t+k}, slot_j_at_t)` separating never-undone from undone slot changes (from the previous draft).
  - Ablation with card 201's frozen `c_t` concatenated, to verify that dropping `c_t` loses nothing on bars 1–3.
  - Per-class breakdown of `J_t` across the five event classes (gain, sleep, vital-empty, health drop, death).

**Result of the data check** (seed 0; `runs/203/datacheck_s0.json`, `sup_full_s0.json`, `sup_frame_s0.json`; run 2026-12-03 on the user's go-ahead to run the cards not yet run).

1. **Support is there.** Body tile i shows item i (checked on three items), so "a wood pickaxe is held" is slot 10 showing its token. Stages kept (300 steps, 10 episodes): 2 for the wood pickaxe, 3 for the stone pickaxe, 7 for a table in view. A table is out of view and in the bank on 14,028 held-out steps (79 episodes); stone on 1,485 (26 episodes).
2. **Bar 1's rank correlation is not passable as written.** With labels, steps-to-goal within a stage is fitted at a mean rank correlation of 0.41 from frame and bank, 0.32 from the frame alone, and 0.26 from steps since the stage began. The bank adds 0.09, under the 0.15 the check asked for. The bar was left as written and is reported against this bound.
3. **Deaths.** `test`: 21 deaths (7 in the dark), 231 steps within 10 of one and 651 within 30. `neglect_test`: 24 deaths, 264 and 744 steps. Baselines, AUROC within 10 and within 30: health alone 0.951 and 0.775 on `test`, 0.960 and 0.902 on `neglect_test`; health and vitals (a small network) 0.913 and 0.847, 0.948 and 0.897. Bar 2 is scored against the better of the two.
4. **Goal bank.** 85 distinct body-slot tokens are seen 30 times or more; with "ended", 86 goals. Held-out body-token changes: 2,876 listed, 6,352 unlisted, as card 201 counted.
5. **Added: the night in the recordings.** In the dark the script is closed in on 84% of steps. An early end follows within 30 steps on 0.5% of closed-in dark steps and 23% of open ones (held out: 0% and 14%). The recordings therefore show both how a night is survived and what happens otherwise.

**As built.** `tools/card203/data.py`, `datacheck.py`, `dist.py`. State: an additive read of all 1,250 entries of the bank's window (offset, age, token), the 18 scaled body tokens, the facing; 256 numbers. Goal encoders for the three kinds of goal. MRN head (TMD's equation 9, 32 groups of 8), TMD's equation 7 as the loss with equal goals left out of the denominator, k geometric with mean 50 steps (γ 0.98). 1.07 million parameters, 150 s a fit, 0.37 ms a step. The irreversibility diagnostic ran; the ablation with card 201's `c_t` did not.

**Result of the gate: no-go** (seed 0, held out; `runs/203/gate_*_s0.log`; four fits of 180 s, 6.9 GB GPU, 3.8 GB RAM).

| Bar | Distance, frame and bank | Distance, frame alone | Compared with | Bar |
|---|---|---|---|---|
| 1. Rank correlation with steps-to-goal within a stage | 0.25 | 0.29 | steps since the stage began 0.26; labelled fit 0.41 (0.32 from the frame) | 0.15 above both: **fails** |
| 1. Clearing the bank raises the distance, share of steps | table 17%, stone 83%, pooled 23% | | | 75%: **fails** |
| 2. Ends within 30 steps, `test`, AUROC | 0.802 | 0.891 | health and vitals 0.847; labelled fit 0.830 | above with the interval over 0: **fails** with the bank (frame alone: passes, interval 0.006 to 0.097) |
| 2. Ends within 10 steps, `test` | 0.916 | 0.957 | health alone 0.951 | **fails** (frame alone: no different) |
| 2. `neglect_test`, within 10 and 30 | 0.951, 0.917 | 0.942, 0.919 | 0.960, 0.902 | not below: met within the interval |
| 3. Distance jump tells listed from unlisted changes, AUROC | 0.61 | 0.66 | body-token change 0.61; labelled fit 0.99 | 0.70: **fails** |

- **The bank read memorises episodes.** A bank's contents identify the world, and there are 424 learning episodes. The distance with the bank is worse than without it on every held-out measure, after 16 passes over the data; after 20 s of training it scored 0.895 on "ends within 30". With a table remembered, clearing the bank lowers the distance to "table in view" on 83% of steps: the wrong way.
- **The distance to the end reads the night.** On dark held-out steps it ranks "ends within 30 steps" at AUROC 0.985 to 0.990 (health alone 0.945). Its median is 11.1 by day, 11.6 in the dark when closed in, and 9.8 in the dark in the open.
- **Jumps are not importance.** Going to sleep moves the distances less than a thirst tick does (AUROC 0.29 to 0.40 against unlisted changes); a health drop moves them most (0.74 to 0.77), a gain 0.65 to 0.71. Old tokens are not read as gone for good (irreversibility AUROC 0.51 to 0.52).

Result of the gate, before the main run: no-go; section 6 was not run.

## 6. Success criteria and prediction

Three seeds (caches for seeds 1 and 2 built first if absent, ~5 minutes a seed), held out, under 10 minutes a seed (`MemoryMax=16G`, `GPU_FRAC=0.5`).

1. **Closeness uses remembered layout (P2, P10, P12):** bar 1 (both within-stage rank correlation and counterfactual bank-clear shift) passes on every seed.
2. **Early-end risk adds world danger beyond vitals (P5, C6):** bar 2 passes on the three-seed mean on `test`, and does not fall below health + vitals on `neglect_test`.
3. **Distance jumps mark important events without labels or $L_0$ gating (P7, P19):** bar 3 passes on every seed, with inference ≤ **1.0 ms/step** (P17).

**Prediction.** Bar 3 is the most informative test and has a real chance of passing cleanly: gaining wood/stone/pickaxe or losing health directly changes future reachability of goals in `G` and of `end`, whereas routine hunger/thirst ticks barely shift them. Bar 1's counterfactual check should pass if the wide bank read trains cleanly, though within-stage rank correlation may be tight if the recording script follows regular paths. Bar 2 is the riskiest: beating health + vitals on `test` requires reading nearby/remembered mobs cleanly from only 21 held-out deaths in `test`, which gives a wide bootstrap interval. Budget: ~35 minutes total across three seeds, no single run over 10 minutes.

## 7. Result

**Fail at the gate (seed 0); the three-seed run was not made.** Tables and readings are in section 5.

| | Result | Compared with | Bar |
|---|---|---|---|
| 1. Closeness within a stage, frame and bank | 0.25 | steps since the stage began 0.26; frame alone 0.29 | 0.15 above both |
| 1. Bank cleared raises the distance | 23% of steps | | 75% |
| 2. Ends within 30 steps on `test` | 0.802 with the bank, 0.891 without | health and vitals 0.847 | above, interval over 0 |
| 3. Distance jumps | 0.61 with the bank, 0.66 without | body-token change 0.61 | 0.70 |
| Speed | 0.37 ms a step | | 1.0 ms |

## 8. Decision

**Revise.** One distance over single-token goals is learned in 150 s, and its distance to the end of the episode does what the series needs of it: from the frame's tokens it beats health and vitals on ordinary play and reads a night in the open against a night closed in. The three bars fail as written.

1. **The bank must not be an episode's fingerprint.** The read is kept; it needs training in which memory varies apart from the world (the bank cleared or cut at random) and more worlds than 424. The next card that reads the bank does both and checks the bank-cleared case again.
2. **Steps-to-goal within a stage is a weak target here** (0.41 with labels). Whether memory is used is better judged by acting: reaching a remembered table or stone with the bank against without it (card 202).
3. **Importance is not a jump in distance.** Bar 3's idea is dropped, not retried. What is important is left to what changes the reachable goals for long (GOAL P19), which needs the action-conditioned distance of the next cards.
