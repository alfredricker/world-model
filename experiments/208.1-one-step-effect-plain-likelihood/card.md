---
id: "208.1"
title: one-step effect on tokens with plain likelihood
rung: 7
serves: [P6, C6, P21, P2, C1, C2, P17]
status: done
verdict: fail (no-go at gate)
arch_version: cr5
date: 2026-12-04
---

# 208.1: one-step effect on tokens with plain likelihood

Roadmap step 1 (System 1, one step), rung 7. Approved by the user 2026-12-04 ("approve and run card 208.1"). Revision of [card 208](../208-one-step-effect-on-tokens/card.md), which failed its feasibility gate on two flaws in its own design rather than in the model or state.

**What card 208 showed.** Told the simulator labels on seed 0 by day, the one-step network learned arrival (AUROC 1.00, move choice 97.9%), pose (99.4% of blocked moves, 99.99% of free moves), and changed interaction targets (98.3%) in 400 seconds—fixing the bottleneck that stalled [card 202.2](../202.2-closeness-by-propagation/card.md) (arrival AUROC 0.69, move choice 56%). Two design flaws broke the gate: (1) averaging changed and unchanged targets separately up-weighted rare changes so strongly that the model predicted a change on 93.4% of steps where nothing changed (bar: 2%); (2) the "every move goes through" baseline scored 0.97 AUROC and 100% move choice on arrival, passing card 208's 0.95 bar without knowing what blocks a move.

## 1. Question

Trained with plain unweighted loss (every position, body slot, and step weighted alike), does one action-conditioned network over tokens and the map-shaped token bank predict next world tokens, next body tokens, and pose change accurately enough to beat "every move goes through" on blocked arrivals while keeping false-change predictions below 2%? Rung 7, Roadmap step 1; serves P6 (action consequences), C6 (scored on consequences, not pixels), P21 (one imagined effect at a time), and P2.

## 2. What changes

No architecture or input change from [card 208](../208-one-step-effect-on-tokens/card.md). Two training and evaluation fixes only:

```
before (card 208)
  loss      world, body, and pose losses each split into changed vs. unchanged (or blocked vs. free)
            and averaged apart -> forecasts random changes on 93.4% of unchanged steps
  bar 1     arrival AUROC >= 0.95, four-move >= 90% -> passed by "every move goes through" (0.97, 100%)

after (card 208.1)
  loss      plain unweighted mean over every observed target per step (tools/card208/step.py --plain):
            62 world tokens (squared error on unit tokens), 16 used body slots (squared error),
            and pose shift + next facing (squared error). No re-weighting of changed targets.
  bar 1     arrival AUROC >= 0.985 (above 0.97) AND blocked-arrival accuracy >= 90% (on arrival rows
            where the move toward the target is blocked, predicting no arrival; baseline 0%).
```

- **Why this** (CHARTER rule 0, [LESSONS.md](../../LESSONS.md)). A proper unweighted likelihood neither ignores deterministic rare changes (`do`, `place`, `make`) nor hallucinates random ones (vital ticks, wandering mobs). Putting blocked arrivals directly in criterion 1 ensures the model actually learns collision physics rather than assuming every move succeeds.
- **Dark slices stay without a bar.** Card 208's data check proved that in the dark, card 181's frozen encoder matches an unchanged tile to itself on only 9–16% of steps (vs. 99.2%+ by day). Dark metrics are logged for reference, and repairing dark perception is a separate card required before any night test.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Pose change is a small shift and facing in the adapter's frame | holds (3D shift, yaw, pitch) | holds (one cell or none) | no body; zero | holds (odometry) | general; frame is the adapter's |
| Imagined view is predicted tokens read around the predicted pose | holds | holds | holds, pose fixed | holds | general; placement is the adapter's rule |
| One action is one world step with local change | several frames/action | holds | holds | several frames/action | adapter (frameskip) |
| Bank read as a 25 × 25 grid via convolutions | no | holds | holds | no | environment-specific, declared in card 202.1; attention over `(p, z, t)` replaces it |
| Tokens of an unchanged position match across steps | holds by day | holds by day; fails in dark | holds | holds under steady light | adapter's limit; dark encoder repair follows |
| Experience contains both successful and blocked/failed actions | own play | 15% random actions in recordings | own play | own play | declared (C3); verified in card 208 |

## 3. Dependencies

- Frozen card 181 encoder (`runs/181/enc_b_s{0,1,2}.pt`), card 201 token bank, and card 202 state/conv read (97.9% from memory when told the answer, card 202.1).
- Card 208's data check (`runs/208/datacheck_s0.json`) and codebase (`tools/card208/step.py --plain`).
- DINO-WM (`dino-wm`, [LITERATURE.md](../../LITERATURE.md)): frozen patch tokens, action-conditioned one-step teacher-forced transition model.

## 4. Data check

Reuses card 208's completed data check on seed 0 (`runs/208/datacheck_s0.json`): all daylight slices are supported (10,401 training / 1,144 held-out blocked moves; 28,481 / 3,122 `do` effects; 3,600 / 393 `place` effects; 2,002 / 233 `make` effects), daylight unchanged tokens match 99.2–99.999% of the time, and bank-recovered pose shifts match stored shifts on 468,147 of 468,147 steps.

**One new check before the gate:** count how many of the 7,647 daylight arrival rows (a tree, stone, water, or table two cells away) have the taken move blocked. If fewer than 100 held-out rows are blocked, broaden the blocked-arrival check to all daylight steps where a target is 2–3 cells away and the taken move is blocked (threshold declared before training).

**Result (`runs/208.1/baselines_s0.json`, before any fit).** Of the 7,647 daylight held-out arrival rows, the move taken is blocked on 371. On 184 of those the move would have put the target beside the agent had it gone through; these 184 are the **blocked-arrival rows** (37 more in the dark, no bar). That is above 100, so the check is not broadened. **The measure, fixed before the gate:** on those 184 rows, the share where the imagined state does not show the target beside the agent (the same read and cut as arrival: cosine 0.995 for tokens, probability 0.5 for labels). The target arrives on 0 of the 184. Under it: every move goes through 0% (arrival AUROC 0.972, four-move 100%); nothing changes 100% (AUROC 0.51, four-move 41.9%); the true next tokens 100% (AUROC 1.00).

## 5. Feasibility gate

Seed 0, daylight held-out worlds, each fit under 10 minutes (`--secs 400`, `MEMMAX=24G`, `GPU_FRAC=0.5`).

- **Upper bound (labels, `--target lab --plain`):** must pass every bar of section 6, confirming plain likelihood eliminates card 208's 93.4% false-change rate without losing changed interaction targets or blocked moves.
- **Trivial baselines:**
  - *Nothing changes:* fails arrival, free moves, and changed interactions.
  - *Every move goes through:* fails blocked-arrival accuracy (0%), blocked pose (0%), and changed interactions (0%).
  - *Action withheld (`--target tok --noact --plain`):* fails four-move choice and scores at least 20 points below the full model on changed interactions.
- **Go:** upper bound passes all three criteria and every trivial baseline fails at least one.

## 6. Success criteria and prediction

Three seeds (card 181's three encoders), one plain-likelihood token fit (`--target tok --plain`) each on the recordings, scored on daylight held-out worlds. Bars apply to the three-seed mean, with every seed within 5 points of the bar.

1. **Arrival and collision physics (P6, P21).** On daylight arrival rows (target two cells away): overall arrival AUROC **≥ 0.985** (every-move-goes-through: 0.97; card 202.2: 0.69), blocked-arrival accuracy **≥ 90%** (every-move-goes-through: 0%), and four-move preferred move brings the target nearer **≥ 95%** (chance: 41.8%; card 202.2: 56%).
2. **Pose prediction (P6).** Blocked moves predicted as no shift **≥ 95%** and free moves predicted as the true shift **≥ 99%** (every-move-goes-through: 0% and 100%; series 105 misplaced 15–24% of blocked moves).
3. **Interactions without hallucination (P6, C6).** On daylight `do`, `place`, and `make` steps: changed targets matched **≥ 80%** (nothing-changes: 0%) and false change predicted where nothing changed **≤ 2%** (card 208 up-weighted: 93.4%). Action-withheld changed-target match must be at least 20 points lower.

**Reported without a bar:** dark slices; transfer to card 202's own play (`dag1–5`, seed 0); overall fraction of all 62 predicted world tokens and 18 body tokens matching the observed next tokens (needed before chaining closeness onto imagined states); milliseconds per step.

**Prediction.** Plain likelihood should drop the false-change rate from 93.4% to < 1% while keeping pose (blocked ~98%, free ~99.9%) and arrival (AUROC ~0.995, blocked arrival ~95%) high. The main risk is whether unweighted loss still recalls rare `make` changes (2,002 of 468,971 steps) above the 80% combined interaction bar; if `make` drops while `do` and `place` pass, that will show cleanly in the per-action breakdown.

**Budget.** Data check (< 30 s), 2 gate fits (`lab --plain`, `tok --noact --plain`) + 3 main token fits (`tok --plain`, seeds 0–2), ~7 minutes each; ~40 minutes total, every individual run under 10 minutes.

**What follows if kept (not this card).** Two immediate unblocked steps: (1) **Closeness over imagined next states** (Roadmap step 3, scored on card 202.1's offline and live trials, with goal-against-bank matching as an arm), and (2) **Repairing card 181's encoder in the dark** so token stability matches daytime before any night-survival card runs.

## 7. Result

**No-go at the gate.** The label-told upper bound misses two bars, so the three-seed main run was not made. The token model was fitted on seed 0 only, because the gate compares the action-withheld baseline with it. Seed 0, daylight, held-out worlds (`runs/208.1/`, `results.json`):

| Predictor | Arrival AUROC | Blocked arrivals seen | Chosen move brings nearer | Blocked moves seen | Free moves right | Changed targets matched | Change predicted where none |
|---|---|---|---|---|---|---|---|
| Nothing changes | 0.51 | 100% | 41.9% | 100% | 0% | 0% | 0.4% |
| Every move goes through | 0.972 | **0%** | 100% | 0% | 100% | 0% | 0.4% |
| Action withheld (tokens, plain) | 0.77 | 97.3% | 41.9% | 85.7% | 60.4% | 43.6% | 32.8% |
| True next tokens (the measure's ceiling) | 1.00 | 100% | | 100% | 100% | 100% | 0.5% |
| **Told the labels, plain (upper bound)** | 0.998 | 94.6% | 97.9% | **94.3%** | 99.93% | 88.0% | **8.8%** |
| Tokens, plain, 6,911 iterations | 0.999 | 97.3% | 98.2% | 97.8% | 100.0% | 78.2% | 25.2% |
| **Tokens, plain, 12,735 iterations** | 0.999 | 98.9% | 98.0% | 98.9% | 100.0% | 82.4% | **25.2%** |
| Bar | 0.985 | 90% | 95% | 95% | 99% | 80% | 2% |

Rows: 7,647 arrival steps, 184 blocked arrivals, 902 blocked and 15,232 free moves, 4,763 changed targets, 2,030 steps where nothing changed. The two token rows are the same command run twice: the first got half the iterations in its 400 seconds, for a reason not found, so it was repeated.

1. **Every trivial baseline fails a bar, as the gate asks.** "Every move goes through" now fails criterion 1 (0% of blocked arrivals). With the action withheld, changed targets are matched 38.8 points lower than with it (bar 20).
2. **The upper bound misses two bars.** It predicts a change on 8.8% of the steps where nothing changed (card 208's weighting: 93.4%; bar 2%), and it sees 94.3% of blocked moves (bar 95%).
   - **False changes sit where the state does not decide the outcome.** 113 of the 179 are a `do` facing a cow or a zombie (72% of such steps at a cow, 11% at a zombie). Whether the creature is gone at the next step depends on how many hits it has taken and on its own step, and the state shows neither. On the other 1,574 steps the rate is 4.2%, still above the bar.
   - **Blocked moves: water.** 31 of the 51 misses are moves into water (74.6% seen of 122; every other blocker 98% or more). The token fit sees 100% of them.
   - **Rare changes are learned more slowly than in card 208.** `place` targets are matched on 55% and `make` on 80% (`do` 94.5%); card 208's weighting matched 98.3% of all three together in the same time.
3. **The token model passes criteria 1 and 2 on seed 0, in both runs.** Arrival 0.999, blocked arrivals 97 to 99%, the chosen move 98%, blocked moves 98 to 99%, free moves 100%. Card 202.2 had 0.69 and 56% on the same rows. This is the part the closeness needs, on one seed.
4. **The token model fails criterion 3 on false changes: 25.2% in both runs.** 441 of the 511 are a faced creature: every `do` at a cow (106 of 106) and 93% at a zombie. A squared error averages "the creature stays" with "it is gone", and the average matches neither token. On the other 1,563 steps the rate is 4.5%, as with labels. Changed targets rise with training, 78.2% to 82.4% (`do` 89%, `make` 79%, `place` 47%).

**Reported without a bar** (the first token run unless said):
- **Own play** (card 202's `dag1–5`, 334,000 steps, no labels): blocked moves seen 82.8% of 7,785 by day (recordings 97.8%), free moves 99.99%.
- **Share of predicted world tokens that match**, by day: unchanged in view 98.6%, unchanged from the bank 98.6%, never seen 38%, changed at an interaction 24%, changed otherwise 16% (30% and 24% in the second run).
- **Body tokens** within the 0.01 tolerance where a count changed: 38% and 49%.
- **Dark:** arrival 0.997, blocked moves 97.0%, free moves 99.96%; world tokens match on 11 to 21% (the encoder, card 208's data check).
- **Time:** 1.0 ms a step.

### As built

- `tools/card208/step.py --plain --out 208.1` (the file name now carries `_plain`); `--own` names the own-play sets. Fits ran at a batch of 256, as card 208's.
- Blocked-arrival rows are counted in `arrival()`; `tools/card208_1/diag.py` splits false changes by action and faced kind, and blocked moves by blocker.
- Card 208's three "diagnostics not yet read" never finished: only a partial log exists. This card's fits replace them.

## 8. Decision

**Revise.** Plain weighting is right for moves and wrong as a point prediction for outcomes the state does not decide.
- **Kept:** the token model's moves. Arrival, blocked arrivals and the pose pass on seed 0; seeds 1 and 2 are unrun.
- **To revise:** a prediction for the faced position and the body that is a likelihood over possible next tokens, not their average ([LESSONS.md](../../LESSONS.md): "score the next code by its likelihood"); and a false-change measure that scores faced creatures apart, with its bar set from the label-told fit, which reaches 4.2% elsewhere, not 2%.
- **Open for the user:** whether the closeness over imagined next states waits for that revision. It reads moves, which pass; own play's blocked moves (82.8%) are the risk it would meet first.
