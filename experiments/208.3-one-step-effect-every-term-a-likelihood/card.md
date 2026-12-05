---
id: "208.3"
title: one-step effect on tokens, every term of the loss a likelihood
rung: 7
serves: [P6, P5, C6, P21, P2, C1, C2, P17]
status: done
verdict: fail (criterion 4 of 4)
arch_version: cr5
date: 2026-12-04
---

# 208.3: every term a likelihood

Roadmap step 1 (System 1, one step), rung 7. Revision of [card 208.2](../208.2-one-step-effect-likelihood-of-the-next-code/card.md), drafted on the user's message of 2026-12-04 (a review of card 208.2 with three recommendations, quoted in section 2). Approved by the user 2026-12-04 ("approved").

**What card 208.2 left.** Scored by the likelihood of the next token's code, the model learned the interactions (90.3% of changed targets, `place` 84%, the imagined body token exact on 92.9% of changed counts) and lost the moves: it saw 42.8% of blocked moves (bar 95%; squared error 98.9%). The pose's squared error was one term beside 78 cross-entropies at a temperature near 0.01, and it was drowned. A diagnostic on seed 0 that made the pose's error a likelihood with a learned spread saw 99.8% of blocked moves, with every other measure within 0.3 points of its bar. That was one seed, read after the result.

## 1. Question

With the pose's error scored as a likelihood like every other term, does the one-step model pass card 208.2's four criteria on three seeds: moves, interactions where the state decides, and a calibrated probability where it does not? Rung 7, Roadmap step 1. Serves P6, P5, C6 and P21.

## 2. What changes

One component, the training rule of card 208.2's model. The network, inputs, codes and batches are card 208.2's.

```
before (card 208.2)
  pose      squared error, weight 1: drowned beside 78 cross-entropies
  targets   every world token seen next, by day or in the dark, named by its nearest code
  codes     near-duplicates merged once: 7 pairs of codes still within the tolerance of each other
  length    400 seconds: 6,900 to 14,000 iterations, as the machine allowed

after (card 208.3)
  pose      -log N(error; 0, sigma^2) over its 4 numbers, sigma learned, not below 0.02 (--poselik)
  targets   a world token with no code within the match tolerance has no code, and carries no term (--codemask)
  codes     merged until no two codes lie within the tolerance of each other (codes.py --iterate)
  length    13,000 iterations (--iters), with a cap of 1,300 seconds
scoring     a `do` at grass is counted with the outcomes the state does not decide
```

- **Why the pose as a likelihood** (rule 0; [LESSONS.md](../../LESSONS.md): "make every term a likelihood"). The codes' temperature is learned, so their term sets its own scale; the pose's did not. A learned spread gives it the same: as the error falls the spread falls and the term's weight rises. The floor of 0.02 of a cell stops the weight growing without bound once the error is near zero; it is the resolution below which a difference of pose means nothing here, and belongs to the adapter. In card 208.2's diagnostic the spread ended at 0.024, above the floor. The final spread is logged.
- **Why targets without a code are dropped** (the review's recommendation: "mask out world-token targets whose nearest code has cos ≤ TH ... keep dark slices unbarred"). In the dark 7% of tokens lie within tolerance of a code. Naming the other 93% by their nearest code trains the model on noise, on 39% of steps. The rule reads only tokens; it needs no daylight flag. Body tokens and the pose are trained on every step, as before.
- **Why the merge runs to the end** (the review's recommendation on the zombie's probability: "keep the 10-point bar as-is ... or iterate merge() to convergence"). Both are done. It removes 4 to 9 codes of 124 to 137 per seed. It does not close the leak by itself: 46 to 66 codes still have another within a cosine of 0.99, which the tolerance of 0.995 keeps apart.
- **Why `do` at grass moves** (the review's recommendation: "move it to undecided"). Grass gives a sapling at random: something changes on 11.4% of 1,459 such steps in the recordings and 14.8% of 128 held out. Card 208.2 counted its 100 no-change steps as decided, and they were its largest share of false changes.
- **Three changes to one rule, and how they are told apart.** Card 208.2's diagnostic fit is the pose change alone, already run. If this card misses where that fit passed, the dropped targets or the merged codes are the cause.
- **CHARTER, Current direction:** unchanged from card 208.2 (one vector out in the encoder's space, codes as the encoder's own clusters, no list of kinds of change).

### Portability check (CHARTER rule 9)

Card 208.2's table stands. Added here:

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| The pose's error has one spread, with a floor at the sensor's resolution | holds (floor from the game's pose) | holds (0.02 of a cell) | no body | holds (odometry's noise) | general; the floor is the adapter's |
| A token far from every code has no target | holds once a quantiser covers the encoder | by day; in the dark 93% of tokens go untrained | holds | holds once covered | general rule; what it leaves untrained is the adapter's limit (the dark repair card) |

## 3. Dependencies

- Card 208.2: the model, the loss over codes, the batches, the measures and its fits (`runs/208.2/`), its seed-0 diagnostic above all.
- Cards 181, 201, 202 and 105.8, as in card 208.2.

## 4. Data check

Done while drafting, no model trained (`runs/208.3/datacheck_s{0,1,2}.json`, `codes_s*.pt`).

1. **Codes after merging to the end:** 128, 129 and 117 world codes (137, 133, 124 before), no two within tolerance of each other; 81 body codes. On held-out daylight worlds 99.7 to 99.8% of tokens lie within tolerance of a code, a code names one kind on 100%, an unchanged position keeps its code on 99.5 to 99.7% of steps and a changed one changes code on 99.9% or more. In the dark 7%.
2. **What `do` changes, by what is faced** (recordings, daylight, seed 0): water 99.7% of 13,772 steps, a tree 100% of 8,244, stone 95.4% of 4,281, a cow 66.5% of 4,319, a zombie 35.5% of 6,183, grass 11.4% of 1,459. Held out: cow 66.2%, zombie 33.2%, grass 14.8%. The recordings and the held-out worlds agree, so a calibrated model can match both.
3. **Rows** (seed 0, daylight, held out): as card 208.2 for arrival and pose. Where the state decides, without `do` at grass: 4,557 changed targets and 1,443 steps where nothing changed.
4. **Time:** a 600-iteration smoke fit ran at 33 iterations a second, so 13,000 take about 6.5 minutes, or 13 when the machine runs at half speed. A fit may then pass 10 minutes, which is why this card needs approval before any fit.

## 5. Feasibility gate

Seed 0, daylight, held-out worlds; 13,000 iterations a fit.

- **Upper bound, told the labels,** with the pose as a likelihood and the same batches (`--target lab --plain --balance --poselik`). It must pass **all four** criteria, the pose included this time.
- **The codebook's own loss:** the true next tokens replaced by their codes, by the same measures; it must pass every criterion that reads a token.
- **Trivial baselines,** each failing at least one criterion: nothing changes; every move goes through; the token model with the action withheld (refitted under this card's rule).
- **Go:** all hold. If the label-told fit misses a bar, the card stops.

## 6. Success criteria and prediction

Three seeds, one fit each (`--target tok --plain --loss code --codemask --balance --poselik --und grass`), daylight held-out worlds. Bars are card 208.2's, for the mean of the seeds, every seed within 5 points.

1. **Arrival (P6, P21).** AUROC at least 0.985, blocked arrivals seen on at least 90%, the preferred of four moves brings the target nearer on at least 95%.
2. **Pose (P6).** Blocked moves predicted as no shift on at least 95%, free moves as the true shift on at least 99%.
3. **Where the state decides (P6, C6).** On `do`, `place` and `make` with no creature or other object faced, and not a `do` at grass: changed targets matched on at least 80% overall and 70% for each action; a change predicted where none happened on at most 5%; the imagined body token within tolerance on at least 75% of changed counts; with the action withheld, changed targets at least 20 points lower.
4. **Where the state does not decide (P5).** On `do` facing a cow or a zombie: the mean probability given to "the faced position's token changes" within 10 points of how often it does, for each apart; on steps where nothing changed, a change is the most probable outcome on at most 10 points more than for the label-told fit.

**Decision rule, set now.** Keep if all four pass. Any miss is a revise, however small.

**Reported, no bar:** the probability that the faced kind is gone (mass on codes of another kind) against how often it is; `do` at grass; dark slices; own play (`dag1–5`, seed 0); the share of imagined world tokens that match, by group; the final spread and temperatures; iterations and seconds a fit.

**Prediction.** Criteria 1 and 2 pass: the diagnostic saw 99.8% of blocked moves and 100% of blocked arrivals. Criterion 3's matched targets pass (95% in the diagnostic). **Two bars are within half a point in the diagnostic, and either may miss:** false changes where the state decides (4.7% once grass is removed; bar 5%), and the zombie's probability (10.3 points off; bar 10). The leak to neighbouring zombie codes that makes the second is not removed by this card. What dropping the dark's targets does to either is not known: most zombies are met at night.

**Budget.** Codebooks done. Two gate fits and three main fits, 13,000 iterations each: 35 minutes at full speed, 70 if every fit runs at half speed; no fit over 25 minutes (the run's time limit).

**What follows if kept (not this card).** The closeness over imagined next states (Roadmap step 3); the encoder's reading of the dark before any night test.

## 7. Result

**Criteria 1 to 3 pass on all three seeds; criterion 4 misses, so by the rule set in section 6 the card fails.** The model predicts moves and the interactions the state decides; its probability at a zombie is 13 points too high. Daylight, held-out worlds; every fit ran its 13,000 iterations (381 to 402 seconds) (`runs/208.3/`, `results.json`):

| Measure | Bar | Told the labels (gate) | Seed 0 | Seed 1 | Seed 2 | Mean | |
|---|---|---|---|---|---|---|---|
| 1. Arrival AUROC | 0.985 | 1.000 | 1.000 | 1.000 | 0.998 | 0.999 | pass |
| 1. Blocked arrivals seen | 90% | 100% | 100% | 100% | 100% | 100% | pass |
| 1. Chosen move brings nearer | 95% | 97.8% | 97.6% | 97.4% | 97.7% | 97.6% | pass |
| 2. Blocked moves seen | 95% | 99.8% | 99.6% | 99.4% | 99.2% | 99.4% | pass |
| 2. Free moves right | 99% | 100% | 100% | 100% | 100% | 100% | pass |
| 3. Changed targets matched | 80% | 94.8% | 96.3% | 96.7% | 96.4% | 96.5% | pass |
| 3. `do` / `place` / `make` | 70% each | 97 / 84 / 92% | 98 / 92 / 93% | 98 / 95 / 93% | 98 / 92 / 92% | 98 / 93 / 92% | pass |
| 3. Change predicted where none | ≤ 5% | 2.4% | 3.5% | 4.9% | 4.6% | 4.3% | pass |
| 3. Imagined body token within tolerance | 75% | 97.7% | 97.3% | 96.6% | 97.0% | 97.0% | pass |
| 4. Probability at a cow, off by | ≤ 10 points | 3.0 | 1.4 | 0.2 | 4.7 | 2.1 | pass |
| 4. Probability at a zombie, off by | ≤ 10 points | 2.2 | 16.2 | 13.9 | 9.1 | **13.1** | miss |
| 4. False change at a creature | ≤ 43.1% | 33.1% | 45.6% | 47.4% | 40.6% | **44.5%** | miss |

1. **The gate was go on all four criteria.** The label-told fit with the pose as a likelihood sees 99.8% of blocked moves (card 208.2's: 92.5%). The true next tokens replaced by their codes pass every token measure. Each trivial baseline fails: with the action withheld, arrival AUROC is 0.52 and changed targets 52.2%, 44 points under the token model.
2. **Moves are back, and better than under squared error.** Blocked moves 99.4% (card 208.2: 42.8%; card 208.1: 98.9% on one seed), every blocker at 96% or more in every seed. The pose's spread ended at 0.038 to 0.044, above its floor, so it was learned.
3. **Interactions where the state decides pass with room.** 96.5% of changed targets (card 208.2: 90.3%), `place` 93% (84%), false changes 4.3% (7.5%). The largest single share of the false changes left is one action, placing a table on grass: predicted to work on 15, 22 and 17 of 35 steps where it did not (of about 50, 71 and 67 false changes in all). Not diagnosed.
4. **The cow is calibrated; the zombie is not.** At a zombie the model gives "the faced token changes" 0.42 to 0.49 where it happens on 0.33. Three things add up, by the breakdown of each fit:
   - **The codebook's own loss, 3.5 points.** With the true next codes the same read gives 0.367: some zombie codes lie outside the tolerance of the token they name.
   - **Mass on neighbouring zombie codes:** 13%, 6% and 5% of the mass, where the next token is one on 3%, 5% and 1% of steps. Merging the codes to the end did not remove it, as section 2 expected.
   - **The zombie judged gone too often** in seed 1 (0.43 against 0.33).
5. **Read as "the creature is gone" (no bar), the model is inside 10 points in every seed:** cow off by 4.1, 0.9 and 2.7 points, zombie by 2.9, 9.4 and 4.0 (means 2.6 and 5.4).

**Reported without a bar.**
- **Own play** (`dag1–5`, seed 0): blocked moves seen 83.8% of 7,785 by day (card 208.1: 82.8%), free moves 100%. The gap to the recordings stays.
- **Dark:** blocked moves 99.0, 99.5 and 96.5%, free 100%. Arrival AUROC 0.45: the read needs a code within tolerance of the target, and in the dark 7% of tokens have one.
- **Imagined world tokens that match,** by day: unchanged 99.3 to 99.8%, never seen 77%, changed at an interaction 59%, changed otherwise 47%.
- **`do` at grass:** a change predicted on 1, 3 and 9 of 100 steps where none happened.
- **Time:** 1.0 ms a step. Temperatures 0.009 (world) and 0.09 to 0.13 (body).

### As built

- `tools/card208/step.py --loss code --codemask --balance --poselik --iters 13000 --und grass`, with `runs/208.3/codes_s*.pt` from `tools/card208_2/codes.py --iterate`.
- The kind-level read in `step.py` samples the codes' kinds too thinly and is wrong for seed 2; the figures in point 5 come from `tools/card208_1/diag.py`, which reads every held-out token.
- Budgeting in iterations worked: no fit ran slow this time, so the half-speed runs of cards 208.1 and 208.2 stay unexplained.

## 8. Decision

**Revise,** by the rule set before the run: criterion 4 misses on the zombie's probability (13.1 points, bar 10) and on false changes at a creature (44.5%, bar 43.1%).
- **Passed on three seeds, and what the next card needs:** arrival, the pose, and the interactions the state decides (criteria 1 to 3).
- **Not passed:** a calibrated probability for the faced token at a zombie.
- **For the user to rule on.** Either (a) the closeness over imagined next states goes ahead on criteria 1 to 3, with the zombie's probability recorded as a known limit: that card reads the most probable token and the pose, not the probability; or (b) a card on the codes first (one code per token cluster wide enough to hold a kind's variants, or a temperature of its own for each code), since the miss is in how codes are found and scored and not in the transition model.
- **The user's ruling, 2026-12-04:** (a). The closeness card goes ahead ([card 209](../209-closeness-over-imagined-next-states/card.md)), and the zombie's probability is recorded as a known limit of the one-step model: read at the level of codes it is 13 points high; read as "the creature is gone" it is within 5.4. It goes into ARCHITECTURE's known limits with the version that first adopts this model.
