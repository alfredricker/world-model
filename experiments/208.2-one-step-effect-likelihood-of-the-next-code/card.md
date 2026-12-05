---
id: "208.2"
title: one-step effect on tokens, scored by the likelihood of the next code
rung: 7
serves: [P6, P5, C6, P21, P2, C1, C2, P17]
status: done
verdict: fail
arch_version: cr5
date: 2026-12-04
---

# 208.2: the likelihood of the next code

Roadmap step 1 (System 1, one step), rung 7. Revision of [card 208.1](../208.1-one-step-effect-plain-likelihood/card.md), drafted on the user's go-ahead of 2026-12-04 ("let's do this option A"). Approved by the user 2026-12-04 ("approved").

**What card 208.1 left.** With every target weighted alike, the one-step model learned moves on seed 0: arrival AUROC 0.999, 98.9% of blocked moves, 100% of free ones. It failed on false changes: it predicted a change on 25.2% of interaction steps where none happened (bar 2%), and 441 of those 511 were a `do` facing a cow or a zombie. Whether the creature is still there next step depends on hits it has taken and on its own step, which the state does not show. A squared error answers with the average of "stays" and "gone", a vector that matches neither. The same fit also learned rare certain changes slowly (`place` matched 47%; told the labels, 55%).

**This path was walked once before.** In October, on Crafter with the hand-built stack, a weighted squared error forecast random changes ([105.2](../archive/105.2-one-model-crafter-places/card.md)), a plain one never learned rare certain ones ([105.7](../archive/105.7-plain-loss/card.md)), and scoring the predicted vector by the likelihood of the next code fixed both ([105.8](../archive/105.8-likelihood-of-the-next-code/card.md): 83 to 87% of `do`'s changes right against 0%, no-op steps 94 to 96% right against 45%). Card 105.8 failed on moves, because its view was placed by matching; the pose now comes from proprioception (105.10), and card 208.1's moves pass.

## 1. Question

If the model's predicted vector is scored by the likelihood of the next token's code, does it (a) keep card 208.1's moves, (b) learn `do`, `place` and `make` where the state decides the outcome, and (c) give a calibrated probability, not a blur, where the state does not decide it? Rung 7, Roadmap step 1. Serves P6 (action consequences), P5 (calibrated uncertainty), C6 and P21 (one imagined effect at a time).

## 2. What changes

One component: the training rule of the one-step model. The network, its inputs and the state are card 208's.

```
before (card 208.1)
  output    one vector per map position and per body slot
  loss      squared error to the next token, every target weighted alike
  imagined  the predicted vector itself: an average where two outcomes are possible
  batches   steps drawn uniformly: `place` and `make` are 5% of them

after (card 208.2)
  codes     found from the frozen encoder's tokens alone: a token beyond the match tolerance of every code so far
            starts a new code; a code is the mean of its members (tools/card208_2/codes.py). No label is used.
  output    the same one vector per position and slot (no second head)
  loss      -log p(next code), with p(c) proportional to exp(-|v - m_c|^2 / tau): v the predicted vector, m_c the
            code, tau learned. Every target weighted alike; the pose's change by squared error, as before.
  imagined  the most probable code's vector, with its probability kept
  batches   half of each batch uniform, half drawn evenly over the 17 actions
```

- **Why a likelihood** (rule 0; [LESSONS.md](../../LESSONS.md): "a loss must neither drop rare certain changes nor forecast random ones; score the next code by its likelihood"). A proper scoring rule favours no outcome. Where two outcomes are possible it is minimised by their true probabilities, so the answer is "gone with probability 0.66", and the imagined token is one real token. The form is card 105.8's: a softmax of negative distances to prototypes (Snell, Swersky and Zemel 2017, in [LITERATURE.md](../../LITERATURE.md)).
- **Why batches drawn evenly over actions.** Card 208.1's label-told fit matched 55% of `place` targets in 400 seconds; card 208's, with changes weighted up, 98.3% of all changes. Weighting by the *outcome* is what made card 208 forecast changes. Drawing by the *action* is a weighting by the input: it changes how often a kind of step is seen, and leaves what follows a given state and action untouched. The gate separates the two parts with labels: card 208.1's label-told fit is the uniform arm, already run.
- **CHARTER, Current direction.** "One encoder ... what is ruled out is a second representation beside the encoder's, such as a separate encoder or output head": the output stays one vector in the encoder's space. "Codes quantise them" and "what a code means is never engineered": the codes are the encoder's own clusters. No list of kinds of change is written.
- **Declared limit: one distribution per token.** "The cow is gone" and "food rose" are scored apart, not as one joint outcome (as in card 105.8).
- **The brain's counterpart.** The hippocampus does not average two possible futures; it alternates between them cycle by cycle (Kay et al. 2020, Cell). Each alternative stays a state the animal could be in.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Tokens fall into codes that can be found at the match tolerance | no (continuous patch features) | by day (99.9% of held-out tokens); not in the dark (7%) | holds (colours) | no | perception's (adapter): there a learned quantiser of the frozen encoder supplies the codes. The brain's part, a likelihood over perception's codes, is general |
| One distribution per token, not joint | holds | holds | holds | holds | declared limit |
| Steps can be drawn evenly over actions | discrete actions: holds | holds | holds | continuous actions: no | declared (C3); a data policy, removed when own play supplies the variety |
| Pose change is a small shift and a facing | holds | holds | no body; zero | holds | general (card 208) |
| The bank is read as a 25 × 25 grid by convolutions | no | holds | holds | no | environment-specific, declared in card 202.1 |
| Tokens of an unchanged position match across steps | by day | by day; not in the dark | holds | under steady light | adapter's limit; the dark repair is its own card |

## 3. Dependencies

- Card 208.1: the model, its measures and `tools/card208/step.py`; its fits are the comparison (`runs/208.1/`).
- Card 181's encoder, card 201's bank, card 202's state and map-shaped read.
- Card 105.8's loss; prototypical networks (Snell et al. 2017, LITERATURE.md).

## 4. Data check

Done while drafting, seed 0, no model trained (`runs/208.2/datacheck_s0.json`, `codes_s0.pt`).

1. **Do codes name the tokens?** Yes, by day. From 3.7 million daylight training tokens: 137 world codes, 23 of which hold 99% of tokens (70 are arrows in flight; cows, zombies and skeletons have 10 each). On held-out daylight worlds 99.91% of tokens lie within the match tolerance (cosine 0.995) of a code, and a code names one simulator kind on 100%. An unchanged position keeps its code on 99.2% of steps; a changed one changes code on 100%. Body: 81 codes; 99.97% within tolerance; within its slot a code names one count on 99.97%. **In the dark** 7% of world tokens lie within tolerance, so dark slices carry no bar, as in card 208.1.
2. **How often does the state not decide?** Held-out daylight `do` steps: facing a cow (346) the faced position changes on 66%; facing a zombie (633), on 33%. Facing water, stone or a tree it changes, or does not, on 99.4% or more. So a model that predicts the likelier outcome is "wrong" on a third of creature steps whatever it knows, and these 979 steps are scored for calibration, apart.
3. **Rows** (seed 0, daylight, held out): 7,647 arrival steps, 184 blocked arrivals, 902 blocked and 15,232 free moves. With no creature or other object faced: 4,574 changed targets (`do` 3,522, `place` 623, `make` 429) and 1,543 steps where nothing changed.

Seeds 1 and 2 get their own codebooks before their fits; a seed with under 99% of held-out daylight tokens within tolerance is reported and stops the card.

## 5. Feasibility gate

Seed 0, daylight, held-out worlds; each fit 400 seconds, under 10 minutes capped.

- **Upper bound, told the labels,** with batches drawn evenly over actions (`--target lab --plain --balance`). It must pass criteria 1, 3 and 4. Its pose is reported, not gated: the pose's target is the same in both fits, and card 208.1's token fits showed the bars passable (98.9% and 100%) while its label-told fit missed by 0.7 points on moves into water.
- **The codebook's own loss:** the true next tokens replaced by their codes, read by the same measures. It must pass every criterion that reads a token.
- **Trivial baselines,** each must fail at least one criterion: nothing changes; every move goes through; the token model with the action withheld.
- **Attribution, no new run:** card 208.1's label-told fit (uniform batches) beside this one says what the batches add.
- **Go:** all hold. If the label-told fit misses a bar, the card stops and the slice names what is missing.

## 6. Success criteria and prediction

Three seeds (card 181's three encoders, each with its own codebook), one fit each (`--target tok --plain --loss code --balance`), daylight held-out worlds. Bars are for the mean of the seeds, every seed within 5 points.

1. **Moves kept: arrival (P6, P21).** As card 208.1: arrival AUROC at least 0.985 (every move goes through: 0.972), blocked arrivals seen on at least 90% (0%), and the preferred of four moves brings the target nearer on at least 95% (chance 41.8%). The score is the probability that a neighbour shows a token matching the target.
2. **Moves kept: pose (P6).** Blocked moves predicted as no shift on at least 95%, free moves as the true shift on at least 99%.
3. **Where the state decides (P6, C6).** On `do`, `place` and `make` steps with no creature or other object faced:
   - changed targets matched on at least 80% overall and at least 70% for each of `do`, `place` and `make` (card 208.1's token fit: 89%, 47%, 79% over all steps);
   - a change predicted where none happened on at most 5% (card 208.1: tokens 4.5%, told the labels 4.2%; the 2% bar was below what labels reach);
   - the imagined body token within the match tolerance of the true one on at least 75% of changed counts (card 208.1: 38% and 49%);
   - with the action withheld, changed targets at least 20 points lower.
4. **Where the state does not decide (P5).** On `do` facing a cow or a zombie (979 steps on seed 0):
   - the mean probability given to "the faced position's token changes" within 10 points of how often it does, at a cow and at a zombie apart (66% and 33% on seed 0; one number for both would miss by 12 to 21 points);
   - on the steps where nothing changed, a change is the most probable outcome on at most 10 points more than for the label-told fit (card 208.1: told the labels 24.8%, tokens 94.4%).

**Reported, no bar:** dark slices; own play (`dag1–5`, seed 0), blocked moves above all (card 208.1: 82.8%); the share of imagined world tokens that match the observed ones, by group; the learned temperatures; milliseconds a step.

**Prediction.** Criteria 3 and 4 pass: card 105.8 saw the same loss learn rare certain changes and stop forecasting random ones, though a 40-second smoke fit is not there yet (0.69 on a cow's change against 0.66 observed, 0.79 on a zombie's against 0.33). `place` is the likeliest miss in criterion 3. **The main risk is criterion 2.** Told the labels, with a cross-entropy on the world, card 208.1 saw 94.3% of blocked moves (74.6% of those into water); the token fits under squared error saw 98 to 99%. If the cross-entropy is what cost the label-told fit its water, the token fit loses it here too.

**Budget.** Codebooks for seeds 1 and 2 (1 minute each); two gate fits and the baselines; three main fits. Five fits of about 7 minutes: 40 minutes, every run under 10. The smoke fit ran at card 208.1's speed (33 iterations a second, 1.0 ms a step).

**What follows if kept (not this card).** The closeness over imagined next states (Roadmap step 3), reading the most probable code's token; and the encoder's reading of the dark before any night test.

## 7. Result

**Fail: the gate was go, and the three-seed run lost the moves.** Under the new loss the model stopped seeing blocked moves (43% against a bar of 95%; card 208.1's squared error 98.9%). It learned the interactions and gave a calibrated probability at a cow. Daylight, held-out worlds (`runs/208.2/`, `results.json`):

| Measure | Bar | Told the labels (gate) | Seed 0 | Seed 1 | Seed 2 | Mean | |
|---|---|---|---|---|---|---|---|
| 1. Arrival AUROC | 0.985 | 0.996 | 0.979 | 0.982 | 0.977 | 0.979 | miss |
| 1. Blocked arrivals seen | 90% | 91.8% | 34.2% | 47.3% | 37.5% | **39.7%** | miss |
| 1. Chosen move brings nearer | 95% | 97.9% | 99.5% | 98.9% | 99.0% | 99.1% | pass |
| 2. Blocked moves seen | 95% | 92.5% (not gated) | 31.5% | 58.5% | 38.4% | **42.8%** | miss |
| 2. Free moves right | 99% | 99.8% | 99.9% | 99.7% | 99.7% | 99.8% | pass |
| 3. Changed targets matched | 80% | 93.4% | 90.2% | 93.8% | 87.0% | 90.3% | pass |
| 3. `do` / `place` / `make` | 70% each | 96 / 82 / 89% | 91 / 86 / 89% | 95 / 90 / 91% | 89 / 75 / 89% | 92 / 84 / 90% | pass |
| 3. Change predicted where none | ≤ 5% | 4.9% | 9.0% | 6.2% | 7.3% | **7.5%** | miss |
| 3. Imagined body token within tolerance | 75% | 96.6% | 92.1% | 94.8% | 91.7% | 92.9% | pass |
| 4. Probability at a cow, off by | ≤ 10 points | 4.7 | 1.8 | 7.0 | 4.3 | 4.4 | pass |
| 4. Probability at a zombie, off by | ≤ 10 points | 3.8 | 12.9 | 9.4 | 11.8 | **11.4** | miss |
| 4. False change at a creature | ≤ 47.3% | 37.3% | 42.3% | 39.3% | 42.8% | 41.5% | pass |

Iterations in 400 seconds: 7,350, 11,901 and 7,116. Two fits ran at half speed, as one did in card 208.1; the cause is not found. Seed 1, at full speed, still misses the moves.

1. **The gate was go.** The label-told fit with batches drawn evenly over actions passes criteria 1, 3 and 4; the true next tokens replaced by their codes score 100% on every token measure; each trivial baseline fails (action withheld: arrival AUROC 0.46, changed targets 42.5%, 48 points under the token model).
2. **Even batches are what taught `place`.** Told the labels, `place` targets matched rose from 55% (card 208.1, uniform batches) to 82%, `make` from 80% to 89%, with false changes where the state decides at 4.9% (4.2%).
3. **The likelihood did what it was for.** Changed targets 90.3% (card 208.1: 82.4% on seed 0), `place` 84% (47%), the imagined body token exact on 92.9% of changed counts (49%). Never-seen positions that come into view match on 77% (38%). At a cow the model gives a change 0.59 to 0.64 where it happens on 0.66.
4. **Moves were lost, and the diagnostics below place the cause in the weight of the pose term.** In training the squared error on blocked moves stays at 0.27 to 0.75 to the end (card 208.1: 0.0007 by iteration 3,500). The pose is one squared error beside 78 cross-entropies at a temperature near 0.01, and one clipped gradient step shares them. Static blockers are missed most: trees 0 to 49%, stone 2 to 35%.
5. **False changes where the state decides: 7.5%.** By the breakdown on seed 1, the largest share is a `do` at grass (27 of 100), where a sapling comes with a chance near 0.15: another outcome the state does not decide, counted here as decided. A place action on grass is next (8 of 95); it was not diagnosed further.
6. **The zombie's probability is 9 to 13 points high.** A zombie has 10 codes close together, and a softmax over distances leaks mass to the neighbours of the right one. Measured on seed 1 and on the learned-spread fit below: 5 and 11% of the mass goes to another zombie code, where the next token is one on 3 and 2% of steps. That is 3 and 10 of the missing points.

### Diagnostics after the result (seed 0; they do not re-run the criteria)

Two fits that change only the pose term's weight, both at full speed (13,714 and 13,960 iterations):

| Measure | Bar | Main, seed 0 | Pose error × 100 | Pose as a likelihood with a learned spread |
|---|---|---|---|---|
| Arrival AUROC / blocked arrivals / chosen move | 0.985 / 90% / 95% | 0.979 / 34% / 99.5% | 1.000 / 99.5% / 97.7% | 1.000 / 100% / 97.5% |
| Blocked / free moves | 95% / 99% | 31.5% / 99.9% | 99.3% / 100% | **99.8% / 100%** |
| Changed targets; `do` / `place` / `make` | 80%; 70% | 90%; 91 / 86 / 89% | 95%; 96 / 91 / 93% | 95%; 96 / 92 / 92% |
| Change predicted where none | ≤ 5% | 9.0% | 4.0% | 5.3% |
| Imagined body token within tolerance | 75% | 92.1% | 96.9% | 95.8% |
| Cow / zombie, off by | ≤ 10 points | 1.8 / 12.9 | 0.0 / 16.9 | 2.4 / 10.3 |
| False change at a creature | ≤ 47.3% | 42.3% | 50.2% | 38.8% |
| Own play: blocked moves seen (7,785) | none | 21.3% | 83.7% | 84.1% |

With the pose weighted, every move measure passes on seed 0, and the remaining misses are within 0.3 points of their bars in the learned-spread fit (false change 5.3%, zombie 10.3). One seed, read after the result: a pointer for the revision, not a pass.

**Reported without a bar.** Dark: arrival AUROC 0.46 (card 208.1's squared error read 0.997 there). The arrival read asks for a code within tolerance of the target token, and in the dark 7% of tokens have one. Own play, learned-spread fit: blocked moves 84.1% by day (card 208.1: 82.8%), free 100%. Temperatures end at 0.008 to 0.013 (world) and 0.10 to 0.14 (body). 1.0 ms a step.

### As built

- `tools/card208/step.py --loss code --balance` with `--codes`; `--posew` and `--poselik` are the diagnostics. Codebooks: `tools/card208_2/codes.py` (137, 133 and 124 world codes, 81 body codes; 99.8% or more of held-out daylight tokens within tolerance in each seed).
- "No creature or other object faced" is a faced simulator class below the objects; `do` at a creature is cow and zombie only.
- `tools/card208_1/diag.py` now also splits the mass at a faced creature.

## 8. Decision

**Revise.** The likelihood over codes and the even batches are kept; the pose's loss is the fault.
- **Kept:** the code likelihood (interactions 90%, exact imagined tokens, a calibrated cow) and batches drawn evenly over actions.
- **To revise (card 208.3, not drafted):** the pose's error as a likelihood with its own learned spread, so that every term of the loss is a likelihood and none is drowned; three seeds on this card's criteria. A fit budgeted in iterations, not seconds, so that a slow run is not a shorter one.
- **Open for the user:** the zombie's leak to neighbouring codes (coarser codes for one kind, or the bar read per kind of token), and what the dark's tokens, which have no code within tolerance, should count for in the loss and in the arrival read (0.997 under squared error, 0.46 here).
