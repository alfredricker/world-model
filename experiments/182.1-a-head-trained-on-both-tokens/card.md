---
id: "182.1"
title: the persistence head trained on both of a cell's tokens — card 182's test rerun after a review found the head overruling tokens it had never been trained on
rung: 7
serves: [P2, P10, P5, C2]
status: done
verdict: fail
arch_version: og6
date: 2026-11-29
---

# 182.1: the head trained on both tokens

Roadmap step 6 (belief over conditions), rung 7. Revision of [card 182](../182-open-set-token-memory-with-learned-drift/card.md), made at the user's request after a review of cards 181–183 (Gemini's, pasted by the user on 2026-11-29: "fix it now before 183").

## 1. Question

Card 182's memory lost 7 to 14 points on static kinds (trees, stone, tables, ores) after a night. Is that loss the memory's own, as the review argued, or perception's, as card 182 concluded? Rung 7; serves P2, P10, P5 and C2.

## 2. What changes

One component: the data and input of the **persistence head**, the small network that says whether the token a cell holds is still what is there. The memory itself (two tokens per world cell: the last calm look and the last look of any clarity) is unchanged.

```
card 182   head trained on pairs whose stored token is the calm one; asked about any stored token
182.1      head trained on pairs from either token, with one input bit: "is this the calm token?"
```

The review's finding, checked in section 4: card 182's head never saw a token written in the dark during training, and then overruled a third of them.

Also changed, as a correction to [card 181](../181-crafter-perception-and-belief-test-bed/card.md) and not as an arm: the encoder's pair sampler used the simulator's daylight value to pick frame pairs of differing light. It now uses the frame's own mean pixel value. Both heads below run on the retrained encoders, so the comparison differs in the head alone.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| The agent's pose is given | holds | holds | no pose; cells are given | holds (odometry) | declared (C1, as amended) |
| A token is stored per place, on a grid of cells | needs a 3-D key | holds | holds | needs a 3-D key | declared in card 182; unchanged |
| A look can be clear or unclear, told from the picture's change between steps | holds (night, fog) | holds | no noise: all looks clear | holds (blur, low light) | general: the cut is found from the data |
| The agent knows when it is asleep | holds | holds | not applicable | not applicable | declared in card 182; unchanged |

## 3. Dependencies

- [Card 181](../181-crafter-perception-and-belief-test-bed/card.md): the test bed and the tile encoder (retrained, see section 4).
- [Card 182](../182-open-set-token-memory-with-learned-drift/card.md): the two-token memory, the two cuts and the scoring.

## 4. Data check

**The review's claims, checked against the runs.**

| Claim | Check | Holds? |
|---|---|---|
| After dark, card 182's memory scores below naive last seen | Seed 1, 20–50 steps: 71.4% against 95.2%. At 51–150 steps: 80.1% against 86.2% (seed 1), 91.0% against 92.3% (seed 2) | yes |
| The head is asked about tokens of a kind it never trained on | 3,028 of 175,808 learning pairs have no calm token and were dropped; on held-out episodes the head overrules 39.9% of the dark tokens it is asked about and scores 74.5% where naive scores 91.0% (seed 1) | yes |
| A stale calm token hides a later, correct look ("shadowing") | Of 38 stale tokens on held-out episodes, 1 had a later look holding the right class | no |
| Creatures: the head has no "ground" token to fall back to | Over 150 steps, half the stored tokens are not a creature at all (the creature never stood still for two looks), and the head overrules 54% and answers the token it expects instead | yes; card 182's wording is corrected |
| Card 181's pair sampler reads the simulator's daylight | `tools/card181/percept.py`, the far-pair condition | yes |

**The encoder without the simulator's daylight.** On held-out learning episodes (85–99), two seeds: night reading of static classes by a read-out fitted by day is 94.8, 95.6% with frame brightness, 95.0, 94.5% with the simulator's value and 91.9, 96.4% with frame colour saturation. No difference beyond the spread between seeds, so brightness is used (`--pair bright`, encoders `runs/181/enc_b_s{0,1,2}.pt`). On the test episodes the retrained encoders read 94.9, 92.9, 95.6% at night against 98.2, 95.9, 98.6% before (raw pixels 32.2%, bar 80%): about 3 points lower, still a pass of card 181.

## 5. Feasibility gate

- **Upper bound:** naive last seen. A head that only ever agrees with the stored token scores what naive scores; the head should not fall below it.
- **Trivial baseline:** card 182's head on the same encoders.

Result on held-out learning episodes, static kinds whose stored token was a non-calm one and whose time out of view crossed a dark interval (387–389 returns), seeds 0, 1, 2: card 182's head 72.1, 82.7, 85.6% against naive 85.3, 83.5, 90.0%; the revised head 87.6, 87.1, 91.3% against naive 87.6, 84.5, 90.7%. **Go.**

## 6. Success criteria and prediction

Card 182's three criteria, unchanged, on the same 40 test episodes: (1) static kinds within 5 points of card 181's bound in every gap bin; (2) creatures over 150 steps at least 12 points above naive last seen; (3) calibration error under 0.06 and static kinds after a dark interval within 5 points of daylight.

Prediction, written after the gate: the head's harm goes, criterion 1 still fails, because naive last seen is itself 8 to 15 points under daylight after dark.

## 7. Result

**Fail: 1 of 3 criteria passes, as in card 182; the head's own harm is removed.** Three seeds, `tools/card182/belief2.py --head calm|bit`, `runs/182/belief2_main_*_b_s*.json`. The head's training on the GPU is not repeatable to the last digit: a rerun moves a cell by up to about a point; the table quotes the stored runs. Each run 15 s, peaks 6.6 GB of RAM and 3.7 GB of GPU memory, capped at 8 GB and half the GPU.

| Static kinds, steps out of view | Returns | Naive last seen | Card 182's head | **Revised head** | Bound |
|---|---|---|---|---|---|
| 20–50 | 1,650 | 97.9, 97.9, 98.2 | 94.8, 97.3, 98.2 | **97.6, 95.8, 98.2** | 100.0% |
| 51–150 | 3,123 | 87.4, 89.3, 93.4 | 82.1, 89.1, 90.7 | **87.3, 90.0, 93.1** | 100.0% |
| over 150 | 1,539 | 96.5, 96.5, 96.6 | 96.4, 96.5, 96.6 | **96.6, 96.6, 96.4** | 99.9% |
| 51–150, after a dark interval | 2,155 | 82.7, 85.5, 91.4 | 75.0, 85.2, 87.6 | **82.6, 86.5, 91.0** | daylight 97.8% |
| stored token non-calm, after dark, 20 steps or more | 852–856 | 85.0, 85.9, 91.6 | 66.7, 85.0, 82.4 | **84.7, 88.4, 91.4** | |

1. **Static kinds within 5 points: fail.** At 51–150 steps the revised head is 12.7, 10.0 and 6.9 points under the bound. It gains 5.2, 0.9 and 2.4 points on card 182's head and now equals naive last seen (−0.1, +0.7, −0.3).
2. **Creatures: pass.** 96.5% over 150 steps in every seed against naive 48.2% and card 181's bound 71.9%, unchanged.
3. **Calibration passes, nightfall fails.** Calibration error 0.018, 0.025, 0.018 (card 182's head 0.030, 0.029, 0.032; bar 0.06). After a dark interval at 51–150 steps: 82.6, 86.5, 91.0% against 97.8% in daylight.

**So both readings were partly right.** The head did harm that card 182 missed: up to 18 points on the tokens it was never trained on, and that is fixed. But once the head is level with naive last seen, the remaining loss is naive's own: a token written in the dark is misread by the read-out fitted by day. Of the revised head's wrong answers on static kinds after 20 steps (seeds 0, 1, 2: 357, 302, 167), 278, 226 and 94 hold a token written on the right class, and the head overruled 74, 88 and 44.

One residue of the head's harm stays: at 20–50 steps after dark (227 returns) the revised head scores 92.5, 79.3, 96.9% against naive 94.7, 94.7, 96.9%: seed 1 still loses 15 points there.

**Tried on held-out episodes and not adopted** (three seeds each; static kinds at 51–150 steps, revised head 88.8, 90.3, 94.4%):
- The head also sees the cell's other token (`--head joint`): 90.2, 89.5, 95.0%. No different.
- The answer is always the token the head expects at the next clear look (`--answer pred`): 86.0, 88.1, 92.7%. Worse.
- A look that agrees with the stored token renews its time and leaves the token (`--keep`): 88.8, 91.6, 91.4%. No different.
- A look that agrees is averaged into the stored token (`--avg`): naive last seen on non-calm dark tokens rises from 87.6, 84.5, 90.7% to 92.8, 92.8, 95.6% (the night noise cancels), but the head overrules a quarter of them and the memory ends at 89.8, 92.0, 92.9%. No different overall; the averaging itself is worth another look once the head stops overruling.

## 8. Decision

**Keep.** The head trained on both tokens with the calm bit replaces card 182's; the memory is otherwise as card 182 built it. The criterion that fails is not the memory's to pass: it needs tokens written in the dark to sit where the same class sits by day, which is the encoder's training (card 181), and the calm tokens written at night (92.5–97.1% read correctly) lose more returns than the noisy ones. That is recorded as an open problem; cards 183 and 184 go on with the night loss stated, and card 184's night tasks must not assume a remembered place is read correctly after dark.
