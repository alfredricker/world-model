---
id: "190"
title: night-robust tokens — self-supervised low-light and noise invariance so perception, memory and spoilers survive nightfall
rung: 7
serves: [P1, P2, P4, P5, C5]
status: done
verdict: fail
arch_version: cr4
date: 2026-11-29
---

# 190: night-robust tokens

Roadmap steps 4 and 6, rung 7. Closes the #1 blocker exposed by Card 188: on 400 steps of unmodified Crafter, **every arm** (even `cr4`'s upper bound) died on `98–100%` of episodes, with `25–34` of `50` deaths caused by creatures after dark. In Card 181's encoder (`enc_b_s*.pt`), `moved_flags` excludes moving creatures from cross-lighting pairs and raw tiles have no low-light/noise invariance—so dark tiles drift past `tau`, `q_spoil` stops seeing zombies at night, `182.1` static memory drops to `87–93%`, and `185` under-predicts skeletons in the dark by 20 points.

## 1. Question

Can adding self-supervised low-light/noise invariance and frame-level illumination context to Card 181's label-free tile encoder—with zero class labels and zero Crafter lighting rules—keep static and moving creature tokens aligned between day and night so that `q_spoil`, memory (`182.1`, `185`), and System 1 threat response survive nightfall? Rung 7; serves P1, P2, P4, P5 and C5.

## 2. What changes

One component: **the tile encoder training objective and input context** in `tools/card181/percept.py` (producing `enc_n_s{0,1,2}.pt`), then refitting the downstream heads/statements (`182.1`, `183`, `185`, `187`, `188`) on the new frozen tokens with zero changes to their algorithms or to the planner.

```
before (cr4 / enc_b_s*.pt)
  raw tile (147 dims) -> MLP -> z
  trained ONLY on cross-time pose pairs with volatile/moving tiles filtered out
    -> moving creatures (zombies, skeletons, cows) are NEVER paired across day and night
    -> night dimming + pixel noise shifts z past tau -> q_spoil & memory fail after dark

after (190 / enc_n_s*.pt)
  tile (147 dims) + frame mean/std RGB context (6 dims, already in percept.py --ctx) -> MLP -> z
  trained with TWO label-free positive pairs:
    (a) Card 181's existing cross-time pose pairs (frame-brightness sampled, no simulator light leak)
    (b) Self-supervised photometric/noise view pairs on EVERY tile (including moving creatures):
        pair tile x with a synthetically dimmed, desaturated, noisy view x' (sampled from the
        training frames' own dark-frame brightness/noise distribution, zero labels)
```

- **Why photometric view pairs fix moving creatures:** `moved_flags` must exclude moving tiles from long-gap pose pairs (a zombie isn't on the same cell 100 steps later). Pairing every tile with a dimmed/desaturated/noisy view of itself (standard SimCLR/BYOL photometric invariance) aligns day and night embeddings for *all* tokens—zombies, skeletons, arrows, cows, and static blocks alike—without any labels or Crafter-specific shader code.
- **No simulator daylight leak:** Frame context uses only the frame's own RGB mean and std (`--ctx`); photometric augmentation ranges are estimated from the training frames' own brightness/contrast percentiles.

### As built (Claude, 2026-11-29; the card above and below is Gemini's draft, approved by the user: "approve / run 190, 191, 192")

**The encoder was not retrained.** The card stopped at its feasibility gate (section 5), before the main run. What was built is the data check, the night family and an upper bound.

| Draft | As built | Why |
|---|---|---|
| New encoders `enc_n_s{0,1,2}.pt`, then every head and statement refitted | not built | the gate's upper bound shows the encoder cannot lift night survival |
| Upper bound: cr4 with true tile classes | `--arm oracle --cr4`: true classes and counts as tokens, statements learned on them, every zombie's true position in the hazard field and as the strike target, true food and drink counts | the strongest reading of "perception solved" the harness has |
| Family 8a | family 19 of `tools/card184/run.py`: an ordinary world, 400 steps, night falls as Crafter has it, energy held at 9, food and drink running, goal a stone pickaxe; success is the pickaxe made and the agent alive at step 400 | as drafted |

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Appearance should be invariant to global illumination dimming, desaturation, and sensor noise | holds (night, caves, torches) | holds (day/night cycle) | holds (palette/lighting shifts) | holds (shadows, low-light cameras) | general (self-supervised invariance) |
| Frame-level RGB mean/std provides global lighting context | holds | holds | holds | holds | general (pixel-only) |
| Cross-time pose pairs align static patches | holds | holds | holds | holds | existing `cr1` mechanism |

## 3. Dependencies

- `cr4` (Cards 181–189): `tools/card181/percept.py`, `182.1` memory head, `183` statement learner, `185` region head, `187` hazard kernel, `188` body scorer, `189` clearing.
- Existing recorded datasets (`runs/181/train.npz`, `test.npz`, `poke.npz`, `revisit.npz`, `revisit_test.npz`).

## 4. Data check

Run before the gate on `test.npz` + `revisit_test.npz` (seed 0) using `cr4`'s current `enc_b_s0.pt` to establish the exact night failure baseline:
1. **Night creature & spoiler reading:** Measure `q_spoil` recall and false-alarm rate on **dark frames** (bottom 25% frame brightness) vs. **bright frames** for zombies, skeletons, arrows, and safe terrain.
2. **Dark-token stability:** Measure Card 182.1's static accuracy on dark-written tokens (`87.3–93.1%` in `cr4`) and Card 185's skeleton `r=4` belief at `>150` steps (`0.25–0.32` vs true `0.79`).
3. **Pin live night-survival family (8a):** 50 fresh Crafter worlds with **nightfall active** (400 steps, energy held so night is isolated from Card 191's sleep gap, food/drink active, goal = stone pickaxe). Measure survival and goal completion through at least one full night cycle (`step 160–300`).

**Result of the data check** (`runs/190/datacheck_b.json`; seed 0, every second step of `test.npz` and `revisit_test.npz`, cr4's encoder and spoiler query). A frame is dark when its own mean pixel value is in the lowest quarter of recorded frames (mean true daylight 0.24).

| Share of tokens the spoiler query flags | Bright frames | Dark frames | Night (daylight under 0.3) |
|---|---|---|---|
| zombie | 95.6% of 4,638 | **84.4%** of 1,609 | 78.7% of 2,086 |
| skeleton | 43.1% of 4,564 | 1.7% of 822 | 0.5% of 1,122 |
| arrow | 69.1% of 2,382 | 42.1% of 511 | 0% of 443 |
| cow | 0% | 0% | 0% |
| grass, sand, path, tree, stone, water, table, coal, iron | 0% of 620,670 | 0% of 208,727 | 0.006% of 109,198 |

- **The draft's premise is half right.** The query still flags 84% of zombies in dark frames, not none. What it loses is in the cells Crafter fills with noise: at night it flags 87% of zombies where under 0.3 of the cell's image is noise, 85% at 0.3 to 0.55, 34% at 0.55 to 0.7 and 2% above 0.7. Those two outer bands hold 258 of the 2,086 night zombies (12%).
- **Skeletons and arrows are not flagged at night at all**, and skeletons under half the time by day. No family here has a skeleton.
- **Memory and sightings at night** were measured by their own cards: static tokens written in the dark are read back at 87.3 to 93.1% (card 182.1, bar 95%), and card 185's belief in a skeleton within 4 cells after 150 steps is 0.25 to 0.32 against a true 0.79.

## 5. Feasibility gate

- **Upper bound:** `cr4` on Family 8a with **true tile classes** (`--oracle`) or daytime-equivalent tokens during night.
- **Trivial baseline:** `cr4` (`enc_b_s0.pt`) on Family 8a.
- **Go or no-go (seed 0, 16 episodes of 8a + offline test split, under 5 minutes):**
  1. On dark test frames, `q_spoil` recall on zombies rises by at least **25 points** over `enc_b_s0.pt` without pushing false alarms above `5%` on safe terrain.
  2. On Family 8a (16 episodes with nightfall, energy held), `cr4` (`enc_b`) survives/completes on **$\le 30\%$**, while the new encoder (`enc_n`) reaches **$\ge 70\%$**.

**Result of the gate: no-go. The main run was not made.** Seed 0, the first 16 test worlds of family 8a (`runs/190/*_gate_s0.json`; each run 10 s on 4 workers, 1.0 GB of RAM, no GPU).

| Arm | 8a: stone pickaxe made and alive at step 400 | The same 400 steps with full daylight held (card 188's family) |
|---|---|---|
| cr4, its own tokens (the trivial baseline) | 2 of 16 (12.5%) | 13 of 16 (81%) |
| Upper bound: true classes, true zombie positions, true counts | **2 of 16 (12.5%)** | 16 of 16 (100%) |

1. **Condition 1 cannot be met.** It asks for 25 points more recall on dark zombies; cr4's encoder already gives 84.4%, so at most 15.6 points are there to gain.
2. **Condition 2 cannot be met.** cr4 is under the 30% the gate asks of the baseline, but the agent with perception solved scores the same 12.5%, far under the 70% asked of the new encoder. No encoder can score above an agent that reads the true class of every tile.
- **How the upper bound dies:** all 14 deaths are by a zombie, 12 of them in the dark, at step 216 on average (the darkest step is 210). It takes 79 hits from creatures in 16 episodes, 63 in the dark, and in 78 of the 79 the hazard at its cell was already 0.5 or more: it saw every one coming. It defeats 2.4 zombies an episode and each costs a hit (card 189).
- **Why:** Crafter keeps up to three zombies in every grassy 12 × 12 chunk in the dark and replaces each one defeated within some tens of steps. Retreat and striking back, cr4's two responses, do not last a night in the open.
- **cr4 dies as often but differently:** 8 of its 14 deaths are a last loss to an empty vital and 5 to a creature. It takes 62 creature hits, 11 of them with a hazard under 0.5 at its cell (the upper bound: 1 of 79), and drinks 1.5 times an episode against 4.8. Its perception does cost it at night; removing that cost changes how it dies, not whether.

## 6. Success criteria and prediction

Three seeds (`enc_n_s{0,1,2}.pt` with downstream heads/statements refitted by the unchanged scripts), 50 fresh episodes per live family, capped under CHARTER rule 5 (`MemoryMax=8G`, half GPU, each run under 5 minutes).

1. **Night perception & memory (`P1`, `P2`, `P4`):** On held-out dark frames, day-fitted linear readout on static classes stays **$\ge 93\%$**, `q_spoil` recall on dark zombies reaches **$\ge 80\%$** (at `< 5%` false alarms on safe terrain), and Card 182.1's static-after-night memory reaches **$\ge 95\%$** in every seed (closing `182.1`'s missed bar).
2. **Surviving nightfall live — Family 8a (`P12`, `C4`):** On 400-step Crafter episodes with full day/night cycles (food and drink active, energy held), `cr4` with `enc_n` makes a stone pickaxe and survives to step 400 on **$\ge 70\%$** of episodes across 3 seeds ($\ge 65\%$ in every seed), beating `cr4` (`enc_b`) by at least **40 points**.
3. **No regression on `cr4` (`C5`, `P17`):** Refitted on `enc_n`, all daytime `cr4` families (1–3, 4a, 4b, 5a, 5b, 6a-day, 6b, 7a-long) stay within **3 points** of `cr4` (`enc_b`), and planning stays under **20 ms/decision**.

Reported without a bar: Card 185's skeleton `r=4` belief beyond 150 steps (was 20 points low); false-interrupt rate at night; number of dark-token sightings entering Card 185's buffer `B` at night.

**Prediction.** Photometric/noise invariance should close both `182.1`'s dark-written token gap and `q_spoil`'s blindness to dark zombies cleanly. The main risk is Crafter's radial torch/vignette gradient at night (tiles at the edge of the 7×9 view are much darker than tiles near the center, and Crafter adds salt-and-pepper-like pixel noise): if tile-level noise is too high at the very edge of the view, including a spatial-context or stronger noise augmentation range (chosen on validation episodes, never test) will be key.

**Budget:** ~20 minutes total across data check, 3 encoder fits, downstream refits (`182.1`, `183`, `185`, `187`, `188`), gate, and 3-seed live evaluation (each run `< 3` min, `< 8 GB` RAM, half GPU).

## 7. Result

**Fail at the gate; no criterion was run.** The encoder was not retrained, because the gate's upper bound shows the card's judged criterion (2, surviving nightfall) cannot be passed by any encoder.

| Criterion | Result | Verdict |
|---|---|---|
| 1. Night perception and memory | not run. Baseline measured: the spoiler query flags 84.4% of zombies in dark frames (the bar was 80%), 34% and 2% in the two noisiest bands of cells | not judged |
| 2. Surviving nightfall, family 8a | not run. Gate, 16 worlds of seed 0: cr4 12.5%, the same agent with true classes, zombie positions and counts 12.5%; the bar was 70% | cannot be passed |
| 3. No regression on cr4 | not run; nothing changed | not judged |

- **What the card found instead:** night is not survived because of what the agent does, not because of what it sees. An agent that reads every tile correctly dies to zombies in 14 of 16 nights, having seen all but one of the hits coming.
- **What recorded play does at night:** the script that recorded the learning episodes digs two cells into stone, walls the way in and sleeps there (`tools/card181/record.py`), and is hit by a creature in 1 to 4% of its sleeps. The agent has the statements that would build such a place (collect stone, place stone) and nothing that makes it want one.

## 8. Decision

**Stop.** The card set out to close the night with a better encoder, and its own upper bound says the encoder is not what stands in the way: with perception solved the agent survives 2 nights of 16, the same as cr4. Retraining the encoder and refitting five heads in three seeds would have measured criterion 1 only, against bars cr4 partly meets already, so it was not run. Two findings carry on. First, the next step toward a night survived is a response to a hazard that neither retreat nor striking ends, such as a place no pursuer can enter; that is a new card and the user's call. Second, three perception gaps are measured and open for a later card, once an agent with true perception survives the night: zombies in the noisiest cells (34% and 2% flagged), skeletons and arrows at night (0%), and static tokens written in the dark (87 to 93% read back).
