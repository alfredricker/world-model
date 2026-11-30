---
id: "188"
title: homeostatic survival and goal re-weighing — learned body-state spoilers trigger maintenance subgoals and resume long-horizon goals
rung: 7
serves: [P12, P6, P18, C4, C5]
status: done
verdict: pass
arch_version: cr3
date: 2026-11-29
---

# 188: homeostatic survival and goal re-weighing

Roadmap step 8, rung 7 (serves **P12: Goals are re-weighed as the situation changes** and **P18: Integrated competence**). Closes Card 186's main long-episode failure mode: `cr3` dies after 170–240 steps because nothing maintains food, drink, or energy. Learns body-state spoilers from the same declared pain/death signal used for world spoilers, and uses `cr3`'s existing backward-chaining planner to restore them before resuming the main goal.

## 1. Question

Using only body-slot tokens, Card 183's learned statements, and the declared pain/death signal (with no hardcoded hunger, thirst, or sleep rules), can the agent learn which body-slot states predict imminent health loss or death, interrupt its active crafting goal to satisfy the corresponding maintenance subgoal through the same planner, and resume to survive long unmodified episodes? Rung 7; serves P12, P6, P18, C4 and C5.

## 2. What changes

One component: **body-state spoiler detection and goal arbitration** in `tools/card184/agent.py` (plus a small offline contrast fit on recorded play). Perception (Card 181), cell + region memory (Cards 182.1, 185), statements (Card 183), persistent revision (Card 186), and System 1 threat retreat + hazard-weighted paths (Card 187) are unchanged.

```
before (cr3)
  q_spoil(z) flags WORLD tokens that predict pain (zombies, arrows)
  body slots are never checked for danger -> agent starves / dehydrates / collapses after ~170-240 steps

after (188)
  1. Body-spoiler scorer q_body(slot, z_s) learned from recorded play:
       contrast body-slot tokens preceding unexplained pain/death (no world spoiler within 2 cells)
       against safe steps -> flags low-vital tokens per slot without inventory labels.
  2. Goal arbitration (P12, checked after System 1 threat reflex):
       if any slot s holds a flagged danger token (risk >= theta_b):
         set active subgoal = "slot s shows a safe token (risk <= theta_safe)"
         solve via the SAME backward-chaining planner (producers_body -> e.g. collect_drink, eat_cow, sleep)
       once slot s reaches a safe token (hysteresis prevents 1-tick oscillation):
         resume the interrupted crafting goal from memory.
```

- **Unified with world spoilers (C2, P12):** World spoilers (`q_spoil`, Card 183) answer "what *around me* predicts pain?" Body spoilers (`q_body`, Card 188) answer "what *in my body state* predicts pain when nothing around me is attacking?" Both come from the same declared pain signal, with zero Crafter-specific rules.
- **Reuses the existing planner:** Maintenance is not a hardcoded survival script. Once `q_body` names a danger token in slot `s`, leaving that danger set is just another body-condition goal fed to `cr3`'s backward-chaining planner (`fire()` + `producers_body()`), using Card 183's learned `collect_drink`, `eat_cow`, and `sleep` statements (and Card 182/185 memory to return to remembered water or cows).
- **Hysteresis:** Triggering at `risk >= theta_b` and resuming only once `risk <= theta_safe` (or after a safe-margin restoration) prevents the agent from taking one sip and walking away only to dehydrate 15 steps later.

### As built (Claude, 2026-11-29; the card above and below is Gemini's draft, approved by the user)

| The draft | As built | Why |
|---|---|---|
| 6a: 400 steps of unmodified Crafter | Judged on **6a by day**: an ordinary world, a stone pickaxe, then 400 steps in all with full daylight held and energy held; food and drink run. The unmodified family is run and reported beside it. This is the card's one change of criterion, made at the gate | Unmodified, the upper bound survives 0 of 16 gate worlds: night falls at step 160 and zombies kill it in the dark, a known limit of cr3. Energy is held because no learned statement changes the energy slot |
| 6b: one vital starts 1–2 ticks above danger, the episode ends at the goal | An ordinary world by day, a wood or a stone pickaxe in turn, **120 steps whatever happens**; food or drink in turn starts at 2. Success: the goal made, alive at step 120, and no health lost to an empty vital. Energy starting at 2 is run apart (6c) | Started 6 steps from empty, the upper bound lost health in half the worlds: finding water or a cow takes about 30 steps. Ended at the goal, cr3 finishes a wood pickaxe before any loss |
| `q_body(slot, z_s)` by contrast | One logistic model over all body slots except health: one weight for each token a slot is known to show (card 183's prototypes). `q_body` of a token is the model's risk with every other slot as on an average step. Fitted twice: pain within 30 steps (the trigger) and within 150 steps (the safe set) | Fitting the slots together stops a slot that merely changes over an episode from taking the blame. Health is left out as the slot whose fall is the pain signal. One horizon cannot say both "danger soon" and "full enough to stop" |
| Recorded play as it is | A supplementary set: the recorder's script with each of food, drink and energy let run out in half the episodes and restored only after 10 to 80 steps at nothing (240 episodes to fit, 40 held out) | The script drinks at 3, eats at 4 and sleeps at 1, so recorded play holds 13 unexplained losses with food empty and none with drink or energy empty; the card asks for 50 |
| Resume at `theta_safe` | The subgoal is "the slot shows a token whose 150-step risk is at most `theta_safe`" | As drafted, with the second horizon |
| After the goal | With the goal met the agent wants nothing and stays where it is; System 1 and maintenance still run | The families run past the goal |
| Oracle: true counts, trigger at 2 or less, resume at 6 or more | As drafted, on the learned agent | |

Code: `tools/card188/datacheck.py`, `tools/card188/qbody.py`, `tools/card181/record.py` (`--neglect`), `tools/card184/agent.py` (`slot_state`, `maintain`), `tools/card184/run.py` (`--qb on|truth`, `--tb`, `--ts`; families 18, 15, 16, 17 are 6a by day, 6b, 6c and 6a as drafted).

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Pain/failure signal is declared | health drop / death | health drop / death | failure / penalty | battery cutoff / fault | existing `cr1` interface |
| Internal body-state readings (vitals, battery, stamina) are represented as body tokens | health / hunger | 18 body slots | status bar if any | battery, temp, torque | declared (Card 183) |
| Some learned statements change body-slot tokens out of danger states | eat / heal / rest | drink / eat / sleep | restore action | dock / recharge / cool | general (`cr3` statements) |
| Maintenance interrupts and resumes the active goal | holds | holds | holds | holds | general (GOAL P12) |

## 3. Dependencies

- `cr3` (Cards 181–187): frozen encoders (`enc_b_s{0,1,2}.pt`), statements (`statements_z_s*.pt`), cell + region memory, persistent revision, and System 1 retreat + hazard-weighted paths.
- Recorded play (`runs/181/train.npz`, `poke.npz`, `revisit.npz`) for fitting `q_body`.

## 4. Data check

Run before the gate on recorded play and `cr3` (seed 0):
1. **Unexplained pain/death counts:** Count steps with health drop or death where no world spoiler (`q_spoil >= 0`) is within 2 cells, broken down by true `food`, `drink`, and `energy` levels, and check whether recorded play has enough low-vital events (at least 50 per vital, or record a small supplementary long-wandering set if the scripted player rarely starved/dehydrated).
2. **Restoration statements:** Check which statements in `statements_z_s*.pt` increase `drink`, `food`, and `energy` (`collect_drink`, `eat_cow`, `sleep`), their reliability, and whether `sleep` is present in Card 183's statement bank (if `sleep` was filtered out because the action sets `asleep`, note it before the gate).
3. **Pin two live evaluation families** (50 fresh episodes each, 3 seeds; validation worlds separate for setting `theta_b`, `theta_safe`):
   - **6a. Long-horizon unmodified Crafter (400 steps):** Ordinary Crafter worlds from a fresh start with **all vitals and day/night running normally** (nothing held). Goal: craft a stone pickaxe (or iron pickaxe / furnace, pinned at the data check so the episode routinely exceeds 200 steps or runs a 400-step survival+goal horizon where `cr3` dies from vitals). Measure: survival rate and goal completion rate.
   - **6b. Low-vital interruption and resume (P12):** Fresh wood- or stone-pickaxe worlds starting with one vital (food, drink, or energy—split evenly across episodes) initialized near depletion (1–2 ticks above danger) so `cr3` dies before finishing. Measure: safe recovery of the vital and completion of the interrupted crafting goal.

**Result of the data check** (`runs/188/datacheck*.json`, `qbody_s*.json`).

1. **Recorded play has too few events.** In 104,513 recorded steps health falls 37 times with no zombie, skeleton or arrow within 2 cells: 13 with food empty, none with drink or energy empty (the card asks for 50 a vital). The supplementary set (99,521 steps) has 83, 78 and 150.
2. **Statements that restore:** `collect_drink` (reliability 1.0 over 2,367 tries) changes the drink slot and `eat_cow` (0.67 over 536) the food slot. **No statement changes the energy slot.** Card 183 compares the body before and after one action, and energy rises only after about 11 steps asleep. Energy therefore cannot be restored by this agent.
3. **The scorer** (fitted on 204,034 steps, 466 to 500 unexplained pain steps a seed):

| Token (true count, for the report only) | Risk of unexplained pain within 30 steps, by seed |
|---|---|
| food at 0 | 0.24, 0.24, 0.24 |
| energy at 0 | 0.20, 0.20, 0.19 |
| drink at 0 | 0.13, 0.13, 0.12 |
| food at 1 | 0.09, 0.09, 0.09 |
| drink at 1 | 0.06, 0.06, 0.05 |
| the highest token of any other slot | 0.06, 0.05, 0.05 |
| an average step | 0.03 |

   Held-out AUROC, pain within 30 steps: **0.88, 0.88, 0.87** on the 40 held-out episodes of the supplementary set; 0.75, 0.79, 0.78 on held-out ordinary play, where a vital is almost never empty and most unexplained pain is a creature the spoiler query missed in the dark.
4. **Thresholds**, on validation worlds only, three seeds:

| `theta_b`, `theta_safe` | 6a by day | 6b |
|---|---|---|
| 0.10, 0.20 | 82, 86, 92% | 74, 70, 70% |
| 0.05, 0.20 | 86, 90, 90% | 82, 86, 88% |
| 0.10, 0.17 | 94, 92, 88% | 74, 72, 70% |
| **0.05, 0.17** | 88, 90, 92% | 80, 86, 88% |

   The highest sum is taken (174.7 against 174.0 for the second row). In words: maintenance starts with food at 2 or 3 and below or drink at 1 and below (0 in seed 2), and goes on until food is at 4 or 5 and drink at 5 to 7, depending on the seed. One token of the wood-pickaxe slot is also over 0.05; no statement leads from it to a safe token and it never started maintenance.

## 5. Feasibility gate

- **Upper bound:** Oracle (true vital counts triggering maintenance at `<= 2`, resuming at `>= 6`, using `cr3`'s planner to reach water/cow/sleep).
- **Trivial baseline:** `cr3` (no body-spoiler monitoring or maintenance interruption).
- **Go or no-go (16 episodes per family, seed 0, under 3 minutes):**
  1. Offline `q_body` on held-out episodes separates low-vital unexplained-pain precursors from safe steps at **$\ge 0.80$ AUROC**.
  2. On **6b (low-vital interruption)**, `cr3` fails/dies on **$\ge 50\%$** of episodes, while the oracle recovers and finishes the goal on **$\ge 85\%$**.
  3. On **6a (400-step unmodified Crafter)**, `cr3` dies on **$\ge 40\%$** of episodes, while the oracle survives and completes on **$\ge 80\%$**.

**Result of the gate: no-go on 6a as drafted, go on the families as pinned** (seed 0, the first 16 test worlds of each family).

1. The scorer: AUROC 0.88 (bar 0.80). **Passes.**
2. 6b as pinned: cr3 fails 16 of 16 (bar: half); the upper bound succeeds in 14 of 16 (bar 85%). **Passes.**
3. 6a as drafted: cr3 dies in 16 of 16, and so does the upper bound, 10 of 16 to a creature after dark. **Fails.** 6a by day with energy held: cr3 dies of thirst or hunger in 16 of 16; the upper bound survives with the pickaxe in 16 of 16. **Passes.**

Two pinnings were tried and dropped before these: 6b started 6 steps from empty (upper bound 8 of 16), and the light held at its starting level, which keeps a zombie in every grass chunk (upper bound 1 of 16 on 6a).

## 6. Success criteria and prediction

Three seeds (`enc_b_s{0,1,2}.pt`, `statements_z_s*.pt`, `rhead_s*.pt`), 50 fresh episodes per family, identical test worlds across arms, capped under CHARTER rule 5 (`MemoryMax=8G`, CPU-only, each run under 3 minutes).

1. **Label-free body-spoiler identification (`P6`, `P12`):** On held-out recorded episodes, `q_body` predicts unexplained pain/death within a short horizon from body-slot tokens at **$\ge 0.85$ AUROC** in every seed (against `0.50` constant), without inventory labels.
2. **Long-episode survival and resume (`P12`, `P18`, `C4`):** On Family **6b** (low-vital interruption) and Family **6a** (400-step unmodified Crafter), the agent survives and completes its goal on **$\ge 80\%$** of episodes (mean across 3 seeds, $\ge 75\%$ in every seed), beating `cr3` by at least **25 points**, and resumes the interrupted crafting goal after restoring the vital.
3. **No regression (`C5`, `P17`):** On all `cr3` families (1–3, 4a, 4b, 5a, 5b), success stays within **3 points** of `cr3`, false maintenance interrupts on short safe episodes stay under **2%**, and planning stays under **20 ms/decision**.

Reported without a bar: survival rate broken down by vital (food, drink, energy); whether eating a cow benefits from Card 185's region memory when no cow is in view; Crafter milestone achievements reached in 400-step unmodified play (`P18`).

**Prediction.** Drink and sleep should work cleanly—water is static in `M[p]` and `sleep` needs no target. Food (`eat_cow`) is the interesting stress test: cows move (so finding one tests memory/exploration) and `eat_cow` has reliability `0.67` (multiple hits), plus night episodes may expose dark-token drift (`182.1`) if the agent sleeps or walks at night. The data check will immediately tell us whether `sleep` is already in Card 183's statements and whether dark tokens interfere during 400-step runs.

**Budget:** ~10 minutes total across data check, `q_body` fit, gate, and 3-seed evaluation (CPU-only, `< 2 GB` RAM).

## 7. Result

**Pass, 3 of 3, on the families as pinned at the gate. On 400 steps of unmodified Crafter, the family the draft names, every arm fails, the upper bound included.** `runs/188/`; each run under 100 s on 8 workers, 1.0 GB of RAM, no GPU. Seeds 0, 1, 2; 50 test worlds a family, the same worlds for every seed and arm. cr3's own numbers on its families are in `runs/cr3/`.

| | Result | Compared with | Bar |
|---|---|---|---|
| **1. Scorer**, held-out AUROC | **0.88, 0.88, 0.87** | 0.50 for a constant | 0.85 in every seed |
| **2. 6a by day**, stone pickaxe made and alive at step 400 | **94, 94, 94%** | cr3 0, 0, 0%; upper bound 94, 90, 98% | mean 80%, every seed 75%, 25 points over cr3 |
| **6b**, goal made, alive at step 120, no health lost to an empty vital | **86, 90, 94%** (mean 90) | cr3 0, 0, 0%; upper bound 84, 84, 86% | the same |
| goal made in episodes that maintained | 98, 98, 100% (6a); 90, 94, 96% (6b) | | resumes |
| 6a as drafted (nothing held) | 2, 2, 0% | cr3 0, 0, 0%; upper bound 2, 0, 0% | reported; the draft's criterion |
| **3. cr3's families** | table 100; wood pickaxe 96, 96, 100; stone pickaxe 92, 96, 96; two wood 100; 4a 100; 4b 100; 5a 84, 80, 82; 5b 98, 98, 96 | cr3: the same in every cell | within 3 points |
| maintenance in short safe episodes (families 1 and 3) | 0 of 1,082 steps | | under 2% |
| planning | 0.31 to 0.48 ms a decision; worst 18.6 ms | cr3 0.28 ms | 20 ms |

1. **The scorer finds the body tokens that come before pain: pass.** With no item named it puts the empty food, energy and drink tokens highest, in every seed.
2. **Survival and resuming: pass as pinned.** By day the agent drinks 9 to 11 times and eats 1.6 to 1.8 cows in 400 steps, spends 18 to 20% of its steps on maintenance, and ends with 8.2 to 8.3 of 9 health; cr3 dies of thirst or hunger in every world, at step 334 to 338 on average. It takes its goal up again after every maintenance but a few.
   - **It is at the upper bound** on 6a (94% against 94%) and above it on 6b (90% against 85%): the learned safe set stops at food 4 to 5 where the upper bound fills to 6, which costs it steps.
   - **Unmodified Crafter is not survived.** With night and energy running, 98 to 100% of episodes end in death for every arm; for the agent 25 to 34 of 50 are to a creature after dark and the rest to an empty vital.
3. **No loss: pass.** Across cr3's 450 ordinary-world episodes a seed, maintenance starts 2, 1 and 0 times, each in a stone-pickaxe episode past step 150 with food or drink truly low.

**Reported without a bar.**

| Arm, by seed | 6a by day | 6b |
|---|---|---|
| The agent (`theta_b` 0.05, `theta_safe` 0.17) | 94, 94, 94% | 86, 90, 94% |
| Start only at the empty token (`theta_b` 0.10) | 90, 94, 88% | 72, 74, 84% |
| Stop as soon as the token is not a danger token | 90, 90, 92% | 82, 84, 90% |
| Upper bound (true counts, 2 and 6) | 94, 90, 98% | 84, 84, 86% |
| cr3 | 0% | 0% |

- **By vital, 6b:** drink 83, 88, 92%; food 88, 92, 96%.
- **Energy (6c, energy starts at 2):** 0% for every arm. Maintenance never starts: nothing the agent has learned changes the energy slot.
- **Stopping early** quadruples the number of trips to water (about 8 an episode against 2) for 3 to 4 points lost.
- **Cows and region memory:** not measured apart. Cows are found through the cell memory and by exploring; card 185's sightings are read only for danger.
- **Crafter achievements** unlocked in 400 daytime steps: 6.9 of 22 against cr3's 5.0 (the two added are drinking and eating).

**What this does not show.**
- **Survival through a night.** Every judged episode is by day. In the dark the tokens are noise and the hazard response fails; that is the first limit of the whole stack now.
- **Sleep.** A statement whose effect arrives many steps after its action is not learned by card 183, so energy is held in the judged families.
- **Learned thresholds.** `theta_b`, `theta_safe` and the two horizons are set by hand, the thresholds on validation worlds.
- **Risk learned from the agent's own life.** The scorer is fitted on a recorded set built to contain empty vitals; ordinary recorded play holds too few.
- **A trade between needs.** The slot most at risk is served first; nothing weighs a hazard nearby against thirst, or the goal's value against either.
- Walking still reads the true map (declared, cr1).

## 8. Decision

**Keep.** A scorer fitted on the pain signal names the body tokens that come before unexplained pain, and handing "this slot shows a safe token" to the planner already in place is enough to find water or a cow, restore the slot and take the goal up again: 94% against 0% over 400 daytime steps and 90% against 0% from a low start, at the upper bound, with no change on cr3's families. The draft's own long family, unmodified Crafter, is failed by every arm, because night and sleep are outside what this card changes; that was settled at the gate, where the upper bound survived 0 of 16. The code is behind `--qb on --tb 0.05 --ts 0.17`. Whether this becomes a new version is the user's decision; `arch_version` is unchanged.
