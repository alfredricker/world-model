---
id: "188"
title: homeostatic survival and goal re-weighing — learned body-state spoilers trigger maintenance subgoals and resume long-horizon goals
rung: 7
serves: [P12, P6, P18, C4, C5]
status: draft
verdict:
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

## 5. Feasibility gate

- **Upper bound:** Oracle (true vital counts triggering maintenance at `<= 2`, resuming at `>= 6`, using `cr3`'s planner to reach water/cow/sleep).
- **Trivial baseline:** `cr3` (no body-spoiler monitoring or maintenance interruption).
- **Go or no-go (16 episodes per family, seed 0, under 3 minutes):**
  1. Offline `q_body` on held-out episodes separates low-vital unexplained-pain precursors from safe steps at **$\ge 0.80$ AUROC**.
  2. On **6b (low-vital interruption)**, `cr3` fails/dies on **$\ge 50\%$** of episodes, while the oracle recovers and finishes the goal on **$\ge 85\%$**.
  3. On **6a (400-step unmodified Crafter)**, `cr3` dies on **$\ge 40\%$** of episodes, while the oracle survives and completes on **$\ge 80\%$**.

Result of the gate, before the main run:

## 6. Success criteria and prediction

Three seeds (`enc_b_s{0,1,2}.pt`, `statements_z_s*.pt`, `rhead_s*.pt`), 50 fresh episodes per family, identical test worlds across arms, capped under CHARTER rule 5 (`MemoryMax=8G`, CPU-only, each run under 3 minutes).

1. **Label-free body-spoiler identification (`P6`, `P12`):** On held-out recorded episodes, `q_body` predicts unexplained pain/death within a short horizon from body-slot tokens at **$\ge 0.85$ AUROC** in every seed (against `0.50` constant), without inventory labels.
2. **Long-episode survival and resume (`P12`, `P18`, `C4`):** On Family **6b** (low-vital interruption) and Family **6a** (400-step unmodified Crafter), the agent survives and completes its goal on **$\ge 80\%$** of episodes (mean across 3 seeds, $\ge 75\%$ in every seed), beating `cr3` by at least **25 points**, and resumes the interrupted crafting goal after restoring the vital.
3. **No regression (`C5`, `P17`):** On all `cr3` families (1–3, 4a, 4b, 5a, 5b), success stays within **3 points** of `cr3`, false maintenance interrupts on short safe episodes stay under **2%**, and planning stays under **20 ms/decision**.

Reported without a bar: survival rate broken down by vital (food, drink, energy); whether eating a cow benefits from Card 185's region memory when no cow is in view; Crafter milestone achievements reached in 400-step unmodified play (`P18`).

**Prediction.** Drink and sleep should work cleanly—water is static in `M[p]` and `sleep` needs no target. Food (`eat_cow`) is the interesting stress test: cows move (so finding one tests memory/exploration) and `eat_cow` has reliability `0.67` (multiple hits), plus night episodes may expose dark-token drift (`182.1`) if the agent sleeps or walks at night. The data check will immediately tell us whether `sleep` is already in Card 183's statements and whether dark tokens interfere during 400-step runs.

**Budget:** ~10 minutes total across data check, `q_body` fit, gate, and 3-seed evaluation (CPU-only, `< 2 GB` RAM).

## 7. Result

Appended after the run. One table; a verdict per criterion.

## 8. Decision

Exactly one: keep, revise or stop, with one paragraph of reasoning.
