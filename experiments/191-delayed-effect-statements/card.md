---
id: "191"
title: delayed-effect statements — learning action consequences that unfold over multiple steps (sleep and energy restoration)
rung: 7
serves: [C6, P6, P12, C4, C5]
status: done
verdict: fail
arch_version: cr4
date: 2026-11-29
---

# 191: delayed-effect statements

Roadmap step 5, rung 7 (directly serves **[GOAL.md C6](../../GOAL.md)**: *"predict abstract consequences, on the horizon they unfold; no fixed prediction window"*). Closes the second blocker exposed by Card 188: `q_body` already flags empty energy as a top pain/death predictor, but Card 183's statement learner only inspects single-step transitions `t -> t+1`, so it never learns `sleep -> energy restored` (whose effect arrives ~11 steps later on waking), leaving Card 188's energy family (`6c`) at **`0%`**.

## 1. Question

If Card 183's statement learner extracts action effects across **event-bracketed / multi-step intervals** (from an action at `t` until the agent regains control or the resulting change settles) rather than only `t -> t+1`, can it learn delayed-effect statements like `sleep -> energy restored` without labels or Crafter rules, and does `cr4`'s unchanged planner + Card 188's `q_body` use that statement to survive energy depletion? Rung 7; serves C6, P6, P12, C4 and C5.

## 2. What changes

One component: **effect-horizon extraction in Card 183's statement learner** (`tools/card183/learn.py`). Perception (Card 181/190), memory (Cards 182.1, 185), `q_body` (Card 188), and `cr4`'s backward-forward planner + System 1 (Cards 184–189) are unchanged.

```
before (cr4 / Card 183)
  for each action step t: compare state(t) -> state(t + 1) ONLY
    -> action=sleep sets asleep=True at t+1; energy rises over steps t+1..t+11
    -> t -> t+1 shows little or no net change -> NO statement learned for energy -> 6c scores 0%

after (191)
  for each action step t where the agent takes action a:
    define the effect endpoint t_end:
      - if the action enters an unresponsive/committed interval (declared "asleep" proprioception),
        t_end is the first step back in control (awake again);
      - more generally, also check delayed body-token changes over a small horizon ladder
        (e.g. when the same action is not repeated and no intervening action explains the change)
    run Card 183's EXACT SAME lifted-change effect detector and focal-set condition learner
    on (state(t), action(t), state(t_end))
    -> discovers sleep -> energy restored (with its learned conditions and reliability)
    -> feeds straight into cr4's existing producers_body() and Card 188's q_body maintenance loop
```

- **Zero planner changes:** Card 188's `q_body` *already* flags empty energy as a top body spoiler (`AUROC 0.87–0.88`). The moment a statement exists in `statements_z_s*.pt` that moves the energy slot from low to high, `cr4`'s `producers_body()` picks it up automatically.
- **Safety while sleeping:** Because `sleep` leaves the agent unresponsive for ~11 steps, if a spoiler is nearby (`D(pos) >= theta_int`), System 1's existing threat reflex preempts `sleep` (retreat first, then sleep when safe). If recorded play shows `sleep` failing or causing pain when a hazard is near, focal-set contrast can also surface that naturally.
- **No Crafter rules in the brain:** The learner never names "sleep" or "energy"; it only brackets `t -> t_end` using the already-declared `asleep` proprioception flag (`cr1` declared prior) and runs Card 183's unchanged contrast algorithm.

### As built (Claude, 2026-11-29; the card above and below is Gemini's draft, approved by the user: "approve / run 190, 191, 192")

| Draft | As built | Why |
|---|---|---|
| The effect arrives about 11 steps after the action | a sleep lasts until energy is full: 12 steps from 8, 77 from 2, 99 from 0, with one point of energy per 11 steps asleep | Crafter's rule; recorded sleeps run 3 to 101 steps, median 12 |
| A try ends at the first step back in control, and "more generally" a ladder of horizons is checked | only the bracket: a try ends at the next step, or, if the agent is asleep then, at the first step it is awake again (`--bracket` in `tools/card183/learn.py`) | sleep is the only action in Crafter that takes control away; a ladder with no bracket was not needed here and is untested |
| Card 183's detector unchanged | for an action whose tries run over several steps, a body token's change counts as its effect when the tries make it five times as often as **stretches of recorded play of the same length in which the agent kept control and did not take the action**; for one-step tries this is card 183's test | compared with single steps, as card 183 does, every slow drift over 30 steps looks like an effect |
| Front-cell changes | compared one step on only, not over a bracket | the same cell is rarely looked at across a like stretch of play |
| Zero planner changes | none to the planner; one to the agent: asleep, it does nothing, and it judges the try that put it to sleep at the step it wakes | card 186 judges a try one step on, and would count every sleep as a surprise |
| `statements_z_s*.pt` refitted | the refit is written to `runs/191/`; the agent reads cr4's statements and appends the delayed one (`--stm 191`) | card 186's recorded support, the kept conditions and card 189's statement are stored by a statement's place in the list |
| Upper bound: true energy count and a true sleep statement | cr4 with the true food, drink and energy counts (danger at 2 or less, safe at 6 or more, as card 188's upper bound) and a statement written by hand, "sleep moves energy to full" (`--qb truth --sleep-truth`) | as drafted |
| 6c, 120 steps | **6c as run** (family 21): energy starts at 2, full daylight held, 300 steps, wood and stone pickaxe in turn; success is the goal made, alive, and no health lost to an empty vital | a sleep from 2 lasts 77 steps or more, which leaves under 43 of 120 steps for the goal; the gate reports the drafted length |
| 6a-all-vitals-day, 400 steps | **600 steps** (family 20): full daylight held, food, drink and energy running; success is the stone pickaxe made and alive at step 600 | at 400 steps cr4 is still alive: energy empties at step 279 and health then falls 1 in 16 steps, so 400 steps cannot tell the arms apart |
| Criterion 1: balanced accuracy of 0.90 on held-out sleeps | the share of held-out sleeps whose energy token at waking is the one the statement predicts | held-out sleeps almost never fail (177 of 177 restore energy in seed 0's test episodes), so there are no failures to balance |

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Some actions commit the agent for multiple steps before control returns or the effect completes | holds (digging, sleeping, crafting timers) | holds (`sleep`) | holds (animated/multi-step moves) | holds (macro-actions, docking, charging) | general (GOAL C6) |
| Proprioception reports when the agent is in a committed/unresponsive state (`asleep`) | holds (action busy/sleep) | holds (`asleep`) | holds (busy/animating) | holds (controller busy/charging) | declared (`cr1`) |
| Same focal-set contrast learns conditions on `(state(t), action, state(t_end))` | holds | holds | holds | holds | general (Card 183) |

## 3. Dependencies

- `cr4` (Cards 181–189; or `cr4` + Card 190 if run after 190): `tools/card183/learn.py`, `tools/card188/qbody.py`, and `tools/card184/agent.py`.
- Recorded datasets (`runs/181/train.npz`, `poke.npz`, `revisit.npz`, and Card 188's vital-depletion recording).

## 4. Data check

Run before the gate on recorded play (seed 0):
1. Count `sleep` episodes (`t_start -> t_wake`), their duration distribution (mean/max steps asleep), and how often the energy body slot changes from `t_start` to `t_wake` (and whether any other body slot changes spuriously—e.g. food/drink ticking down during sleep, which must not create a spurious "sleep makes you thirsty" goal).
2. Verify whether Card 188's `q_body` already triggers on low energy (`theta_b = 0.05`, `theta_safe = 0.17`) once an energy-restoring statement exists, or check the exact `q_body` scores across energy levels `0..9`.
3. Pin two live evaluation families (50 fresh episodes each, 3 seeds):
   - **6c. Energy-depletion interruption and resume (from Card 188):** Fresh stone-pickaxe worlds starting with `energy = 2` (120 steps, daytime), where `cr4` scored `0%`. Measure: goal made, alive, no health lost to empty energy.
   - **6a-all-vitals-day (400 daytime steps, NOTHING held except daylight):** Food, drink, **and energy** all running normally for 400 steps; goal = stone pickaxe made and alive at step 400.

**Result of the data check** (`runs/191/datacheck.json`, `runs/188/qbody_s*.json`).

1. **Sleeps in recorded play.** A sleep runs from the action that starts it to the first step awake.

| Recorded set | Sleeps (complete) | Steps, median and longest | Energy higher at waking | Energy changed one step after the action | Food fell, drink fell | Hit by a creature asleep |
|---|---|---|---|---|---|---|
| `train` (learning) | 515 (493) | 12, 79 | 99.4% | 0.4% | 56%, 61% | 1.4% |
| `poke` (learning) | 26 (16) | 57, 79 | 100% | 0% | 81%, 69% | 0% |
| `neglect` (card 188's set) | 458 (417) | 12, 101 | 96.2% | 0.4% | 59%, 62% | 3.8% |
| `test`, `neglect_test` (held out) | 173 (168), 75 (71) | 12, 79 and 12, 101 | 100%, 98.6% | 0%, 0% | 63%, 62% and 61%, 66% | 0%, 2.8% |

   - Card 183 compares one step with the next, where the energy slot changes in 0.4% of sleep actions; that is why cr4 has no statement for sleep.
   - Food and drink do fall during a sleep, in over half of them. Whether the learner makes that an effect of sleep is reported in section 7.
2. **The body scorer on energy** (card 188, unchanged). The risk of unexplained pain within 30 steps is 0.19 to 0.20 at empty energy in the three seeds and 0.04 to 0.07 at 2 to 4. With card 188's threshold of 0.05 the agent would start a sleep at energy 3 or 4 in seeds 0 and 1 and only at 1 or 0 in seed 2. The safe set (risk within 150 steps at most 0.17) is energy 6 or 7 and above.
3. **Families:** pinned as in the table above.

## 5. Feasibility gate

- **Upper bound:** Oracle (true energy count + true `sleep` statement) on 6c and 6a-all-vitals-day.
- **Trivial baseline:** `cr4` (Card 183 single-step statements only; scores `0%` on 6c).
- **Go or no-go (seed 0, 16 episodes per family, under 3 minutes):**
  1. The extended Card 183 learner discovers a statement with `action = sleep` that moves the energy slot to high energy, with precision `>= 0.90` on Card 183's existing 11 statements unchanged.
  2. On **6c (energy starts at 2)**, `cr4` scores `0%` while the agent with the learned `sleep` statement scores **$\ge 80\%$**.
  3. On **6a-all-vitals-day**, `cr4` (energy unheld) dies on **$\ge 80\%$** of episodes, while the agent with `sleep` survives and completes on **$\ge 80\%$**.

**Result of the gate: go, with criterion 2 restated against the upper bound** (seed 0, the first 16 test worlds of each family; `runs/191/*_gate_s0.json`; each run 13 s on 4 workers, 1.0 GB, no GPU; the learner 144 s, 5.9 GB of RAM, 4.2 GB of GPU memory).

| Arm | 6c as run (energy starts at 2, 300 steps) | 600 daytime steps, all vitals running | 6c as drafted (120 steps) |
|---|---|---|---|
| cr4 | 0 of 16; all dead at step 214 | 0 of 16; dead at step 420 on average | 0 of 16 |
| cr4 with the learned sleep statement | **12 of 16 (75%)** | **13 of 16 (81%)** | 8 of 16 |
| Upper bound: true counts and a hand-written sleep statement | 12 of 16 (75%) | 12 of 16 (75%) | 10 of 16 |

1. **The statement is found: pass.** The learner finds one effect of the sleep action, in 499 of 509 recorded sleeps, with no condition. Its 11 named statements score as cr4's: 19 of 20 learned conditions correct (0.95), 19 of 22 true conditions recovered.
2. **6c: 75% against the 80% asked, with the upper bound at 75%.** cr4 scores 0%. The four failures are not about energy: the agent sleeps at step 31 and wakes rested at step 120, with food and drink run down by 89 steps asleep; it then looks for a cow and loses health to thirst meanwhile, because card 188 restores one slot at a time and holds on to it.
3. **600 daytime steps: 81% against 80%: pass.** cr4 dies in 16 of 16. The three deaths: two of thirst while looking for a cow, one to five hits it never saw coming while it stood idle (skeletons are not flagged, card 190).
- **The 6c numbers above count a health loss to any empty vital**, which is how the family was pinned; counting only losses with energy empty, as the card words it, the gate reads 16 of 16 for the agent and 13 of 16 for the upper bound. Section 7 gives both.
- **Criterion change (the one this card allows).** The level of criterion 2 (85%) is above what the planner reaches with a hand-written sleep statement (75%), so a learner cannot pass it. Criterion 2 is judged instead on: the agent within 5 points of the upper bound in the mean of three seeds, no more than 10 under it in any seed, and at least 60 points over cr4. The drafted level is reported beside it.

## 6. Success criteria and prediction

Three seeds (`statements_z_s*.pt` refitted with multi-step bracketing), 50 fresh episodes per family, capped under CHARTER rule 5 (`MemoryMax=8G`, CPU/half GPU, each run under 3 minutes).

1. **Delayed-effect statement learned without labels (`C6`, `P6`):** In all 3 seeds, the learner discovers the `sleep -> energy restored` statement with **$\ge 0.90$** balanced prediction accuracy on held-out test episodes, while keeping Card 183's existing statement precision and recall within **0.02** of `cr4`.
2. **Energy survival and resume (`P12`, `C4`):** On **6c** (energy starts at 2) and **6a-all-vitals-day** (400 daytime steps, food + drink + energy all running), the agent makes the stone pickaxe and survives on **$\ge 85\%$** of episodes across 3 seeds ($\ge 80\%$ in every seed), against **`0%`** for `cr4`.
3. **No regression (`C5`, `P17`):** All `cr4` families (1–3, 4a, 4b, 5a, 5b, 6b, 7a-long) stay within **3 points** of `cr4`, and planning stays under **20 ms/decision**.

Reported without a bar: whether any other delayed-effect statement is discovered; mean sleeps per 400-step episode; health lost while asleep.

**Prediction.** All three criteria should pass cleanly—bracketing `asleep` intervals is exact, `sleep` requires no navigation target, and `q_body` already flags empty energy at the top of its risk ranking. The only subtlety to watch at the data check is ensuring the agent doesn't try to `sleep` when a zombie is within aggro range (System 1 already preempts if `D(pos) >= theta_int`, though a zombie 4–5 cells away could walk up during the 11-step sleep).

**Budget:** ~10 minutes total across data check, 3-seed statement refit, gate, and 3-seed live evaluation (each run `< 3` min, `< 8 GB` RAM).

## 7. Result

**Fail, 2 of 3, on a measure stricter than the card's; on the card's own measure all three pass.** The sleep statement is learned in every seed and the planner uses it. Criterion 2 fails on 6c because I pinned its success as "no health lost to *any* empty vital"; the card says "to empty energy". The verdict stands on what was pinned before the run, and both readings are in the table. `runs/191/`; seeds 0, 1, 2; 50 test worlds a family, the same for every arm; each live run under 100 s on 4 workers, 1.0 GB, no GPU; the learner 144 to 161 s, 5.9 GB of RAM, 4.2 GB of GPU memory.

| | Result by seed | Compared with | Bar |
|---|---|---|---|
| **1.** Held-out sleeps whose energy token at waking is the one predicted | **100, 100, 100%** of 177 | cr4 has no statement for sleep | 90% |
| Named statements: learned conditions correct, true conditions recovered | 0.95, 0.95, 0.95 and 0.86, 0.91, 0.91 | cr4: the same in every seed | within 0.02 |
| **2.** 600 daytime steps, all vitals running: stone pickaxe made and alive | **86, 86, 88%** (mean 86.7) | cr4 0, 0, 0%; upper bound 82, 86, 96% (88.0) | within 5 points of the upper bound, 60 over cr4: **pass** (drafted level of 85%: met) |
| 6c as run, as pinned: goal, alive, no health lost to any empty vital | **64, 84, 50%** (mean 66.0) | cr4 0%; upper bound 86, 84, 84% (84.7) | within 5 points of the upper bound: **fail**, 18.7 under |
| 6c as run, the card's measure: goal, alive, no health lost with energy empty | 96, 94, 96% (mean 95.3) | cr4 0%; upper bound 92, 94, 90% (92.0) | reported; it meets both the restated and the drafted level |
| **3.** cr4's ten families | every family as cr4 in every seed; 1,498 of 1,500 episodes identical | `runs/cr4/` | within 3 points |
| Planning | 0.25 ms a decision, worst 2.8 ms | cr4 0.25 ms | 20 ms |

1. **A statement with a delayed effect, learned without labels: pass.** Ending a try when control is back makes sleep's effect visible: the energy slot moves to its full token in 499 of 509 recorded sleeps, against 2 in 100,000 stretches of the same length without sleep. No condition is found, because only 10 recorded sleeps fail. No other action in Crafter takes control away, so sleep is the one statement found; the 11 named statements are unchanged.
   - **The statement also carries what a sleep costs and gives.** Drink falls by two or more over a long sleep, and health rises by several; stretches awake of the same length rarely show either, so both are attached. They are predicted on 32% and 16 to 19% of held-out sleeps. Food is not attached. Nothing in the planner asks for lower drink, so no goal comes of it.
2. **Energy kept up: pass on 600 daytime steps, fail on 6c as pinned.**
   - **600 steps:** cr4 dies in every episode, at about step 415. The agent sleeps 1.8, 1.9, 0.9 times an episode and is alive with its pickaxe in 87%, 1 point under the upper bound. Of its 20 deaths in 150 episodes, 12 are to an empty vital and 8 to a creature.
   - **6c:** the agent starts its sleep at step 31 in every seed, sleeps 87 to 108 steps and wakes with full energy; energy is never empty in an episode that loses health. What fails is thirst afterwards: of the 44 episodes with a loss, drink was empty in 43. Food and drink run down during the long sleep and come due together, and card 188 restores one slot at a time and holds on to it, so the agent hunts a cow while drink runs out. The upper bound starts on a slot at 2 or less, earlier than the learned thresholds do (drink at 1), and loses health in 14 episodes.
3. **No loss: pass.** Two episodes of 1,500 differ from cr4's: a stone-pickaxe world that runs past step 155, where energy reaches 4 and the agent sleeps 5 and 22 steps. Both still succeed.

**Reported without a bar.**

| | 6c as run | 600 daytime steps |
|---|---|---|
| Sleeps an episode | 0.98, 1.0, 0.92 | 1.76, 1.86, 0.90 |
| Steps asleep an episode | 108, 107, 87 | 114, 120, 91 |
| First sleep starts at step | 31 (energy 1) in every seed | 155 (energy 4) in seeds 0 and 1; about 254 (energy 1) in seed 2 |
| Creature hits while asleep, in 50 episodes | 7, 8, 15 | 15, 15, 6 (upper bound 32, 15, 29) |
| Other delayed statements found | none | |

- **When the agent sleeps depends on the seed.** Card 188's scorer puts energy 3 and 4 just over its threshold of 0.05 in seeds 0 and 1 (0.052 to 0.069) and just under in seed 2 (0.043, 0.045), so seed 2 sleeps only when nearly empty. The scorer and its thresholds were not touched.
- **It sleeps where it stands.** The statement has no condition, and a zombie hits a sleeper for 7 of 9 health. By day, with full light held, that costs 6 to 15 hits in 50 episodes; card 192 measures it at night.

## 8. Decision

**Keep.** The card's question has a yes on both halves: bracketing a try by the declared "asleep" lets card 183's learner find sleep's effect with no label (energy at waking predicted for every held-out sleep), and cr4's planner and card 188's scorer use it unchanged, taking 600 daytime steps from 0 to 87% alive with the goal made, level with a hand-written sleep statement. The one failed row is on a measure I made stricter than the card's by reusing card 188's success test; it counts thirst after a long sleep, which is card 188's one-slot-at-a-time maintenance and not the statement. That is the first thing a longer horizon now exposes, with two more: the agent sleeps where it stands, and when it sleeps hangs on a threshold that sits inside the scorer's noise between seeds. The code is behind `--bracket` (learner) and `--stm 191` (agent).

**Adopted as cr5** by the user, 2026-11-30 ("adopt 191 as cr5"); `--cr5` sets cr4's flags and `--stm 191`. Portability tests are paused.
