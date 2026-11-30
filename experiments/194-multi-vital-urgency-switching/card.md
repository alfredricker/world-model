---
id: "194"
title: multi-vital urgency switching — serving the highest-risk body slot so concurrent needs do not starve each other
rung: 7
serves: [P12, C4, C5]
status: done
verdict: fail
arch_version: cr5
date: 2026-11-30
---

# 194: multi-vital urgency switching

Roadmap step 6, rung 7. Closes the planner limitation exposed by Card 191: on family 6c (energy starting at 2, 300 daytime steps), `cr5` wakes from a 90-step sleep with both food and drink depleted, then Card 188's `maintain()` **locks onto one slot** (`self.maint`) until it reaches the long-horizon safe threshold—so the agent hunts a cow while drink hits 0 and drains health (`64, 84, 50%` on Claude's strict "no health lost to any empty vital" measure, vs `86, 84, 84%` for the upper bound).

## 1. Question

If Card 188's `maintain()` ranks all threatened body slots by their current **short-horizon unexplained-pain risk** (`q_short`, with a small hysteresis margin for the active slot) rather than locking onto the first threatened slot until safe, does `cr5` eliminate concurrent-vital starvation after long sleeps without regressing any existing family? Rung 7; serves P12, C4 and C5.

## 2. What changes

One component: **slot priority ordering in `maintain()`** in `tools/card184/agent.py` (~10 lines). `q_body` (Card 188), statements (183, 191), and all other components are unchanged.

```
before (cr5 / Card 188 maintain)
  cands = [self.maint] + [other slots with q_short >= tb]
    -> once self.maint starts (e.g. food at 2, q_short = 0.06), it holds lock until q_long <= ts
    -> if drink drops to 0 (q_short = 0.25) while hunting a cow, drink is ignored -> health lost

after (194)
  for each active slot s (either s == self.maint and not yet safe, or q_short(s) >= tb):
      urgency(s) = q_short(s) + (delta_h if s == self.maint else 0.0)
  order cands by descending urgency(s); serve the highest-urgency slot with an executable plan
    -> if drink's risk exceeds food's by more than delta_h, immediately switch to drink
    -> once drink rises above danger (or safe), resume food without thrashing
```

- **Zero Crafter rules:** Uses only the learned `q_short` risk already computed by Card 188 (`q["short"][s][k]`) and a single small hysteresis constant `delta_h` (e.g. `0.02`, chosen on validation, never test).
- **Optional check on immediate vs. long-search plans:** If the highest-urgency slot's producer requires `explore` while a comparably urgent slot is immediately actionable (`act` or `nav` to known water), note in the data check whether pure `q_short` urgency suffices or if a small reachability tie-break helps.

### As built (2026-11-30, approved by the user: "run / approve 193-194")

| Drafted | Built | Why |
|---|---|---|
| Order the slots by 30-step risk, a margin for the current one | The same (`--urg 0.02`). A slot once begun stays a candidate until it is safe, so the agent returns to it | "resume food" in the draft needs the first slot remembered |
| Nothing else | **Added at the gate, the card's one revision** (`--pre`): before a statement that takes control away fires (a try that ends when control is back, card 191), every other body slot its learned effect changes must show a safe token; one that does not is restored first | Ordering by risk alone sends the agent to sleep with drink low and loses the two-vitals family (gate, section 5). The sleep statement's learned effect already names drink |
| `delta_h` chosen on validation | 0.02, from 0, 0.02 and 0.05 on the first 16 validation worlds of each family in three seeds | 0 and 0.02 score the same; 0.02 switches half as often; 0.05 loses the gain |
| 6d: food 2 and drink 1, or energy 2 and drink 2 | Both, in turn by episode: family 23, 300 steps, full daylight held, goal a stone pickaxe, success as 6c | |
| Upper bound: the oracle with urgency by count | `--cr5 --arm oracle --urg`: true classes, zombie positions and counts; the slot with the lowest count first, a margin of half a count. It does not depend on the seed, so it is one arm of 50 episodes | Card 191's upper bound on 6c (86, 84, 84%) was a different arm: learned tokens with true counts |

Code: `maintain()`, `risk_now()` and `before()` in `tools/card184/agent.py`; flags and family 23 in `tools/card184/run.py`; `tools/card194/datacheck.py`.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Multiple internal needs can become urgent simultaneously | holds (health/hunger/air) | holds (food/drink/energy) | holds (multi-resource limits) | holds (battery/thermal/load) | general (Card 188 `q_body`) |
| Serving the highest short-horizon pain risk with hysteresis prevents starvation without thrashing | holds | holds | holds | holds | general (standard priority scheduling) |

## 3. Dependencies

- **`cr5`** (`cr4` + Card 191 adopted; independent of Card 193 and can be run before, after, or alongside it).
- `tools/card184/agent.py` (`maintain()`), `runs/188/qbody_s*.pt`, and Card 191's families (`6c` / family 21, `600 daytime steps` / family 20).

## 4. Data check

Run before the gate on seed 0 (`runs/191/` failure episodes of family 21 / `6c`):
1. Inspect the 44 episodes of `6c` where `cr5` lost health to an empty vital: verify in how many of them `self.maint` was locked onto another slot while the empty vital had strictly higher `q_short`.
2. Check the `q_short` gap between `drink=0..2` and `food=0..3` across all 3 seeds to pick a sensible hysteresis `delta_h` on validation episodes (first 16 validation worlds, never test).
3. Pin a **dual-vital stress family (`6d`)**: 50 fresh daytime worlds starting with **food=2 and drink=1** (or **energy=2 and drink=2**, 300 steps, goal = stone pickaxe; success = goal made, alive, no health lost to any empty vital).

**Result of the data check** (`runs/194/datacheck.json`; cr5 rerun on 6c with a log of each health loss, 10 s a seed).

1. **Half the losses are the lock.** cr5 loses health to an empty vital in 16, 5 and 23 of 50 episodes (44 of 150). At the first loss drink is the empty vital in 43.

| What the agent was restoring at the first loss | Seed 0 | Seed 1 | Seed 2 | All |
|---|---|---|---|---|
| Another slot, with a lower risk than the empty one (the lock) | 9 | 0 | 13 | 22 |
| The empty slot itself: on its way to water, too late | 7 | 5 | 10 | 22 |

   - The second row is not about order. Drink's 30-step risk crosses card 188's threshold of 0.05 only at a count of 1 (0.056, 0.057 in seeds 0 and 1) or 0 (seed 2: 0.048 at 1), so the agent sets out for water about 20 steps before health is lost. Food crosses it at 3 or 2.
2. **Risk by count** (30-step risk of pain nothing nearby explains, seed 0; the other seeds within 0.02):

| Count | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Food | 0.24 | 0.09 | 0.08 | 0.05 | 0.03 |
| Drink | 0.13 | 0.06 | 0.03 | 0.03 | 0.03 |
| Energy | 0.20 | 0.20 | 0.05 | 0.05 | 0.05 |

   - Empty drink (0.13) outranks food at 1 to 3, so the order turns the agent to water once drink is empty. It does not outrank empty food (0.24) or energy at 1 (0.20). The scorer measures how often pain followed in recorded play, not how soon it comes.
3. **6d pinned** as in the table above (family 23).

## 5. Feasibility gate

- **Upper bound:** Oracle (`--arm oracle --cr5`) with urgency switching (urgency = `-count`) on strict `6c` and `6d`.
- **Trivial baseline:** `cr5` with Card 188's one-slot lock (scored `64, 84, 50%` on strict `6c`).
- **Go or no-go (seed 0, 16 episodes per family, under 2 minutes):**
  1. On strict **6c** (energy starts at 2, no health lost to *any* empty vital), urgency switching beats `cr5`'s one-slot lock by at least **15 points** and stays within **10 points** of the upper bound.
  2. On **6d** (dual-vital start), urgency switching beats `cr5` by at least **20 points** with zero vital-thrashing loops (mean switches per episode `< 6`).

**Result of the gate: no-go for the mechanism as drafted; go after the card's one revision, with the bars restated against the upper bound** (seed 0, the first 16 test worlds of each family; `runs/194/*_gate_s0.json`; each run 10 s on 6 workers, 1.0 GB, no GPU).

| Arm | Strict 6c (energy starts at 2) | 6d (two vitals start low) | 6d by start: energy and drink, food and drink | Switches an episode |
|---|---|---|---|---|
| cr5 (one slot until safe) | 12 of 16 (75%) | 10 of 16 (62%) | 7 of 8, 3 of 8 | 0.1, 0.1 |
| Ordered by risk, as drafted | 14 of 16 (88%) | **8 of 16 (50%)** | 3 of 8, 5 of 8 | 1.9, 1.5 |
| Ordered by risk, slots safe before a sleep (the revision) | **14 of 16 (88%)** | **12 of 16 (75%)** | 7 of 8, 5 of 8 | 1.8, 0.7 |
| Upper bound, one slot until safe | 13 of 16 (81%) | 9 of 16 (56%) | 5 of 8, 4 of 8 | 0, 0.1 |
| Upper bound, ordered by count | 13 of 16 (81%) | 13 of 16 (81%) | 7 of 8, 6 of 8 | 0.5, 1.8 |

1. **As drafted, the order loses 6d.** With energy and drink both at 2, energy reaches 1 while the agent is on its way to water. Energy at 1 carries a risk of 0.20 against 0.06 for drink at 1, so the agent turns to energy and sleeps about 90 steps with drink at 1. Five of the eight episodes lose health to thirst at step 118, as that sleep ends. cr5's lock finishes drinking first.
2. **The revision.** The learned sleep statement already says a sleep lowers drink (card 191). Before a statement that takes control away fires, the slots its effect changes are made safe. Chosen with the margin on validation worlds (mean of three seeds, 16 worlds each): cr5 46% and 46% on 6c and 6d; order alone 54% and 48%; safe-before-sleep alone 46% and 60%; both 54% and 65%.
3. **Criterion change (the one this card allows).** The drafted bars ask for 15 points over cr5 on 6c and 20 on 6d. On these worlds the upper bound is 6 and 19 points over cr5, so neither can be passed. The gate is judged on: over cr5 on both families and within 10 points of the upper bound. Both hold (88% against 81%, 75% against 81%), with under 2 switches an episode. In section 6, the 6d part of criterion 2 becomes "within 5 points of the upper bound and 10 over cr5 in the mean of three seeds"; criterion 1 and the 600-step part stand as drafted.

## 6. Success criteria and prediction

Three seeds (`cr5` + urgency switching), 50 fresh test episodes per family, capped under CHARTER rule 5 (`MemoryMax=8G`, CPU-only, each run under 2 minutes).

1. **Strict 6c closed (`P12`, `C4`):** On Card 191's pinned **6c** (energy starts at 2, 300 daytime steps, no health lost to *any* empty vital), `cr5 + urgency` scores within **5 points** of the upper bound across 3 seeds (no more than 10 under in any seed) and beats `cr5` (`66.0%` mean) by at least **15 points**.
2. **Dual-vital stress & 600-step survival (`P12`, `C4`):** On **6d** (dual-vital start), `cr5 + urgency` beats `cr5` by at least **20 points** across 3 seeds; on **600 daytime steps** (all vitals running), it matches or beats `cr5` (`86, 86, 88%`).
3. **No regression (`C5`, `P17`):** All `cr5` families (1–3, 4a, 4b, 5a, 5b, 6a-day, 6b, 7a-long) stay within **3 points** of `cr5`, and planning stays under **20 ms/decision**.

**Prediction.** Switching `maintain()` from FIFO slot lock to `q_short` priority with hysteresis is a ~10-line change that should cleanly eliminate the 43/44 thirst-while-hunting-cow failures in `6c` and lift 600-step all-vitals survival by a few points as well. The only edge case to watch is if `q_short` for `drink=1` is noisier than `food=1` in one seed (which the data check will reveal immediately).

**Budget:** ~5 minutes total across data check, gate, and 3-seed live runs (CPU-only, `< 1.5 GB` RAM).

## 7. Result

**Fail, 1 of 3.** Ordering the slots by risk, with the slots a sleep changes made safe first, reaches the upper bound on both families (76% against 78%, 65% against 64%) and costs cr5's families nothing. It is 10 points over cr5 on strict 6c where the card asks 15, and 600 daytime steps are 3 points lower, not better. Three seeds, 50 fresh episodes a family, `runs/194/`; each run under 70 s on 6 workers, 1.0 GB, no GPU.

| | Result by seed | Compared with | Bar |
|---|---|---|---|
| **1.** Strict 6c: goal, alive, no health lost to any empty vital | **78, 84, 66%** (mean 76.0) | cr5 64, 84, 50% (66.0); upper bound 78% | within 5 of the upper bound: met in the mean, seed 2 is 12 under (bar 10); 15 over cr5: **10.0, fail** |
| **2.** 6d: two vitals start low | **68, 64, 62%** (mean 64.7) | cr5 60, 64, 26% (50.0); upper bound 64%; order alone, as drafted, 50, 44, 22% (38.7) | restated: within 5 of the upper bound and 10 over cr5: met (drafted bar of 20 over cr5: 14.7) |
| 600 daytime steps, all vitals running | 78, 90, 82% (mean 83.3) | cr5 86, 86, 88% (86.7); upper bound 84% | matches or beats cr5: **fail**, 3.3 under |
| **3.** cr5's ten families | as cr5 in every family and seed, except 400 daytime steps: 90, 94, 92% against 92, 92, 94% | `runs/191/` | within 3 points: **pass** |
| Planning | 0.26 ms a decision, worst 2.9 ms | cr5 0.25 ms | 20 ms: pass |

1. **Strict 6c: fail on the gain asked.** Health lost to an empty vital falls from 0.70, 0.18, 0.90 losses an episode to 0.30, 0.26, 0.46. Seed 1 had no lock failures to fix (data check) and is unchanged. The order alone gives the same 78, 84, 66%: on this family the agent sleeps with drink still high, so the revision does nothing.
   - **What still fails** (36 of 150 episodes): the agent is already on its way to water or a cow when the vital empties (20), food and drink are empty together and it serves food, the higher risk (8), the goal is not made (5), it dies (2), other (1).
2. **6d: at the upper bound, by the revision.** The order alone is 11 points under cr5; with slots made safe before a sleep it is 15 over. The largest gain is seed 2 (26 to 62%), where drink at 1 sits under the threshold, so cr5 too goes to sleep thirsty.
   - **600 steps got no better.** 33 of 150 episodes change, 14 for the better and 19 for the worse. Losses to an empty vital fall (2.1, 2.9, 2.5 an episode to 1.7, 1.3, 2.1) and creature hits rise in two seeds (43 to 64, 37 to 54 in 50 episodes): seed 2 switches four times an episode. More trips across open ground is the likely cause; it was not traced.
3. **No loss: pass.**

**Reported without a bar.** Switches an episode: 1.1, 0.5, 2.5 on 6c; 0.9, 0.4, 0.7 on 6d; 1.1, 0.5, 4.1 on 600 steps (cr5: under 0.1).

- **The upper bound is low, and the agent is at it.** With true counts and the lowest count served first, 22% of 6c and 36% of 6d still fail. What is left is not the order of the slots.
- **The risk is not an urgency.** Card 188's scorer gives how often pain followed a token in recorded play. Empty drink reads 0.13 and energy at 1 reads 0.20, though empty drink hurts within 16 steps and energy at 1 not for 30 or more. The order built on it needed the revision for that reason.
- **Drink is started late.** Its risk crosses the threshold only at a count of 1 or 0. That is card 188's threshold, set by hand, and it accounts for the largest group of remaining failures.

## 8. Decision

**Keep, not adopted.** The card's question has half a yes. Serving the most urgent slot ends the failures the lock caused, and the agent reaches the upper bound on both families with no loss on cr5's. It needed a second rule the card did not draft: a slot that a sleep will lower is made safe before the sleep, read from the sleep statement's own learned effect. Two things the card predicted did not happen: the gain on 6c is 10 points, not 15 (only half of cr5's failures were the lock), and 600 daytime steps did not improve. The code is behind `--urg 0.02 --pre`; whether it becomes part of a version is the user's decision. What limits these families now is when a slot is started, not which slot comes first: the threshold at which drink is restored, and a risk that would count how soon pain comes.
