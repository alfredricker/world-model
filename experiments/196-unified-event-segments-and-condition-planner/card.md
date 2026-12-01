---
id: "196"
title: unified event segments and condition-level belief planner
rung: 7
serves: [P7, P12, P21, C2, C4, C5, C6]
status: draft
verdict:
arch_version: cr5
date: 2026-11-30
---

# 196: unified event segments and condition-level belief planner

Roadmap steps 2, 5, 6, 7 and 8, rung 7. Approved by the user to change several parts at once in order to remove accumulated special-case engineering in `tools/card184/agent.py` (cards 187–195).

**Why this card.** Between cards 187 and 195, six instances of the same phenomenon—a transition that changes whether conditions hold—were built as separate subsystems wired together by a hard-coded `if/else` priority tree: 1-step action statements (183), delayed actions using a declared `asleep` flag (191), a separate body-pain scorer with hand-set `0.05/0.17` thresholds and `maintain`/`top_up`/`--urg`/`--pre` (188, 194), a separate spoiler-hazard field with `flee`/`clear`/`kc=30` (187, 189), a separate dusk forecast with a binary `p95` switch (195), and a ~100-line Crafter-only 2-cell bunker state machine (193). Every recent failure came from seams between these special cases: card 194's urgency order sent the agent to sleep thirsty until `--pre` was bolted on; card 195's binary forecast cost 13 points by day because false alarms had no cost in the decision.

## 1. Question

If `cr5`'s separate survival, hazard, forecast and delayed-action mechanisms are unified into (a) unsupervised event segmentation over `(p, z, t)` tokens covering both agent actions and autonomous world processes, (b) one condition-evaluation check over each event's `before → after` state change (with no trajectory simulation), and (c) one backward-chaining planner ranked by belief, does the unified brain match `cr5` across its daytime, spoiler and multi-vital families while deleting the hard-coded decision tree and the declared `asleep` flag? Rung 7; serves P7, P12, P21, C2, C4, C5 and C6.

## 2. What changes

Three unified components replace the special-case pipelines in `tools/card183/learn.py` and `tools/card184/agent.py` (all behind a clean new flag `--u196`, leaving `--cr5` reproducible):

```
before (cr5 + cards 193–195)
  learners:  1-step statements (183) + asleep-bracketed sleep (191) + q_body (188) + q_spoil (187) + forecast (195)
  forward(): steps body tokens Zb only; ignores world effects and spoilers
  act():     hard-coded tree: flee -> shelter -> clear -> maintain(0.05/0.17, urg, --pre) -> forecast(p95) -> top_up -> plan

after (196, unified)
  1. Unsupervised event segments (one format for actions AND autonomous world processes):
       E = (trigger, preconditions, before -> after, reliability)
     - Agent events: segment a try from action until changing tokens reach a stable plateau
       (1 step for ordinary actions; multi-step plateau for sleep, with NO declared `asleep` flag).
       Captures every persistent token change of the segment (e.g. sleep: energy -> full AND drink -> lower).
     - World / spoiler events (trigger = world): recurring token transitions that happen without a
       lifting agent action—spontaneous body decay, pain onset (unifying empty-vital pain and
       adjacent-mob pain into one spoiler family), and global-view regime shifts (day -> dusk/dark).
  2. Condition evaluation on state changes (no trajectory simulation):
     - Every goal, precondition and spoiler precondition is a predicate c(state) on the same (p, z, t) tokens (C2).
     - Evaluating c on an event's `before -> after` change answers both:
         False -> True : E achieves c (backward chaining)
         True  -> False: E undoes c, or enables a spoiler whose precondition becomes True (forward check).
  3. One backward-chaining + belief-ranked planner (no hard-coded priority tree):
     - Every goal carries the universal condition `not pain` (no spoiler fires).
     - Backward: for any unmet condition—or any spoiler whose preconditions hold or are enabled by the
       active chain—find an event segment whose state change makes the condition true or negates a
       spoiler precondition (e.g. restore a body slot, step out of adjacency, remove the flagged token).
     - Forward check (one event segment at a time, abstract condition level only): apply each event's
       `before -> after` change along the chain; any undone precondition or enabled spoiler (such as
       sleep moving drink into the thirst-pain region) becomes a condition to satisfy first.
     - Chain selection: rank candidate chains by belief (CHARTER: product of reliabilities x condition
       beliefs x belief that no spoiler fires), replacing binary thresholds and the `act()` cascade.
```

- **Removed:** declared `asleep` flag in learning and acting, `q_body` (`0.05/0.17`), `maintain()`, `top_up()`, `--urg`, `--pre`, `forecast()` binary `p95` switch, separate `flee`/`clear` state machine, and card 193's Crafter-only 2-cell bunker (`site_ok`/`build`/`leave`).
- **Kept unchanged:** encoder (card 181), cell memory + belief head (182.1), moving-token region head (185), live cross-episode condition revision (186), and declared true-map walking (`free`/`path`).
- **General-form margin (AGENTS.md):** replacing hand-tuned Crafter thresholds (`ti/tr/lam/kc/tb/ts`) with one belief-ranked planner may cost up to **5 points** on `cr5`'s spoiler families initially; any loss is recorded in `ARCHITECTURE.md` to win back later.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Events are stable-to-stable token transitions (agent or autonomous world) | holds | holds | holds | holds | general (replaces declared `asleep` and separate `q_body`/`q_spoil`/`forecast`) |
| Conditions and spoiler preconditions live in the same `(p, z, t)` token space | holds | holds | holds | holds | general (C2) |
| A pain/harm signal marks terminal spoiler events | holds (health/damage) | holds | holds (loss/reset) | holds (collision/fault) | declared (as in cr1–cr5) |
| Pose with facing, body-slot layout, and walking on the true map | pose yes; walking no | holds | screen coords | odometry yes; walking no | declared in adapter (as in cr1–cr5; walking to be replaced by learned skills later) |

### As built so far (2026-11-30, in progress; the user: "start working on card 196")

| Drafted | Built | Why |
|---|---|---|
| Plateau segmentation over `(p, z, t)` tokens | Boundaries in one adapter token for the frame as a whole (mean and spread of each colour over the view): a step whose change is beyond the two-cluster cut, where the agent's own pose did not move. A try whose next step is a boundary runs to the next boundary or the first step the pose moves; a step inside such a stretch starts no try (`tools/card196/seg.py`) | Card 181's encoder ignores the grey tint of sleep: 4.8% of cells change at sleep onset (data check 1, first try). Moves explain most frame changes |
| An action is delayed if any try is held | If most of its tries open a stretch; the few held tries of other actions (a placement that changed the frame) are left out | One held placement made "place stone" delayed and cost it 13 points of reliability |
| Logistic pain model | Additive rates: rate = e^(g·inside) × (base + one rate per body token + one per flagged-token distance); p(pain next step) = 1 − e^(−rate) (`risk.py`) | The logistic gave empty vitals 0.015–0.018 per step against 0.05 true, and full vitals 0.006–0.009 against 0.0005; causes of pain add (CHARTER's independence) |
| World events as segments | Per body token, the rate at which it changes by itself, outside a stretch and inside one; per step, how the nearest flagged token's distance (1–4, none) changes when the agent stays, steps away or steps toward it | What the forward check carries the body and the hazard forward with |
| Forward check applies the event's `before → after` | The statement's pairs where they apply, the inside rates for slots it has no pair for, for as long as its stretch lasts (by start token); a statement whose conditions still hold after its effect repeats until its slot stops gaining; a slot whose pairs all end at one token is set to it from any start | Sleep's drink pairs never start at 2 or below; one drink valued water at +1; sleep had no pair from energy 0 or 1 |
| Belief-ranked chains | Each decision: the goal's chain, every statement whose body effect applies now as a prefix, the clearing statement, and one step away; belief = prefix reliabilities × e^(−expected pain onsets) over walking, the stretch, and the goal's chain (resting: 150 steps) | `agent196.py`; `--u196`, `--no-world-events` in `tools/card184/run.py` |

| (review by the user, 2026-11-30) | The pain model gives **health lost per step** (Poisson rates; a death loses the health left), with **no factor for being inside a stretch**, fitted on steps outside one; a statement whose effect moves another slot to a token with more pain is also tried **after the statement that improves that slot** (drink → sleep → goal); **away** is the first step of the least-pain path on the field to a cell no flagged token reaches | The inside factor (rate × e^−2.5) said sleep protects, because recorded play slept only where safe; one prefix deep sent the agent to sleep thirsty (card 194's failure); the old step away ignored walls |

Declared beyond cr5: a search into the unknown counts as 30 steps; resting is judged over 150 steps.
**Simplification target (the user's review):** the forward check still carries the body and the flagged token's distance step by step over each phase (up to 1,200 matrix powers precomputed), and the candidates come from four templates (goal, prefix, clear, away). This is a forward simulator at the level of conditions; it must not be locked into the next arch_version without a card that replaces it by chaining over conditions.

## 3. Dependencies

- **`cr5`** perception, memory, region head and revision (`runs/181/enc_b_s*.pt`, `runs/182/head_b_s*.pt`, `runs/185/rhead_s*.pt`, `tools/card184/agent.py`).
- **Unsupervised plateau segmentation:** Zacks et al. 2007 and Baldassano et al. 2017 ([LITERATURE.md](../../LITERATURE.md), stable states between boundaries).
- **Belief-ranked backward/forward condition chaining:** [CHARTER.md](../../CHARTER.md) Roadmap steps 5–7 and Cheng 1997 focal-set contrast (card 183).
- Recorded play `runs/181/train.npz` and `test.npz` (and card 188's neglect recording if needed for empty-vital spoiler contrast).

## 4. Data check

Before the gate, seed 0, on recorded play (`train.npz` / `test.npz`):
1. **Unsupervised multi-step bracketing without `asleep`:** Check whether plateau segmentation recovers the `sleep` segment (`energy → full` and `drink → lower`) in all 3 seeds with precision/recall ≥ 0.95 against the true `asleep` spans, without reading `D["sleep"]`.
2. **Unified spoiler discovery:** Check that contrast before `pain` (with no separate `q_body` vs. `q_spoil` split) discovers both (a) adjacent-mob spoilers and (b) empty-food, empty-drink and empty-energy spoilers, with held-out AUROC ≥ 0.85.
3. **Condition-change consistency:** Verify on held-out `sleep` segments that applying the learned `before → after` effect to a low-drink state (`drink ≤ 2`) flips the thirst-pain spoiler's precondition to `True` in ≥ 90% of cases (so the planner catches it with no `--pre` rule).
4. **Autonomous regime events:** Check whether unsupervised global-token segmentation discovers the day → dusk/dark transition and links it to elevated spoiler-event rate without reading `daylight`.

## 5. Feasibility gate

Seed 0, first 16 test worlds per family, CPU-only under CHARTER rule 5 (`MemoryMax=8G`, under 3 minutes):
- **Upper bound:** Unified planner on oracle tokens (`--arm oracle --u196`, true classes/counts, no `asleep` flag, no hard-coded priority tree).
- **Trivial baselines:** (a) `cr5` as adopted; (b) unified planner with autonomous world/spoiler events disabled (`--no-world-events`, showing the unified event model is what carries survival and spoilers).
- **Go:**
  1. Unsupervised segmentation recovers `sleep` (energy + drink side effect) and both body and mob spoilers with no `asleep` flag (Data checks 1–3 pass).
  2. On **6c** (energy=2) and **6d** (dual low vitals), `--u196` beats `--no-world-events` by ≥ 40 points and matches or beats `cr5` (`12/16` and `10/16` at card 194's gate) with no `--pre` or `--urg`.
  3. On **5a** (chasing zombie, family 10) and **600 daytime steps** (family 20), `--u196` stays within 2 of 16 of `cr5` (`13/16` each).

## 6. Success criteria and prediction

Three seeds (`--u196`), 50 fresh test episodes per family, capped under CHARTER rule 5 (`MemoryMax=8G`, 6 cores, CPU-only):

1. **Unified multi-vital & long-horizon survival (P12, C2, C4):** On **6c** (family 21, strict no health lost to empty vital) and **6d** (family 23, dual low vitals), `--u196` beats `cr5` (`66.0%` and `50.0%` mean) by at least **8 points** on each and stays within **5 points** of the oracle upper bound, with **600 daytime steps** (family 20) within **3 points** of `cr5` (`86.7%`)—using zero hand-coded maintenance rules (`maintain`, `top_up`, `--urg`, `--pre`) and no `asleep` flag.
2. **Unified spoiler handling (P12, P21, C4):** On `cr5`'s spoiler families (**4a** family 5, **4b** family 6, **5a** family 10, **5b** family 11, **6b** family 13), `--u196` stays within **5 points** of `cr5` in the 3-seed mean (stated general-form margin) using only spoiler-precondition negation and belief-ranked chaining (no separate `flee`/`clear` state machine).
3. **No regression & speed (C5, P17):** Core chaining and revision families (**1–3**, **R1/R3**) stay within **3 points** of `cr5`; planning stays under **20 ms/decision**.

Reported without a bar: unmodified Crafter (**8a** family 19, **Mode A** family 17, **Mode B** family 22) as the clean unified baseline before adding learned topological barriers (Card 197) or online discovery; ablation of world events (`--no-world-events`).

**Prediction.** Unsupervised plateau segmentation should cleanly recover `sleep` and its `drink` side effect because energy steps monotonically while the agent is immobile, so `6c` and `6d` should match card 194 (`~76%` and `~65%`) *without* `--pre` or `--urg`. The hardest part will be matching `cr5`'s `5a`/`6b` spoiler scores within 5 points without hand-tuned `ti/tr/kc`: belief-ranked chaining may hesitate between retreating and clearing until spoiler-event reliability and per-hit pain belief are calibrated cleanly from recorded play.

**Budget:** ~35 minutes total (event segmentation & learner fit ~3 min/seed on GPU, 4 GB; all 3-seed live evaluations < 3 min each on 6 CPU cores, < 2 GB RAM). No single run exceeds 10 minutes.

**Data checks (2026-11-30):**
1. **Pass.** Boundaries in the frame token bracket every true sleep in all 8 recorded splits (recall 1.0); precision 0.971 on the pooled test splits (312 stretches, 9 false: a table or stone placed by day, each closed by the next move) and 0.965 on the learning splits. Statements learned with `--seg` match card 191's in seed 0, the sleep statement exactly (499 tries, reliability 0.98). `runs/196/datacheck1.json`, `learn_s*.log`.
2. **Near the bar.** One additive model, seed 0, held-out AUROC: creature pain 0.89 (test) and 0.86 (neglect test); empty-vital pain 0.86 and 0.84 (4 and 44 events). `runs/196/risk_s0.json`.
3. **As worded it cannot be met:** only 7 of 33 held-out sleeps that start with drink at 2 or less end with it empty. The predicted drink token at waking is right in 29 of 33; 5 of the 7 that end empty are predicted to enter the thirst-pain region, none of the others.
4. **Regime found, weak link.** The frame token's first component splits off a regime holding 98% of dark steps and under 1% of day steps, with no daylight read; creature pain per step is 1.4 times higher in it in learning play, 1.1 on test. Not used by the pain model. `runs/196/regime.json`.

**Gate, in progress (seed 0, first 16 test worlds; goal made and alive, unhurt for 5a):**

| Arm | 6c (21) | 6d (23) | 5a (10) | 600 days (20) |
|---|---|---|---|---|
| cr5 | 12 | 10 | 14 | 13 |
| u196, first build | 13 | 6 | 10 | 9 |
| u196, no world events | 12 | 3 | 8 | 9 |
| u196 + remembered sightings for the nearest flagged token | 13 | 5 | 10 | 12 |
| the same + set-to effects (sleep from any energy) | 12 | 5 | 7 | 10 |
| **+ the review's fixes** (health lost, no inside factor, two-statement prefixes, away on the field) | **12** | **10** | **8** | **12** |
| the same, no world events | 7 | 1 | 7 | 8 |
| **+ the second review** (away as a complete event: the least-pain retreat to a cell no flagged token reaches, then the goal from there, as clear is scored; approach, strike and retreat hold their chase mode for the whole phase; the chase record and the nearest distance count only flagged tokens the region head expects to move) | **13** | **10** | **10** | **15** |
| the same, no world events | 8 | 2 | 9 | 11 |
| + every moving flagged token within 4 cells carried through the forward check (rates add; clear removes only its target) | 13 | 11 | 10 | 15 |
| + a retreat ends with the tokens at distance 4, not gone (the review's wording; gate 6 had them vanish) | 13 | 11 | 9 | 15 |
| **+ pain = chance of pain (fitted on 0/1) × mean health lost per cause** (the third review) | **13** | **11** | **9** | **12** |
| the same, no world events | 8 | 4 | 8 | 11 |

Against the gate as written: 6c and 6d match cr5 (12, 10); over no world events by 31 and 56 points (asked 40 on each: 6c fails); 5a 8 against cr5's 14 (asked within 2: fails); 600 days 12 against 13 (passes).

After the second review, against the gate as written: 6c 13 and 6d 10 match or beat cr5 (12, 10); over no world events by 31 and 50 points (6c fails the 40 asked; the review proposes restating that bar against cr5, which is the user's call); 5a 10 against cr5's 14 (asked within 2: fails); 600 days 15 against 13 (passes). Retreat is now chosen in all 16 5a worlds; it fixed worlds 0, 5 and 11, but in worlds 1, 2 and 9 the zombie closed during the retreat, the agent cleared late at distance 1 (8–16 strike decisions, the zombie not defeated) and **died**, where gate 4 had no deaths. Moving-only tokens barely changed the chase record: a moving flagged token beside a still agent stays beside it 85% of 19,775 steps (88% before), so the record is not polluted after all; zombies do stay. Data check 2b (diagnostic): the same model fitted to whether pain fired (0/1) reads empty-vital pain at 0.81 and 0.79 (health lost: 0.70, 0.72; outside a stretch both), so the drop came from the health-lost target, not from asleep steps in the scoring.

Third review, checked on a trace of all 16 5a worlds (the truth printed, never read for acting). Neither suspected cause holds: strike never had a static token to target (every one it could strike was a zombie), and the retreat lacked a target in only 2 steps each of worlds 1 and 3. Every world that cleared and died (1, 2, 9), and world 3, had **two zombies** near; the planner carried only the nearest, so clearing looked like "then nothing is near" and the second attacker's hits were not counted. Carrying every moving flagged token (rates add, as in the pain model) removed all three deaths. cr5 passes worlds 1, 3 and 8 by walking to the goal and never being hit; u196 there retreated for 22–38 steps. Ending a retreat with the tokens at distance 4 rather than gone (an error of mine in the second review's fix) cost one world (10 to 9), within the noise of 16; it is kept because it is the honest belief. The factored pain model: severity 1.24 for an empty vital and 1.93 beside a flagged token (shared among causes by their rates; health lost on pain steps: 662 ones, 2,276 twos, 52 more); data check 2 scored on the chance of pain reads empty-vital 0.81 and 0.79, creature 0.86 and 0.85 (bar 0.85); chance × severity, which the agent uses, ranks empty vitals at 0.70 and 0.73, as expected when creature states are weighted ~1.6× more.

Against the gate as written, after the third review: 6c 13 and 6d 11 beat cr5 (12, 10); over no world events by 31 and 44 points (6c fails the 40 asked; the review proposes "beats no world events by at least 25 and matches or beats cr5", the user's call); 5a 9 against 14 (fails); 600 days 12 against 13 (passes). What still separates 5a from cr5: u196 retreats where cr5 walks on unhurt; the retreat's score counts a chaser that the chase record says stays near, but not the time lost, and the goal's own path passing the zombie is scored only through the nearest-distance chain.

What limits 5a now: every failure makes the goal and is hit, either walking on while the zombie closes (2 of 8) or clearing once it is adjacent (6 of 8). The chase record is polluted: beside a flagged token with the agent still, the token "stays adjacent" 88% of 21,645 steps, mostly static tokens the spoiler query flags by mistake (29% false alarms), so the planner believes a chaser never leaves unless cleared. Next: count only flagged tokens the region head (card 185) expects to move, in the chase record and the nearest distance. With the review's fixes, data check 2 reads empty-vital pain at 0.70 and 0.72 (creature 0.86, 0.86) on steps outside a stretch.

Before the review: (a) the pain model learns from recorded play that pain is rare inside a stretch (rate × e^−2.5), because the recorder slept where it was safe; a zombie hits a sleeper for 7, and the planner now sees sleep as safe near flagged tokens; (b) the rate beside a flagged token is 0.05 per step, so clearing and resting differ by a hair, and a zombie hits a resting agent four or five times; (c) a hit costs 2 health and an empty vital 1, but the belief counts onsets, not health lost. Planning 6 ms a decision (cr5 0.2 ms).

## 7. Result

*(Pending the gate.)*

## 8. Decision

*(Pending.)*
