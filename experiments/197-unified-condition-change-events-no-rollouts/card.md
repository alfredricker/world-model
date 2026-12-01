---
id: "197"
title: unified condition-change events without rollouts
rung: 7
serves: [P6, P12, P21, C2, C4, C6]
status: draft
verdict: revise (no-go at gate)
arch_version: cr5
date: 2026-11-30
---

# 197: unified condition-change events without rollouts

Roadmap steps 5 and 7, rung 7. First card of the zero-rollout series (197–199): unifies agent effects and spoilers into one condition-change event model and deletes [Card 196](../196-unified-event-segments-and-condition-planner/card.md)'s 1,200-step Markov rollout (`Pn_pow`, `exposure`, `body_logits`) and four candidate templates.

**Why this card.** Card 196's `agent196.py` replaced `cr5`'s `if/else` cascade, but it did so by introducing a step-by-step forward simulator (`Pn_pow` up to 1,200 steps) over four hard-coded templates (`goal`, `prefix`, `clear`, `away`). That violates [GOAL.md](../../GOAL.md) P21 (System 2 deliberates over chains of conditions, not rolled-out trajectories) and caused the `5a` failure mode: `goal` rolled step 1 with `mode_of` and the rest with `P_neutral`, while `away` rolled `away*` for the whole retreat. Treating "spoilers" and "agent effects" as the **same** object—a state transition that flips conditions—removes both the rollout and the special-case templates.

## 1. Question

If agent actions and autonomous world processes (vital decay, creature harm, regime shifts) are stored in one unified condition-change event format and System 2 chains strictly over abstract `before → after` condition flips with zero step-by-step rollouts, does it match or beat `cr5` on multi-vital survival (`6c`, `6d`, 600 daytime steps) and match `u196` on spoiler families (`4a`, `4b`, `5a`, `5b`, `6b`) at under 2 ms per decision? Rung 7; serves P6, P12, P21, C2, C4 and C6.

## 2. What changes

One component replaces `tools/card196/risk.py`'s Markov chase/decay rollout and `agent196.py`'s `exposure()`/`decide()` templates:

```
before (card 196 draft, u196)
  risk.py:     Poisson pain rates + per-step body drift rates + 5x5 chase Markov matrices
  agent196.py: precomputes Pn_pow[1200], rolls out 4 hard-coded templates (goal, prefix, clear, away)
               step-by-step over Lg + REST steps to integrate expected health lost (6 ms/decision)

after (card 197, zero-rollout unified events)
  1. One condition space C over (p, z, t) tokens (C2):
       Every goal, statement precondition, vital-danger region, threat-proximity region,
       darkness regime, and the terminal condition `pain` is a predicate c(state) -> [0, 1].
       Spoiler preconditions are not a separate mechanism: they are the learned preconditions
       of the world event whose effect is `pain = True`.
  2. One event table E (actions AND world processes share one schema):
       E = (trigger, preconditions, before -> after, reliability, severity)
       - trigger = action: 1-step and unsupervised plateau-segmented delayed actions (card 196 seg.py).
       - trigger = world:  spontaneous transitions learned from the same data—e.g. a vital token
         stepping into a pain precondition, a moving flagged token entering strike range, or
         `pain` firing when its preconditions hold.
  3. Zero-rollout System 2 chaining (backward + 1-event-at-a-time forward check):
       - Every goal carries the standing condition `not pain`.
       - Backward: for any unmet condition c—or any active/enabled world event W whose effect is
         `pain`—retrieve events E whose `before -> after` flips c (False -> True) or negates a
         precondition of W (True -> False). No hard-coded `prefix`/`clear`/`away` templates.
       - Forward check (one event segment at a time, no step loops): apply E's `before -> after`
         to the abstract token state. Evaluate all conditions and spoiler preconditions on the
         resulting state. Any condition flipped True -> False (or spoiler precondition flipped
         False -> True, e.g. `sleep` pushing `drink` into the thirst-pain precondition, or
         `sleep` holding while `mob_near` holds) is inserted as a prerequisite subgoal before E.
       - Ranking: CHARTER belief product = prod(reliability) * prod(b(cond)) * prod(1 - p_spoil(E)),
         where p_spoil(E) is evaluated purely at event boundaries (start state, end state, and
         whether E is a multi-step stretch during which an active world event can fire).
```

- **Removed:** `Pn_pow`, `body_logits()`, `exposure()`, `EXPLORE = 30`, `REST = 150`, separate `chase` Markov matrices, and the 4 hard-coded candidate templates in `agent196.py`.
- **Kept unchanged (declared exceptions):** card 181 encoder, card 182.1 cell memory, card 185 region head, card 196 unsupervised `seg.py`, card 186 live revision, and declared true-map walking (to be replaced by learned System 1 in [Card 198](../198-system1-local-skills-and-avoidance/card.md)).
- **General-form margin (AGENTS.md):** removing the 1,200-step rollout may cost up to **5 points** on `5a` until Card 198 adds fast System 1 local avoidance; any loss is recorded in `ARCHITECTURE.md`.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Actions and autonomous world changes share one `(trigger, precond, before -> after, rel)` event schema | holds | holds | holds | holds | general (unifies effects and spoilers) |
| Goals, preconditions and spoiler preconditions are predicates over the same `(p, z, t)` tokens | holds | holds | holds | holds | general (C2) |
| Pain / harm signal marks terminal spoiler events | holds (damage) | holds | holds (loss) | holds (fault) | declared in adapter (as in cr1–cr5) |
| Walking on the true map and pose with facing | pose yes; walking no | holds | screen coords | odometry yes; walking no | declared (walking removed in Card 198) |

## 3. Dependencies

- Unsupervised plateau segmentation without `asleep` ([Card 196](../196-unified-event-segments-and-condition-planner/card.md), `tools/card196/seg.py`, data check 1 passed: recall 1.0, precision 0.97).
- Open-set `(p, z, t)` tokens, cell memory, region head and contrast statement learner (`cr5`, cards 181–186, 191).
- Cheng 1997 focal-set causal contrast and Zacks et al. 2007 event boundaries ([LITERATURE.md](../../LITERATURE.md)).

## 4. Data check

Before the gate, seed 0 on recorded play (`train`, `poke`, `revisit`, `neglect`, tested on `test` and `neglect_test`):
1. **Unified event-table coverage:** Verify that the single event learner extracts (a) all `cr5` action statements including unsupervised `sleep` (energy + drink side effect), (b) autonomous vital-drift world events, and (c) the `pain` world event whose learned preconditions recover both empty vitals and adjacent moving flagged tokens (held-out AUROC ≥ 0.80 on each, no separate `q_body`/`q_spoil` code paths).
2. **Boundary-only spoiler detection:** On held-out transitions where `sleep` starts with `drink ≤ 2` or with a moving flagged token within 2 cells, verify that evaluating `pain`'s preconditions on `before → after` flags the spoiler with ≥ 85% precision and ≥ 75% recall, with zero step-by-step simulation.

## 5. Feasibility gate

Seed 0, first 16 test worlds per family (`MemoryMax=8G`, 6 CPU cores, under 3 minutes):
- **Upper bound:** Zero-rollout planner on oracle tokens (`--arm oracle --u197`).
- **Trivial baselines:** (a) `cr5` as adopted; (b) zero-rollout planner with world events disabled (`--u197 --no-world-events`).
- **Go:**
  1. Data checks 1–2 pass and decision latency is **≤ 2.0 ms/decision** (down from `u196`'s 6.0 ms).
  2. On **6c** (energy=2) and **6d** (dual low vitals), `--u197` matches or beats `cr5` (`12/16` and `10/16`) and beats `--no-world-events` by ≥ 25 points on each.
  3. On **600 daytime steps** (family 20) and **4b/5a** (spoiler families), `--u197` stays within 2 of 16 of `cr5` on 600 daytime steps and at least matches `u196` on `5a` (≥ 10/16, 0 deaths).

## 6. Success criteria and prediction

Three seeds (`--u197`), 50 fresh test episodes per family, capped under CHARTER rule 5 (`MemoryMax=8G`, 6 CPU cores, CPU-only):

1. **Unified multi-vital & long-horizon survival without rollouts (P12, P21, C2):** On **6c** (family 21) and **6d** (family 23), `--u197` beats `cr5` (`66.0%` and `50.0%` mean) by at least **8 points** each, and stays within **3 points** of `cr5` (`86.7%`) on **600 daytime steps** (family 20)—with zero step-by-step rollout loops and zero hand-coded candidate templates.
2. **Unified spoiler negation (P6, P12, C4):** On `cr5`'s spoiler families (**4a** family 5, **4b** family 6, **5a** family 10, **5b** family 11, **6b** family 13), `--u197` stays within **5 points** of `cr5` in the 3-seed mean (declared general-form margin) using only backward chaining over spoiler preconditions.
3. **Speed and zero regression (P17, C5):** Core chaining and revision families (**1–3**, **R1/R3**) stay within **3 points** of `cr5`; System 2 planning stays **≤ 2.0 ms/decision** (at least 3× faster than `u196`).

**Prediction.** Removing the 1,200-step Markov rollout will preserve `u196`'s gains on `6c` and `6d`—because `drink → sleep → goal` is a pure 2-event condition dependency, not a horizon-integration problem—while cutting compute by 3–5×. Local kiting against a chasing zombie (`5a`) will still be slightly below `cr5` until [Card 198](../198-system1-local-skills-and-avoidance/card.md) moves immediate movement and threat avoidance into System 1.

**Budget:** ~25 minutes total (~2 min/seed learner fit; all 3-seed live evaluations < 2 min each on 6 CPU cores, < 2 GB RAM). No single run exceeds 10 minutes.

## 7. Result

**No-go.** The data checks, revised by the user after the first round, pass except empty-vital pain on the neglect test (0.785, asked 0.80); the gate fails on 6c, 6d and 600 daytime steps, where the agent never sleeps, drinks or eats once the goal is made and dies of deprivation in 44 of 48 worlds. Numbers in [results.json](results.json); code `tools/card197/events.py`, `tools/card197/agent197.py`, `--u197` in `tools/card184/run.py`; outputs `runs/197/`, `runs/184/*u197_gate*`.

### As built

| Part | Built as | Why, where the card left it open |
|---|---|---|
| One event table | `(trigger, preconditions, before → after, reliability, severity)` for every event (`runs/197/events_<tokens>_s0.pt`) | — |
| Action events | Card 183's statements by contrast, with card 196's segments (`runs/196/statements_z_s0.pt`); the upper bound: card 183's statements on true tokens and cr5's hand-written sleep statement | The action events come from card 183's learner, the world events from counts over the same recorded play, all in one schema |
| World events: drift | A body slot's token moving by itself, per step, on steps whose action no statement says changes the body; outside and inside a stretch | — |
| World events: a moving flagged token | approach (Chebyshev 2–4 → 1), leave (1 → 2+), arrive (none → within 4), per step, by what the agent's step does to the distance (stays, away, toward, across); "moves" = card 185's region head does not expect a like token on the cell 50 steps on | Replaces card 196's 5×5 chase matrices |
| World events: pain | **The user's rule (2026-11-30):** every condition (each body slot's token, a moving flagged token at 1–4, card 196's regime) fitted jointly as independent causes whose rates add, on whether pain fired outside a stretch; a precondition when its rate ≥ 5 × base, on ≥ 50 steps, with ≥ 3 pain steps attributed to it. Each body slot's most common token is its reference (rate 0), since a slot always shows one token and its columns would otherwise absorb the base. Severity: health lost shared among the causes present by their rates | Reference coding fixed before the run. The base comes out at about 0 (with every slot at its usual token and nothing near, pain almost never fires), so "≥ 5 × base" passes every positive rate and only the 3-pain-step count selects: 16 preconditions on learned tokens, 22 on true tokens, among them energy at 2–8 with small rates |
| Data check 2 | **Revised by the user (2026-11-30):** 2a, sleeps starting with drink ≤ 2: the drink token predicted at waking against the true one; 2b, every sleep: p_spoil separating sleeps a creature spoiled from safe sleeps (AUROC). Boundary-only: the statement's pairs, the inside drift for the stretch's learned length, the flagged token by approach and leave with the agent still; a condition counts for the length times the mean of its belief at the two ends | The original check (precision ≥ 0.85, recall ≥ 0.75 on "health fell") scored the recorder's wall-sheltered sleeps as false alarms; the user judged the check confounded |
| The planner | The goal's chain (card 184's backward chaining) as one event; with the goal made in a body family, "stay" until the next world event that would make a precondition hold (its expected time). Forward check at each event's two ends only: drift to the end (each next token after 1/rate steps), each flagged token's belief of adjacency by 1 − (1 − r)^L; a precondition counts for L × the mean of its belief at the two ends; p_spoil = 1 − e^(−Σ rate × steps). A precondition holding at an event's start or coming to hold at its end retrieves the events that negate it (a statement moving that slot to a lower rate; for a flagged token, the clearing statement or a walk to a cell beyond the preconditions' distances), inserted before it as alternatives, to depth 2; the chain as it was stays a candidate. Belief = Π reliability × Π (1 − p_spoil); the highest chain's first event is executed. No step loop, no `Pn_pow`, no `REST` or `EXPLORE` | Walking to a cell where a world condition does not hold is the same declared walking that meets any world condition; a statement repeated until its effect (clearing) counts its expected tries 1/reliability and the chance of the effect within them |

**Builds of data check 1 before the user's rule, kept on the record.** (1) Each condition against all other steps: only "a moving flagged token adjacent" passed; creature AUROC 0.76, 0.72, empty vital 0.42, 0.43; old check 2 precision 0.19, recall 0.38. (2) Focal sets one at a time, without card 183's 3-occurrence count: 51 conditions (add-one smoothing gives a condition with no pain step a 5× lift once the focal set holds almost none). (3) With the count: learned tokens empty vital 0.77, 0.77; true tokens found no precondition (a true zombie or skeleton adjacent stands at 4.5× on the first round). The user then chose the joint fit and revised check 2.

### Data checks (seed 0; held out: test, neglect test)

| Check | Asked | Learned tokens | True tokens |
|---|---|---|---|
| 1a every action statement, sleep with its side effect | all | 17; sleep changes health, drink, energy: **pass** | 15 (sleep written by hand) |
| 1b the vitals' drift | found | food, drink, energy: **pass** | **pass** |
| 1c creature pain AUROC | ≥ 0.80 | 0.87, 0.85: **pass** | 0.81, 0.81: **pass** |
| 1c empty-vital pain AUROC | ≥ 0.80 | 0.81 (n = 4), **0.785** (n = 44): **fail** | 0.82, 0.86: **pass** |
| 2a drink token at waking (33 sleeps) | exact ≥ 85%; empty precision ≥ 0.80, recall ≥ 0.70 | 88%; 1.00, 0.71 (5 predicted, 7 true): **pass** | no learned sleep statement |
| 2b creature-spoiled against safe sleeps (5 against 233) | AUROC ≥ 0.80 | 0.88: **pass** (5 spoiled sleeps only) | — |

### Gate (seed 0, first 16 test worlds per family)

| Of 16 | 6c (21) | 6d (23) | 5a (10) | 600 days (20) | 4b (6) | ms a decision |
|---|---|---|---|---|---|---|
| cr5 | 12 | 10 | 14 | 13 | 16 | 0.2 |
| u196 (card 196) | 13 | 11 | 9 | 12 | — | 18 |
| **u197** | **0** (16 dead) | **0** (13 dead) | **12** (1 dead) | **0** (16 dead) | **16** | **2.02** (worst 68) |
| u197, no world events | 0 (11 dead) | 0 (13 dead) | 11 (1 dead) | 0 (16 dead) | 16 | 1.58 |
| upper bound (true tokens) | 9 | 2 | 1 | 3 | 2 | 0.98 |

Against the go conditions: (1) data checks: 1c fails by 0.015; 2.02 ms against ≤ 2.0: **fail**. (2) 6c and 6d: 0 and 0 against cr5's 12 and 10; over no world events by 0 points: **fail**. (3) 600 days 0 against 13: **fail**; 5a 12 (≥ 10) but one death (asked none): **fail**.

**What fails.** Every loss in 6c, 6d and 600 days is deprivation, and the agent never sleeps (0 sleeps in 48 worlds). After the goal, "stay" lasts only until the next world event that would make a precondition hold (about 20 steps: the next drift of a vital), so its p_spoil is small (log belief about −0.44 at energy 0), while "sleep, then stay" carries the whole sleep stretch of about 100 steps (about −7). Chains of different lengths are compared by the product of their events' beliefs, and the shorter one always wins; staying is chosen again at the next step, until the agent starves. Card 196 compared every candidate over the same span (REST = 150 after the goal); removing that span is the change that breaks multi-vital survival. 5a and 4b do not depend on it and pass (12 and 16 of 16).

**The upper bound is no bound.** On true tokens the planner reaches 9 of 16 on 6c (it does sleep, 15 of 16 worlds, because energy's true tokens at 0–1 carry large rates), but 1 of 16 on 5a and 2 of 16 on 4b: a true zombie or skeleton anywhere within 4 cells is a precondition, and its negations (walk away, clear) are taken until the goal is never reached. The learned spoiler query and region head flag fewer of these.

## 8. Decision

**Revise.** What holds: one event table for actions and world processes; spoiler preconditions learned with no separate code path (creature AUROC 0.87/0.85; sleep's drink side effect at waking exact 88%); a forward check at events' two ends only, at 2 ms a decision against card 196's 18. What breaks: ranking chains that cover different spans by the product of their events' beliefs. A rerun needs the user's choice of how chains of different lengths are compared — a common span (what REST was), a rate per step, or a standing condition judged until the next event the agent itself chooses — and the user's view on whether the 5× rule, which selects nothing against a base near 0, should stay.

Cards 198 and 199 depend on this card passing its gate and were not started.
