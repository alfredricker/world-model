---
id: "197.1"
title: health as a body slot with a learned penalty on its tokens; close-range creatures left to cr5's System 1 stand-ins
rung: 7
serves: [P6, P12, P21, P4, P5, C2, C4, C6]
status: draft
verdict:
arch_version: cr5
date: 2026-12-01
---

# 197.1: health as a body slot, with a learned penalty on its tokens

Roadmap steps 5 and 7, rung 7. A revision of [card 197](../197-unified-condition-change-events-no-rollouts/card.md), which failed its gate in five rounds. It keeps card 197's one event table and its forward check at an event's two ends, and changes what a plan is judged by.

**Why this card.** Card 197 ranks a plan by the chance that no pain at all occurs while it runs (`p = 1 − exp(−hazard)`). Three failures followed from that one choice. (1) Over a 100-step sleep even small rates push that chance toward 1, so every long plan looked doomed: sleep lost to "stay", and plans of different lengths needed a common span and then a correction for zombies arriving from nowhere. (2) A plan to drink or sleep existed only as the negation of a *kept* precondition of pain, so the rule for keeping preconditions decided whether the agent drank at all; four rounds went to that rule. (3) Nothing said how bad a loss was. [GOAL.md](../../GOAL.md) P12 puts it differently: a goal is a condition in the learned state, and survival "follows from death making every goal unreachable". Pain is not the end of a goal. It is a change in a body slot, like thirst.

The user's form (2026-12-01): the agent plans to produce a desired state of a token, and some token states carry a penalty that is learned. Low health is bad to the degree the episode's end follows it. This is the body's set point (homeostasis: Keramati and Gutkin 2014; acting ahead of a predicted deviation is allostasis, Sterling 2012; [LITERATURE.md](../../LITERATURE.md)). Card 197 also asked System 2 to out-walk a chasing zombie with a check at two ends; P21 gives that to System 1.

## 1. Question

If health is treated as one more body slot whose tokens carry a penalty learned from the episode's end, and "health at its least penalised token" is a standing goal that plans must keep, does the event-table planner match `cr5` on multi-vital survival (6c, 6d, 600 daytime steps) with close-range creatures left to `cr5`'s existing System 1 stand-ins? Rung 7; serves P6, P12, P21, P4, P5, C2, C4 and C6.

## 2. What changes

One component against `cr5`: its planner and body-risk scorer are replaced by card 197's event-table planner, judged as below. Against card 197's fifth round, two things differ; the gate has an arm that separates them.

```
before (card 197, round 5)
  pain        one world event; its preconditions chosen by a keep/drop rule (BIC and 0.5 x mean rate)
  ranking     product of reliabilities x product over events of P(no pain during the event)
  creatures   System 2 follows a flagged token through each event (approach, leave) and has a "walk" negation;
              walking weighs cells by pain's powers (added in round 5)

after (card 197.1)
  1. Health is body slot 0, carried through every event like food, drink and energy. Its changes are world
     events learned by the fit card 197 already uses (rates that add, Cheng 1997), one per learned transition
     between its tokens:
       toward the token the episode's end needs   preconditions: every condition with a positive jointly
                                                  fitted rate. No keep/drop rule: a small rate moves health
                                                  a little and cannot decide behaviour by itself.
       away from it                               same fit (expected: no vital empty).
       the episode ends                           the slot and token it needs are found by contrast
                                                  (expected: health at its lowest token).
  2. A learned penalty on each token of that slot, with no fixed window (C6): of the times recorded play
     showed token u, the share in which the episode ended before the slot was back at its least penalised
     token. It is a belief, b(the episode ends before recovery | token u), and graded: no threshold says
     what "low" is.
  3. The standing goal. Every goal carries "the slot is at its least penalised token". A plan's evaluation
     stays one belief (CHARTER): the product of its statements' reliabilities and the belief of coming
     through, which is the belief that the episode does not end during the chain and its common span
     (the longest candidate's, as the user set on 2026-12-01) times 1 minus the penalty of the token the
     slot is predicted to end at. No cost rule and no rate of exchange between cost and survival.
  4. Forward check, still at an event's two ends with no step loop: the expected number of each transition
     over the event (rate x length, the mean of the two ends) gives the token at the end and, in closed
     form, the belief that the slot does not reach the token the end needs.
  5. Subgoals by the same backward step as card 197: a plan that would leave the slot at a penalised token
     is repaired by negating a precondition of the transition that takes it there (a vital empty: eat,
     drink, sleep; a flagged token adjacent: clear), before it holds where the forward check foresees it.
     Empty drink has no penalty of its own; it is bad through what it does to health.
  6. Close-range creatures go to cr5's System 1 stand-ins, unchanged and at cr5's settings: paths that pay
     for hazard and the retreat that interrupts a plan (card 187), clearing in front (card 189).
     System 2 loses its "walk" negation. A flagged token reaches System 2 only as a precondition that
     holds when an event would start (for example: do not begin a sleep with one near).
```

- **Removed:** the keep/drop rule for pain's preconditions; "no pain" as the standing condition; the planner's use of the pain signal (the spoiler flags of card 183 still use it); System 2's "walk" negation.
- **Kept unchanged:** card 197's event table, segments, forward check at two ends, repair search to depth 2, common span; cards 181–186 and 191; `cr5`'s System 1 stand-ins (declared, to be replaced by [card 198](../198-system1-local-skills-and-avoidance/card.md)).
- **Stated loss (AGENTS.md, exception for general forms):** `cr5` counts a 6c or 6d world as failed on any health lost to an empty vital. This planner avoids such a loss only as far as the learned penalty of the token it leads to. That strict count may fall up to 3 of 16 below `cr5`. It is reported, not gated. The user sets this number.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| The episode's end is observed and makes every goal unreachable | holds | holds | holds (game over) | holds (fault, shutdown) | general; the one source of the penalty |
| Some slot's token predicts the episode's end, found by contrast | holds (health) | holds | sometimes (lives) | sometimes (battery, load) | learned; with no such slot only the end's direct preconditions remain |
| A token's penalty is how often the end followed it before recovery, in the agent's own record | holds | holds | holds | holds, but ends must be few (simulation or a fault signal) | general; it reflects the recorded play until card 199 learns online |
| Changes in that slot are world events with learned preconditions | holds | holds | holds | holds | general (card 197's schema) |
| Which body slot is which; pose with facing; the true map for walking | as cr5 | as cr5 | as cr5 | as cr5 | declared, as in cr5 |
| Close-range avoidance by a hand-built retreat and hazard field | no | holds | no | no | declared stand-in; card 198 removes it |

## 3. Dependencies

- Card 197's event table and zero-rollout forward check (`tools/card197/`): built and measured over five rounds; drift and sleep checks passed (2a exact 88%, 2b 0.89).
- `cr5`'s retreat, hazard-weighted paths and clearing (cards 187, 189; adopted in cr3 and cr4).
- Additive causal rates (Cheng 1997), event boundaries (Zacks et al. 2007), body set points (Keramati and Gutkin 2014; Sterling 2012): [LITERATURE.md](../../LITERATURE.md).

## 4. Data check

Seed 0, recorded play (`train`, `poke`, `revisit`, `neglect`; held out: `test`, `neglect_test`). Under 5 minutes.

0. **The explanation, before anything is built** (LESSONS: check an explanation before building on it). Replay card 197's round 5 on the 16 worlds of 6d with its trace on and nothing changed. Report the share of resting decisions in which every candidate's chance of pain exceeds 0.9. If it is under 20%, the diagnosis above is wrong and the card stops here.
1. **The events are found.** The episode's end has at least 10 recorded occurrences and its contrast names slot 0 and one token; the transitions toward that token give positive rates to the three empty vitals and an adjacent flagged token; the transitions away from it are at least 5 times as frequent with no vital empty as with one empty. Counts reported for each.
2. **The penalty can be learned and is graded.** Every health token is shown at least 50 times; the penalty is reported for each with its count of ends. It must rise toward the token the end needs, differ by at least 0.3 between the two ends of the slot, and on `neglect_test` match the observed share within 0.10 at every token (P5). If recorded play holds too few ends at some token, the card stops here: the penalty cannot be learned from this data.
3. **The forward check on health.** On held-out stretches of 20 to 100 steps, the predicted health token at the end is within one token of the true one in at least 80% of stretches (trivial baseline: health stays as it is).

## 5. Feasibility gate

Seed 0, first 16 test worlds of 6c, 6d, 5a, 600 daytime steps and 4b; six arms of about 20 seconds each (`MemoryMax=8G`, 6 cores).

- **Upper bound:** the same planner on true tokens. In card 197 it scored below the agent on four families of five and bounded nothing. Here it must be within 1 of 16 of the agent or above on every family, or the gate is uninterpretable and the card stops.
- **Trivial baselines:** (a) `cr5`, from its existing run; (b) card 197's round 5 with `cr5`'s System 1 stand-ins added and its ranking by pain kept, which separates the two changes; (c) this card with world events off.
- **Go:**
  1. Data checks 0–3 pass; at most 2.0 ms a decision.
  2. Alive with the goal made, of 16: within 1 of `cr5` on 6c and 6d (`cr5` 16 and 13; round 5 15 and 12) and within 2 on 600 days (`cr5` 13; round 5 8). Mean health at the end within 1.5 of `cr5`'s (8.6, 8.3, 7.1; round 5 7.9, 7.8, 4.3).
  3. 5a within 2 of `cr5`'s 14 with no deaths; 4b within 1 of 16.
  4. The penalty matters (C4): this card beats arm (b) by at least 3 of 16 on 6d or 600 days and is nowhere more than 1 below it; and it beats arm (c) by at least 25 points on 600 days (round 5: 8 against 0). Card 197's margin over (c) on 6c is dropped: a low energy token already starts a sleep with no world event.

## 6. Success criteria and prediction

Three seeds, 50 episodes a family, against `cr5`'s recorded numbers (`runs/191/`); under 10 minutes in all.

1. **Survival with the goal made.** 600 daytime steps alive at least 82% in the three-seed mean (`cr5` 86, 86, 88%), and 6c and 6d alive with the goal made no more than 5 points under `cr5`. Shows that every vital is restored from one event table and one learned penalty, with no body-risk scorer.
2. **A calibrated belief decides** (P5, P12). Across all decisions of criterion 1's runs, the belief of coming through for the chosen chain against what happened: calibration error at most 0.10; and the pain-ranked arm at least 5 points lower on 600 days or 6d.
3. **Nothing lost elsewhere.** `cr5`'s spoiler families (4a, 4b, 5a, 5b, 6b) within 5 points; at most 2.0 ms a decision (P17). The strict count of 6c and 6d is reported beside these.

**Prediction.** 6c and 6d pass on survival: round 5 is already 1 world from `cr5` there. 600 days is the risk. Round 5 lost 5 of its 8 worlds to creatures (39 hits against `cr5`'s 15), and the stand-ins should bring that near `cr5`. Two weak points. (1) The penalty comes from recorded play, where ends cluster in the `neglect` recordings; if few ends follow the middle health tokens, the penalty is flat there and the agent lets health fall before it acts (data check 2 shows this before the gate). (2) Chains are separated by the difference in penalty between neighbouring health tokens, which may be smaller than one statement's unreliability; then the shorter chain wins and a vital is restored late. Mean health at the end (go 2) measures both.

**Budget:** data checks 5 minutes; gate 2 minutes; main run under 10 minutes. No run over 10 minutes.

## 7. Result

**Stopped at the data checks (seed 0, learned tokens). No agent was built and the gate was not run.**

| Check | Asked | Measured | |
|---|---|---|---|
| 0 Every candidate's chance of pain over 0.9 (card 197's round 5, 6d, 3,158 resting decisions) | at least 20% of decisions | 21.0% (over 0.5 in 91.5%; the chosen plan's median 0.66; before the goal the best two plans tie in half the decisions) | pass, by 1 point |
| 1 The episode's end | at least 10 ends; the contrast names slot 0 and one token | 242 ends in 424 episodes (158 of them in `neglect`); slot 0, the token of true health 1 (lift 39) | pass |
| 1 Transitions toward that token | positive rates for the three empty vitals and an adjacent flagged token | food 0.018, drink 0.006, energy 0.015, adjacent 0.053 a step (100, 32, 131 and 1,264 changes attributed) | pass |
| 1 Transitions away from it | at least 5 times as frequent with no vital empty | 0.0089 a step against 0 | pass |
| 2 Each health token seen | at least 50 visits | 179 to 1,456 | pass |
| 2 Penalty graded | rises toward the end's token; at least 0.3 across the slot | true health 1 to 9: 0.80, 0.70, 0.50, 0.42, 0.32, 0.24, 0.14, 0.21, 0.14 (spread 0.66); health 8 is out of order | **fail** (order) |
| 2 Penalty on `neglect_test` | within 0.10 at every token | worst gap 0.18 (health 3: 0.50 learned, 0.68 observed) | **fail** |
| 3 Health token at the end of a "stay" of 20 to 100 steps | within one token in at least 80%; baseline: health stays | 93.2% with tokens ordered by transitions (5 levels), baseline 94.3%; 73.2% with tokens ordered by penalty, baseline 75.8% | no better than the baseline |

**What the checks show.**

- **The penalty as defined is a fact about the recorded play, not about the token.** 158 of the 242 ends are in the `neglect` recordings, where the scripted agent does not eat or drink. On ordinary held-out play (`test`) the observed share is less than half the learned penalty at every token (health 4: 0.17 against 0.42; health 2: 0.39 against 0.70). "How often the end follows this token" depends on what the agent does next, so it is the value of the recording's behaviour. An agent that will drink has other prospects.
- **The definition has no stable reference token.** "Back at its least penalised token" names that token by the penalty itself. With health 9 as the reference, health 8 is the least penalised (0.13 against 0.26: from 8 the agent often gets back to 9, and leaving 9 means going down); with health 8 as the reference, health 9 is. The two alternate and never settle.
- **The health events are found.** The end's slot and token, the rates toward it under each empty vital and an adjacent flagged token, and recovery only when no vital is empty all come out of card 197's fit with no rule for keeping preconditions.
- **The check at two ends does not predict health.** Over 100 steps it is worse than "health stays" (76% against 85% on `neglect_test`, by transitions; 37% against 56%, by penalty). Vitals empty one after another inside a long stretch, and the mean of the two ends misses when.
- Two things were corrected in the check's code after its first run, both to match the card's wording: the contrast for the end compared a token with all other steps (it picked a slot that shows one token 99% of the time) and now uses card 183's lift over the overall rate; the first run ordered health tokens by penalty and took the reference token from one pass. Both orderings are reported above. First-run numbers: `runs/197.1/health_z_s0_first.json`.

## 8. Decision

**Revise.** Health as a body slot holds: the end's token and the events that move health toward and away from it are learned by the existing fit. The learned penalty does not hold in the form written here: it measures the recorded behaviour (off by 0.18 on held-out play, by more than half on ordinary play) and its reference token is not defined. A next form needs a penalty that does not depend on what the recording agent did next, for example how many learned steps a health token is from the end's token (P12's learned closeness to a condition, here the end), or a penalty learned from the agent's own play ([card 199](../199-online-event-discovery-and-informative-exploration/card.md)). It also needs a forward check on health that beats "health stays". The user chooses.
