---
id: "195"
title: a forecast of hazard read from the encoder's tokens, and the longer horizon it sets for the body and the room
rung: 7
serves: [C6, P12, P18, C4, C5]
status: done
verdict: fail
arch_version: cr5
date: 2026-11-30
---

# 195: a forecast of hazard, and acting on the horizon it gives

Roadmap step 6 (a belief about a condition that is not yet in view) and step 8, rung 7. Rewritten by Claude at the user's request ("write a better card 195") from Gemini's draft of the same day. Three changes from that draft: the forecast reads the encoder's tokens and not pixel statistics (CHARTER, "One encoder"); the bars are set against the upper bound measured at the gate, because cards 191, 192 and 194 each had to restate fixed bars there; and the three parts are switched on one at a time at the gate, so a pass can be attributed.

**What card 193 left.** A room the agent closes with its learned place-stone and collect-stone statements keeps creatures out (6 hits in 7,510 steps, each as the room was opened), and the night is still lost (2 of 16 with learned tokens, 6 of 16 with true perception). The agent starts the room after the first hits, enters it with food and drink half used, and cannot tell when to come out. Everything it does is a response to hazard that is already there.

## 1. Question

If cr5 learns, from recorded play and with no label, to forecast from its own tokens how much hazard the next 60 steps hold, and judges its body and its exposure on that longer horizon while the forecast is high, does it get through a night? Rung 7; serves C6 (a consequence predicted on the horizon it unfolds), P12, P18, C4 and C5.

## 2. What changes

One component: **a forecast of hazard**, and the one thing it sets, the horizon on which the agent's existing needs are judged. Perception (card 181), memory (182.1, 185), statements (183, 191), revision (186), the hazard field (187), the body scorer (188) and clearing (189) are unchanged. Card 193's room code is reused as it stands, with its leave rule replaced.

```
before (cr5, with card 193's room)
  hazard      = flagged tokens in view and remembered sightings: what is here now
  body        = a slot is restored when its 30-step risk reaches 0.05, up to "safe" (about 6 of 9)
  room        = started after two flagged tokens in view or two hits; left when fewer than two are in view

after (195)
  forecast g  = expected share of the next 60 steps with a flagged token in view,
                from the mean of the view's 62 tokens now and 12 steps ago (a small network on the encoder's vectors)
                target: the agent's own spoiler flags over the following 60 recorded steps. No light, no class, no clock.
  while g is high (above the split between the two modes of its values in recorded play):
    body      = every slot is wanted at its safest tokens (lowest 150-step risk), where a remembered place serves
    room      = closed once the slots are there, or at once when a flagged token can walk to the agent
    place     = the room made last is returned to; with none known, walk to the nearest remembered token
                the opening statement accepts and look again
  leaving     = g is low, or a slot is in 30-step danger; and no flagged token, seen or remembered, can walk to the door
```

- **Why the encoder's tokens.** CHARTER rules out "a second representation beside the encoder's". The forecast is a readout on encoder vectors, of the same form as the belief head (182.1), the region head (185) and the body scorer (188). Pixel mean and spread run at the gate as a comparison only.
- **Why one rule.** Card 188 already scores each body token at two horizons and uses the short one to start. The forecast says the agent will soon be unable to restore anything for a long time, so the long horizon applies. The room is the same idea for exposure. No new threshold is set by hand: the level of g comes from the two modes of its own values, and the body levels are card 188's.
- **The brain's counterpart** (the user, 2026-10-31): regulation ahead of need (allostasis), entrained by light. Card 188 is the reactive half, homeostasis. A LITERATURE entry is added if the card is kept.
- **What stays declared:** the pose, "asleep", the pain signal, walking on the true map, and card 193's room of two cells in a line.

### As built (2026-11-30, approved by the user: "run it")

| Drafted | Built | Why |
|---|---|---|
| "High" is the split between the two modes of the forecast's values | "High" is a level the forecast reaches in 1 of 20 recorded frames whose next 60 steps are quiet (0.40, 0.39, 0.43 by seed), on the mean of its last 8 values; it ends after 10 steps under the level | Data check 2: the two-mode split reads high only once it is dark. The level was picked between the two on validation worlds |
| Leaving: no flagged token, seen or remembered, can walk to the door | Leaving: the hazard field at the cells beside the door is at most the level to resume (0.15). The field counts a flagged token only where it can walk (card 193) and a remembered one with the region head's belief | As first written the rule trapped the agent: a remembered sighting is never answered from inside a room. 600 daytime steps on validation fell to 11 of 16; with the field, 14 |
| With no place known, walk to the nearest remembered token the opening statement accepts | The same, then explore from there, looking again every 3 steps | The nearest such token is often a thin edge of stone with no room in it |
| Data check 5 on card 193's 16 daytime episodes | On 16 validation worlds of the same family | Those 16 are test worlds |
| Section 6, three seeds, for a verdict | **Not run for a verdict: the gate is a no-go.** The main arms were then measured on 50 episodes and three seeds and are reported in section 7 | Validation and test worlds disagree at 16 episodes (unmodified steps: 7 of 16 and 1 of 16 for the same agent) |

Code: `tools/card195/forecast.py` (fit), `levels.py` (levels), `tab.py`; `forecast()`, `door_reach()` and the forecast's branches in `tools/card184/agent.py`; `--fc toklag|pix|clock`, `--fc-level`, `--no-fill`, `--leave2` in `tools/card184/run.py`. All off without the flags.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Something visible now predicts how much hazard is coming | holds (dusk, a cave mouth) | holds (frames darken and fill with noise before zombies come) | sometimes (a counter or a phase cue; not in every game) | holds (light, weather, load) | general where it holds; where nothing predicts, g stays flat and the agent is cr5 |
| The agent's own recorded play covers both high and low hazard | holds | holds (100 episodes, 40% of their steps in the dark) | needs replays of a level | needs logged operation | declared: the forecast is only as old as the play |
| A need can be met ahead of time and lasts | holds | holds (drink lasts 180 steps from full) | sometimes | holds (charge) | general: read from card 188's 150-step risk |
| A place can be closed with a learned pair of statements | holds (blocks, doors) | holds | sometimes | holds (a gate, a dock) | from card 193, declared room shape |

## 3. Dependencies

- **cr5**, adopted. Card 188's two-horizon scorer (passed). The readout form of cards 182.1 and 185 (both in cr5).
- **Card 193's room code** (`--dpath --shelter`). The card stopped at its gate, so this is not a passed card. What is relied on was measured there: the two statements are found in every seed, the hazard inside a closed room reads 0, and creatures do not hit an agent inside. Its triggers and leave rule, which failed, are what this card replaces.
- Card 194 (`--urg 0.02 --pre`) is off. It is on in one reported arm.
- Recorded play `runs/181/train.npz` and `test.npz`; families 19 (8a), 17 (mode A), 20, 22 (mode B) and cr5's ten.

## 4. Data check

Before the gate, seed 0, on recorded play and validation worlds; nothing on test worlds.

1. **Is the target there?** Measured for this draft from the true classes (the data check repeats it with the agent's own flags): a zombie is in view in 6% of the 60 steps that follow a frame at full light, 29% as light falls through 0.70–0.85, 52% through 0.25–0.50, and 70 to 83% in the dark. The target exists and is far from flat.
2. **Can it be read, and how early?** Fit g on `train`, test on `test`: AUROC for "a flagged token in view in half or more of the next 60 steps", by input: pooled tokens; pooled tokens with their value 12 steps ago; pixel mean and spread (comparison); true daylight (bound). Then the step at which each first reads high in an episode.
   - **The known risk.** Mean frame brightness does not fall until light is under 0.7 (about step 125), and the second zombie of a chunk arrives near step 148. If the tokens see dusk no earlier than brightness does, the lead is about 25 steps.
3. **Is the lead enough?** On 16 validation worlds with the upper bound: steps from g reading high to the room closed, split into filling, walking and building; and the share of nights in which the room is closed before the first hit.
4. **Does the body last?** Steps inside until g reads low and nothing can reach the door, against the steps food and drink last from their level at entry.
5. **The leave rule.** Card 193's 16 episodes of 600 daytime steps in which the agent waited 530 steps inside: with the new rule, steps waited and deaths there.

**Result of the data check** (seed 0 unless said; `runs/195/forecast_s*.json`, `levels_s*.json`, `v_*.log`).

1. **The target is there.** With the agent's own flags, a flagged token is in view in 21% of the 60 steps after a frame at full light, 36% as light falls through 0.70–0.85, 50% through 0.25–0.50, and 66 to 82% in the dark. The daytime level is higher than with true zombies (6%): the flags also fire on skeletons and arrows near tunnels.
2. **It can be read as well as daylight itself allows, and not early.**

| Input | Held-out AUROC, seeds 0, 1, 2 | Reads high as light falls through 0.5–0.7 | At full light |
|---|---|---|---|
| Pooled tokens now and 12 steps ago (the agent's) | **0.851, 0.864, 0.879** | 8% at the two-mode split; 55% at the level built | 3%; 14% |
| Pooled tokens now | 0.850, 0.857, 0.887 | | |
| Pixel mean and spread (comparison) | 0.847, 0.851, 0.871 | 6%; 13% | 0%; 0% |
| True daylight now and 12 steps ago (bound) | 0.840, 0.847, 0.866 | 0%; 0% | 0%; 0% |

   - The forecast's mean follows the target in every band of light, for every input. Tokens carry what daylight carries.
   - **No lead from a calibrated forecast.** The target rises slowly, because zombies arrive over 60 steps. At the two-mode split even true daylight reads high 31 to 47 steps after dusk begins, near step 155, when the second zombie is already there. A lower level buys lead with false alarms: at the level built the token forecast reads high in 14, 9 and 6% of full-light frames.
3. **The lead, with the clock** (upper bound, 16 validation worlds, 8a): high at step 117; a room is closed after it in 11 of 16, 32 steps later on average, and before the first hit in 9.
4. **The body:** the upper bound loses 1.3 health an episode to an empty vital inside the room on 8a, 2.3 on mode A.
5. **The leave rule:** see "as built".
- **Validation worlds, goal made and alive, of 16** (8a, mode A, 600 daytime steps): cr5 4, 0, 16; card 193's room with the new leave rule 5, 7, 14; the forecast at the two-mode split 2, 8, 15, at the level built 4, 7, 15; the upper bound with the clock 8, 8, 14.

## 5. Feasibility gate

Seed 0, the first 16 test worlds of 8a, mode A and 600 daytime steps. Success in each family: the stone pickaxe made and the agent alive at the last step (step 400, 400, 600).

- **Upper bound:** `--arm oracle` (true classes, zombie positions, vital counts, a hand-written sleep statement) with the forecast replaced by Crafter's clock: high while daylight is under 0.85 and falling, or under 0.5.
- **Trivial baselines:** cr5 (2, 0 and 13 of 16), and cr5 with card 193's room (2, 0 and 11).
- **Arms, to attribute a result:** the new leave rule alone on card 193's room; the forecast with the room and no filling; all three; all three with the forecast from pixel statistics; all three with card 194 on.
- **Go:** (a) g's held-out AUROC is at least 0.85; (b) the upper bound survives at least 8 of 16 on 8a and 6 of 16 on mode A (card 193's room: 6 and 5); (c) the agent is at least 4 of 16 over cr5 on 8a; (d) 600 daytime steps are at least 12 of 16.
- **No-go** if (b) fails: the card stops, and what the upper bound died of is the result. Fixed levels are not restated here.

**Result of the gate: no-go.** Seed 0, the first 16 test worlds of each family; `runs/195/g_*.log`; each run under 20 s on 6 workers, 1.0 GB, no GPU. Goal made and alive, of 16.

| Arm | 8a | Mode A | 600 daytime steps |
|---|---|---|---|
| cr5 | 2 | 0 | 13 |
| cr5 with card 193's room | 2 | 0 | 11 |
| The new leave rule alone, on card 193's room | 4 | 1 | 10 |
| Forecast and room, no filling | 3 | 1 | 9 |
| **Forecast, room and filling (the card)** | **4** | **1** | **12** |
| The same with the forecast from pixel statistics | 4 | 1 | 12 |
| The same with card 194 on | 4 | 2 | 12 |
| Upper bound | 2 | 1 | 15 |
| **Upper bound with the clock as forecast** | **9** | **5** | 15 |

- (a) AUROC at least 0.85: **0.851, met.** (b) Upper bound at least 8 and 6 of 16: **9 and 5; mode A fails.** (c) Agent at least 4 over cr5 on 8a: **2 over; fails.** (d) 600 daytime steps at least 12: **12, met.**
- **What the upper bound died of.** Of its 7 failures on 8a, 3 never closed a room, 3 lost their health to an empty vital in or after one, and 1 lived without making the pickaxe. Of its 11 on mode A, 6 never closed a room: they looked for a place for 8 to 14 steps, found none, and slept in the open. 4 more died of an empty vital after the night.
- **What the agent died of.** It never closed a room in 7 of 16 on 8a and 9 of 16 on mode A; every one of those held a pickaxe, and 4 in each family had started a room.

## 6. Success criteria and prediction

Three seeds (one forecast fitted per seed on that seed's flags), 50 fresh test episodes a family, 100 for mode B.

1. **The forecast is learned and early (C6).** In every seed, held-out AUROC of at least 0.85, and g reads high no more than 10 steps later than the true-daylight forecast (median over held-out dusks).
2. **A night is survived (P12, P18, C4).** On 8a and on mode A, in the mean of three seeds: within 10 points of the upper bound, no more than 15 under it in any seed, and at least 30 points over cr5 run alongside (2 of 16 on 8a at card 193's gate; 2, 0, 0% on mode A in card 192).
3. **No loss by day, at speed (C5, P17).** cr5's ten families and 600 daytime steps within 3 points of cr5; System 1 and planning together under 20 ms a decision.

Reported without a bar: mode B (Crafter score, steps survived, deaths by cause, the second night); share of nights with the room closed before the first hit; steps inside and health lost to an empty vital there; creature hits while asleep; the arms of section 5 on three seeds where the gate left them open.

**Prediction.** Criterion 1's AUROC passes: the target moves from 6% to 80%. Its lead is the open question and may fail by itself. For criterion 2 I expect the upper bound at 8 to 11 of 16 on 8a and lower on mode A, and the learned agent 3 to 5 worlds under it: it reads dusk later, and at night it misreads the tokens the room is found by (card 190). The likeliest failure is a room closed late and a body not full, in worlds where water or stone is more than about 15 steps away. Criterion 3 should pass if the leave rule works, because g stays low by day and nothing else changes then. If 8a passes and mode A does not, the cause will be sleep: the agent must fill up, close in and sleep, in that order, inside about 30 steps.

**Budget.** About 30 minutes. The forecast fit encodes recorded play once a seed on the GPU (about 3 minutes and 4 GB, as card 191's learner); every agent run is under 2 minutes on 6 cores and 7 GB with no GPU. No run reaches 10 minutes.

## 7. Result

**Fail at the gate.** The criteria were not run for a verdict. The main arms were measured afterwards on 50 fresh episodes a family (three seeds for the agent's arms, one arm for the upper bound, which does not depend on the seed); `runs/195/m_*.log`; each run under 40 s.

| | Result by seed | Compared with | Section 6's bar, for reference |
|---|---|---|---|
| **1.** Forecast, held-out AUROC | 0.851, 0.864, 0.879 | true daylight 0.840, 0.847, 0.866 | 0.85: met |
| First reads high (8a) | step 129, 138, 124 | the clock, step 117 | within 10 steps: not met in two seeds |
| **2.** 8a: goal made and alive at step 400 | **26, 26, 32%** (mean 28.0) | cr5 12, 4, 4% (6.7); upper bound 42% (10% with no room) | within 10 of the upper bound: 14 under. 30 over cr5: 21 over |
| Mode A: the same, nothing held | **12, 20, 26%** (mean 19.3) | cr5 2, 0, 0% (0.7); upper bound 30% (6%) | 10.7 under; 19 over |
| **3.** 600 daytime steps | 68, 74, 78% (mean 73.3) | cr5 86, 86, 88% (86.7); upper bound 86% | within 3 points: **13 under** |
| The leave rule alone on card 193's room | 8a 22, 16, 16%; mode A 12, 10, 16%; 600 steps 72, 86, 80% | cr5 as above | |
| System 1 and planning | 0.38 and 0.34 ms, worst 6.3 ms | cr5 0.14 and 0.20 ms | 20 ms: met |

1. **The forecast is learned, with no label and from the encoder's tokens.** It scores above true daylight in every seed (it also sees what kind of place the view shows) and level with pixel statistics.
2. **The night moves for the first time, and stays far from survived.** With learned tokens 8a goes from 7 to 28% and unmodified 400 steps from 1 to 19%. With true perception and the clock they reach 42 and 30%.
   - **Most of what is left is a place.** A room is closed in 58 to 60% of the agent's 8a episodes and 76% of the upper bound's. Once the forecast reads high the room is closed 27 to 37 steps later, and before any hit in 14 to 22 of 50 (upper bound 31).
   - **Then the body.** The agent still dies of an empty vital in 9 to 12 of 50 on 8a (cr5 10 to 22) and 14 to 19 on mode A (cr5 9 to 21). For the upper bound the room doubles such deaths on 8a, from 7 to 14 of 50: as in card 193, deaths by creature become deaths by thirst.
   - **Sleep is half inside.** On mode A 55% of sleeps start inside a room (cr5 none); creature hits while asleep fall from 31, 41, 0 to 11, 12, 5.
3. **It costs 13 points by day.** At full light the forecast reads high in 6 to 14% of frames, and over 600 steps that closes a room in 34 to 39 of 50 episodes with no night coming. Deaths by an empty vital go from 3 to 5 of 50 to 11 to 14. The leave rule alone costs 7 points.
- **What was attributed at the gate:** the leave rule alone gives the same 4 of 16 on 8a as the whole card; filling adds 1 world; pixel statistics and card 194 change nothing. On 50 episodes the forecast adds 10 points on 8a and 7 on mode A over the leave rule alone.

## 8. Decision

**Revise.** The card's question has a part of a yes. The forecast is learned to the level daylight allows, and acting on it takes the night families from about 4% to about 24%, the first movement since card 188 found them at 0. It fails its gate, is 11 to 14 points under an upper bound that is itself at 30 to 42%, and costs 13 points by day, so it is not kept as it stands. The code stays behind `--fc`, off by default.

What the revision should change, in the order the measurements give:
1. **A place wherever the agent is.** A room is never closed in 4 of 10 of the agent's episodes and 1 in 4 of the upper bound's. The room needs solid stone two cells deep that the agent has seen. Carrying stone and closing a room on open ground, or learning where rooms can be made from where the recording script made them, removes the search.
2. **No lead is to be had from the frame.** Daylight itself gives the forecast no earlier than dusk. Lead has to come from elsewhere: the agent's own count of steps since the last dark, once it has lived through one, or a body kept fuller at all times.
3. **A cost for a false alarm.** By day a room closed for nothing costs health. The forecast should be weighed against what closing in costs, not compared with a level.
