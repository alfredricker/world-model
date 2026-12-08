---
id: "212"
title: the kept walking and finding, run through a day and a night — where the worlds are lost
rung: 7
serves: [P18, P12, P9, P2, P10, C4]
status: draft
verdict:
arch_version: cr5
date: 2026-12-08
---

# 212: the kept walking and finding, run through a day and a night

A measurement, with no new component. Roadmap step 3 (skills in System 1: a learned closeness that runs toward a target condition), measured on the user's objective of 2026-12-03 (live through nights of unmodified Crafter), rung 7. Drafted on the user's word ("draft that card but don't run anything, just write the text", 2026-12-08). Not approved. **Nothing was run for this draft:** every number below comes from a finished card.

**Why now.** The user, 2026-12-08: "I don't want us to get sidetracked we've been working on this crafter series for a while without significant progress." The last number on the objective is card 202's: a policy cloned from recorded play is alive at step 300 in 32% of validation worlds (the recording script 92%, random actions 0%). Card 202 found that policy lost worlds on every walk to a target. Since then two parts were built and judged only in short trials of one walk each: walking to a seen or remembered tree or water (reached in 99.1% of trials, [card 210.2](../210.2-passability-from-what-moves-do/card.md)) and finding a tree or water that memory does not hold (92.5%, [card 211](../211-conditions-read-from-the-memory-around-a-position/card.md)). Neither has been run on the objective. The cards after 211 chose the next condition to learn by my judgement (the wall around a sleeper), not by what costs the most worlds.

## 1. Question

With every walk of the recording script replaced by the kept learned walking and finding, how many worlds are still alive after a day and a night, and which causes, ranked by worlds lost, account for the gap to the script? Rung 7, Roadmap step 3. Serves P18 (component successes show up in integrated competence), P12, P9, P2 and P10, and C4.

## 2. What changes

Nothing in the model: cr5 is unchanged and no fit is made. What is new is the harness.

```
the script (card 181)   each step: decides what it wants (drink, eat, wood, a table, a pickaxe, stone,
                        a room for the night, sleep) and how to get there, reading the simulator's map

card 212                the script still decides what it wants, and still acts once the simulator's map
                        says the target is next to the agent (turn to face it, collect, place, make, sleep,
                        hit a zombie beside it).
                        The walk is taken away from it. While the target is not next to the agent, the move
                        is chosen by the kept parts, from the encoder's tokens and the remembered map alone:
                          the target's token is in the remembered map -> card 210.2's closeness, spread
                                                                         across the map from that token
                          it is not                                   -> card 211's reader: the remembered
                                                                         positions where standing may show it
```

- **Four arms on the same worlds.**
  - **S, the script alone.** The upper bound: alive at step 300 in 92% of 50 test worlds and at step 600 in 70%; table, wood pickaxe and stone each in 100%.
  - **R, walks by random moves.** The trivial baseline: the script acts when it happens to stand beside its target.
  - **A, learned walks to tokens.** Walks to a tree, water, a cow, stone, a table, coal and iron are learned. Walks to a place (the site of the night's room, a remembered place) stay the script's.
  - **B, every walk learned.** As A, and a walk to a place is learned too: the closeness is spread from the named place across the remembered map.
- **Two diagnoses, no bar.** *B with the day's map:* the remembered map is not written from frames below a brightness the frame itself shows, so it keeps what it held by day. The gap to B is what the encoder's reading of the dark costs. *A without the reader:* card 210.2's closeness alone; the gap to A is what finding adds on the objective.
- **What is recorded.** For each walk: the target, whether its token was in view, remembered or not in memory when the walk began, the true shortest path, the steps taken, day or dark, and how it ended (arrived, arrived late, the script's want changed, died). A walk is late past three times the shortest path plus 10 steps (card 202.1's budget); the run goes on. For each death: what took the health (lava, a zombie, an arrow, an empty vital), the light, asleep or awake, closed in or not, and the walk under way.
- **The brain's counterpart.** None is claimed: this card proposes no mechanism.
- **Declared.** The script chooses what to want and reads the simulator's map to know when the target is beside the agent; that choice is cr5's planner's job in the agent and is not under test here. The harness hands the walk the target's token: the token of the nearest one the agent has seen, or, if it has seen none, the code the encoder most often gives that material in the recordings. The walk chooses among the four moves only (which other action to take is the script's here).
- **Known limits carried in, each counted apart:** lava can be stepped onto and kills, and a position's worth does not include dying there (card 210.2); the remembered map ends 12 cells from the agent, and the script walks to tables up to 22 cells away; in the dark a position's token matches itself on 9 to 16% of steps (card 208); a cow moves, and the trials only ever asked for a tree or water.
- **Not in this card.** Any repair. cr5's planner in place of the script. The sleep condition of cards 211 and 211.1. Draft card 210.3.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| A script that reads the true map can name each target | adapter | adapter | adapter, per game | not available | declared; a stand-in for the planner, used only to measure |
| The simulator tells what took the health and where the target truly is | adapter | adapter | adapter | not available | scoring only |
| A world is repeatable from its seed, so arms meet the same world | holds with a fixed seed | holds (creatures ordered by position, card 186) | holds | does not hold | scoring only; arms are compared by rates once they part |
| The walk needs only the encoder's tokens and the remembered map | holds | holds | holds | holds | general (cards 210.1, 210.2, 211) |

## 3. Dependencies

- Cards [210.1](../210.1-closeness-carried-across-the-remembered-map/card.md) and 210.2 (both keep): the closeness over the remembered map and the passability; card [208.3](../208.3-one-step-effect-every-term-a-likelihood/card.md)'s one-step model under them. Fits exist for three seeds (`runs/211/cl_td_before_pm_s{0,1,2}.pt`).
- Card 211, the reader for "standing here shows a token of this code": its card failed on another statement; this part passed its bar (92.5% against 85%). Fits exist for three seeds (`runs/211/cl_td_before_pr_s{0,1,2}.pt`).
- Card [202](../202-hindsight-system1-policy/card.md)'s live harness and bounds (`tools/card202/live.py`); card 181's script (`record.py`).
- To write once approved: `tools/card212/chain.py` (the script names the target, the walk is handed back, the walk and death records); a source at a named place in `close.py`; the cause of each health loss in `live.py`.

## 4. Data check

From finished cards only. The counts this test most depends on are not known yet, and the gate's first run gives them.

| What the test depends on | Known | From |
|---|---|---|
| The script's links, 50 test worlds | table, wood pickaxe, stone each 100%; dark steps closed in 88%; alive at 300 and 600: 92%, 70% | card 202 |
| Card 202's cloned policy, the same links, 50 validation worlds | 92%, 70%, 38%; closed in 26%; alive at 300: 32% | card 202 |
| One walk to a seen or remembered tree or water | 99.1% reached; paths of 10 to 20 steps 98.7% | card 210.2 |
| One walk to a tree or water not in memory | 92.5% found | card 211 |
| A walk to a cow, stone, a table, coal, iron, or a place | never measured with the kept parts | |
| How many walks the script makes in 600 steps, by target, length and light | not known | gate, arm S |
| How often lava lies on a learned route | not known | gate, arm A |

If every walk were as good as the trials say, a chain of ten walks would be completed in about 0.99 to the tenth power, 90% of worlds. Card 202's lesson is that single-walk figures do not carry to living; this card is the check.

## 5. Feasibility gate

Seed 0, 50 validation worlds, 600 steps, every run under 10 minutes (a run of the kept walking over 50 worlds takes about 0.26 s a step: under 4 minutes).

- **The harness is faithful.** With the walk handed back to the script's own route, all 50 worlds must end at the same step as the script run alone. Crafter is repeatable from its seed, so anything less is a fault in the harness.
- **Upper bound:** arm S. **Trivial baseline:** arm R.
- **Room under the bound:** arm R is at least 25 points below arm S in worlds alive at step 300 and in worlds with a wood pickaxe. If random moves do nearly as well, the measure cannot show what walking is worth.
- **Arm A runs** inside its time, and its walk and death records add up to its worlds.
- **Go** if all four hold. **Stop** if the harness cannot be made faithful.

Result of the gate, before the main run:

## 6. Success criteria and prediction

50 test worlds, 600 steps, three seeds of the fits; 95% interval of one setting about 13 points either way.

1. **The kept walking carries the day's chain** (arm A). A wood pickaxe is made in at least 90% of worlds and stone is collected in at least 85% (the script 100% and 100%; card 202's policy 70% and 38%; arm R from the gate). Meeting it shows the trial figures carry to a chain of walks.
2. **The objective, every walk learned** (arm B). Alive at step 300 in at least 62% of worlds, midway between card 202's policy (32%) and the script (92%). Alive at step 600 is reported against the script's 70%.
3. **The loss is accounted for.** Of the worlds arm B has lost by step 600, at least 80% are given one named cause from the records (a late or failed walk to a named target, lava, a creature met on the way, not closed in when the dark came, hurt while asleep), each set beside the script's own count for that cause.

Reported with no bar: every link by arm; walks by target, by seen, remembered or not in memory, by length and by light; the two diagnoses; the causes ranked by worlds lost.

**Decision rule, set now.** Keep if criterion 3 passes: the harness then stands as the measure every later card reports on, and the largest cause names the next card, whatever criteria 1 and 2 say. Revise if criterion 3 misses. Stop at the gate if the harness is not faithful. Nothing is adopted in any case.

**Prediction.** Criterion 1: about one chance in two; I expect the wood pickaxe in 85 to 95% of worlds and stone in 70 to 85%, with lava and targets beyond the map's 12 cells the main losses by day. Criterion 2: about one chance in four; I expect 35 to 55% alive at step 300, most of the loss at dusk, on the walk to the night's room over a map the dark has overwritten, so that B with the day's map does clearly better than B. Criterion 3: three chances in four. If the dark is the largest cause, the next card is the encoder's reading of the dark, which has waited since card 208.

**Budget.** No fits. Gate: three runs (the faithful harness, R, A), about 10 minutes. Main: arms A and B and the two diagnoses on three seeds, twelve runs of about 4 minutes, one at a time on the shared GPU: about 50 minutes. Arm S on test worlds exists. No run passes 10 minutes.

## 7. Result

## 8. Decision
