---
id: "202"
title: a learned system 1 from recorded play — acting through a night from tokens and memory, with no map
rung: 7
serves: [P9, P16, P18, P2, P10, C1, C4, P17]
status: done
verdict: fail (no-go at gate)
arch_version: cr5
date: 2026-12-03
---

# 202: a learned System 1 from recorded play

Roadmap step 3 (skills in System 1), rung 7. Rewritten by Claude on 2026-12-03 from Gemini's draft, on the user's go-ahead of that day ("improve it to the point of consistently surviving nights in crafter with portable changes, not engineered specificities … there are cards that have not been run yet"). The draft trained on segments cut by card 201's gate, which failed; this version needs no segments. The criteria below were written before any live run of the policy.

**What card 203 left.** A distance to "the episode has ended", read from the frame's tokens, tells a night in the open from a night closed in (medians 9.8 and 11.6; 11.1 by day). The recordings hold the reason: the script that made them is closed in on 84% of dark steps, and an early end follows within 30 steps on 0.5% of those and 23% of the others. cr5 and cards 193 and 195 tried to write that response by hand (a room of two cells, three triggers, a leave rule) and reached 7 to 28% of nights. Nobody has asked the agent to learn the response from the play it already has.

## 1. Question

Trained on recorded play alone, reading only the encoder's tokens, its own pose and its token bank, can one network act through a night of unmodified Crafter: find stone it has seen, dig in, close the way, sleep, and come out, with no map, no clock and no rule of Crafter in the learner? Rung 7; serves P9, P16, P18, P2, P10, C1, C4 and P17.

## 2. What changes

One component: **System 1 becomes a network** (`tools/card202/policy.py`). It replaces, for this test, cr5's planner, its walking on the true map and the hand-written responses of cards 187 to 195. Perception (card 181's encoder) and the bank's rule (card 201) are unchanged.

```
before (cr5)
  walking     shortest paths on the simulator's true map
  the night   hazard field, retreat, clearing, body risk (four thresholds); room, triggers and leave rule (cards 193, 195)

after (card 202)
  state  h_t = trunk( additive read of the bank's 25 x 25 window (offset, age, token; card 203),
                      18 scaled body tokens, facing, the action just taken )
  policy     pi(a | h_t, g): the recorded action, given a goal that did follow (one token, as card 203) or no goal.
             With no goal it is the behaviour of the recordings.
  critic     f(s, a, g) = -d(phi(h_t, a), psi(g)): card 203's distance with the action added. For g = "ended" it is how
             soon the recordings ended after (s, a).
  training   one loss: cross-entropy on the action + TMD's contrastive loss. The bank is cleared (10% of samples) or
             cut to its newest entries (20%) at random; the action before is hidden in half (card 203, decision 1).
  acting     sample from pi with no goal. An arm adds the critic: among actions pi gives 5% or more,
             log pi + beta * d(phi(h, a), "ended").
```

- **Why this is the portable step.** Nothing in the learner names a tile, an item, a clock, a room or a response. A new world changes the adapter and the recordings. The goal input is trained here and first used by card 204.
- **Declared limit (C3): the teacher is not portable.** The recordings come from a script that reads Crafter's true map and clock (card 181). What is learned is to do, from tokens and memory, what was shown (P16). Card 207's own play is what removes the teacher.
- **More play.** 400 more episodes of the same script on new worlds (`play2`, 265,000 steps), because card 203 found 424 worlds too few for a read of the bank. Learning set: 468,971 steps, 824 episodes.
- **The brain's counterpart** (the user, 2026-10-31): habits learned by watching and doing, run by the basal ganglia without deliberation; the hippocampal map says where a remembered place lies.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| The adapter gives tokens with positions from the pose | holds | holds | holds | holds | declared in adapter |
| Recorded play shows the behaviour wanted | needs recordings (human play exists) | holds (the script) | needs replays | holds (demonstrations) | declared: learns only what was shown |
| A fixed list of discrete actions | holds | holds | holds | continuous: the head changes | adapter |
| The bank is cut to 25 × 25 whole-number positions | no | holds | holds | no | card 201's cache; the read uses offsets and ages |

## 3. Dependencies

- Card 181's encoder and card 201's bank (passed their own measures). Card 203's state and loss (the card failed its bars; what is relied on is what it measured: the read trains, and the distance to the end reads the night).
- Behaviour cloning and hindsight goals (`1707_01495`), TMD's critic (`2509_20478`): LITERATURE.md.
- Live harness `tools/card202/live.py`: unmodified Crafter, 50 worlds at a time; test worlds seeds 202000+, validation 202500+; none in any recording.

## 4. Data check

Seed 0, on held-out recordings (`test`, `neglect_test`), before the live gate.

1. **Is the script's action predictable from what the agent sees?** Share of the script's own choices the policy picks, by kind of action, and in the dark while awake; with the bank and with it cleared.
2. **Bounds, live** (measured before this card was written, `runs/202/live_*_50x600.json`, test worlds): the script alive at step 300 in 92% of 50 worlds and at step 600 in 70%; with the 15% random actions of the recordings 76% and 64%. Random actions and doing nothing: 0% at step 300.

**Result (seed 0, the 38,705 scripted steps of held-out `test` and `neglect_test`; `runs/202/train_pol_full_*_s0.log`).** The policy picks the script's own action on 86.7% of steps: doing nothing 99.7%, `do` 96%, sleep 92%, moves 74%, placing 69%, making 61%; in the dark while awake 91%. With the bank cleared 85.6%. As predicted, moves are the hard part. The check passed as a reason to go on, and turned out to say nothing about the live run (section 7).

## 5. Feasibility gate

Seed 0, 50 validation worlds, 600 steps, unmodified Crafter, nothing held.

- **Upper bound:** the recording script (above). **Trivial baselines:** random, nothing (0%). **For reference** (other worlds, 400 steps, a stone pickaxe also asked): cr5 0 to 2%, card 195 12 to 26%, card 195's upper bound 30%.
- **Go:** alive at step 300 in at least 38% of worlds (half the script as recorded). Settings (the sampling temperature, beta) are chosen here, on validation worlds only.

## 6. Success criteria and prediction

Three seeds (encoder and policy), 50 fresh test worlds, 600 steps.

1. **A night is survived (P9, P16, P18, C4).** Alive at step 300: mean of three seeds at least 61% (within 15 points of the script as recorded), every seed at least 50%.
2. **Memory is used (P2, P10).** The same policy with the bank cleared at every step loses at least 10 points at step 300.
3. **No map, at speed (C1, P17).** No simulator read in the loop (by construction); at most 1 ms a step a world.

Reported without a bar: alive at step 600; dark steps closed in; sleeps closed in; Crafter's score (cr5 9.9 to 12.0% over 1,000 steps); the critic arm.

**Prediction.** The data check will show moves as the hard part (the script walks to places it reads from the true map). Live, I expect 40 to 60% at step 300: digging in and closing is a short fixed sequence shown about 700 times, but the walk to stone depends on memory, and a cloned policy drifts from the states it was shown. The bank-cleared arm should lose most where stone is out of view at dusk.

**Budget.** Training 7 minutes a seed (10 GB RAM, 7 GB GPU); a live run about 2 minutes. No run reaches 10 minutes.

## 7. Result

**No-go at the feasibility gate.** The best setting with the bank reaches 32 to 34% of 50 validation worlds alive at step 300, against the bar of 38%, the script's 76% (as recorded) and 92%, and 0% for random actions. The three-seed run was not started, so criteria 1 to 3 were not measured on test worlds. The card's status was `draft`; every run was under 10 minutes and capped (longest 7 minutes of training, 20 GB RAM, 11 GB GPU).

### As built

More than one component changed while looking for a setting that passes, all on seed 0 and validation worlds, each kept or dropped on the live run:

| Step | What | Checkpoint |
|---|---|---|
| 1 | The card as written: additive read of the bank, recordings only (468,971 steps, 824 episodes) | `pol_full_s0` |
| 2 | Rare actions weigh more in the loss (inverse frequency to the power 0.5), and the bank's entries within two cells are read apart from the sum | `pol_full_nb_s0` |
| 3 | **Own play, labelled by the demonstrator** (DAgger, Ross et al. 2011; `dagger.py`): the policy acts in new worlds, and at every state it reaches the recording script is asked what it would do; the policy is refitted on recordings and own play together. Not in the card as written. Rounds of 200 to 300 worlds | `pol_full_d1_s0`, `d2` |
| 4 | **The bank read as a map**: the 25 × 25 window laid out as an image of tokens and ages, through eight 3 × 3 convolutions, read at the agent's cell and by the largest value anywhere (`--read conv`), in place of the sum over entries | `pol_full_c1_s0` (rounds 1–3), `c2` (rounds 1–5; round 5 with the script acting on 30% of steps) |

### The gate

Alive at step 300, 50 validation worlds, 600 steps (`runs/202/live_*_val_50x600.json`). With 50 worlds, one setting's 95% interval is about 13 points either way.

| Policy | Sampling | Alive at 300 | Table placed | Wood pickaxe | Stone collected | Dark steps closed in |
|---|---|---|---|---|---|---|
| Script, no random actions (test worlds) | | 92% | 100% | 100% | 100% | 88% |
| Script as recorded (test worlds) | | 76% | | | | 86% |
| Random; doing nothing (test worlds) | | 0% | | | | |
| 1 as written | argmax / temperature 0.5 / 1.0 | 12% / 24% / 14% | 34–78% | 10–28% | 6–20% | 16% |
| 1, action before hidden | argmax | 28% | | | | 20% |
| 2 | argmax / 0.5 / 1.0 | 22% / 20% / 18% | 44–88% | 18–28% | 16–20% | 9–22% |
| 3, one round; two rounds | 0.5 | 18%; 14% | 74–80% | 28–40% | 22–24% | 17–18% |
| 4 (`c1`) | argmax / 0.5 | **32%** / 24% | 92% | 70% | 38% | 26% |
| 4 with the critic, beta 0.3 / 1 / 3 | argmax | 34% / 30% / 32% | 88–94% | 70–74% | 38–40% | 23–29% |
| 4, action before hidden | argmax | 26% | 86% | 68% | 34% | 19% |
| 4, **bank cleared at every step** | argmax | 38% | 90% | 74% | 48% | 33% |
| 4 after two more rounds (`c2`) | argmax / 0.25 | 26% / 24% | 88% | 58–60% | 30% | 7–27% |

The one figure at the bar is the policy with its memory cleared, which is the arm criterion 2 needed to lose 10 points. Taking it as the setting would be choosing by noise, and on 100 validation worlds `c1` has 21% alive at step 320.

### What the runs show

1. **Action accuracy on recordings does not predict living.** Steps 1, 2 and 4 score 86.7%, 86.8% and 85.6% held out, and 12 to 32% alive. Step 4 lifted the wood pickaxe from 18–30% of worlds to 70% at a lower offline score.
2. **Own play labelled by the demonstrator did not help.** Agreement with the script on the policy's own states rose from 38% to 49% and 51% over two rounds (53% for step 4); alive at step 300 stayed at 14 to 26%. On its own states the policy takes the script's move on 45% of left and right moves, 31% of up and 24% of down; `do` 96% and doing nothing 93% (`pol_full_d1_s0`, 40 worlds).
3. **Every walk to a target loses worlds.** With `c1`: table 92%, wood pickaxe 70%, stone 36 to 38%, stone placed 24%. This is not search: stone had been in view in 90% of worlds (first at step 17, median), and with the pickaxe in hand the policy reached stone in 59% of worlds where it had been seen, and in 69% where it lay within 5 cells; the script 100% (`stonediag_c1_s0.json`).
4. **The night's response is learned only in part.** Over 100 validation worlds at the first dark step (step 148): 19 held a pickaxe and stone and 53% of those were alive at step 320; 34 held a pickaxe and no stone, 26% alive; 45 held no pickaxe, 4% alive (`duskdiag_c1_s0.json`). When the policy sleeps, it is closed in on 89% of those steps (the script 100%).
5. **The goal input is ignored.** Given the body token "a wood pickaxe is held" as the goal from the first step, the policy holds one by step 220 in 66% of worlds; with no goal 70%; with the token for stone 70% (`goaldiag_c1_s0.json`).
6. **The critic adds nothing and memory is not used.** Beta 0.3 to 3: 30 to 34% against 32%. Bank cleared: 38% against 32%, inside the noise and not below.
7. **Speed.** About 0.9 ms a step a world for the whole loop, Crafter and the encoder included.

**The prediction was wrong.** I expected 40 to 60% and named the walk as the risk; the walk cost more than that, and what I expected memory to carry (stone out of view at dusk) is not where the loss is.

**Why, as far as the runs say.** The script chooses each move by a shortest path on the true map, to a target it picks by rules and private random draws (a remembered mark, a stroll). From tokens the next move is one of several that fit, so the cloned policy spreads its probability over them and, running, turns back on itself (left 45%, right 33% where the script said left). A goal that followed in the recording does not settle it either: the policy had learned to act without it.

## 8. Decision

**Revise.** One learned network for System 1 stays the direction (card 200), and three parts are kept: the live harness and its bounds (`live.py`), the bank read as a map (`--read conv`), and the collector for own play (`dagger.py`). What is dropped is the route: a walk is not learned by copying the single moves of a demonstrator that reads the map, with or without its answers on the learner's own states.

Proposed next, for the user to choose (no card drafted). An earlier version of this section proposed walking to a seen token as a component of its own; the user rejected that on 2026-12-03, and it does conflict with CHARTER's "One transition model … every action, moves included" (version 27's drift was "moves kept their own models"), with Roadmap step 3 and with GOAL C2. Nothing found here needs it.

1. **The same policy, trained by its learned closeness on its own play, not by copying actions** (recommended; Roadmap step 3 as written: "a goal-conditioned policy and a learned closeness from reward-free play by hindsight", GOAL P12: closeness "trains its skills"). One network, one goal space (any token: a body token, a world token with its offset, "ended"). Walking is the case where the goal is a world token; it gets no part, loss or mode of its own. Two things change against this card: the policy improves toward what its closeness prefers, so a goal must be read to lower the loss (here it could be ignored); and the data is the agent's own play, where every state reached is a goal reached, so no move depends on a map the learner lacks. This folds card 207's own play into step 3.
2. **Its gate first, because card 203's closeness did not read layout** (rank correlation 0.25) with the bank summed: the same closeness over the bank read as a map, asked to rank the steps to a seen world token. If that fails, the closeness is the component to repair, by rule 2.

Reaching a seen token within some factor of the shortest path is then a measure of the one policy, beside the body-token goals and the night, not a component.

Also open: the 53% alive with a pickaxe and stone at dusk says the night's response is not finished either; it should be measured again once the walk no longer limits it.
