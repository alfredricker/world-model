---
id: "211.1"
title: the agent's own tries with one token changed — does the sleep condition then find the wall
rung: 7
serves: [P12, P4, P7, P19, C4]
status: done
verdict: fail
arch_version: cr5
date: 2026-12-07
---

# 211.1: the agent's own tries with one token changed

Second card of the focus the user set on 2026-12-06 (conditions the agent discovers, not fixed to a visible token). Roadmap step 4 (conditions as regions of the encoder's space), rung 7. Drafted on the user's word ("alright draft it", 2026-12-07) as the revision [card 211](../211-conditions-read-from-the-memory-around-a-position/card.md) decided. Not approved; section 4 holds short checks only.

**Where card 211 left it.** A network reads the tokens the agent remembers within 6 cells of itself and gives the chance that pain follows a sleep there ("the reader"). Fitted on 1,370 recorded sleeps it learned that sleeping dug into stone is safer than sleeping on open ground, which is true. It did not learn that the stone which seals the dug room is what makes the sleep safe. The user's reading (2026-12-07): "It is likely a gap in training not in the theory." This card tests that reading.

## 1. Question

If the agent, after a sleep, changes one token next to it with an effect it already knows and sleeps again in the same place, does the reader fitted on those tries learn that the sealing stone is what makes sleep safe, with nothing else changed? Rung 7, Roadmap step 4. Serves P12, P4, P7 and P19, and C4.

## 2. What changes

One component: **where the tries for "sleep is followed by pain" come from.** The reader, its fit, the memory and the pain signal are card 211's.

```
card 211    a script sleeps by day in one of seven places chosen at fixed odds. One of the seven,
            "dig two cells into stone and seal the opening", was written by me knowing the answer.

card 211.1  the sealed room is taken out of the script. In its place, one rule with no knowledge of walls:
              after a sleep by day, the agent may take up to two steps, apply one effect it knows to the
              token it then faces (place a stone on a free cell; collect the faced token), and sleep again
              in the same place. The step and the effect are drawn at random from those possible there.
            a sealed room can now only come about through that rule.
```

- **Why** (rule 0). Recorded tries of different places differ in many tokens at once, so a learner can settle on whichever token goes with safety most often ("stone around me"). Two sleeps in the same place that differ by one token leave only that token to explain the difference. This is what the project's theory already says a condition needs: "A condition is found only once it is violated", and a failed try is repaired by changing one suspect and trying again (cards [184.1](../archive/184.1-statements-revised-by-the-agents-own-tries/card.md) and [186](../archive/186-persistent-and-world-condition-revision/card.md), for conditions on one token). Here the same step is taken for a reader over many tokens.
- **The change is drawn at random on purpose.** It is the choice that assumes least. Choosing the change where the agent is least sure would need fewer tries; it is left for the next card, and the gate measures whether it is needed.
- **The brain's counterpart.** Acting on the world separates causes that watching leaves tangled: children play longer with a toy when what they saw left its cause ambiguous, and their own interventions settle it (Schulz and Bonawitz 2007; Gopnik et al. 2004). The engineering form is the difference between seeing and doing (Pearl 2000). These are cited from memory and are proposed, not yet read, in [LITERATURE.md](../../LITERATURE.md).
- **Not in this card.** Choosing the change by the agent's own uncertainty. The planner choosing where to sleep, and sleeping through a night. The dark (the map loses its tokens after dusk).
- **Declared.** The script that carries out a try still finds its way with the simulator's map, as in card 211. Tries are sleeps that start by day. Pain is cr5's pain signal (a drop in health during the sleep), so hunger and thirst count as pain too: 3% of sealed sleeps.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| The agent can repeat an action in the same place after changing one token | holds | holds | per game: holds where a move can be retried | holds, at a cost in time | general |
| The agent knows effects that change one nearby token | holds: place and dig | holds: place stone, collect | per game | holds: move one object | learned, cr5's statements |
| The outcome arrives within the try | holds: a mob reaches the sleeper | holds | per game | weaker: outcomes can be late | declared |
| The outcome is rare and noisy, so many repeats are needed (3% against about 20%) | holds | holds | games are mostly exact: few repeats | repeats are costly | declared limit; the gate measures the number |
| The script that carries out a try reads the simulator's map | adapter | adapter | adapter | not available | declared, as in card 211 |

## 3. Dependencies

- Card 211: the reader and `tools/card211/sleepfit.py`; `record.py --trysleep`; the placed-stone test.
- To write once approved: the one-change rule in `record.py` (`--retry`), and a second recording mode for the gate's upper bound (every dug room slept in open, then sealed).
- Written for section 4: `sleepfit.py --modes` (fit on some types of try only) and a held-out table by type of try.

## 4. Data check

Seed 0, two fits under a minute each on card 211's recordings, twice the tries (`runs/211.1/check_dall.log`, `check_drooms.log`). Held-out sleeps by day, by where the agent slept: how often pain followed, and what the reader says on average.

| Where the agent slept | held-out sleeps | pain followed | reader fitted on all 2,666 tries | reader fitted on the 515 dug-room tries |
|---|---|---|---|---|
| Open ground | 107 | 30.8% | 33.6% | 25.7% |
| Behind one placed stone | 47 | 34.0% | 32.2% | 24.8% |
| Behind two placed stones | 33 | 42.4% | 37.4% | 27.5% |
| Dug one cell into stone, open | 27 | 18.5% | 19.1% | 21.0% |
| Dug two cells, open | 26 | 23.1% | 10.7% | 16.1% |
| **Dug two cells, sealed** | 31 | **3.2%** | **15.3%** | 16.1% |
| The script's own sealed room | 165 | 8.5% | 10.5% | 21.6% |

1. **The reader has the two-cell rooms the wrong way round.** It calls the open one safer (10.7%) than the sealed one (15.3%); the truth is 23.1% against 3.2%. Open ground, placed stones and the one-cell room are about right.
2. **Showing it only dug rooms does not help.** Fitted on the 515 dug-room tries it says about 16% for every dug room. Those tries hold about 60 sleeps with pain in open rooms and about 6 in sealed ones: too few for the fit to pick out one stone among some 170 remembered tokens.
3. **So the number of tries matters as much as their type.** Pain by day is rare. What this card has to find out is how many sleeps of the right contrast are needed, and whether one-change tries supply them. A recording of 900 episodes takes about 10 minutes.
4. **What is not known yet:** whether pain can teach the wall at all at an affordable number of tries. The only support is indirect: the same reader fitted on the simulator's "a creature can reach the sleeper" reads the wall at 0.99. The gate's upper bound answers this before anything else is run.

## 5. Feasibility gate

Seed 0. Every run under 10 minutes.

- **Upper bound, the ideal tries.** A recording in which every dug room is slept in open and then sealed (the answer written in), at 900, 1,800 and 3,600 episodes. The reader is fitted on each.
- **Trivial baseline.** Card 211's reader at twice the tries (the table above).
- **The measure, on held-out sleeps where the agent really placed the sealing stone:** the reader's answer before the stone and after it, against the pain that really followed (about 20% before, about 3% after). The bar is the sealed pain rate plus 5 points.
- **Go:** at some size the upper bound puts the answer after the stone under the bar in at least 80% of cases, and the answer before it under the bar in at most 30%. Card 211's reader: 67% after; the share before was not recorded and will be.
- **If the upper bound misses at 3,600 episodes: stop.** Pain by day is then too rare a signal for any choice of tries to fix, and the next step is the night, where pain is frequent, which needs the map repaired in the dark first.
- **Then the one-change rule, at the smallest size where the upper bound passed:** reported are how many of its sleeps came after a sealing change and how many after a change that sealed nothing (counted with the simulator, for the report only). At least 150 of each are needed to go on.

## 6. Success criteria and prediction

Three seeds, held-out worlds, the one-change tries.

1. **The wall is found.** On held-out sleeps where the agent placed the sealing stone: the reader's answer is under the bar after the stone in at least 80% of cases and before it in at most 30%. After a stone that seals nothing: under the bar in at most 30%.
2. **The reader picks the change that works** (a learned quantity is gated on the choice it must make; LESSONS). For each held-out sleep in an open dug room, every change the agent could make is imagined in memory and the reader picks the one it calls safest. The picked change seals the room in at least 80% of cases; a random pick is the baseline.
3. **Nothing is lost.** Over all held-out sleeps by day the reader predicts pain at AUROC 0.80 or more (card 211 at twice the tries: 0.835).

Reported with no bar: the number of one-change tries needed (fits at a quarter, a half and all of them; P19); the same measures for the ideal tries.

**Decision rule, set now.** Keep if all three pass. Revise if the gate passes and a criterion misses. Stop if the upper bound misses the gate.

**Prediction.** The upper bound passes the gate, but only at 1,800 or 3,600 episodes; I put that at about three chances in five. If it passes, the one-change rule passes criterion 3 and probably criterion 1, with fewer sealed sleeps than the ideal tries for the same recording; I put criteria 1 and 2 together at about one chance in two. The likeliest miss is the random draw producing too few sealing changes, which would make the case for choosing the change by uncertainty.

**Budget.** The GPU is shared: one fit at a time. Gate: four recordings of 900 episodes (10 minutes each, on the CPU, two together), their encoding, and four fits: about 45 minutes. One-change tries: one or two recordings, encoding and fits for three seeds: about 35 minutes. No run passes 10 minutes.

## 7. Result

Approved by the user ("go for it") and run on 2026-12-07, seed 0 (`results.json`, `runs/211.1/log/`). **The gate did not pass, so the main run was not made. Verdict: fail.** Two findings come out of the gate, one for the user's reading and one against this card's rule.

**What differs from the card as written.**
- *Sleeps are short.* Crafter lets a sleep start only below full energy, and a day lasts about 140 steps. A sleep, a wait for energy to drop two points and a second sleep did not fit, so every sleep here runs from energy 8 to 9 (11 to 26 steps) and up to six fit in one try.
- *The agent is kept fed and watered during a try.* Waiting in place otherwise let hunger count as pain: 14.5% of sealed sleeps in a first smoke run.
- *So the rates are lower than the card assumed:* pain follows 7 to 10% of open sleeps and 0.4 to 0.7% of sealed ones (the card said about 20% and 3%). The bar became the midpoint of the two rates, about 4.8%.
- *One fit at 7,200 episodes was added,* beyond the gate's 3,600, to see whether the learner was still improving. It does not count for the gate.

**Finding 1: slept in the same room with and without the stone, the unchanged reader learns the wall from pain alone.** The ideal tries: the script digs two cells into stone and sleeps there several times, the opening open and sealed in turn. 900 episodes give about 640 open and 665 sealed sleeps and take 3.5 minutes to record. Held-out: 377 real placings of the sealing stone, the reader asked just before and just after.

| Episodes of ideal tries | Reader's answer before the stone, after it (median) | The answer falls | It at least halves | Tells a reachable sleeper from one that is not (AUROC, 775 sleeps) |
|---|---|---|---|---|
| none (card 211's tries) | 18.9%, 16.8% (means) | not recorded | not recorded | 0.63 |
| 900 | 5.7%, 4.2% (means) | not recorded | not recorded | 0.62 |
| 1,800 | 6.2%, 4.4% (means) | not recorded | not recorded | 0.66 |
| 3,600 | 4.0%, 1.7% | 96% of cases | 55% | 0.74 |
| 7,200, two runs | 3.6%, 0.9% and 2.9%, 0.8% | 97%, 97% | 77%, 67% | 0.79 |

The pain that really followed: 7 to 10% open, 0.4 to 0.7% sealed. At 7,200 episodes the reader says 7.0 and 8.1% for open sleeps and 2.4 and 2.9% for sealed ones. The memory with the stone imagined gives the same answer as the memory after the real placing, within 0.01. Pain over all held-out sleeps is predicted at AUROC 0.87 (card 211: 0.835 on its own held-out set).

**The gate as I wrote it, at 3,600 episodes.** After the stone the answer is under the bar in 83% of cases (bar 80%): met. Before the stone it is under the bar in 57% (bar at most 30%): missed. That second part was badly posed. Most open rooms are in fact low-risk, and the reader knows which: the open sleeps it puts under the bar were followed by pain in 3.0% of 236 held-out cases, those over it in 15.4% of 162. A reader that called every open room dangerous would have passed and been wrong.

**Finding 2: one change drawn at random does not supply these tries.** 900 episodes with this card's rule gave 1,527 repeat sleeps: 1,388 after no change (nothing could be changed: no stone held, no stone beside the agent), 90 after a dug stone, 49 after a placed stone. **Five ended sealed; the gate asked for 150.** The ideal tries needed some 2,600 sealed sleeps before the wall showed. Episodes also ran short (263 steps on average): the agent sleeping again and again on open ground dies.

**Prediction against result.** I gave the upper bound three chances in five of passing, at 1,800 or 3,600 episodes: it shows the wall from 3,600 and misses the letter of the gate. I named the random draw producing too few sealing changes as the likeliest miss: it produced 5.

## 8. Decision

**Stop.** The card's component, a change drawn at random, cannot supply the tries, and the gate did not pass. It is not revised: no tuning of a random draw closes a gap of 5 against thousands.

What the card establishes:
1. **The user's reading holds: the gap was in the tries, not in the form.** Card 211's reader, unchanged, learns from pain alone that the stone on the opening is what makes sleep safe, once it has slept in the same room both ways.
2. **It is costly when the signal is rare:** some 5,000 paired sleeps (3,600 episodes) before the wall shows, about 10,000 before the answer is near the truth. By day, pain follows fewer than one open sleep in ten.
3. **So the experiment has to be chosen, not drawn.** The agent must pick the change it is least sure about, where its guesses about the outcome disagree most. That is the next card's one component.
4. **A bar on a learned risk must allow for risk that really differs from place to place.** Measure the change in the answer when the token changes, not the answer against a fixed line.

Open beside it: sleeps at night would give far more pain per sleep, and the map still loses its tokens in the dark.

Not adopted; cr5 is unchanged. The code stays behind `record.py --trypair` and `--retry`, and `sleepfit.py --test`, `--bar pair`, `--modes`.
