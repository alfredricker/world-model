---
id: "211"
title: conditions read from the memory around a position — fitted to an action's successes and failures, not tied to one token
rung: 7
serves: [P12, P4, P7, P2, P15, P19, C4]
status: done
verdict: fail
arch_version: cr5
date: 2026-12-06
---

# 211: conditions read from the memory around a position

First card of the focus the user set on 2026-12-06: "a general abstraction model that is portable and capable of discovering (crafter) conditions that are not necessarily fixed to a visual token" (CHARTER, Current direction). Roadmap step 4 (conditions as regions of the encoder's space), rung 7. Drafted on the user's word ("draft", 2026-12-06). Not approved; section 4 holds short checks only.

**The first draft, set aside the same day.** It learned one small summary of the current frame from what follows within 10 steps. A critique the user passed on, checked against the user's earlier notes (`~/Projects/machine-learning/experiments/research/trajectories/`), held: the summary read one frame and no memory; it predicted what the recording script's behaviour leads to, not what an action the agent can choose does; and it was squeezed before its uses were known ("An information budget limits what a descriptor stores, but cannot choose the right meaning by itself"). Its data check stays useful as a negative: with no size limit, one frame predicts a tree's arrival within 10 steps at AUROC 0.69 (`tools/card211/bottleneck.py`).

## 1. Question

If a statement's world condition may read the set of tokens the agent remembers around a position, and is fitted to the successes and failures of that statement's own action, does it find conditions that no single token shows ("this place is not yet searched", "a creature cannot reach me here"), and can the agent use it three ways: does it hold here, where does it hold, and what would make it hold? Rung 7, Roadmap step 4. Serves P12, P4, P7, P2, P15 and P19, and C4.

## 2. What changes

One component: **the form of a world condition in a statement.** The effects, the contrast of successes with failures, the memory, the closeness of cards 210.1 and 210.2 and the one-step model are unchanged.

```
cr5        a world condition is "a token with a linear property exists in front, within one cell, within two"
           (card 183); a statement whose failures this cannot explain keeps no condition (sleep), and a
           condition missing from view and memory is "explored for": a walk to a random cell (card 184)

card 211   a world condition is a reader over the tokens remembered around a position p:
             input   every token within 6 cells of p: its vector, where it is from p, or "nothing known there";
                     the body tokens. A set: tokens attend to each other; no grid is assumed
             output  the chance that the action, taken at p, has the effect
             fitted  per statement, on its own recorded tries, successes against failures; accepted on
                     held-out worlds; only for a statement whose record holds failures its conditions
                     leave unexplained. A try is counted at the position where it ended, read in the
                     memory of up to 40 steps before: so the reader is fitted at positions the agent had
                     not yet stood on, as "where" will ask of it
           read three ways, with one set of weights:
             here            at the agent's position: is the action worth taking now
             where           at each remembered position the agent could stand on: these are the sources of
                             card 210.1's closeness, in place of a walk to a random cell
             what makes it   on the memory as a known statement's effect would leave it (a stone placed in
                             front): the statement that raises it is the next link of the chain
```

Two statements test it, chosen because their conditions are of different kinds and neither is a visible token:

- **A. "Standing at p shows a token of code k that memory does not hold."** This is the event cr5's planner waits for when it explores. Its condition is a fact about memory: the same surroundings give a different answer once the agent has already looked there. Where the agent stands it is never met (it has just looked), so A is read as "where".
- **B. "Sleep is followed by pain"** (cr5's declared pain signal, during the sleep). cr5's sleep statement has no condition, and a zombie takes 7 of 9 health from a sleeper (ARCHITECTURE, cr5's limits). Its condition is a configuration: whether what surrounds the sleeper is closed.

- **Why this form** (rule 0). Card 183's condition is the special case of one token and a fixed region. CHARTER, One latent space: a condition is "a region of [the encoder's vectors] … or what recall treats as alike for an action", and "networks inside a component … are used where they improve on the current mechanism in a test". The reader is such a network: it reads the encoder's vectors and makes no new representation.
- **What the user's earlier notes ask of an abstraction, and how this answers** (`gamma/notes/2026-09-21-decision-sufficient-abstraction.md`). A question with an executable behaviour and a stated source for its target: each reader belongs to one action and one effect, scored by that action's tries. Nothing is erased before its use is known: the tries are kept and each statement fits its own reader, with no shared squeeze. A test on paired histories: A's is the same frame with different memory; B's is the same place with two tokens changed.
- **What earlier cards say** (027, 084 to 084.4, 152, 183, 184, 193, 195). A network over raw appearance memorises (027, 084): the reader is accepted on held-out worlds and scored by acting. Hand-set thresholds mark a weak principle (152): there are none; the output is a probability used by the closeness as it is. A condition can fit recordings and be a proxy (183, 184): A is scored live, B by changing the tokens. Cards 193 and 195 tried to get through a night with a hazard field, a forecast and a rule for closing in, and failed on provisions and on finding a place; this card does not sleep through a night, it tests only whether the condition is found and can be read.
- **The brain's counterpart.** A context is learned as a configuration of cues, not as any one cue, and takes on what happens in it (contextual fear conditioning; Fanselow 2000; Rudy and O'Reilly 2001); cells fire by the layout of boundaries around the animal (Lever et al. 2009); a searcher is slow to return to where it has looked (Klein 2000). The engineering form: a symbol is a classifier of the states in which an action succeeds (Konidaris, Kaelbling and Lozano-Pérez 2018); causes by contrast (Cheng 1997, LITERATURE).
- **Not in this card.** Revising a reader live at the step a statement fails (card 186's loop calling this fit) and sleeping through a night with it in cr5's planner: card 211.1. A learned horizon. The dark.
- **Declared.** The radius of 6 cells. The tries for B come from a script that sleeps in varied places (section 4), as card 183's tries on stone did; the agent's own play replaces it later. **B is tested on sleeps that start by day.** In the dark the map loses its tokens (section 4, point 3), which is the encoder's fault and not this card's component; sleeps that start in the dark are reported with no bar.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Memory holds tokens with their place from the agent, and knows which places it has not seen | holds | holds | holds for a hidden part of the board | holds: unvisited space | general: the reader takes a set of tokens with offsets, no grid |
| A try can be marked success or failure from token changes | holds | holds | holds | holds | general (card 183) |
| The record holds both outcomes in varied circumstances | own play needed | sleeps in the open are 58 of 2,957: a recording of tries is needed | per game | own play | declared; a script's tries here |
| The condition is decided by tokens within 6 cells of the position | no: a biome is larger; the radius must grow or be learned | holds for both statements | per game | room scale: no | declared |
| "Where" needs remembered positions the agent could stand on | adapter's map | adapter's 25 x 25 map, as card 210.1 | adapter | a graph of places | declared, with card 210.1 |

## 3. Dependencies

- Cards 210.1 and 210.2 (kept): the closeness over the map, its sources and passability. Card 208.2: the codebook (A's effect is "a token of code k"). Card 183: statements and their contrast. Card 209 and draft card 210.3: the trials, and `trial.py --since` (what was seen before the trial is forgotten).
- Written: `tools/card211/standcheck.py` (A's reader and the time of its "where" read), `movecheck.py` (the view against memory), `sleepcheck.py`, `darkcheck.py`, `eventcheck.py`.
- To write on approval: `record.py --trysleep` (by day, with a set chance, the script sleeps where it stands after placing stone on none to four of its sides, chosen at random: sides that close the place and sides that do not, so both occur in the tries); the reader as a source in `close.py`; B's fit and its test by changed tokens.

## 4. Data check

Seed 0, each run under a minute (`runs/211/`).

1. **A: memory decides what looking somewhere shows.** A first fit on the next step only (`movecheck.py`; 172,409 recorded daytime moves, held-out worlds): given the tokens in view, a reader predicts a tree coming into view at AUROC 0.800; given the remembered map, 0.931. On the 58.5% of moves that show nothing new its loss is 0.74 nats from the view and 0.00 with memory. This is the paired-history test: the surroundings look alike, and only memory says the place has been looked at.
2. **A, as it will be used** (`standcheck.py`; a 27-second fit). The reader is given the memory at step t around a position p the agent reaches 1 to 40 steps later, and says which codes will show there that memory does not hold. Held-out worlds:

   | Tries | n | loss in nats: base rate / reader | a tree shows, AUROC | water |
   |---|---|---|---|---|
   | all | 5,833 | 4.34 / 2.11 | 0.940 | 0.972 |
   | nothing new shows at p | 2,893 | 1.69 / 0.002 | none can | none can |
   | something new shows | 2,940 | 6.95 / 4.19 | 0.836 | 0.927 |
   | an unknown position within two cells of p (never so where the agent stands) | 1,629 | 8.84 / 5.61 | 0.752 | 0.868 |
   | p is 9 or more cells off | 908 | 6.42 / 3.65 | 0.904 | 0.921 |

   Fitted this way the reader has met positions with unknown cells close by; it is weaker there and still well above chance. **Time:** a held-out state has 117 remembered positions from which an unknown position would be in view (of 265 known); reading all of them takes 1.1 ms a state (card 210.2's step: 173 ms). Elsewhere the event cannot happen, by its definition.
3. **The dark empties the map, so B is tested by day** (`darkcheck.py`). By day the map names 99.8% of the positions in view with a code of the right kind; in the dark 9.5% (6.0% after 20 dark steps), and 7.1% at the 216 of 291 held-out sleeps that start in the dark. The current frame is written over what was remembered. Sleeps that start by day keep a full map (75 of 75), and a sleeper a creature can reach is hit as often in full light (13 of 36 sleeps, 36.1%) as with some dark (8 of 22).
4. **B: the condition matters and the recordings barely vary it** (`sleepcheck.py`). A sleep is hit if health falls by 2 or more in one step. Reachable is scored from the simulator: walkable cells joined to the sleeper's reach the edge of the view.

   | Recorded sleeps | learning set | hit | held-out | hit |
   |---|---|---|---|---|
   | a creature cannot reach the sleeper | 2,899 | 1.1% | 283 | 0.0% |
   | a creature can | 58 | 36.2% | 8 | 50.0% |

   The script walls itself in before it sleeps. With 58 sleeps in the open no reader can be tested, so B needs tries the script does not make. Of the closed sleeps, 2,888 have one free cell beside the sleeper (the script's room is two cells), so "a walkable token is beside me" is true in both groups: the condition is a configuration. If the tries held only open ground and the script's room, a reader could pass by recognising that room; so the tries close none to four sides at random, on sides that matter and sides that do not.
5. **Not checked yet:** B's reader (no data); the reader as a source in the closeness (A, live).

## 5. Feasibility gate

Seed 0; no run over 10 minutes.

1. **B's tries.** Record about 60 learning and 20 held-out episodes with `--trysleep` and encode them. Go: among sleeps that start by day in the learning episodes, at least 300 a creature can reach and 100 followed by pain, and at least 50 sleeps at each of none to four sides closed; if short, the recording is doubled once.
2. **Bounds, held-out.** Upper bounds: for A, memory kept from before the trial (99.0% of validation trials, card 210.3's check); for B, the simulator's "cannot be reached". Trivial baselines: the base rate; for A live, random moves (15.5%). Comparison: the best condition of card 183's form (one token, a fixed region, also negated), fitted on the same tries.
3. **Go, A live** (291 validation trials of the exploring test, the reader's "where" read as the closeness's sources): the kind found in at least 85% of trials (card 210.2: 36.8%; card 210.3's flat frequencies: 89.3%), and nothing lost: with memory kept at least 98.0%, a seen token reached in at least 98.7%.
4. **Go, B:** the reader beats the best one-token condition on held-out AUROC.
5. **Time, before any trial set:** 200 live steps with the reader as source take at most 250 ms a step (card 210.2: 173 ms).
6. **Reported:** A by kind; timed-out trials by what the agent did.

## 6. Success criteria and prediction

Three seeds, 50 test worlds, tree and water targets for A. Simulator labels are used for scoring only.

1. **The condition is found, for both statements (P7, P12).** Held-out AUROC of the reader, in every seed: for A (a tree shows) at least 0.90 over all tries and at least 0.75 over tries where something new shows; for B (sleeps that start by day) at least 0.85; and each at least 0.05 above the best one-token condition.
2. **Where it holds: the agent acts on it (P15, P2).** The exploring test: the kind found in at least 85% of trials on average, every seed at least 75%, and at least 40 points above card 210.2 on the same trials; card 209's three measures each within 1 point of card 210.2's 99.1, 89.8 and 99.0%.
3. **What makes it hold (P12, P4).** On held-out sleeps a creature can reach and that placing stone on at most two sides would close (scored on the true map), the reader, given the memory with those tokens changed to the token its own place-stone statement leaves, falls below the rate of sleeps that cannot be reached plus 5 points in at least 80% of cases; and with the same number of tokens changed on sides that do not close the place, in at most 30%.

**Reported, no bar:** B on sleeps that start in the dark; B against the simulator's "cannot be reached" and against "four solid neighbours"; what the reader says where those two disagree; A against card 210.3's flat frequencies on the same trials (seed 0); the reader with the radius at 3 and at 9.

**Decision rule, set now.** Keep if all three pass. Revise if the gate passes and a criterion misses. Stop if the gate's third and fourth points both miss.

**Prediction.** Criterion 1 passes for A (0.94 and 0.84) and for B (0.90 to 0.95); the one-token condition will be far below for both. Criterion 2: 88 to 94%, about level with the flat frequencies, because what is left there is turning back between two equally near places; I put one chance in three on a clear gain. Criterion 3 is the least sure, about two chances in three: the tries now hold places closed on some sides, so a changed memory is no longer unlike anything met, but the changed tokens come from a statement's effect and not from a frame.

**Budget.** The GPU is shared: one fit at a time, trial sets four together. Gate: recording and encoding about 6 minutes, three fits of a minute, six trial sets of about 7 minutes. Main run: nine fits and fifteen trial sets, about 40 minutes in pieces under 10.

**After this card, if kept:** 211.1, the reader inside cr5's statements and planner: fitted at the step a statement fails live, and a night slept through by chaining to "closed" (with cards 193 and 195's lessons on provisions).

## 7. Result

Approved by the user and run on 2026-12-06 (`results.json`, `runs/211/`). **The gate passed; criterion 1 fails for statement B, criterion 2 fails on one of its four measures, criterion 3 fails. Verdict: fail.** Statement A works and is acted on; statement B's reader predicts pain and has not found the configuration.

**What differs from the card as written.**
- *Four closed sides cannot be made in Crafter.* A stone goes on the faced cell, and the agent faces a free cell only by arriving from the opposite side. The gate's "at least 50 sleeps at each of none to four sides closed" was met for none to three (377, 187, 138 and 894 sleeps by day) and could not be for four. The tries were therefore: sleep where the agent stands; behind one or two stones it places; one or two cells dug into stone and left open; two cells dug and walled.
- *A second recording of 900 episodes* was made, for B's learning curve only. The card's numbers use the first.
- *A's reader is not given the body tokens* (the imagined states it is read on hold codes). B's is.
- *B's reader was chosen among four sizes by its loss on held-in validation episodes* (seed 0); the largest, with no turned or mirrored copies, won and was used for every seed.

**Gate, seed 0.** Tries recorded: 1,596 sleeps that start by day in 900 learning episodes; 869 a creature can reach (pain after 31.0%), 727 it cannot (9.9%, from hunger and thirst; hit by a creature 0.4%). A live, 288 validation trials: the forgotten target (a tree or water) found in 93.4% (card 210.2: 36.8%; card 210.3's flat frequencies: 89.3%; memory kept: 99.0%); with memory kept 99.0% (bar 98.0); a seen token 100% (bar 98.7). B: the reader 0.823 against 0.648 for the best one-token condition. A step takes 175 ms (card 210.2: 173; bar 250).

**Criterion 1, the condition is found: A passes, B fails.** Held-out worlds, AUROC.

| | seed 0 | seed 1 | seed 2 | bar |
|---|---|---|---|---|
| A, a tree shows: the reader, all tries | 0.942 | 0.942 | 0.943 | 0.90 |
| A, tries where something new shows | 0.840 | 0.840 | 0.842 | 0.75 |
| A, the best one-token condition | 0.757 | 0.748 | 0.738 | reader at least 0.05 above |
| B, pain follows sleep: the reader | 0.823 | 0.735 | 0.817 | 0.85 |
| B, the best one-token condition | 0.648 | 0.658 | 0.686 | reader at least 0.05 above |

For A, water: 0.975 against 0.676 at best for one token; where nothing new can show, the reader's loss is 0.001 nats against 1.69 for the base rate.

**Criterion 2, the agent acts on "where": the exploring test passes; one of card 209's three measures misses as written, and the miss is the measure's (see the check below the table).** Test worlds, 50 a seed, six passes.

| Measure | seed 0 | seed 1 | seed 2 | mean | card 210.2 | bar |
|---|---|---|---|---|---|---|
| Exploring: a forgotten tree or water found | 89.9% | 94.6% | 92.9% | 92.5% | 37.5% | 85, every seed 75, 40 points above |
| A seen token reached | 99.7% | 99.0% | 99.0% | 99.2% | 99.1% | within 1 point |
| The target out of view, memory kept | 98.6% | 99.0% | 99.0% | 98.9% | 99.0% | within 1 point |
| The target before the other resource (a tree and water both near) | 86.8% | 86.0% | 87.5% | 86.8% | 89.1% on the same 265 trials (89.8% in its card) | within 1 point: **missed by 2.3** |

Exploring: 59 timed-out trials of 888 and 8 deaths; the median path is 1.21 to 1.33 times the shortest.

*The tree-and-water measure, checked on 2026-12-07 after the user called it a weird test.* It ends a trial as failed at the first step the agent stands beside the other resource, even when the agent is walking past it. Rerun with the trial going on past the other resource (`trial.py --through`), same 795 trials, both agents:

| | target reached | stood beside the other resource on the way | of those, then reached the target | timed out |
|---|---|---|---|---|
| Card 211 | 98.6% (784) | 92 | 92 | 10 |
| Card 210.2 | 99.1% (788) | 74 | 74 | 7 |

Every trial the measure counted as "the other resource first" goes on to reach the target. The agents differ by 4 trials of 795 (0.5 points, inside the 1-point bar); card 211's agent passes beside the other resource in 18 more trials, which is a difference of route. The 2.3 points are not a loss of the goal. My reading in the first write-up (a guess outbidding a token in sight) is withdrawn: nothing supports it.

**Criterion 3, what makes it hold: fails.** Memory changed as stone on the closing sides would leave it brings the reader under the bar in 61, 40 and 69% of 83 cases (bar 80%); stone on sides that do not close, in 78, 67 and 89% of 9 cases (bar at most 30%; unchanged, reachable sleeps are already under the bar in 46, 11 and 49%). Most closing cases put stone on all four sides, which no try could show.

**Why B fails: the reader learned a proxy the pain signal allows.**
- It tracks pain better than the simulator's "cannot be reached" does (0.685), so it uses more than enclosure; but asked whether a sleeper can be reached, its output scores 0.79, and 0.67 to 0.71 among sleeps with three solid sides.
- The form can read enclosure: fitted on the simulator's label instead of pain (a diagnostic), it reaches 0.991, and 0.962 at three solid sides, from the same 1,370 tries.
- The stone the agent really places, at the 63 held-out tries that placed one: before a stone that walls a dug room the reader already says 0.13, 0.19, 0.09, and after it 0.11, 0.14, 0.07. It counts "dug into stone" as safe and gives the wall almost nothing. The memory with the faced token changed gives the same answer as the memory after the real placing, within 0.01 to 0.08: the read on an imagined effect is sound, the condition read is not.
- The tries explain it. Pain follows 34% of sleeps on open ground, 15 to 18% in a dug room left open, 2.7% in a walled one. Stone around the sleeper carries most of the difference, and the wall the rest on about 200 open-room tries.
- More of the same tries do not help: fitted on 344, 699, 1,370 and 2,666 tries, pain is predicted at 0.774, 0.792, 0.823, 0.835 and "can be reached" stays at 0.77 to 0.80 (P19's curve; three seeds at 2,666: 0.835, 0.837, 0.840).
- Sleeps that start in the dark (743, no bar): 0.80, 0.88, 0.90, on 2.4% pain; the script only sleeps walled in at night.

**Prediction against result.** Criterion 1 predicted to pass for both: A did (0.94 and 0.84, as predicted), B did not (0.79 on average, predicted 0.90 to 0.95). Criterion 2 predicted 88 to 94% and "about level with the flat frequencies": 92.5%, and 93.4% against 89.3% on the gate's trials; the loss with a tree and water both near was predicted as a risk of a point or two: 2.3 on the measure as written, 0.5 once passing the other resource no longer ends the trial. Criterion 3 was put at two chances in three and failed.

## 8. Decision

**Revise.** The gate passed and criteria 1 (statement B) and 3 missed, so the card's rule gives revise. Criterion 2's miss is a fault of its measure and does not weigh.

What holds and is worth keeping in the next card:
1. **The form.** A condition read from the set of tokens remembered around a position, fitted to an action's successes and failures, at positions the agent had not yet stood on. For "standing at p shows a token of a code memory does not hold" it beats the best one-token condition by 0.19 AUROC and knows exactly where nothing new can show.
2. **"Where" as the closeness's sources.** A forgotten tree or water is found in 92.5% of trials against 37.5%, at no cost in time, with no exploring mode and no prior over cells.
3. **The read on an imagined effect** agrees with the read after the real effect.

What the revision changes, one at a time:
1. **B needs tries that vary the wall alone.** The contrast that names the wall is the same place slept in with and without it; recorded a mix of different tries let "stone around" stand in for it (LESSONS: a condition found by contrast can be a proxy). That is the agent's own experiment on what it suspects, which cards 184.1 and 186 do for a token.
2. **The dark** empties the map and stays in the way of any night test.
3. **The tree-and-water measure** counts reaching the target, with standing beside the other reported (`--through`), from the next card on.

Withdrawn on 2026-12-07: "a source's worth is the closeness it leads to". It answered a loss the check above shows is not there.

Not adopted; cr5 is unchanged. The code stays behind `close.py --prior reader` and `record.py --trysleep`.
