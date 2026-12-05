---
id: "208"
title: system 1, one step, on tokens — what an action does to the tokens around the agent and to its pose
rung: 7
serves: [P6, C6, P21, P2, C1, C2, P17]
status: done
verdict: fail (no-go at gate)
arch_version: cr5
date: 2026-12-03
---

# 208: the one-step effect of an action on tokens

Roadmap step 1 (System 1, one step), rung 7. The dependency [card 202.2](../202.2-closeness-by-propagation/card.md) found missing, drafted on the user's message of 2026-12-03 with the two additions that message asked for: the change of the agent's pose is predicted with the tokens, and the test is scored on four slices apart. Approved by the user 2026-12-03 ("yes"), who also accepted the reading of the CHARTER clause in section 2.

**What card 202.2 left.** A closeness learned by propagation ordered states by distance and could not tell the moves of one state apart. The step it never learned was the first: whether the move taken puts a token two cells away beside the agent (AUROC 0.60 to 0.69). It had one outcome for one goal per recorded step to learn it from. CHARTER gives that knowledge its own part, "an action-conditioned transition model over the encoder's patch tokens, for every action and the world's own changes" (Roadmap step 1). That part was built on `visual-scene` (card 114) and never on Crafter's `(p, z, t)` tokens.

## 1. Question

From the token state and an action, can one network predict the next token at every position around the agent, the next token of every body slot and the change of the agent's pose, well enough that the imagined next state answers "is this token beside me after this action", "does this move go through" and "what does this `do`, `place` or `make` change"? Rung 7, Roadmap step 1; serves P6 (action consequences), C6 (scored on consequences, not on the frame), P21 ("forward from the present, one imagined effect at a time") and P2.

## 2. What changes

One component is added: **the one-step model.** The state, the map-shaped read, the encoder and the bank are card 202's. No policy and no closeness is trained here.

```
before (cr5; cards 202 to 202.2)
  nothing predicts the next token state. cr5's effect model says what a touch changes in a statement;
  card 202.2's closeness had to learn what a move does from one outcome a step.

after (card 208)
  state        card 202's: view tokens at their offsets, body tokens, the bank read as a map, facing, previous action
  T(state, a)  pose   the change of the agent's pose: a shift in the adapter's frame, and the new facing
               world  for every position of the map, the token it shows next (the action joined to every position)
               body   for every body slot, the token it shows next
  imagined     the predicted world tokens read at the offsets around the predicted pose, by the adapter's own
  next state   placement rule, with the predicted body tokens: the same form as an observed state
  trained      one step, teacher-forced, squared error between normalised tokens, at the positions observed at
               the next step (62 world tokens and 18 body tokens a step); the pose's change by squared error.
               Targets that changed and targets that did not are averaged apart, so rare changes are not drowned.
```

- **Why this** (rule 0). A recorded step gives 80 token targets and a pose target for the action taken, with no goal needed; card 202.2 had one. The form is DINO-WM's (frozen encoder, next tokens, the action joined to every token; LITERATURE), in the world's frame.
- **Why the pose is predicted.** Next view tokens alone do not say how an action moved the agent relative to a token that is out of view and in the bank. The pose's change does, and a blocked move is the case where it is zero. LESSONS: "place a view by the agent's own motion, not by matching alone" (learned view motion misplaced 15 to 24% of blocked moves, series 105). The agent is a token like any other: its next state is predicted by the same model (the user, 2026-11-24).
- **A point for the user to rule on.** CHARTER: the brain "reads positions only as differences and never supplies perception's frame. Its predictions are not fed back to place the view." Here every observed view is still placed by the pose the adapter reports. The predicted shift places only the one imagined state and is dropped when the real pose arrives. I read that as inside the clause; if it is not, the imagined state keeps the agent's frame and only the yes/no of a move is predicted.
- **No pixels** (the user, 2026-11-24). The targets are the frozen encoder's tokens; nothing is decoded to a frame.
- **Declared limit: a point prediction.** A change the state does not decide (a cow's step, a position never seen) gets the average of what follows. Those targets are scored apart and carry no bar. LESSONS asks for a likelihood where changes are random; that is the revision if those slices matter.
- **The brain's counterpart.** A forward model: the cerebellum predicts the sensory result of a motor command from a copy of the command (Wolpert, Miall and Kawato 1998). Parietal neurons shift their receptive fields to where a stimulus will be before the eye moves (Duhamel, Colby and Goldberg 1992), which is the imagined shift of the map.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| The pose's change is a small shift and a facing, in the frame the adapter reports | holds (3D shift, yaw, pitch) | holds (one cell or none) | no body; zero | holds (odometry) | general; the frame is the adapter's |
| The imagined view is the predicted tokens read around the predicted pose | holds | holds | holds, pose fixed | holds | general; placement is the adapter's rule (CHARTER, "perception supplies where") |
| One action is one step of the world, and a step's change is local | several frames an action | holds | holds | several frames an action | adapter (DINO-WM skips 5 frames) |
| The map is a 25 × 25 grid read by convolutions | no | holds | holds | no | environment-specific, declared in card 202.1; attention over `(p, z, t)` tokens replaces it |
| Tokens of one position can be compared across steps | holds by day | holds by day; they change with the light | holds | holds under steady light | adapter's limit, measured in check 2 |
| Experience holds each action in varied states, failures included | own play | 15% random actions in the recordings | own play | own play | declared (C3); counted in check 1 |

## 3. Dependencies

- Card 181's encoder and card 201's bank; card 202's state and map-shaped read (told the answer, 97.9% from memory, card 202.1).
- Card 202.2: "this token is beside the agent" read from tokens at a cosine of 0.995 agrees with the simulator on 25,047 of 25,047 held-out steps; its rows and its 0.69 are the comparison.
- DINO-WM (`dino-wm`, LITERATURE.md): next tokens of a frozen encoder, one step, teacher-forced.

## 4. Data check

Seed 0, before the gate. Known already from the recordings (468,971 steps, 824 worlds): 217,551 moves of which 5.8% are blocked; `do` 46,752 times; each `place` and `make` action 2,382 to 3,841 times; 39% of steps are dark; a non-move action never shifts the agent.

1. **Are the changes there?** For each slice, the count in training and in the 51,973 held-out steps, by day and in the dark: blocked moves by what blocks them; `do`, each `place`, each `make` and `sleep`, split by whether the faced position or a body slot changed. A slice with fewer than 300 changes in training or 30 held out is reported as unsupported and carries no bar.
2. **Can a change be read from tokens?** Where the simulator says a position or a slot changed, the share whose token moved beyond the match tolerance (cosine 0.995; body 0.01), and where it says nothing changed, the share whose token stayed within it; by day and in the dark. **Declared before the run:** if more than 5% of unchanged positions fail to match in the dark, the dark slices are reported with no bar, and the encoder's reading of the dark is the next card before any night test.
3. **Is the pose's change in every cache?** Card 202's own play did not store the pose. Its shift is recovered from how the bank's entries move between two steps; on the recordings the recovered shift must equal the stored one on every step.

**Result (`runs/208/datacheck_s0.json`).**

1. **Yes, by day; every slice is supported.** Daylight counts, training and held out: blocked moves 10,401 and 1,144 (trees, cows, stone, zombies and water, in that order); `do` with an effect 28,481 and 3,122 (of 38,799 and 4,322); `place` 3,600 and 393 (of 9,876 and 1,108); `make` 2,002 and 233 (of 15,027 and 1,670). In the dark `make` with an effect has 24 held-out steps and is unsupported.
2. **By day, yes. In the dark, no.** Daylight: an unchanged position's token matches itself on 99.2% of steps when the agent stands still and on 99.999% when it moves, and a changed position's token differs on 100%. Dark: an unchanged position matches itself on 9 to 13% of steps standing still and 16% moving (the renderer adds noise and a vignette at night). Body tokens: 100% both ways, day and dark. **So, as declared, the dark slices carry no bar, and the encoder's reading of the dark is the next card before any night test.**
3. **Yes.** The shift recovered from the bank equals the stored one on 468,147 of 468,147 steps.

## 5. Feasibility gate

Seed 0; each fit under 10 minutes; training on the recordings, scoring on the held-out worlds. The measures are section 6's.

- **Upper bound, told the labels:** the same network and inputs, predicting the simulator's next kind at every position, the next count in every slot and the shift. It must meet every bar of section 6 by day. That shows the state holds what each slice needs.
- **The measure's ceiling:** the true next tokens, read by the same measure (100% for arrival in card 202.2).
- **Trivial baselines:** nothing changes and the agent stays; every move goes through and nothing else changes; the same network with the action withheld (LESSONS: "a baseline given every input except the cue under test"). Each must miss every bar.
- **Go:** both hold. **If the label-told fit misses a bar,** the card stops: the state or the read lacks what that slice needs, and the slice names it.

## 6. Success criteria and prediction

Three seeds (card 181's three encoders), one fit each from the recordings; held-out worlds. Bars are for daylight steps and for the mean of the seeds, every seed within 5 points. Each measure is also given for dark steps, where it may be at most 10 points lower (unless check 2 removes the dark bar).

1. **Arrival (P6, P21).** On steps with a tree, stone, water or table token exactly two cells away (card 202.2's rows, 7,647 by day): for the move taken, the imagined state shows that token beside the agent or not, AUROC at least 0.95 (card 202.2: 0.69; nothing-changes: 0.50). And of the four moves, the one whose imagined state shows the token beside the agent truly brings it nearer on at least 90% of steps (chance about 46%; card 202.2's best 56%).
2. **Pose (P6).** Of held-out moves, at least 95% of blocked ones are predicted as no shift and at least 99% of free ones as the shift (always-moves: 0% and 100%; series 105 misplaced 15 to 24% of blocked moves).
3. **Interactions (P6, C6).** On `do`, `place` and `make` steps: where the faced position or a body slot changed, the predicted token matches the true next token on at least 80% (nothing-changes: 0%); where nothing changed, a change is predicted on at most 2%. With the action withheld the first figure must be at least 20 points lower.

**Reported, no bar:** `sleep`; the world's own changes (a creature's step, a body slot's drift); positions that enter the view, known from the bank and never seen, apart; blocked moves by what blocks; the same measures on card 202's own play (seed 0), which holds states the script does not visit; the share of all predicted tokens that match the observed ones, since the next card reads imagined states (LESSONS: "query a network only in the form it was trained on"); milliseconds a step.

**Prediction.** Arrival and pose pass by day: the shift of the map is local, the faced position is in view, and every step teaches it (AUROC 0.97 or more; blocked 92 to 98%, the misses where a creature steps into the way in the same step). Interactions are the likely miss, 60 to 85%: whether a `make` works depends on counts in the body tokens and on a table nearby, and failed tries are few. The dark figures are open; check 2 decides whether they carry a bar.

**Budget.** The data check, two gate fits and three main fits, each run under 10 minutes; about an hour in all.

**What follows if it is kept (not this card).** The closeness becomes a property of states, learned by card 202.2's propagation, and an action is scored by the closeness of the state this model says it leads to. Its gate is card 202.1's measure. The user's message asks that the goal be matched against the bank's tokens before the bank is read; that goes in as an arm against the present read, which, told the answer, scored 97.9% from memory.

## 7. Result

**No-go at the gate, on two points of its own wording.** The main run (three seeds of the token model) was not made. Seed 0, daylight, held-out worlds (`runs/208/`):

| Predictor | Arrival AUROC | Chosen move brings nearer | Blocked moves seen | Free moves right | Changed targets matched | Change predicted where none |
|---|---|---|---|---|---|---|
| Nothing changes | 0.51 | 41.9% | 100% | 0% | 0% | 0.4% |
| Every move goes through | **0.97** | **100%** | 0% | 100% | 0% | 0.4% |
| Action withheld (tokens) | 0.75 | 41.9% | 92.2% | 58.1% | 59.3% | 99.8% |
| True next tokens (the measure's ceiling) | 1.00 | | 100% | 100% | 100% | 0.5% |
| **Told the labels (upper bound)** | 1.00 | 97.9% | 99.4% | 99.99% | 98.3% | **93.4%** |
| Bar | 0.95 | 90% | 95% | 99% | 80% | 2% |

Rows: 7,647 arrival steps (chance for the chosen move 41.8%, not the 46% the card wrote), 902 blocked and 15,232 free moves, 4,763 changed targets, 2,030 steps where nothing changed.

1. **The upper bound misses one bar.** Told the labels, the network predicts a change on 93% of the steps where nothing changed. It is not that the state lacks something: on those steps it predicts each vital slot falling on 38 to 53% and the faced position changing on 32%. The cause is the training rule this card declared, "targets that changed and targets that did not are averaged apart". Weighting changes up makes the network forecast a change whenever one is possible, and a vital's tick or a cow's step is possible at every step. LESSONS already says it: "a loss must neither drop rare certain changes nor forecast random ones".
2. **A trivial baseline passes criterion 1.** "Every move goes through" scores 0.97 and 100% on arrival, because a move is blocked on few of those rows. The arrival bar has to stand above that baseline, not above 0.95.
3. **What the gate does show.** With labels, arrival (1.00, 97.9%), pose (99.4% of blocked moves, 99.99% of free ones) and the content of real changes (98.3%) are all learnable from this state in 400 seconds. Card 202.2's 0.69 for the same arrival rows was the objective's doing.

### As built

- A position's next token is its last-seen token plus a learned change (a declared default: nothing changes), in the frame of the current pose.
- A predicted body token is read as the count whose stored token it is nearest to; the 0.01 tolerance is between two observed tokens.
- An interaction's effect is a change of the faced position's material, of an item count, or a rise of food or drink. Falling vitals are the world's own.
- Another job held 7 GB of the GPU; fits ran at a batch of 256.

**Diagnostics started after the gate, not yet read** (seed 0, `runs/208/t_tok_plain_s0.json`, `t_lab_plain_s0.json`, `t_tok_s0.json`): the token model and the label-told fit with every target weighted alike, and the token model as drafted. They place the fault; they do not re-run the gate. (2026-12-04: none of the three finished; only a partial log of the first exists. [Card 208.1](../208.1-one-step-effect-plain-likelihood/card.md) ran these fits.)

## 8. Decision

**Revise.** The part is right and the state carries it; the training rule and one bar are wrong. The revision ([card 208.1](../208.1-one-step-effect-plain-likelihood/card.md)): every target weighted alike, so the fit is a plain likelihood; the arrival bar set above "every move goes through" (0.97), which makes it a test of blocked moves on those rows; everything else as here. The dark slices stay without a bar until the encoder's reading of the dark is repaired (data check 2).
