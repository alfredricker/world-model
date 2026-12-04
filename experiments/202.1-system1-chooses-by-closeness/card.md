---
id: "202.1"
title: system 1 chooses by its learned closeness — reaching a seen token and a named goal, with no demonstrator's moves
rung: 7
serves: [P9, P12, P2, P10, C1, C2, C4, P17]
status: done
verdict: fail (no-go at gate)
arch_version: cr5
date: 2026-12-03
---

# 202.1: System 1 chooses by its learned closeness

Roadmap step 3 (skills in System 1), rung 7. The revision [card 202](../202-hindsight-system1-policy/card.md) decided, drafted on the user's go-ahead of 2026-12-03 and approved by the user the same day ("go for it").

**What card 202 left.** A network that copies a map-reading script's actions predicts 87% of them and is alive at step 300 in 32% of worlds (the script 76 to 92%). Every walk to a target loses a quarter to a half of the worlds, the goal token is ignored (a wood pickaxe in 66% of worlds with the goal, 70% without), and memory is not used. The script picks each move from a map the learner does not have, so several moves fit what the learner sees. Card 202's critic (the closeness) was trained beside the policy and never chose an action.

**Not a walking component** (the user, 2026-12-03). CHARTER's "One transition model … every action, moves included" and Roadmap step 3 ask for one goal-conditioned policy and one learned closeness. Here a walk is that policy given a world token as its goal; it has no part, loss, mode or data of its own.

## 1. Question

If System 1 picks the action its learned closeness prefers for the goal it is given, in place of copying a demonstrator's action, does one network reach a token it has seen (in view or only in memory) and go to the goal it is told, from new starts in unmodified Crafter? Rung 7, Roadmap step 3; serves P9 and P12 (a learned sense of closeness that "trains its skills"), P2 and P10 (the target may be out of view), C4, C1, C2 and P17.

## 2. What changes

One component: **how System 1 chooses an action.** The state, the encoder, the token bank, the bank read as a map (card 202, `--read conv`) and the contrastive loss are card 202's.

```
before (card 202)
  policy    pi(a | h, g): cross-entropy to the script's action. The goal could be ignored at no cost, and was.
  critic    d(phi(h, a), psi(g)), contrastive, trained beside the policy; used only as an optional bonus (no effect)
  data      the script's recordings, then the script's answers on the policy's own states

after (card 202.1)
  closeness d(phi(h, a), psi(g)): how far action a in state h leaves the agent from goal g. A goal is one token, as
            before: a body token, a world token at an offset from the agent, or "ended".
            Arm A: card 202's contrastive loss alone (which state-action pairs a goal followed).
            Arm B: A plus TMD's consistency term (its equation 14): an action is as close to a goal as the state it
            leads to, one step further. This is closeness by propagation (the user, 2026-10-05).
  acting    a ~ softmax( -d(phi(h, a), psi(g)) / tau ) over the actions the data shows in like states (the no-goal
            head gives them 2% or more: TMD's behaviour regulariser, for discrete actions). No action is copied.
            A condition given by several example tokens is the nearest of them (CHARTER: closeness to the set).
  data      recordings as first experience (the script's and its 15% random actions, as actions that were taken,
            not as answers); then rounds of the agent's own play toward goals it draws from its own bank.
            Every state reached is a goal reached (hindsight), so nothing depends on a map.
```

- **Own play's goals (data policy, declared C3).** The agent draws an entry of its bank 3 to 15 cells away, rarer tokens more often (by how common the token is in its own bank; no labels), or with probability 0.3 a body token it has seen. It keeps the goal until the token is observed at the goal's offset, or 40 steps pass.
- **Why the current approach cannot get there** (rule 0). Copying needs the demonstrator's reason for each move, which is on its map. Closeness needs only what followed what in the agent's own experience.
- **The brain's counterpart** (the user, 2026-10-31). Hippocampal goal-vector and place cells give a graded sense of how near a remembered goal is; at a choice point an animal samples the options in turn before committing (vicarious trial and error) and takes the one that brings the goal nearer.
- **Not in this card.** Chains of conditions (the night needs a pickaxe, stone and a closed cell: card 204) and choosing what is worth practising (card 207). Night survival is reported here without a bar.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| The adapter gives tokens with positions from the pose | holds | holds | holds | holds | declared in adapter |
| A goal is a token at an offset from the agent, given by example | holds | holds | holds (no body: offset from the cursor or none) | holds | general; the task supplies the example (C1) |
| A fixed list of discrete actions, each scored in turn | holds | holds | holds | continuous | adapter; TMD's actor (its equation 15) replaces the softmax |
| The bank read as a map: a 25 × 25 grid of whole-number positions through convolutions | no | holds | holds | no | **environment-specific, declared.** The general form is attention over entries by relative position, which a convolution is on a grid; card 202's sum over entries was general and did not carry layout. A later card replaces it before Craftium |
| The first experience is recorded play | human play exists | the script | replays | demonstrations | declared (C3); own play replaces it round by round, measured |

## 3. Dependencies

- Card 181's encoder and card 201's bank (passed their own measures). Card 202's live harness, bounds and map-shaped read (kept there on one result: the wood pickaxe from 18–30% of worlds to 70%).
- **The closeness is not yet shown to read layout.** Card 203's reached 0.25 rank correlation with steps to a goal, with the bank summed. Rule 7 makes that this card's gate, before any policy is run.
- TMD (`2509_20478`), hindsight goals (`1707_01495`): LITERATURE.md.

## 4. Data check

Seed 0, before the gate; the evaluator's labels choose and score test cases only.

1. **Do the data hold moves other than the shortest path's?** Share of steps in the recordings where the action was a random one, and in card 202's own play (334,000 steps, `dag1`–`dag5`) where it differed from the script's answer (26 to 62% by round). A closeness cannot rank actions it never saw taken.
2. **Positives.** How often a tree, stone, water or table token 4 to 12 cells away is beside the agent within 50 steps, in view at the start and out of view.
3. **Does a token name its kind across worlds?** Share of world tokens whose nearest stored token from another world has the same true kind. Below 95% the goal examples become several tokens for a kind.
4. **Test cases.** Held-out steps with such a token 2 to 12 cells away, in view and only in the bank; at least 2,000 of each.

**Result (`runs/202.1/datacheck_s0.json`): every check passed.**

1. A random action on 8.2% of the recordings' steps; card 202's own play differs from the script's answer on 26 to 62% of steps by round.
2. A tree, stone, water or table token 4 to 12 cells away is beside the agent within 50 steps on 54 to 73% of such steps (65,000 to 97,000 positives a kind); from the bank alone 50 to 70%.
3. A world token's nearest stored token from another world has the same true kind for 20,000 of 20,000 held-out tokens.
4. Test cases: 34,936 with the token in view and 27,538 with it only in the bank.

## 5. Feasibility gate

Seed 0; each fit 7 minutes, each live check about 1 minute. Data: recordings and card 202's own play.

**Offline: does the closeness point the way?** On the held-out steps of check 4, the goal is the remembered token beside the agent. Measure: share of steps where the move the closeness prefers lowers the distance in cells to that token; and the rank correlation of the closeness with that distance.

- **Upper bound:** the same network and inputs with a head told which moves lower the distance (labels), to show the read holds it. **Baselines:** chance (the share of the four moves that lower it, about 40%); the closeness with the bank summed (card 203's read); the bank cleared.
- **Go, for the stronger of arms A and B:** a lowering move preferred on at least 75% of steps with the token in view and 65% with it only in the bank, and rank correlation at least 0.5.

**Live: 50 validation worlds, 150 trials.** The script plays 20 to 140 steps; the evaluator picks a seen tree, stone, water or table token 4 to 12 cells away and gives it as the goal; a trial succeeds when a token of that kind is beside the agent within three times the shortest path on the true map plus 10 steps.

- **Upper bound:** the script walking there (100% by construction; measured). **Baselines:** random moves; card 202's `pol_full_c1_s0` given the same goal.
- **Go:** at least 60% of trials, and 20 points above both baselines. tau is chosen here, on validation worlds only.

**If the offline gate fails in both arms,** the card stops there and the closeness is the component to repair (rule 2).

## 6. Success criteria and prediction

Three seeds (encoder and network), each from the recordings alone and then two rounds of its own play (300 worlds a round); 50 fresh test worlds, 150 trials a measure.

1. **A seen token is reached (P9, P12).** Mean success at least 85%, every seed at least 75%; median path at most 1.5 times the shortest. Four such walks in a row then succeed 52% of the time, where card 202's chain kept 24%.
2. **The goal decides (C4, P12).** With two seen tokens of different kinds 4 to 12 cells away, the named kind is reached before the other in at least 80% of trials (50% is a policy that ignores the goal, as card 202's did).
3. **Memory is used (P2, P10).** With the target out of view, success is at least 70%, and at least 20 points lower with the bank cleared at every step.

Reported without a bar: each measure after 0, 1 and 2 rounds of own play, and with the recordings removed from the last fit; a body token as the goal (a wood pickaxe by step 150, against 70% with no goal); alive at step 300 with no goal, acting away from "ended" (card 202: 32% of 50, 21% of 100); ms a step.

**Prediction.** Offline, 80 to 90% with the token in view and 60 to 70% from the bank alone; arm B ahead of A, since A's closeness is to what the data's policy did next. Live, 70 to 85% before own play and a few points more after it. Criterion 3 is the one most likely to fail: nothing so far has made this network use its bank. I do not expect the night to move: it needs the chain, which is card 204's.

**Budget.** Gate: three fits and two live checks, about 25 minutes in all. Main run: per seed three fits, two collections of 4 minutes and the tests, about 25 minutes; 75 minutes for three seeds. No single run reaches 10 minutes; all capped (20 GB RAM, 11 GB GPU at most in card 202).

## 7. Result

**No-go at the offline gate: the learned closeness does not point the way, in either arm.** The card stops here, as section 5 said it would. No policy was run and criteria 1 to 3 were not measured.

Share of held-out steps where the move the closeness prefers brings the remembered token nearer (seed 0; `runs/202.1/cl_*_g_s0.json`):

| Fit | Token in view (34,936 steps) | Only in the bank (27,538) | Same, bank cleared | Rank correlation with the distance in cells |
|---|---|---|---|---|
| Chance (the share of the four moves that bring it nearer) | 46.0% | 44.3% | | |
| **Upper bound:** the same network told the answer from labels | 99.6% | 97.9% | 55.2% | 0.48, 0.52 |
| **Arm A:** contrastive closeness, bank read as a map | 46.1% | 45.6% | 45.8% | 0.11, 0.08 |
| **Arm B:** A plus the consistency term | 46.2% | 43.9% | 44.0% | 0.09, 0.07 |
| Baseline: arm A with the bank summed | 45.9% | 44.1% | 44.0% | 0.08, 0.06 |
| **Bar** | 75% | 65% | | 0.5 |

Live bounds, for the card that follows (150 trials, validation worlds, `trial_*_val.json`): the script walking to the target 100%, at the shortest path; random moves 22% (41% with the target in view, 8% with its kind out of view).

### As built

- Fits ran 400 seconds, not 420, to keep each run under 10 minutes with the larger data (20 GB RAM, 11 GB GPU). Four fits, not three: the summed-read baseline is its own fit.
- **Arm B is not TMD's term as published.** TMD embeds the next state with the goal encoder, which works because its goals are states. Here a goal is one token, so the next state has no goal embedding. Arm B instead trains the closeness of a state with no action by the same contrastive loss, and pulls each action's closeness to the next state's (weight 0.1, target not trained through). TMD's other term, which makes every action free to reach from its state, was left out: with no anchor it is satisfied by a constant.
- A goal's view cell is drawn nearer the agent more often in training (weight 1 over the squared distance in cells), so the four cells beside the agent are 43% of world goals.

### What the runs show

1. **The test is passable and the read is not the limit.** Told the answer, the same network and inputs choose a move that brings the token nearer on 99.6% of steps in view and 97.9% from memory, and fall to 55% with the bank cleared: the map-shaped read carries where a remembered token lies, and uses memory to do it.
2. **The contrastive closeness is at chance, with any read.** 46% against a chance of 46%; the bank read as a map, summed, or cleared makes no difference. So the failure is in the objective, not in the read card 203 was faulted for.
3. **Why.** The loss learns which goals followed a state and action under the play that was recorded. Two moves from one state differ in that by less than one step of discount (2% at gamma 0.98), far inside its noise; and across states it follows what the script was after, not how far the token is (rank correlation 0.1). Card 203 found the second half of this (0.25 with steps to a goal). Arm B's consistency only ties each action to the same behavioural closeness one step on, so it inherits the fault.

**The prediction was wrong.** I expected 80 to 90% in view and arm B ahead of A. I did name the risk (the closeness was unshown for layout) and put it in the gate, which is what kept a policy from being built on it.

## 8. Decision

**Revise.** Rule 2 now places the failure: the closeness's objective is the component to change, and only it. Kept: the state and the map-shaped read (shown here to carry layout from memory), the goal space of single tokens, the offline measure with its bounds (chance 46%, told 98 to 99.6%), the live trials with theirs (script 100%, random 22%), and the own-play collector (`play.py`, unrun).

Proposed, for the user to decide (no card drafted): **closeness by propagation.** The closeness of an action to a goal is 1 when the goal token is observed where the goal says in the next state, and otherwise gamma times the best closeness from that next state (goal-conditioned TD with hindsight goals: HER, in LITERATURE.md). Whether a goal holds is read from tokens, with no label. It is the user's own form of 2026-10-05 ("only the next step and whether it brings the agent closer"), it is still one closeness for every goal, and it learns what can be reached, not what the recorded play went on to do: a move that brings the token nearer and one that does not then differ by a factor of gamma squared with no noise from the rest of the episode. Its gate is this card's offline measure, unchanged.
