---
id: "202.2"
title: closeness by propagation — a goal's nearness learned one step at a time, then chosen by
rung: 7
serves: [P12, P9, P2, P10, C1, C2, C4, P17]
status: done
verdict: fail (no-go at gate)
arch_version: cr5
date: 2026-12-03
---

# 202.2: closeness by propagation

Roadmap step 3 (skills in System 1), rung 7. The repair [card 202.1](../202.1-system1-chooses-by-closeness/card.md) decided, drafted on the user's go-ahead of 2026-12-03 and approved by the user the same day ("go for it").

**What card 202.1 left.** System 1 was to pick the action its learned closeness prefers. The closeness could not rank two moves: its preferred move brought a seen token nearer on 46% of held-out steps, which is chance. The same network and inputs, told the answer, scored 99.6% with the token in view and 97.9% from memory (55% with memory cleared). So the state and the map-shaped read of the bank are sound, and rule 2 places the failure in one component: the closeness's objective. A contrastive closeness learns which goals followed under the recorded play; two moves from one state differ in that by less than a step of discount, and across states it tracks what the script was after.

## 1. Question

If the closeness of an action to a goal is learned by propagation (1 when the goal is observed in the next state, otherwise a discounted share of the best closeness from there), does it point the way to a seen token, and does System 1 choosing by it reach that token and go to the goal it is told? Rung 7, Roadmap step 3; serves P12 (a learned sense of closeness that "trains its skills and gives the cost by which alternatives are compared"), P9, P2 and P10, C4, C1, C2 and P17.

## 2. What changes

One component: **the objective that trains the closeness.** The state, the map-shaped read, the goal space, the support head, the acting rule, the trials and the own-play collector are card 202.1's.

```
before (cards 202, 202.1)
  closeness  d(phi(h, a), psi(g)), contrastive: among many state-action pairs, pick the one a goal followed.
             It measures what the recorded play went on to do.

after (card 202.2)
  closeness  c(h, a, g) = exp(-d(phi(h, a), psi(g))), between 0 and 1, the same network and distance head.
  target     c*(h, a, g) = 1                                      if g holds in the next state h'
                         = gamma * max over a' of c(h', a', g)    otherwise          (0 if the episode ended)
             The max runs over the actions the support head gives 2% or more in h' (actions the data shows there),
             and h' is read by a slowly following copy of the network. Fitted by cross-entropy between c and c*.
  g holds    read from tokens, no label: a world goal (token z at an offset) holds when the token observed at that
             offset matches z; a body goal when its slot shows the goal's token; "ended" when the episode ended.
  goals      for each recorded step: a goal that held one step later (20%), one that held later in the same
             episode (50%, hindsight), one taken from another episode (30%). A token goal from another world is
             the same goal here, so paths join across episodes.
  gamma      0.95 (arm 1) and 0.98 as in cards 202 and 203 (arm 2). At 0.95 a move toward and a move away differ
             by 10%, and a goal 12 steps off is still 0.54.
```

- **Why this, and why the current form cannot get there** (rule 0). What can be reached is a property of the world's steps, so it is learned from single steps and carried backward (goal-conditioned temporal-difference learning with hindsight goals, HER; the user's form of 2026-10-05, "only the next step and whether it brings the agent closer"; card 067 did this by hand over a believed map). The contrastive form has no term that compares an action with another action from the same state.
- **Graded, not counted** (CHARTER, the user 2026-10-31). The closeness is a number between 0 and 1 that falls off with what lies between the agent and the goal; no step count is stored or read out. A condition given by several example tokens is as close as the nearest of them.
- **The brain's counterpart.** Hippocampal place cells as a predictive map: each cell's firing reflects the discounted places that follow, learned from one transition at a time (Stachenfeld, Botvinick and Gershman 2017), with dopamine carrying the one-step error.
- **Within one condition only.** LESSONS: "flat TD cannot separate multi-event chains" (cards 163, 164). This closeness is to a single token goal; chains of conditions stay with System 2 (card 204).

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| A goal's holding is read by matching the observed token at the goal's offset to the goal's token | holds, with a tolerance on the offset | holds | holds | holds, with a tolerance | general; the tolerances are the adapter's |
| The best next closeness is a maximum over a fixed list of actions | holds | holds | holds | continuous | adapter; an actor replaces the maximum |
| Experience holds actions other than the best one | own play | 8% random actions, own play | own play | own play, noisy demonstrations | declared (C3); measured in the data check |
| The bank read as a 25 × 25 grid through convolutions | no | holds | holds | no | environment-specific, declared in card 202.1; unchanged here |

## 3. Dependencies

- Card 202.1: the state and read (told the answer, 97.9% from memory); the offline measure with its bounds; the live trials with theirs (script 100%, random moves 22%); the data check (tokens name their kind across worlds, 20,000 of 20,000).
- Card 181's encoder, card 201's bank, card 202's live harness.
- HER (`1707_01495`); a maximum restricted to actions the data supports (Fujimoto et al. 2019, discrete BCQ); the predictive map (Stachenfeld et al. 2017): LITERATURE.md.

## 4. Data check

Seed 0, before the gate.

1. **Can "holds" be read from tokens?** Cosine between a world token and its nearest stored token of the same true kind and of every other kind: a threshold must separate them on at least 99.5% of 20,000 held-out tokens. Likewise the body tokens of one slot at different counts.
2. **How often does a goal hold?** Under the sampling above, the share of (step, goal) pairs whose target is 1, by kind of goal; and for the four test kinds, how many recorded steps end beside the token. Below 1,000 a kind, that kind is reported as unsupported.
3. **Are both kinds of move in the data?** On steps with a test-kind token 2 to 12 cells away, the share of taken moves that bring it nearer and that do not, in the recordings and in card 202's own play. Propagation cannot rank a move that was never taken near a token.

**Result (`runs/202.2/datacheck_s0.json`).**

1. **Yes, by day.** At a cosine of 0.995 a held-out daylight token matches a stored token of its own kind 99.98% of the time and one of another kind 0.0% (12,108 tokens). In the dark only 30% match their own kind: the encoder's tokens change with the light, so a goal token taken by day is rarely "observed" at night. Declared limit, the adapter's. Body tokens of one slot are at least 0.02 apart; the match tolerance is 0.01.
2. **Too often, and for the wrong goals.** Drawn as section 2 says, 43% of world goals and 74% of body goals already hold in the next state (grass beside the agent; a slot that does not change). Arrivals beside a test kind in the recordings: tree 21,370, stone 14,951, table 8,858, water 8,049. *Changed before training:* each step draws four candidate goals and keeps one, rarer tokens more often (as own play's draw in card 202.1).
3. **Yes.** Moves with a test-kind token 2 to 12 cells away: 515,625 in the recordings, 47% bringing it nearer; 441,260 in card 202's own play, 46%.

## 5. Feasibility gate

Seed 0; each fit under 10 minutes. Data: the recordings and card 202's own play, as in card 202.1.

**Offline: card 202.1's measure, unchanged**, on the same 34,936 and 27,538 held-out steps: the share where the preferred move brings the remembered token nearer, and the rank correlation of the closeness with the distance in cells.

- **Bounds, reused from card 202.1, not refitted:** told the answer 99.6% in view and 97.9% from the bank; chance 46.0% and 44.3%; the contrastive closeness 46.1% and 45.6%.
- **Go, for the stronger arm:** at least 75% in view and 65% from the bank alone, and rank correlation at least 0.5 (card 202.1's bars).
- **Reported:** the same with the bank cleared; how often the closeness exceeds what the distance in cells allows (gamma to the power of that distance less one), as a check on over-estimates.

**Live: card 202.1's trials**, 150 on validation worlds. **Go:** at least 60%, and 20 points above random moves (22%) and above card 202's cloned policy given the same goal (measured here). The acting temperature is chosen here, on validation worlds only.

**If the offline gate fails in both arms,** the card stops; what is then in doubt is whether single steps of this data can carry reachability at all, and check 3 says which.

## 6. Success criteria and prediction

Card 202.1's, unchanged; they were never measured. Three seeds, each from the recordings alone and then two rounds of its own play (300 worlds a round); 50 fresh test worlds, 150 trials a measure.

1. **A seen token is reached (P9, P12).** Mean success at least 85%, every seed at least 75%; median path at most 1.5 times the shortest.
2. **The goal decides (C4, P12).** With two seen tokens of different kinds 4 to 12 cells away, the named kind is reached first in at least 80% of trials.
3. **Memory is used (P2, P10).** With the target's kind out of view, success at least 70%, and at least 20 points lower with the bank cleared at every step.

Reported without a bar: each measure after 0, 1 and 2 rounds of own play; a body token as the goal (a wood pickaxe by step 150; 70% with no goal in card 202); alive at step 300 with no goal, acting away from "ended"; ms a step.

**Prediction.** Offline, 85 to 95% in view at gamma 0.95, and 65 to 80% from the bank alone; gamma 0.98 behind it. I am less sure than these numbers look: the last two predictions in this series were wrong, and bootstrapped targets on recorded data are known to over-estimate. If check 3 finds few moves away from a token, the in-view figure will hold up and the far figure will not. Live, 65 to 85% before own play. Night survival should not move: it needs the chain.

**Budget.** Data check 3 minutes. Gate: two fits of 7 minutes and three live checks, about 20 minutes. Main run as card 202.1: about 25 minutes a seed, 75 in all. No run reaches 10 minutes; all capped (20 GB RAM and 11 GB GPU at most so far).

## 7. Result

**No-go at the offline gate in both arms.** The card stops here, as section 5 said. No policy was run and criteria 1 to 3 remain unmeasured.

Share of held-out steps where the preferred move brings the remembered token nearer (seed 0; each fit 400 seconds unless said; `runs/202.2/cl_td_*_s0.json`):

| Fit | Token in view | Only in the bank | Rank correlation with distance (in view) |
|---|---|---|---|
| Chance | 46.0% | 44.3% | |
| Told the answer (card 202.1) | 99.6% | 97.9% | 0.48 |
| Contrastive closeness (card 202.1) | 46.1% | 45.6% | 0.11 |
| **Arm 1:** propagation, gamma 0.95 | 46.9% | 43.7% | 0.14 |
| **Arm 2:** propagation, gamma 0.98 | 47.0% | 43.7% | 0.09 |
| **Bar** | 75% | 65% | 0.5 |
| *After the gate, to place the fault:* | | | |
| D1: gamma 0.9, goals that already hold not drawn | 52.7% | 45.8% | 0.31 |
| D2: D1 with a free network in place of the distance head | 51.6% | 41.8% | 0.25 |
| D3: D1 trained twice as long (800 seconds) | 56.9% | 43.0% | 0.41 |

### As built

- Goals are drawn toward rarer tokens (data check 2). The closeness starts far from every goal (c about 0.05), so that nearness spreads outward from where goals hold; the following copy of the network moves 2% a step.
- "Holds" for a world goal is a cosine above 0.995 (data check 1). Read this way it agrees with the simulator's "that kind is beside the agent" on 25,047 of 25,047 held-out steps.
- The over-estimate check uses gamma to the power of the distance less two, not less one as section 5 wrote: a token two cells off is beside the agent after one move.
- The three fits after the gate are diagnostics. They change the sampling, the discount, the head or the time; they do not re-run the gate.

### What the runs show

1. **Propagation learns the fall-off with distance and almost nothing about the action.** With the token in view, D3's closeness averages 0.83 at 2 cells and 0.75 at 4 (rank correlation with distance 0.41, the contrastive form 0.11). Across the four moves of one state it differs by 0.045, where the targets differ by about 0.2.
2. **The one-step case is the part not learned.** At two cells, one move puts the token beside the agent and the target is 1. The closeness of the move taken tells whether it did at AUROC 0.60 (arm 1), 0.66 (D1) and 0.69 (D3). Everything further out is built on that step.
3. **It is not the head, the read, the reading of "holds" or the alignment of actions.** D2's free head scores as D1. The read, told the answer, scores 99.6%. "Holds" matches the truth exactly. A recorded action is the one that leads to the next frame (the agent turns that way 100% of the time and moves 94%).
4. **It is the amount of signal.** A recorded step shows one action's outcome for the one goal drawn, and only a small share of the goals drawn are a rare token arriving beside the agent. Told the answer, the network had four labels on every sample. Doubling the time gave 4 points in view (52.7% to 56.9%); the bar is 18 further.
5. **Memory gives nothing yet.** With the token only in the bank every fit is at chance (42 to 46%), and clearing the bank changes nothing.

**The prediction was wrong** (85 to 95% in view). I flagged over-estimates as the risk; the fault was elsewhere, in how little one outcome per step teaches about what an action does.

## 8. Decision

**Revise.** Propagation is the right kind of closeness (it orders states by distance, which the contrastive form did not), and it is kept as the objective. What it cannot do in this form is learn, inside a value and from one outcome a step, what an action does to the tokens around the agent. That is a part of its own in CHARTER and it has not been built on tokens: "System 1 … predicts every token's next state at every step, for every action" (Roadmap step 1; built on `visual-scene` in card 114, never in Crafter's token state). Rule 7 makes it the next card: a dependency that is neither built nor established comes first.

Proposed, for the user to decide (no card drafted):

1. **Roadmap step 1 on tokens: the one-step effect of an action** (recommended). From the state and an action, predict the token at every offset of the next view and every body slot. Every recorded step then gives 80 targets, not one, and no goal is needed to train it. Its test is the step that failed here: after this action, is token z beside the agent (AUROC 0.69 now), with blocked moves, `do` and the world's own changes scored apart.
2. **Then the closeness as a property of states**, by the same propagation, with an action scored by the closeness of the state the model says it leads to. One imagined effect, not a rollout (GOAL P21: "one imagined effect at a time"; LITERATURE's QRL entry: "actions scored by d(T(z, a), g)"). The gate is again card 202.1's measure.

Not recommended: more training of this form. At 4 points per 400 seconds in view, and nothing from memory, the bars are hours away if they are reachable at all.
