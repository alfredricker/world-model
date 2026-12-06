---
id: result/210-an-unlocated-goal-is-valued-as-if-six-steps-away
type: result
title: the closeness gives a goal the state does not locate 0.6, the worth of a token six steps away, where the recordings meet it at 0.01 to 0.19; hindsight kept only for what the state holds lowers it to 0.51 to 0.60 (bar 0.39)
card: '210'
model: model/cr5
env: environment/crafter
measure: the closeness of the best action for "a tree token beside me" on held-out daylight steps with no tree anywhere in the 25 x 25 map (seed 0, 695 steps), after the change; lower is better; against the gate's bar
value: 0.603
against: 0.39
n: 695
outcome: fail
lost_points: 0
links:
- rel: tested
  to: principle/closeness-by-propagation-over-token-goals
- rel: tested
  to: principle/closeness-of-an-imagined-next-state
- rel: instance
  to: problem/open-loop-skills
  weight: 1.0
  weight_basis: estimated
- rel: instance
  to: problem/prior-over-unseen-state
  weight: 1.0
  weight_basis: estimated
---
The card stopped at its offline gate on seed 0. Its data check explains why the closeness is flat from memory (cards 209 to 209.3): a goal with no token of its code anywhere in the map is valued 0.59 to 0.69, where the recordings meet such a goal at 0.01 to 0.12 and following the recording until one shows gives 0.12 to 0.19. A token six steps away is worth 0.59 by the discount, so a remembered token beyond that is worth less than knowing nothing; from the bank alone the value follows the path down to about 0.55 and stops, and live trials are reached at 94 to 97% at 3 to 5 steps and 14 to 24% at 10 to 20. One change was tested: a hindsight goal is kept only if the bank already holds that token where it is later met, so that no goal chosen by its outcome teaches how soon the unseen turns up. The unlocated value fell to 0.60 (tree) and 0.51 (water), bar 0.39, with the choice of move unchanged (96.9% in view, 71.0% from the bank alone). Two short fits after the miss place the rest: with the target's maximum replaced by the mean over what the data did next, the unlocated value is 0.27 and 0.20, and with an upper expectile 0.79 and 0.73. A never-met goal's value is only ever copied from the next state's times 0.9, and a maximum over 17 noisy imagined states (rated 8.5 to 11% above doing nothing) or an upper expectile lifts each copy enough to hold it up. The lean cannot be dropped: without it a token 4 cells away in view is worth 0.56 against 0.81. Decision: revise; next, the best action chosen by one closeness and valued by a second ([card 210](../../experiments/210-hindsight-only-for-what-the-state-holds/card.md)).
