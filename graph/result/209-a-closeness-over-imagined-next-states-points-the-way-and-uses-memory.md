---
id: result/209-a-closeness-over-imagined-next-states-points-the-way-and-uses-memory
type: result
title: choosing the action whose imagined next state is closest to a token goal reaches 83.7% of seen tree and water tokens in live Crafter on three seeds (bar 85%; cloned policy 56%, random moves 26%), and 77.0% with the target's kind out of view against 38.8% with memory cleared
card: '209'
model: model/cr5
env: environment/crafter
measure: share of live trials in which a tree or water token seen 4 to 12 cells away is beside the agent within three times the shortest path plus 10 steps, 300 trials on 50 test worlds a seed, mean of three seeds; against the bar
value: 0.837
against: 0.85
n: 900
outcome: fail
lost_points: 0
links:
- rel: tested
  to: principle/closeness-of-an-imagined-next-state
- rel: tested
  to: principle/closeness-by-propagation-over-token-goals
- rel: tested
  to: principle/one-step-effect-of-an-action-on-tokens
- rel: instance
  to: problem/open-loop-skills
  weight: 1.0
  weight_basis: estimated
---
Two of three criteria miss narrowly and one passes on every seed. A seen token is reached in 83.7% of trials (seeds 81.7, 81.7, 87.7; bar 85%) by the shortest path (median ratio 1.0); the named kind of two is reached first in 76.9% (bar 80%; the other kind first in 5 to 7%); with the kind out of view 77.0% are reached (bar 70%) and 38.8% with the bank cleared (a drop of 38 points; bar 20). Offline the preferred move brings a token in view nearer on 96.4 to 97.5% of held-out steps (card 202.2's best 56.9%; the one-step model alone 61.8%) and a token only in the bank on 63.6 to 67.0% (chance 44%), the first use of memory in the series. The goal must be matched against the imagined map before the read: joined after it, the fit scores 65.6% and 47.1%. The misses are stalls: in 82 to 90% of timed-out trials the agent moves on under a quarter of its steps and repeats `place table` (about half the steps) or `sleep`, and on 81% of those steps the one-step model imagines a changed map where doing nothing would not. Moves blocked where the model said free are the lesser cause; with only the four moves to choose from (a diagnosis) 85.2% are reached against 78.9% on validation worlds. Decision: revise; the closeness is kept as built and the one-step model is to be trained on the agent's own transitions ([card 209](../../experiments/209-closeness-over-imagined-next-states/card.md)).
