---
id: result/178-true-edges-end-the-detours-not-the-put-away-gap
type: result
title: with the true edges set by hand the model-driven search stops its needless touches, and put-away stays 19 points under og5
card: '178'
model: model/og5
env: environment/ogbench-visual-scene
measure: locked put-away problems solved (%), 100 fresh self-made problems identical for every agent, effects from the scene model with hand-set edges (an upper bound, not the method)
value: 65.0
against: 84.0
n: 100
outcome: fail
lost_points: 19.0
links:
- rel: tested
  to: principle/plan-backward-over-conditions
- rel: instance
  to: problem/relations-between-variables
  weight: 1.0
  weight_basis: counted
---
Card 171's needless touches were planned detours: the model's prediction for a drawer touch moved with the window or its lock (a quarter of recorded drawer pulls), and the search flipped that part to make a chain reach the goal. With the wrong edges closed, needless touches fall from 16.3% to 4.6% of touches (og5 2.8%), all but one of the rest being misreadings, and mixed problems rise to 91% (og5 86%, card 171 79%). Put-away does not move (65% against card 171's 63%): 24 of 35 failures are now give-ups ([card 178](../../experiments/178-edges-between-slots-kept-by-exclusion/card.md)).
