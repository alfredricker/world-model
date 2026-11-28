---
id: result/175-correlation-cost-from-the-first-step-flattens-the-state
type: result
title: a cost on correlation between coordinates, applied from the first step, leaves three of six coordinates and three of five variables with a factor
card: '175'
model: model/og5
env: environment/ogbench-visual-scene
measure: variables (of five) with a factor at the weight the gate's rule picked (0.1), seed 2, six coordinates, validation episodes
value: 3
against: 4
n: 1
outcome: fail
lost_points: 0
links:
- rel: tested
  to: principle/state-from-nearness-in-time
- rel: instance
  to: problem/object-discovery
  weight: 1.0
  weight_basis: counted
---
Without the cost the same seed gives four (no cube). At weight 0.3 two coordinates and two variables remain. Without the cost the coordinates grow together and separate later (their correlation cost is 21.6 at step 100 and 1.7 at step 4,000); the cost forbids the shared start and the others sit at zero from step 300. Removing the floor on a coordinate's deviation, or adding VICReg's variance term, did not cure it; switching the cost on at step 800 did, and in that probe the freed coordinate still did not go to the cube ([card 175](../../experiments/175-a-cost-on-correlated-coordinates/card.md)).
