---
id: result/178-exclusion-drops-the-lock-edges
type: result
title: edges between slots found by leaving a slot out drop the lock's edge, because the scene shows the lock on the slide itself
card: '178'
model: model/og5
env: environment/ogbench-visual-scene
measure: recorded drawer pulls (%) that the model blocks when the drawer's own lock is put in its other state, edges kept by exclusion on 80 held-out episodes
value: 0.0
against: 99.5
n: 1200
outcome: fail
lost_points: 0
links:
- rel: tested
  to: principle/effect-model-over-variables
- rel: instance
  to: problem/relations-between-variables
  weight: 1.0
  weight_basis: counted
---
The test kept one of three true edges (window from its lock, 3.3 standard errors; drawer from its lock 0.0; cube from drawer 0.1). The simulator paints a slide's handle red while locked, so a linear probe reads the drawer's lock from the drawer's own slot at 93.9% (from the lock's slot 95.8%), and a model with no edge into the drawer predicts held-out pulls at 91.0% (91.4% with the true edges). The search then cannot see that a press enables a pull: 30% of development put-away problems against og5's 83% ([card 178](../../experiments/178-edges-between-slots-kept-by-exclusion/card.md)).
