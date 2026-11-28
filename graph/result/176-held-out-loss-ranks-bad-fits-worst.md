---
id: result/176-held-out-loss-ranks-bad-fits-worst
type: result
title: the held-out loss ranks every bad fit below every good fit of its size, at 6, 8 and 12 coordinates, by gaps too small for a threshold
card: '176'
model: model/og5
env: environment/ogbench-visual-scene
measure: sizes (of the three, 6, 8 and 12 coordinates) at which every bad fit's held-out loss is above every good fit's; fifteen fits, four bad
value: 3
against: 3
n: 15
outcome: pass
lost_points: 0
links:
- rel: tested
  to: principle/state-from-nearness-in-time
- rel: instance
  to: problem/object-discovery
  weight: 1.0
  weight_basis: counted
---
A bad fit is one where a variable has no factor or is read under 0.95. Chance of this ranking if the loss were unrelated to factoring: 1 in 270. Gaps: 0.035, 0.011 and 0.0001 nats, against 0.02 between two fits of one size, so no threshold separates them. The seed with the lowest held-out loss was a good fit at every size. Why the cube is the variable lost: its first coordinate is worth about 0.02 nats to the objective and a second axis 0.005 at most ([card 176](../../experiments/176-every-variable-in-every-seed-at-8-or-12/card.md)).
