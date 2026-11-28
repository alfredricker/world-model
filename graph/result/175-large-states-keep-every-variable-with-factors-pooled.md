---
id: result/175-large-states-keep-every-variable-with-factors-pooled
type: result
title: with a variable's factors pooled, the fits at 8, 12 and 16 coordinates give every variable a factor; the cube's second table axis is still not read
card: '175'
model: model/og5
env: environment/ogbench-visual-scene
measure: fits with 8 or more coordinates (cards 173 and 174, all seed 0) in which each of the five variables has a factor, pooled scoring, validation episodes
value: 4
against: 4
n: 4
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
Each variable is read through its factors at 0.968-0.992. At 12 and 16 coordinates 93% and 90% of the cube's change is in its two factors, where card 174's one-factor scoring gave 48-51%. The copies a variable takes at these sizes correlate at 0.99-1.00 and are tied into one factor. Weakest lines: the second lock's share at 8 (57%) and 16 (78%), the cube's stray movement at 12 (11.1%). One seed per size, so not yet a test of stability. The cube's x on the table is read at R2 0.994 by the same encoder given labels and at 0.04 at most, in a straight line, by every label-free fit ([card 175](../../experiments/175-a-cost-on-correlated-coordinates/card.md)).
