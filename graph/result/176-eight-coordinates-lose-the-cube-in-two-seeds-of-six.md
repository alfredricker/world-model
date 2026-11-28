---
id: result/176-eight-coordinates-lose-the-cube-in-two-seeds-of-six
type: result
title: at 8 coordinates the label-free state loses the cube in two seeds of six
card: '176'
model: model/og5
env: environment/ogbench-visual-scene
measure: seeds (of six) at 8 coordinates in which each of the five variables has a factor, pooled scoring, 100 fresh episodes
value: 4
against: 6
n: 6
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
The cube has no factor in seeds 1 and 3; mean cube reading 0.822 against a bar of 0.95. At 6 coordinates it was lost in one seed of three (card 174), so a state somewhat larger than the count of variables is not enough ([card 176](../../experiments/176-every-variable-in-every-seed-at-8-or-12/card.md)).
