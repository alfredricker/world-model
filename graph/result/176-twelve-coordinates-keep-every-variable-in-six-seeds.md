---
id: result/176-twelve-coordinates-keep-every-variable-in-six-seeds
type: result
title: at 12 coordinates the label-free state gives every scene variable a factor in six seeds of six
card: '176'
model: model/og5
env: environment/ogbench-visual-scene
measure: seeds (of six) at 12 coordinates in which each of the five variables has a factor, pooled scoring, 100 fresh episodes
value: 6
against: 6
n: 6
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
Mean reading through own factors 0.977-0.993 (card 168's rule-built slots 0.984-1.000; untrained encoder 0.53-0.68); mean share of change 82, 95, 91, 89 and 82%; mean stray movement 0.8-8.6%. The bars are met on the mean: per seed the cube is read at 0.934-0.996 and has 66-96% of its change in its factors; one seed of six meets every bar alone. The cube takes two factors in four seeds ([card 176](../../experiments/176-every-variable-in-every-seed-at-8-or-12/card.md)).
