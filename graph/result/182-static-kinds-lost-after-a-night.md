---
id: result/182-static-kinds-lost-after-a-night
type: result
title: after a dark interval the memory is 7 to 14 points under the bound on static kinds
card: '182'
model: model/og6
env: environment/crafter
measure: accuracy (%) on which class is at a cell last seen as a static kind, back in view after 51 to 150 steps, 40 test episodes, mean of three seeds; against the bound from true classes
value: 90.0
against: 100.0
n: 3123
outcome: fail
lost_points: 10
links:
- rel: tested
  to: principle/two-tokens-per-place-calm-and-any
- rel: instance
  to: problem/perception-from-narrow-signal
  weight: 1.0
  weight_basis: counted
- rel: instance
  to: problem/object-permanence
  weight: 1.0
  weight_basis: counted
---
Seeds 91.4, 85.6, 93.1% against 100%; the bar was within 5 points. Returns that stayed in daylight score 97.8%; returns after a dark interval 88.5, 80.1, 91.0%. On held-out learning episodes 118 of 125 wrong tokens were written under light below 0.5, where the day read-out takes dark stone for a zombie, an arrow or a cow; 36 were stale after a change seen only in noisy looks. One slot per cell scores 89.8% ([card 182](../../experiments/182-open-set-token-memory-with-learned-drift/card.md)).
