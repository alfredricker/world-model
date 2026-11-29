---
id: result/181-a-pull-between-frames-erases-creatures
type: result
title: a penalty on the distance between a tile's tokens in two frames erases creatures from the tokens
card: '181'
model: model/og6
env: environment/crafter
measure: share of cows read as cows by day (%), held-out learning episodes, one seed, penalty weight 2 against no penalty
value: 0
against: 100
n: 1
outcome: fail
lost_points: 100
links:
- rel: tested
  to: principle/tokens-tied-by-pose-when-nothing-changed
- rel: instance
  to: problem/object-discovery
  weight: 1.0
  weight_basis: counted
---
Five variants of the penalty (plain, saturating, cut off beyond a distance, with and without a warm-up) raised the night score of static classes to 98 to 99% and read no cow by day; skeletons fell to 31% in three of them. A cow moves on half its steps, so its tile is tied to grass more often than to a cow. Tying only tiles that show no change keeps creatures at 100% by day ([card 181](../../experiments/181-crafter-perception-and-belief-test-bed/card.md)).
