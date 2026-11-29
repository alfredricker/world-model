---
id: result/181-label-free-tile-tokens-read-at-night
type: result
title: a tile encoder trained with no labels reads Crafter's static classes at night with a read-out fitted by day
card: '181'
model: model/og6
env: environment/crafter
measure: balanced accuracy (%) over nine static classes on readable night tiles of 40 test episodes, linear read-out fitted on day tiles only, mean of three seeds
value: 97.6
against: 32.2
n: 3
outcome: pass
lost_points: 0
links:
- rel: tested
  to: principle/tokens-tied-by-pose-when-nothing-changed
- rel: instance
  to: problem/perception-from-narrow-signal
  weight: 1.0
  weight_basis: counted
---
Seeds 98.2, 95.9, 98.6% against 32.2% for raw tile pixels and 56.1% for frozen DINOv2; by day all are 100%. With night labels the read-out reaches 99.5 to 99.8%. A table at night is read at 99.1%. Zombies 95 to 99% and skeletons 82 to 99.5% at night; cows 46 to 65% ([card 181](../../experiments/181-crafter-perception-and-belief-test-bed/card.md)).
