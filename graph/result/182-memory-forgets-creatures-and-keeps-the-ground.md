---
id: result/182-memory-forgets-creatures-and-keeps-the-ground
type: result
title: a token memory with a learned persistence head forgets creatures and answers with the ground under them
card: '182'
model: model/og6
env: environment/crafter
measure: accuracy (%) on which class is at a cell where a creature was last seen, back in view after more than 150 steps, 40 test episodes, three seeds; against naive last seen
value: 96.5
against: 48.5
n: 114
outcome: pass
lost_points: 0
links:
- rel: tested
  to: principle/two-tokens-per-place-calm-and-any
- rel: instance
  to: problem/object-permanence
  weight: 1.0
  weight_basis: counted
- rel: instance
  to: problem/prior-over-unseen-state
  weight: 1.0
  weight_basis: counted
---
96.5% in each of three seeds against 48.2 to 49.1% for the memory without the head and 71.9% for a bound that knows the class last seen and the time. The head was trained on 204,000 re-observations with no labels; "same by tokens" agrees with "same class" at 99.5%. Calibration error of "still there" 0.022 to 0.024. In a 1 to 2 step bin it is 5 to 8 points under naive last seen on 65 returns ([card 182](../../experiments/182-open-set-token-memory-with-learned-drift/card.md)).
