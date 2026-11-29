---
id: result/179-reading-test-misses-on-one-cell
type: result
title: the label-free targets pass the reading test on the mean and miss it on the window's 4–10 cm cell by 0.7 points
card: '179'
model: model/og5
env: environment/ogbench-visual-scene
measure: balanced accuracy (%) on pairs of frames whose window opening is the same against 4–10 cm apart, 300 test episodes, mean of three seeds
value: 88.8
against: 94.5
n: 6082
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
The criterion allowed 5 points under og5 per cell; this cell is 5.7 under (per seed 89.4, 89.0, 87.9%). The nine-cell mean is 93.0% (bar 92.0%, og5 94.9%, card 177 90.4%). A label-free measure, the noise of each fixture's carried value, ranked the two best fits first and the two worst last of six; the second-ranked fit passes every cell with one model seed (94.2%) ([card 179](../../experiments/179-shut-by-two-clusters-and-a-cut-for-distant-frames/card.md)).
