---
id: result/177-factor-targets-fail-the-drawer-and-the-put-away-tasks
type: result
title: with the label-free state supplying the scene model's fixture targets, the five-task mean falls from 90.4% to 64.8%
card: '177'
model: model/og5
env: environment/ogbench-visual-scene
measure: live five-task success (%), 50 episodes per task at evaluation seed 0, planner unchanged, scene model trained on targets from the 12-coordinate state in place of five patch rules
value: 64.8
against: 90.4
n: 250
outcome: fail
lost_points: 25.6
links:
- rel: tested
  to: principle/state-from-nearness-in-time
- rel: instance
  to: problem/object-discovery
  weight: 1.0
  weight_basis: counted
---
Tasks 1 to 3 hold within 4 to 6 points of og5 (96, 86, 92% against 100, 90, 98%); the two put-away tasks fall to 42% and 8% (88% and 76%). On card 168's test the drawer's pair cells are 84.3% and 88.3% against 95.9% and 97.2%, the hidden cube 80.2% against 92.4%, and "closing the drawer hides the cube" 67.4% against 82.2%; the nine-cell mean is 90.4% against a bar of 92.0%. None of six fits of the state meets that bar (81.7–90.9%) ([card 177](../../experiments/177-factors-in-place-of-the-patch-rules/card.md)). A check after the verdict splits the loss three ways: the kept "shut within 22% of the range" rule reads the factor value at 68.8% (og5's value 91.9%; two clusters of the same value 91.2%), the model's own cut costs 5 points on the widest cells, and the picked fit's drawer value is the weakest of six (4–10 cm cell 80.7% from the state itself, 92.5% in the best fit).
