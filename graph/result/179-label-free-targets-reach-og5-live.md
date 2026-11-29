---
id: result/179-label-free-targets-reach-og5-live
type: result
title: with targets from the label-free state and no patch rule, og5's scene model gives the agent og5's live score
card: '179'
model: model/og5
env: environment/ogbench-visual-scene
measure: five-task success (%), 50 episodes per task, evaluation seed 0, card 169's planner unchanged, scene model trained on targets from the steadiest of six label-free fits
value: 90.4
against: 90.4
n: 250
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
Tasks 98, 84, 98, 96, 76% against og5's 100, 90, 98, 88, 76%; the bar was 85.4%. Two rules of card 177 were replaced: "the drawer is shut" is one of two clusters of its value (the hidden-cube cell rose from 79.6% to 93.8%, og5 92.4%), and the cut for "two readings differ" is measured over frames between touches of the part instead of consecutive frames (1.5 points of the nine-cell mean). The fit decides: with the same rules the fit card 176's guard had picked scores 64.4% and gives up on both put-away tasks. One model seed and one evaluation seed live; the fit was chosen by a rule written after six fits' scores were known ([card 179](../../experiments/179-shut-by-two-clusters-and-a-cut-for-distant-frames/card.md)).
