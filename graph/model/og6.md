---
id: model/og6
type: model
title: 'og6: og5 with the scene model''s targets read from a label-free state'
links:
- rel: uses
  to: principle/plan-backward-over-conditions
- rel: uses
  to: principle/conditions-asked-of-the-effect-model
- rel: uses
  to: principle/effect-model-over-variables
- rel: uses
  to: principle/skill-as-remembered-touch
- rel: uses
  to: principle/frozen-pretrained-patch-features
- rel: uses
  to: principle/touch-brackets-events
- rel: uses
  to: principle/replay-shifted-by-read-out
- rel: uses
  to: principle/aim-read-out-from-own-contact
- rel: uses
  to: principle/groups-from-two-way-moves
- rel: uses
  to: principle/own-tries-first
- rel: uses
  to: principle/conditions-from-own-failed-try
- rel: uses
  to: principle/release-point-labels-the-object
- rel: uses
  to: principle/absence-as-a-value
- rel: uses
  to: principle/state-from-nearness-in-time
- rel: has
  to: ability/scene-task1
  value: 0.98
  n: 50
  source: card 179
- rel: has
  to: ability/scene-task2
  value: 0.84
  n: 50
  source: card 179
- rel: has
  to: ability/scene-task3
  value: 0.98
  n: 50
  source: card 179
- rel: has
  to: ability/scene-task4
  value: 0.96
  n: 50
  source: card 179
- rel: has
  to: ability/scene-task5
  value: 0.76
  n: 50
  source: card 179
- rel: has
  to: ability/scene-five-task-mean
  value: 0.904
  n: 250
  source: card 179
---
og5 with the training targets of its scene model's fixtures read from a 12-coordinate state learned without labels, touch or a decoder, in place of five rules over image patches ([card 179](../../experiments/179-shut-by-two-clusters-and-a-cut-for-distant-frames/card.md)). The planner is og5's. The current version, adopted by the user 2026-11-29 at a stated loss: the card failed its reading test on one cell, 5.7 points under og5 against 5 allowed, and the fit was chosen by a rule tried on six fits only. The scores are one evaluation seed; og5's on the same 250 episodes are 100, 90, 98, 88, 76%, mean 90.4%.
