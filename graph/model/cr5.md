---
id: model/cr5
type: model
title: 'cr5: cr4 with statements whose effect arrives late (sleep restores energy)'
links:
- rel: uses
  to: principle/a-try-ends-when-control-returns
- rel: uses
  to: principle/body-tokens-that-precede-unexplained-pain-become-subgoals
- rel: uses
  to: principle/clear-a-spoiler-with-a-learned-statement-when-retreat-fails
- rel: uses
  to: principle/hazard-field-from-pain-with-a-retreat-reflex
- rel: uses
  to: principle/belief-about-a-moving-token-over-a-region
- rel: uses
  to: principle/tokens-tied-by-pose-when-nothing-changed
- rel: uses
  to: principle/two-tokens-per-place-calm-and-any
- rel: uses
  to: principle/conditions-as-properties-of-tokens
- rel: uses
  to: principle/plan-backward-over-conditions
- rel: uses
  to: principle/acting-by-chaining-learned-statements
- rel: uses
  to: principle/conditions-from-own-failed-try
- rel: has
  to: ability/crafter-remembered-table
  value: 1.0
  n: 150
  source: runs/191
- rel: has
  to: ability/crafter-wood-pickaxe-fresh
  value: 0.973
  n: 75
  source: runs/191
- rel: has
  to: ability/crafter-stone-pickaxe-fresh
  value: 0.947
  n: 75
  source: runs/191
- rel: has
  to: ability/crafter-resource-forward-check
  value: 1.0
  n: 150
  source: runs/191
- rel: has
  to: ability/crafter-yard-recent
  value: 1.0
  n: 150
  source: runs/191
- rel: has
  to: ability/crafter-yard-drift
  value: 1.0
  n: 150
  source: runs/191
- rel: has
  to: ability/crafter-chased-by-a-zombie
  value: 0.807
  n: 150
  source: runs/191
- rel: has
  to: ability/crafter-hazard-on-the-path
  value: 0.973
  n: 150
  source: runs/191
- rel: has
  to: ability/crafter-pursuers-never-removed
  value: 0.667
  n: 150
  source: runs/191
- rel: has
  to: ability/crafter-400-steps-by-day
  value: 0.927
  n: 150
  source: runs/191
- rel: has
  to: ability/crafter-low-vital-start
  value: 0.9
  n: 150
  source: runs/191
- rel: has
  to: ability/crafter-600-steps-by-day
  value: 0.867
  n: 150
  source: runs/191
- rel: has
  to: ability/crafter-score-open-ended
  value: 0.112
  n: 300
  source: card 192
- rel: has
  to: ability/crafter-400-steps-unmodified
  value: 0.007
  n: 150
  source: card 192
- rel: has
  to: ability/crafter-night-in-the-open
  value: 0.125
  n: 16
  source: card 193
- rel: has
  to: ability/crafter-two-vitals-low-start
  value: 0.5
  n: 150
  source: card 194
---
cr4 with the delayed-effect statements of [card 191](../../experiments/191-delayed-effect-statements/card.md): a try ends at the first step the agent has control again, so the statement learner finds "sleep moves energy to full" with no label, and cr4's planner and body maintenance use it unchanged. The current version, adopted by the user 2026-11-30. Alive with the stone pickaxe after 600 daytime steps with every vital running in 86, 86, 88% of episodes against 0% for cr4; cr4's families are unchanged. Limits: a night in the open is not survived ([card 190](../../experiments/190-night-robust-tokens/card.md)), nor with a room the agent closes itself into ([card 193](../../experiments/193-path-hazard-and-barrier-shelter/card.md)); the agent sleeps where it stands; body maintenance restores one slot at a time, which loses health to thirst after a long sleep ([ARCHITECTURE](../../ARCHITECTURE.md)).
