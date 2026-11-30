---
id: model/cr2
type: model
title: 'cr2: cr1 with sightings of moving tokens and a learned belief over a region'
links:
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
  source: card 184
- rel: has
  to: ability/crafter-wood-pickaxe-fresh
  value: 0.96
  n: 75
  source: card 184.1
- rel: has
  to: ability/crafter-stone-pickaxe-fresh
  value: 1.0
  n: 75
  source: card 184.1
- rel: has
  to: ability/crafter-resource-forward-check
  value: 1.0
  n: 150
  source: card 184.1
- rel: has
  to: ability/crafter-yard-recent
  value: 0.993
  n: 150
  source: card 185
- rel: has
  to: ability/crafter-yard-drift
  value: 1.0
  n: 150
  source: card 185
---
cr1 with a memory of sightings: the last look at a cell whose token a learned head does not expect to stay, with the head's belief that a like token is within 0, 2 or 4 cells, read by the planner's spoiler check ([card 185](../../experiments/185-region-belief-for-moving-tokens-and-spoilers/card.md)). Adopted by the user 2026-11-29; followed by [cr3](cr3.md). Limits: no response to a hazard that reaches the agent, danger checked only at the target, by day only ([ARCHITECTURE](../../ARCHITECTURE.md)).
