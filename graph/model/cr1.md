---
id: model/cr1
type: model
title: 'cr1: the first Crafter agent over label-free (p, z, t) tokens'
links:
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
---
A tile encoder trained with no labels and tied across frames by the pose (card 181), a memory of two tokens per world cell with a learned persistence head (cards 182, 182.1), statements whose conditions are properties of tokens found by contrast (card 183), a planner that chains backward over them and runs the chain forward on body tokens (card 184), and statements revised by the agent's own tries (card 184.1). The current version, adopted by the user 2026-11-29 after card 184.1 passed; cards 182, 183 and 184 failed criteria and their limits stand: tokens written in the dark, no belief about creatures beyond a cell, walking on the true map ([ARCHITECTURE](../../ARCHITECTURE.md)).
