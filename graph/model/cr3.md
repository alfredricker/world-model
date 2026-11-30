---
id: model/cr3
type: model
title: 'cr3: cr2 with revision over world conditions kept across episodes, a hazard field, a retreat reflex and hazard-weighted paths'
links:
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
  source: runs/cr3
- rel: has
  to: ability/crafter-wood-pickaxe-fresh
  value: 0.973
  n: 75
  source: runs/cr3
- rel: has
  to: ability/crafter-stone-pickaxe-fresh
  value: 0.947
  n: 75
  source: runs/cr3
- rel: has
  to: ability/crafter-resource-forward-check
  value: 1.0
  n: 150
  source: runs/cr3
- rel: has
  to: ability/crafter-yard-recent
  value: 1.0
  n: 150
  source: runs/cr3
- rel: has
  to: ability/crafter-yard-drift
  value: 1.0
  n: 150
  source: runs/cr3
- rel: has
  to: ability/crafter-chased-by-a-zombie
  value: 0.82
  n: 150
  source: runs/cr3
- rel: has
  to: ability/crafter-hazard-on-the-path
  value: 0.973
  n: 150
  source: runs/cr3
---
cr2 with the revision of [card 186](../../experiments/186-persistent-and-world-condition-revision/card.md) (suspects among body slots and tokens near the agent, what a working retry confirms kept across episodes) and the hazard response of [card 187](../../experiments/187-threat-interruption-and-path-aware-danger/card.md) (a hazard field read from the pain signal, a retreat that interrupts the plan, paths that pay for hazard). Adopted by the user 2026-11-29; followed by [cr4](cr4.md). The two cards were first run together for the adoption: the stone pickaxe is one world lower than cr2 in seed 0 (92, 96, 96% against 96%). Limits: retreat does not end a chase, nothing keeps food, drink and energy up, by day only ([ARCHITECTURE](../../ARCHITECTURE.md)).
