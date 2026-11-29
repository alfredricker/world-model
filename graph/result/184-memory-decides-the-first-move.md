---
id: result/184-memory-decides-the-first-move
type: result
title: an agent chaining backward over learned statements walks to a table it remembers; without memory it finds it half the time
card: '184'
model: model/og6
env: environment/crafter
measure: success (%) at making a wood pickaxe in 14 steps with one wood and a table seen earlier 8 cells away, 50 episodes, three seeds; against the same agent with only the tokens in view
value: 100.0
against: 56.0
n: 150
outcome: pass
lost_points: 0
links:
- rel: tested
  to: principle/two-tokens-per-place-calm-and-any
- rel: instance
  to: problem/object-permanence
  weight: 1.0
  weight_basis: counted
---
150 of 150 episodes, and the first sideways move goes toward the table in all of them (54% without memory). The forward pass over body tokens is worth 100 points where two wood must cover a table and a pickaxe (seeds 0 and 1). Planning takes 0.1 ms a decision. Walking uses the true map (declared) ([card 184](../../experiments/184-backward-chaining-over-token-memory/card.md)).
