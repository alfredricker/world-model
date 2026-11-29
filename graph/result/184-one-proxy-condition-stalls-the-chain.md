---
id: result/184-one-proxy-condition-stalls-the-chain
type: result
title: one proxy condition in a learned statement stalls a five-step chain for good
card: '184'
model: model/og6
env: environment/crafter
measure: success (%) at making a stone pickaxe from a fresh start in 350 steps, 25 episodes, mean of three seeds; against the same planner on true tokens
value: 33.3
against: 100.0
n: 75
outcome: fail
lost_points: 67
links:
- rel: instance
  to: problem/relations-between-variables
  weight: 1.0
  weight_basis: counted
---
0, 0 and 100% by seed. In seeds 0 and 1 card 183's statement for the stone pickaxe names the wood pickaxe in place of stone and wood, so the agent stands at its table pressing the action. With the right statement (seed 2) the learned agent equals the oracle: 25 of 25 in 47 steps. The spoiler and drift family could not be built as a fair test in Crafter and is untested ([card 184](../../experiments/184-backward-chaining-over-token-memory/card.md)).
