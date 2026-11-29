---
id: result/183-a-proxy-condition-where-two-never-vary-apart
type: result
title: with under 50 successes, or where two conditions never vary apart, contrast finds a proxy that predicts well and is wrong
card: '183'
model: model/og6
env: environment/crafter
measure: share (%) of Crafter's conditions the data can show that are found, 22 conditions, mean of three seeds; against the bar
value: 89.4
against: 90.0
n: 22
outcome: fail
lost_points: 1
links:
- rel: instance
  to: problem/relations-between-variables
  weight: 1.0
  weight_basis: counted
---
Recall 0.86, 0.91, 0.91 (bar 0.90); the same learner on true tokens reaches 0.86. In two seeds `make_stone_pickaxe` reads "a table near and a wood pickaxe held": whoever holds stone holds the pickaxe that mined it, so no try separates them, and the statement still predicts recorded tries at 0.99. F1 on seven core statements at 30 successes is 0.95, 0.82, 0.63 (bar 0.80) ([card 183](../../experiments/183-condition-statements-over-token-properties/card.md)).
