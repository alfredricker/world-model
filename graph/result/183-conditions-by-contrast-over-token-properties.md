---
id: result/183-conditions-by-contrast-over-token-properties
type: result
title: conditions found by contrast over label-free tokens are right 95% of the time and predict success on new layouts
card: '183'
model: model/og6
env: environment/crafter
measure: share (%) of learned conditions that agree with one of Crafter's rules on test tries, 11 statements, mean of three seeds; against the same learner on true classes and counts
value: 95.0
against: 90.0
n: 62
outcome: pass
lost_points: 0
links:
- rel: instance
  to: problem/relations-between-variables
  weight: 1.0
  weight_basis: counted
---
Precision 0.95 in each of three seeds (bar 0.90); the statements predict success on 52 test episodes at 0.986 to 0.996 balanced accuracy against 0.50 for the action alone, and each world property retrieves its class from the token memory at 0.96 AUROC or better. An effect is a token change one action makes five times as often as the others; a condition is a linear property of one token, kept if tries without it fail while the other conditions hold. "Stone needs a pickaxe" is found once the data holds 194 failed tries ([card 183](../../experiments/183-condition-statements-over-token-properties/card.md)).
