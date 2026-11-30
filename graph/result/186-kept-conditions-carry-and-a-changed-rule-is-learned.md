---
id: result/186-kept-conditions-carry-and-a-changed-rule-is-learned
type: result
title: conditions confirmed by a working retry carry across episodes, and a changed rule is learned without losing other skills
card: '186'
model: model/cr2
env: environment/crafter
measure: success (%) at a stone pickaxe in episodes 3 to 5 after the world began to require a stone sword for it, 10 chains of 5 fresh worlds, mean of three seeds; against the agent with no revision
value: 98.9
against: 0.0
n: 90
outcome: pass
lost_points: 0
links:
- rel: tested
  to: principle/conditions-from-own-failed-try
- rel: instance
  to: problem/conditions-without-negative-examples
  weight: 1.0
  weight_basis: counted
---
100, 100, 97% (oracle 97%). No recorded success held a stone sword, so the agent tests slots a reliable statement can change, one at a time, and keeps the one whose retry works: 70 of 70 kept conditions true. cr2's other families are unchanged from the kept conditions. On chains without a rule change, surprises fall to zero from episode 3 and steps match the intact oracle (50 against 50); episodes 2 to 5 average 0.12 surprises against a bar of 0.1, the card's one miss ([card 186](../../experiments/186-persistent-and-world-condition-revision/card.md)).
