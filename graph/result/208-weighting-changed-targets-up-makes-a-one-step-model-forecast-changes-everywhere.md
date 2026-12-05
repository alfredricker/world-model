---
id: result/208-weighting-changed-targets-up-makes-a-one-step-model-forecast-changes-everywhere
type: result
title: a one-step model told the labels, with changed targets averaged apart, predicts a change on 93.4% of interaction steps where nothing changed (bar 2%), while learning arrival, blocked moves and real changes
card: '208'
model: model/cr5
env: environment/crafter
measure: share of held-out daylight do, place and make steps with no change of the faced position or an item count on which the label-told fit predicts one, seed 0; against the bar
value: 0.934
against: 0.02
n: 2030
outcome: fail
lost_points: 0
links:
- rel: tested
  to: principle/one-step-effect-of-an-action-on-tokens
- rel: instance
  to: problem/open-loop-skills
  weight: 1.0
  weight_basis: estimated
---
No-go at the gate; the three-seed run was not made. The same fit reaches arrival AUROC 1.00, the chosen move right on 97.9%, 99.4% of blocked moves and 98.3% of changed targets in 400 seconds, where card 202.2's closeness had 0.69 and 56%. A second fault: "every move goes through" scores 0.97 and 100% on arrival, above the card's bar. In the dark an unchanged position's token matches itself on 9 to 16% of steps, so dark slices carry no bar. Decision: revise ([card 208](../../experiments/208-one-step-effect-on-tokens/card.md)).
