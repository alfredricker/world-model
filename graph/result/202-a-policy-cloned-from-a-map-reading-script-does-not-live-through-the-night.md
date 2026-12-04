---
id: result/202-a-policy-cloned-from-a-map-reading-script-does-not-live-through-the-night
type: result
title: one network cloned from recorded play, reading tokens and the token bank with no map, is alive at step 300 in 32% of worlds, against 76% for the script that made the recordings and 0% for random actions
card: '202'
model: model/cr5
env: environment/crafter
measure: share of 50 validation worlds alive at step 300 of unmodified Crafter (a first night lived through), seed 0, the best setting with the bank; against the recording script with its 15% random actions
value: 0.32
against: 0.76
n: 50
outcome: fail
lost_points: 0
links:
- rel: tested
  to: principle/system-1-cloned-from-recorded-play
- rel: instance
  to: problem/open-loop-skills
  weight: 1.0
  weight_basis: estimated
---
No-go at the feasibility gate (bar 38%); the three-seed run was not started. The policy predicts 87% of the script's actions on held-out recordings and that says nothing about living: variants at 85.6 to 86.8% reach 12 to 32%. Labelling the policy's own states with the script's answers (DAgger) raised agreement there from 38% to 51% and survival not at all. Reading the bank as a map through convolutions lifted the wood pickaxe from 18–30% of worlds to 70%. Each walk to a target loses worlds (table 92%, pickaxe 70%, stone 36%, stone placed 24%) although stone had been seen in 90% of them. The policy ignores a goal token (66% against 70% without), gains nothing from the critic, and does as well with its memory cleared (38%). Holding a pickaxe and stone at dusk, 53% live through the night. Decision: revise ([card 202](../../experiments/202-hindsight-system1-policy/card.md)).
