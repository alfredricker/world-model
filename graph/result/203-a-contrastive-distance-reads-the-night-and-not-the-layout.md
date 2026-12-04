---
id: result/203-a-contrastive-distance-reads-the-night-and-not-the-layout
type: result
title: a contrastive one-way distance over frame tokens and the token bank ranks steps-to-goal within a stage at 0.25 (0.29 from the frame alone, the bar was 0.15 above that), barely uses the bank, and does not single out listed events; its distance to "ended" separates a night in the open from a night closed in
card: '203'
model: model/cr5
env: environment/crafter
measure: rank correlation between the learned distance to a goal and the true steps to it, within a stage of the crafting chain, mean over goals, held-out test recordings, seed 0; with the bank against the same distance from the frame's tokens alone, which the bar asked it to beat by 0.15
value: 0.25
against: 0.29
n: 9228
outcome: fail
lost_points: 0
links:
- rel: tested
  to: principle/one-quasimetric-distance-to-single-token-goals
- rel: instance
  to: problem/state-across-time
  weight: 1.0
  weight_basis: estimated
---
No-go at the feasibility gate; the three-seed run was not started. Three bars, all missed. (1) Layout: within-stage rank correlation 0.25 with the bank and 0.29 from the frame alone (a supervised bound on the same state reaches 0.41), and clearing the bank raises the distance on 23% of steps where the goal's source is remembered and out of view (bar 75%). (2) Risk: early end within 30 steps, AUROC 0.80 against 0.85 for health and vitals read directly. (3) Events: jumps of the distance separate listed events from other body-token changes at AUROC 0.61 to 0.66 (bar 0.70; the change of the body tokens itself 0.61). The read of the bank memorises episodes: 424 recorded worlds are few enough for the bank to act as a fingerprint. Kept: on dark steps the distance to "ended" predicts an end within 30 steps at AUROC 0.99 (health 0.95), with medians 9.8 in the open, 11.6 closed in and 11.1 by day; 0.37 ms a step. Decision: revise ([card 203](../../experiments/203-quasimetric-and-event-jump-dynamics/card.md)).
