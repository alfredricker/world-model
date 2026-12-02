---
id: result/201-an-l0-gated-state-does-not-find-crafters-events-from-either-objective
type: result
title: gate openings of an L0-gated condition state match Crafter's listed events at F1 0.32 (contrastive) and 0.31 (event-jump), under a body-token change threshold at 0.58 and a supervised gate at 0.93
card: '201'
model: model/cr5
env: environment/crafter
measure: F1 of boundaries within one step of a true event, mean of three groups (inventory gain; sleep begins or ends; health drop or death), held-out test and neglect_test recordings, seed 0; the better arm (multi-horizon contrastive, a gate open on 9% of steps) against a threshold on the change of the body tokens
value: 0.32
against: 0.58
n: 2876
outcome: fail
lost_points: 0
links:
- rel: tested
  to: principle/event-boundaries-from-a-sparsely-gated-state
- rel: instance
  to: problem/state-across-time
  weight: 1.0
  weight_basis: estimated
---
No-go at the feasibility gate; the three-seed run was not started. The event-jump arm's gates are open on 79% of steps and switch from 92% to 0.3% between L0 weights of 0.05 and 0.07; the contrastive arm opens 8 times as often at a listed event as on a quiet step, finds a third of the events, and does not tell a health drop from a thirst tick. The same backbone trained on the true boundaries scores 0.93 with a gate open on 7.6% of steps, so the test is passable. Probes of the state read the body's conditions at AUROC 0.90 to 0.95 in every arm, gated or not. The token bank's learned read matches last-seen memory for static kinds (99.5% against 99.4%) at 0.47 ms a step. A listed event falls on 6.8% of steps and some body token changes on 21.9%. Decision: revise ([card 201](../../experiments/201-gated-events-and-memory-ablation/card.md)).
