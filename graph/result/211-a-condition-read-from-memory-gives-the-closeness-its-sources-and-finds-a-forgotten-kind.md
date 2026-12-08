---
id: result/211-a-condition-read-from-memory-gives-the-closeness-its-sources-and-finds-a-forgotten-kind
type: result
title: with remembered positions where standing may show the goal's token as sources of the closeness, a tree or water the agent has forgotten is found in 92.5% of trials against 37.5%, at no cost of time, and with a tree and water both near the target is still reached (98.6% against 99.1%)
card: '211'
model: model/cr5
env: environment/crafter
measure: share of exploring trials (the target out of view, what was seen before the trial forgotten) in which the target is reached, mean of three seeds, 888 test trials; against card 210.2 on the same trials
value: 0.925
against: 0.375
n: 888
outcome: pass
lost_points: 0.5
links:
- rel: tested
  to: principle/conditions-read-from-the-memory-around-a-position
- rel: tested
  to: principle/closeness-carried-across-the-remembered-map
- rel: instance
  to: problem/prior-over-unseen-state
  weight: 1.0
  weight_basis: counted
---
The condition of "standing at p shows a token of code k that memory does not hold" is read from the tokens remembered within 6 cells of p, fitted on recorded play in hindsight (the memory at one step, the position reached up to 40 steps later). Held out: a tree showing at AUROC 0.942 (the best one-token condition 0.748), and a loss of 0.001 nats where nothing new can show (base rate 1.69). Live on test worlds, three seeds: exploring 89.9, 94.6, 92.9% (card 210.2: 38.2, 36.8, 37.5%; card 210.3's flat frequencies 89.3% on validation trials where this reached 93.4%); a seen token 99.2% and the target out of view with memory kept 98.9% (card 210.2: 99.1 and 99.0%); a step takes 182 ms as before. With a tree and water both near, the target is reached in 98.6% of 795 trials against 99.1%. Card 209's measure "the target first" reads 86.8% against 89.1%, but it ends a trial when the agent walks past the other resource; all 92 such trials go on to reach the target. The card's verdict is fail, on its second statement.
