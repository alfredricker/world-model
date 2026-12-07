---
id: result/211-a-reader-fitted-on-pain-after-sleep-predicts-it-and-misses-the-wall
type: result
title: a reader of the tokens around a sleeper, fitted on whether pain followed, predicts pain at AUROC 0.79 and does not find that a wall is what makes sleep safe; changing memory as a closing stone would leave it lowers its answer enough in 57% of cases against a bar of 80%
card: '211'
model: model/cr5
env: environment/crafter
measure: share of held-out reachable sleeps for which the reader, given the memory with stone on the closing sides, falls under the pain rate of sleeps that cannot be reached plus 5 points; mean of three seeds, 83 cases; against the card's bar
value: 0.57
against: 0.8
n: 83
outcome: fail
lost_points: 0
links:
- rel: tested
  to: principle/conditions-read-from-the-memory-around-a-position
- rel: instance
  to: problem/conditions-without-negative-examples
  weight: 1.0
  weight_basis: counted
---
1,370 recorded sleeps that start by day, in places a script varied (open ground, behind one or two placed stones, a cell or two dug into stone and left open, two dug and walled). Held out, three seeds: pain predicted at 0.823, 0.735, 0.817 (bar 0.85; the best one-token condition 0.648, 0.658, 0.686; the simulator's "cannot be reached" 0.685). Asked whether the sleeper can be reached, the reader's output scores 0.79, and before the stone that walls a dug room it already says 0.13 (0.11 after). Fitted on the simulator's label, the same reader reads the wall at 0.991. Pain follows 34% of sleeps on open ground, 15 to 18% in an open dug room and 2.7% in a walled one, so stone around the sleeper carries most of the signal; from 344 to 2,666 tries pain rises from 0.774 to 0.835 and "can be reached" stays at 0.77 to 0.80. The read on an imagined placing agrees with the read after the real one (within 0.01 to 0.08).
