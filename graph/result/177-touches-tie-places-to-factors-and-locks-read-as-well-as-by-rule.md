---
id: result/177-touches-tie-places-to-factors-and-locks-read-as-well-as-by-rule
type: result
title: without patch rules, touches tie each place to its factor and the locks are read and used as well as by og5's rules
card: '177'
model: model/og5
env: environment/ogbench-visual-scene
measure: balanced accuracy (%) of predicting whether a pull moves the slide, 1,678 pulls of 300 test episodes, mean of three seeds, lock state and lock-to-slide pairing taken from the label-free state
value: 89.8
against: 91.5
n: 1678
outcome: pass
lost_points: 0
links:
- rel: tested
  to: principle/state-from-nearness-in-time
- rel: instance
  to: problem/object-discovery
  weight: 1.0
  weight_basis: counted
---
The bar was 88.0% (the action alone 82.7%). Each touched place is tied to the factor its touches move most, with no threshold; a lock is paired to its slide by whether its state before a pull tells moved from not moved (83% and 94% for the right pairs, 50–54% for the wrong ones). Lock pair cells 91.9% and 93.0% (og5 91.9% and 93.1%); swapping the lock slot flips 93.5% of predictions (97.1%). In one fit of six a lock holds two factors and the slots are not found ([card 177](../../experiments/177-factors-in-place-of-the-patch-rules/card.md)).
