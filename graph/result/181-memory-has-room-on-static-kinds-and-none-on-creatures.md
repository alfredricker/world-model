---
id: result/181-memory-has-room-on-static-kinds-and-none-on-creatures
type: result
title: on exact cells, remembering keeps static kinds and can only forget creatures
card: '181'
model: model/og6
env: environment/crafter
measure: accuracy (%) of "last seen" on which class is at a cell returning to view after more than 150 steps, static kinds, 40 test episodes; against the same for creatures
value: 99.9
against: 0.9
n: 1539
outcome: pass
lost_points: 0
links:
- rel: instance
  to: problem/object-permanence
  weight: 1.0
  weight_basis: counted
- rel: instance
  to: problem/prior-over-unseen-state
  weight: 1.0
  weight_basis: counted
---
Static kinds (tree, stone, coal, iron, table): last seen 99.9 to 100% in every gap bin against 0% for answering the commonest class. Creatures: last seen 7.5% after 20 to 50 steps and 0.9% after 150; the best answer, the ground the creature stood on, scores 72 to 74%, the same as remembering nothing. A cow is on its cell 26% of the time two steps later. Tables do change unseen: a skeleton's arrow turns them to path, 2 of 62 after 150 steps ([card 181](../../experiments/181-crafter-perception-and-belief-test-bed/card.md)).
