---
id: principle/state-from-nearness-in-time
type: principle
title: A scene state trained to tell near moments apart, the arm's pose given
status: tested
links:
- rel: addresses
  to: problem/perception-from-narrow-signal
  basis: shown
  evidence: result/172-moments-loss-reads-every-variable
- rel: addresses
  to: problem/object-discovery
  basis: claimed
---
A frame is mapped to a few bounded numbers, trained only to pick the moment near in time out of other moments, with the distance a sum of absolute differences and a frozen term that sees only the two poses. No decoder, no contact signal, no label. The loss is over moments, so a variable counts by how often it tells two moments apart and not by its area. It read every variable of OGBench's scene in five minutes; it did not put them on separate coordinates ([card 172](../../experiments/172-factors-from-sparse-change-over-time/card.md)). With the temperature fixed and eight coordinates, one fit gave a factor per variable; one seed, and the state still moves when nothing in the scene does ([card 173](../../experiments/173-tight-box-sparse-change-factors/card.md)). Over three seeds at a size picked by the held-out loss, two factor every variable and one loses the cube ([card 174](../../experiments/174-do-the-five-factors-hold/card.md)). A cost on correlation between coordinates does not recover the cube: from the first step it flattens half the coordinates, and the larger states already keep every variable once a variable's factors are pooled ([card 175](../../experiments/175-a-cost-on-correlated-coordinates/card.md)). At 12 coordinates every variable has a factor in six seeds of six on fresh episodes; at 8 the cube is lost in two of six. The cube is the weak variable because the objective gains little from it ([card 176](../../experiments/176-every-variable-in-every-seed-at-8-or-12/card.md)). As the source of the scene model's fixture targets in place of five patch rules (card 177), it kept the locks, the pull predictions and the three tasks without a put-away, and lost the drawer (pair cells 84–88% against 96–97%) and with it the two put-away tasks (42% and 8% against 88% and 76%); none of six fits met the reading bar. With the fit chosen by how steady each fixture's value is between touches, and "shut" found as one of two clusters, the same targets give the agent og5's live score, 90.4% ([card 179](../../experiments/179-shut-by-two-clusters-and-a-cut-for-distant-frames/card.md)).
