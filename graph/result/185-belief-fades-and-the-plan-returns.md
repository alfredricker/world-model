---
id: result/185-belief-fades-and-the-plan-returns
type: result
title: after 150 steps the belief in a zombie's region has faded and the agent uses the near trees again
card: '185'
model: model/cr1
env: environment/crafter
measure: three wood in budget without being hurt (%), half the episodes with the zombie seen 6 to 14 steps ago, half 150 to 200 steps ago and gone; 50 episodes, mean of three seeds; against the same memory believed for ever
value: 100.0
against: 50.0
n: 150
outcome: pass
lost_points: 0
links:
- rel: tested
  to: principle/belief-about-a-moving-token-over-a-region
- rel: instance
  to: problem/prior-over-unseen-state
  weight: 1.0
  weight_basis: counted
---
100% in each seed against 50% without drift, which avoids the yard for ever and misses the budget. The head, trained on 4.7 million sightings with no labels, gives a creature within 4 cells 0.80 up to 20 steps and 0.19 beyond 150 (AUROC 0.77, calibration error 0.05 against the true class). It is 20 points low beyond 150 steps, on skeletons, which stay and are seen again in the dark ([card 185](../../experiments/185-region-belief-for-moving-tokens-and-spoilers/card.md)).
