---
id: result/187-a-retreat-keeps-the-agent-unhurt-under-a-chasing-zombie
type: result
title: a retreat reflex on a learned hazard field keeps the agent unhurt under a chasing zombie in 82% of worlds, 3 points under the bar
card: '187'
model: model/cr2
env: environment/crafter
measure: wood pickaxe made with no health lost (%), ordinary worlds with a zombie added 5 to 7 cells away, 50 episodes, mean of three seeds; against cr2, which has no response to a hazard that reaches it
value: 82.0
against: 32.0
n: 150
outcome: fail
lost_points: 0
links:
- rel: tested
  to: principle/hazard-field-from-pain-with-a-retreat-reflex
- rel: instance
  to: problem/open-loop-skills
  weight: 1.0
  weight_basis: counted
---
84, 80, 82% against cr2's 32% and a bar of 85%; the same agent given every zombie's true position scores 86%. The goal is taken up again after 107 of 108 interruptions. The misses are chases the agent cannot end: the zombie follows at nine tenths of its speed and catches it when a tree or water costs a step. Retreat to the least-hazard neighbour alone gives 76 to 80% ([card 187](../../experiments/187-threat-interruption-and-path-aware-danger/card.md)).
