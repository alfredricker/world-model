---
id: result/188-body-tokens-before-pain-are-restored-and-the-goal-resumed
type: result
title: body tokens that come before unexplained pain are restored through the planner and the goal resumed, over 400 daytime steps
card: '188'
model: model/cr3
env: environment/crafter
measure: stone pickaxe made and alive at step 400 (%), ordinary worlds with full daylight and energy held, food and drink running, 50 episodes, mean of three seeds; against cr3, which never drinks or eats
value: 94.0
against: 0.0
n: 150
outcome: pass
lost_points: 0
links:
- rel: tested
  to: principle/body-tokens-that-precede-unexplained-pain-become-subgoals
- rel: tested
  to: principle/plan-backward-over-conditions
- rel: instance
  to: problem/open-loop-skills
  weight: 1.0
  weight_basis: counted
---
94, 94, 94% against 0% for cr3, which dies of thirst or hunger at about step 336; the upper bound that reads true counts scores 94, 90, 98%. From food or drink starting at 2, the goal is made in 120 steps with no health lost to an empty vital in 86, 90, 94% against 0% (upper bound 84, 84, 86%). The scorer's held-out AUROC is 0.88, 0.88, 0.87. cr3's own families are unchanged, and maintenance starts 3 times in 1,350 ordinary episodes, each with food or drink truly low. The families were pinned at the gate ([card 188](../../experiments/188-homeostatic-survival-and-goal-reweighing/card.md)).
