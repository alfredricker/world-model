---
id: result/191-thirst-after-a-long-sleep
type: result
title: after a long sleep food and drink come due together, and restoring one slot at a time loses health to thirst
card: '191'
model: model/cr4
env: environment/crafter
measure: a pickaxe made, alive, and no health lost to any empty vital (%), ordinary worlds by day where energy starts at 2, 300 steps, 50 episodes, mean of three seeds; against the upper bound with true counts and a hand-written sleep statement
value: 66.0
against: 84.7
n: 150
outcome: fail
lost_points: 18.7
links:
- rel: tested
  to: principle/body-tokens-that-precede-unexplained-pain-become-subgoals
- rel: instance
  to: problem/open-loop-skills
  weight: 1.0
  weight_basis: estimated
---
64, 84, 50% against 86, 84, 84% for the upper bound and 0% for cr4. Energy is never empty: the agent sleeps at step 31 for about 100 steps and wakes rested. Of 44 episodes that lose health, drink was empty in 43: both slots ran down during the sleep, and the agent hunts a cow while drink runs out, because card 188 restores one slot at a time and holds on to it, and its learned threshold starts on drink only at 1. Counting only losses with energy empty, as the card words the family, the agent scores 96, 94, 96% against 92, 94, 90%; the stricter measure was pinned before the run and the verdict stands on it ([card 191](../../experiments/191-delayed-effect-statements/card.md)).
