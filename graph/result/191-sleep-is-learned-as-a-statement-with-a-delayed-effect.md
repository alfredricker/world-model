---
id: result/191-sleep-is-learned-as-a-statement-with-a-delayed-effect
type: result
title: sleep is learned as a statement whose effect arrives when control returns, and the planner uses it to keep energy up for 600 daytime steps
card: '191'
model: model/cr4
env: environment/crafter
measure: stone pickaxe made and alive at step 600 (%), ordinary worlds with full daylight held and food, drink and energy running, 50 episodes, mean of three seeds; against cr4, which has no statement for sleep
value: 86.7
against: 0.0
n: 150
outcome: pass
lost_points: 0
links:
- rel: tested
  to: principle/a-try-ends-when-control-returns
- rel: tested
  to: principle/body-tokens-that-precede-unexplained-pain-become-subgoals
---
86, 86, 88% against 0% for cr4 and 82, 86, 96% for the upper bound with true counts and a hand-written sleep statement. The learner finds the statement in every seed (499 of 509 recorded sleeps, no condition) and predicts the energy token at waking for all 177 held-out sleeps; cr4's 11 named statements and ten families are unchanged. The card's verdict is fail, on the second family as pinned ([low energy start](191-thirst-after-a-long-sleep.md)). The agent sleeps where it stands, and when it sleeps depends on a threshold inside the scorer's noise between seeds ([card 191](../../experiments/191-delayed-effect-statements/card.md)).
