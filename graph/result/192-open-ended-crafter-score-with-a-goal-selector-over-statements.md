---
id: result/192-open-ended-crafter-score-with-a-goal-selector-over-statements
type: result
title: with no goal given, an agent that wants the effect of each learned statement in turn scores 11.2% on unmodified Crafter and dies at the first night
card: '192'
model: model/cr4
env: environment/crafter
measure: Crafter score (%, geometric mean over the 22 achievements of 1 + % of episodes that unlock it, less 1), 100 episodes of up to 1,000 steps from ordinary starts, nothing held, mean of three seeds; cr4 with card 191's sleep statement against cr4 without it, both with the selector
value: 11.2
against: 9.5
n: 300
outcome: fail
lost_points: 3.8
links:
- rel: tested
  to: principle/acting-by-chaining-learned-statements
- rel: tested
  to: principle/a-try-ends-when-control-returns
- rel: instance
  to: problem/open-loop-skills
  weight: 1.0
  weight_basis: estimated
---
9.9, 12.0, 11.8% against 8.4, 10.4, 9.7% without sleep, 11.4% for the upper bound with true perception, and a bar of 15%. The agent unlocks 9.7 achievements an episode in a life of about 225 steps; none of 300 episodes reaches step 1,000, and 85 to 91 of 100 deaths are to a creature, most in the dark. Nine of the 22 achievements have no statement, because recorded play holds under 30 of each, which caps the score at 14.3%. The agent sleeps where it stands: the killing hit comes while it is asleep in 3 to 12 of 100 episodes. On 400 unmodified steps with the stone pickaxe as goal it scores 2, 0, 0% (the upper bound 6%, the bar 70%). Published scores for scale: random 1.6%, DreamerV3 14.5%, human 50.5%, on longer episodes and with reward ([card 192](../../experiments/192-unmodified-crafter-benchmark/card.md)).
