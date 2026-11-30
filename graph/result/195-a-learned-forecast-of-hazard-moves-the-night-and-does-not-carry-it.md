---
id: result/195-a-learned-forecast-of-hazard-moves-the-night-and-does-not-carry-it
type: result
title: closing in and filling up when a learned forecast of hazard reads high takes a night from 7 to 28% survived, under an upper bound of 42%, and costs 13 points by day
card: '195'
model: model/cr5
env: environment/crafter
measure: stone pickaxe made and alive at step 400 (%), ordinary worlds where night falls, energy held, 50 episodes, mean of three seeds (measured after a no-go at the gate); cr5 with the forecast, the room and filling against cr5
value: 28.0
against: 6.7
n: 150
outcome: fail
lost_points: 13.4
links:
- rel: tested
  to: principle/a-forecast-of-hazard-sets-the-horizon-for-needs
- rel: tested
  to: principle/a-closed-room-from-learned-closing-and-opening-statements
- rel: instance
  to: problem/open-loop-skills
  weight: 1.0
  weight_basis: estimated
---
The card failed its gate on 16 worlds (upper bound 5 of 16 on unmodified steps where 6 were asked; the agent 2 worlds over cr5 where 4 were asked) and its main arms were then measured on 50. The forecast, from pooled encoder tokens with no label, scores AUROC 0.851, 0.864, 0.879 against 0.840, 0.847, 0.866 for true daylight. Night with energy held: 26, 26, 32% against 12, 4, 4% for cr5 and 42% for the upper bound with Crafter's clock as its forecast. Unmodified 400 steps: 12, 20, 26% against 2, 0, 0% and 30%. 600 daytime steps: 68, 74, 78% against 86, 86, 88%, because at full light the forecast reads high in 6 to 14% of frames and a room closed for nothing costs food and drink. A room is closed in 6 of 10 of the agent's night episodes and 3 of 4 of the upper bound's; where none is closed the agent knew no place. A calibrated forecast gives no lead: even true daylight reads high only 31 to 47 steps after dusk begins. Decision: revise ([card 195](../../experiments/195-hazard-forecast-and-proactive-shelter/card.md)).
