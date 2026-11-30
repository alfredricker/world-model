---
id: result/193-a-closed-room-keeps-creatures-out-and-the-night-is-still-lost
type: result
title: an agent that closes itself into a room with learned statements is safe from creatures inside it and survives a night no more often
card: '193'
model: model/cr5
env: environment/crafter
measure: stone pickaxe made and alive at step 400 (%), ordinary worlds where night falls, energy held, 16 episodes of seed 0 (the gate); cr5 with the room against cr5
value: 12.5
against: 12.5
n: 16
outcome: fail
lost_points: 0
links:
- rel: tested
  to: principle/a-closed-room-from-learned-closing-and-opening-statements
- rel: tested
  to: principle/hazard-field-from-pain-with-a-retreat-reflex
- rel: instance
  to: problem/open-loop-skills
  weight: 1.0
  weight_basis: estimated
---
The card stopped at its gate. The closing and opening statements (place stone, collect stone) are found in every seed with no label, and inside a closed room creatures hit the agent 6 times in 7,510 steps, each on the step it opened the room. Survival does not follow. With true tile classes, zombie positions and counts the room takes the night family from 2 to 6 of 16 (bar 12); with learned tokens it stays at 2 of 16 (bar 10), unmodified 400 steps stay at 0 of 16, and 600 daytime steps fall from 13 to 11 of 16. Deaths move from creatures to hunger and thirst: two or more zombies stay in view for about 190 steps, nothing restores food or drink inside, and card 188 fills a slot only to "safe" and only once it is in danger. The threat trigger fires after the first hits, and 19 to 25 more land while the room is built; in 3 to 6 of 16 episodes the agent knows no place for one. By day the learned agent waits inside while skeletons it is walled off from stay in view ([card 193](../../experiments/193-path-hazard-and-barrier-shelter/card.md)).
