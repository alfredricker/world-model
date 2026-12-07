---
id: principle/closeness-carried-across-the-remembered-map
type: principle
title: The closeness of a goal that has a place is computed over the remembered map, each position worth the discount times its best neighbour where a step can be taken, and what stops a step is the move action's learned effect
status: tested
links:
- rel: addresses
  to: problem/open-loop-skills
  basis: shown
---
Value iteration inside the network (Tamar et al. 2016; [LITERATURE.md](../../LITERATURE.md)), the form the user set on 2026-10-05: only the next step and whether it brings the agent closer, built locally on the believed map. A map position is worth 1 where the agent would stand with the goal token at the goal's place; any other position is worth 0.9 times its best of four neighbours if a step can be taken onto it. The distance is computed, so what holds one step from the goal holds across the map, and a goal with no source on the map is worth nothing. Only the local quantity is learned: whether a step can be taken onto a token, read from the one-step model's answer about moves (CHARTER: properties are learned action effects). Each action is scored by the worth of the state the one-step model imagines for it, over all 17 actions; doing nothing is charged one step by the discount. The brain's counterpart: replay carrying a goal's value across place cells, and border cells marking where movement stops. Declared: the four-neighbour grid is the Crafter adapter's instance of neighbouring remembered places. Cards [210.1](../../experiments/210.1-closeness-carried-across-the-remembered-map/card.md) and [210.2](../../experiments/210.2-passability-from-what-moves-do/card.md): 99.1% of seen tokens reached, 99.0% with the kind out of view (card 209: 83.7% and 77.0%). Not covered: a goal nowhere in the map.
