---
id: principle/closeness-by-propagation-over-token-goals
type: principle
title: The closeness of an action to a token goal is 1 when the goal is observed next and otherwise a discounted share of the best closeness from the next state
status: tested
links:
- rel: addresses
  to: problem/open-loop-skills
  basis: claimed
---
Goal-conditioned temporal-difference learning with hindsight goals (HER; [LITERATURE.md](../../LITERATURE.md)), with a goal's holding read from tokens and the maximum taken over actions the data supports. Tested in [card 202.2](../../experiments/202.2-closeness-by-propagation/card.md) over card 181's tokens and the bank read as a map, and it failed its gate: the closeness falls off with distance (rank correlation 0.41 after 800 seconds, the contrastive form 0.11) but barely differs between the moves of one state, because one recorded outcome a step teaches little about what an action does to the tokens around the agent. Read over the imagined next state of each action instead of the action's name ([closeness of an imagined next state](closeness-of-an-imagined-next-state.md), card 209) the same objective reaches 96.4% in view. The hand-built form over a believed map passed in card 067. From memory it stays flat (0.6 at 8 and at 12 cells) whether the target takes the best of 17 imagined actions or only the action the data took next (card [209.3](../../experiments/209.3-closeness-target-from-the-datas-own-actions/card.md): 72.5% and 58.6% from the bank alone); the recordings do not walk back to remembered tokens, so nothing in them anchors it. Card [210](../../experiments/210-hindsight-only-for-what-the-state-holds/card.md) found the floor: a goal the state does not locate is valued 0.6 (met at 0.01 to 0.19), because a never-met goal's value is only copied from the next state's and the target's maximum, or an upper expectile, lifts each copy; hindsight kept only for tokens the state holds lowers it to 0.51 to 0.60, the mean in place of the maximum to 0.2.
