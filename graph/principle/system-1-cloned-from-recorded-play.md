---
id: principle/system-1-cloned-from-recorded-play
type: principle
title: System 1 as one network that copies recorded play from tokens and memory, given a goal that followed or none
status: tested
links:
- rel: addresses
  to: problem/open-loop-skills
  basis: claimed
---
Behaviour cloning with hindsight goals (Andrychowicz et al. 2017; [LITERATURE.md](../../LITERATURE.md)): the policy is trained to give the recorded action from the encoder's tokens, the agent's pose and its token bank, with a goal token that did follow or no goal. Tested in [card 202](../../experiments/202-hindsight-system1-policy/card.md) in Crafter on play recorded from a script that reads the true map, and it failed its gate: single actions are copied (87%), walks are not, and neither the demonstrator's answers on the learner's own states nor a goal token repaired them. The demonstrator chooses each move from a map and private draws the learner does not have, so several moves fit what the learner sees.
