---
id: principle/one-step-effect-of-an-action-on-tokens
type: principle
title: One network predicts, from the token state and an action, the next token at every map position, the next body tokens and the change of the agent's pose
status: tested
links:
- rel: addresses
  to: problem/open-loop-skills
  basis: claimed
---
DINO-WM's form (a frozen encoder, next tokens, the action joined to every position; [LITERATURE.md](../../LITERATURE.md)) over card 181's tokens and the bank read as a map, in the world's frame, with the pose's change predicted beside the tokens. It gives 80 token targets and a pose target for every recorded step, where a closeness had one outcome for one goal. Tested in [card 208](../../experiments/208-one-step-effect-on-tokens/card.md) and [card 208.1](../../experiments/208.1-one-step-effect-plain-likelihood/card.md), both no-go at their gates, and in card 208.2, which failed its criteria. Under squared error moves are learned (arrival AUROC 0.999 and 98 to 99% of blocked moves on seed 0 by day) and outcomes the state does not decide are not: it forecasts changes when they are weighted up and blurs them when they are not. Scored by the likelihood of the next code ([card 208.2](../../experiments/208.2-one-step-effect-likelihood-of-the-next-code/card.md)) it learns the interactions (90.3% of changed targets) and a calibrated chance at a cow, and loses the moves (42.8% of blocked ones) until the pose's error is a likelihood too: in [card 208.3](../../experiments/208.3-one-step-effect-every-term-a-likelihood/card.md) blocked moves 99.4% and changed targets 96.5% on three seeds, with the probability at a zombie 13 points high. Limits: a 25 x 25 grid read by convolutions, codes found at a tolerance, daylight only.
