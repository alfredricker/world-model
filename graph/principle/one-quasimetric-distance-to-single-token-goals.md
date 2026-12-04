---
id: principle/one-quasimetric-distance-to-single-token-goals
type: principle
title: One contrastive, one-way distance from the state to goals given as single tokens, the episode's end among them
status: tested
links:
- rel: addresses
  to: problem/state-across-time
  basis: claimed
---
Temporal metric distillation (TMD; [LITERATURE.md](../../LITERATURE.md)): a state and a goal are mapped to one space, and a one-way (quasimetric) distance between them is trained only to pick, among many states, the one a goal followed. A goal is one token: a body token, a world token with its offset, or "the episode has ended". Tested in [card 203](../../experiments/203-quasimetric-and-event-jump-dynamics/card.md) over card 181's tokens with card 201's token bank, and it failed its gate on all three bars. What it did show: the distance to "ended" tells a night in the open from a night closed in. Used again, with the action added, as the critic of [card 202](../../experiments/202-hindsight-system1-policy/card.md).
