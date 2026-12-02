---
id: principle/event-boundaries-from-a-sparsely-gated-state
type: principle
title: A recurrent state whose gate is penalised for opening changes only at events; the openings are the event boundaries and the state between them is the condition
status: tested
links:
- rel: addresses
  to: problem/state-across-time
  basis: claimed
---
GateL0RD and THICK (Gumbsch et al. 2021, 2024; [LITERATURE.md](../../LITERATURE.md)): condition slots updated through a gate with an L0 penalty, trained by a prediction objective, with no boundary detector and no threshold on change. Tested in [card 201](../../experiments/201-gated-events-and-memory-ablation/card.md) over card 181's tokens in Crafter with two objectives, and it failed its gate: the openings did not match the listed events (F1 0.32 and 0.31 against 0.58 for a threshold on the change of the body tokens), although the same backbone told the boundaries scored 0.93. What an opening is worth to a prediction loss is not which changes matter, and the L0 weight is a sensitive constant (one objective switched from open on 92% of steps to 0.3% within a factor of 1.4).
