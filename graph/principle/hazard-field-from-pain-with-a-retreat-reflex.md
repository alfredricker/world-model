---
id: principle/hazard-field-from-pain-with-a-retreat-reflex
type: principle
title: A hazard field read from the pain signal interrupts the plan with a retreat and is paid for along every path
status: tested
links:
- rel: addresses
  to: problem/open-loop-skills
  basis: shown
  evidence: result/187-a-retreat-keeps-the-agent-unhurt-under-a-chasing-zombie
- rel: addresses
  to: problem/prior-over-unseen-state
  basis: shown
  evidence: result/187-paths-that-pay-for-hazard-go-round-a-zombies-yard
---
The hazard of a cell is how often health fell in recorded play with a flagged token at that distance, for tokens in view and, spread over where each is believed to be, for sightings of tokens that move. A fast check before planning takes the cheapest way to a cell of low hazard when the agent's own cell is over a threshold and hands back to the planner below a lower one; walking minimises steps plus a weight times hazard. In Crafter this keeps the agent unhurt in 82% of worlds with a chasing zombie (32% without) and sends it round a zombie's yard (97% against 12%). It does not end a chase, and its three numbers are set by hand ([card 187](../../experiments/187-threat-interruption-and-path-aware-danger/card.md)).
