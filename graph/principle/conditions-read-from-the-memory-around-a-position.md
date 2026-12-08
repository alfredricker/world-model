---
id: principle/conditions-read-from-the-memory-around-a-position
type: principle
title: A statement's world condition may read the set of tokens remembered around a position, fitted to the successes and failures of the statement's own action, and is read here, at remembered positions and on an imagined effect
status: tested
links:
- rel: addresses
  to: problem/prior-over-unseen-state
  basis: shown
---
Card 183's condition is one token with a linear property in a fixed region. This one reads every token within some cells of a position (its vector, where it is, or that nothing is known there) as a set whose tokens attend to each other, and gives the chance that the action taken there has the effect. A symbol as the classifier of the states in which an action succeeds (Konidaris, Kaelbling and Lozano-Pérez 2018; [LITERATURE.md](../../LITERATURE.md)), with the brain's counterpart in contexts learned as configurations of cues (Rudy and O'Reilly 2001). Fitted in hindsight at positions the agent reached later, it can be asked of positions the agent has not stood on, and those answers are the sources of the closeness over the map ([principle](closeness-carried-across-the-remembered-map.md)).

Card 211 tested it on two statements. "Standing at p shows a token of code k that memory does not hold" is found (AUROC 0.94 for a tree against 0.75 for the best one-token condition) and acted on (a forgotten tree or water found in 92.5% of trials against 37.5%). "Sleep is followed by pain" is not: fitted on pain the reader took being dug into stone for being walled in, though fitted on the simulator's label it reads the wall at 0.99. The form holds; a condition's cause needs tries that vary it alone.
