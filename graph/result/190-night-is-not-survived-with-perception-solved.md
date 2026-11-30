---
id: result/190-night-is-not-survived-with-perception-solved
type: result
title: an agent that reads every tile's true class and every zombie's true position survives a night in the open as rarely as cr4
card: '190'
model: model/cr4
env: environment/crafter
measure: stone pickaxe made and alive at step 400 (%), ordinary worlds where night falls, energy held, food and drink running, 16 episodes of seed 0 (the gate); the upper bound with true classes, zombie positions and vital counts, against cr4
value: 12.5
against: 12.5
n: 16
outcome: fail
lost_points: 0
links:
- rel: tested
  to: principle/hazard-field-from-pain-with-a-retreat-reflex
- rel: tested
  to: principle/clear-a-spoiler-with-a-learned-statement-when-retreat-fails
- rel: instance
  to: problem/open-loop-skills
  weight: 1.0
  weight_basis: estimated
---
The card meant to close the night with an encoder that holds its tokens in the dark, and stopped at its gate: the upper bound scores 2 of 16, as cr4 does, so no encoder can lift the judged family. The upper bound dies to zombies in 14 of 16 nights, having seen 78 of its 79 hits coming; Crafter keeps up to three zombies in each grassy chunk in the dark and replaces those defeated, and retreat and striking back do not last a night in the open. cr4's perception does cost it at night (11 of 62 creature hits unwarned, the spoiler query flags 84% of zombies in dark frames against 96% in bright ones, 34% and 2% in the noisiest cells), which changes how it dies, not whether. The script that recorded the learning episodes survives nights walled into stone ([card 190](../../experiments/190-night-robust-tokens/card.md)).
