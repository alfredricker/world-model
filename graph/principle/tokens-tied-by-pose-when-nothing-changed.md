---
id: principle/tokens-tied-by-pose-when-nothing-changed
type: principle
title: A tile's token is tied to the same world place in another frame, only where nothing shows it changed
status: tested
links:
- rel: addresses
  to: problem/perception-from-narrow-signal
  basis: shown
  evidence: result/181-label-free-tile-tokens-read-at-night
---
The agent's pose says which view cell of one frame is the same world tile in another. An encoder is trained, with no labels and no decoder, to pick that tile out of all tiles of both frames in one softmax, so candidates under both lights compete (card 098.2). A tile is tied only if nothing shows it changed: for frames a few steps apart its pixels, for frames far apart that it was not changing against the step before or after. In Crafter a read-out fitted by day then reads static classes at night at 96 to 99% (raw pixels 32%, frozen DINOv2 56%). A penalty that pulls a tile's tokens together across frames reads static classes as well and erases creatures, whose tiles are tied to the ground they leave ([card 181](../../experiments/181-crafter-perception-and-belief-test-bed/card.md)). Cows at night are still read at about half.
