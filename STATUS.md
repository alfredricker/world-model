# Status

Overwritten each session. At most 40 lines.
- **Date:** 2026-11-29, `master`. Cards up to 176 are committed. Uncommitted: cards 177–184, `tools/card177`–`card183`, graph nodes for 177–182,
  and the edits of 2026-11-29 to ARCHITECTURE (og6), CHARTER, AGENTS, LITERATURE, LESSONS (278 lines: over its limit, needs a prune) and this file.
- **World:** **Crafter** (the user, 2026-11-29; cards 181–184 written by Gemini after a conversation with the user and handed to Claude to run:
  "get to work on the series"). Craftium is the portability target; [card 180](experiments/180-a-belief-test-bed-in-craftium/card.md) is abandoned,
  its control probes kept in `runs/180/ctl.json`. OGBench `visual-scene` is history (og1–og6).
  **Architecture:** **og6** (the `visual-scene` agent). Nothing acts in Crafter yet, so no new version. **Rung 7**, Roadmap step 6.
- **Direction:** learned methods below, our conditions on top; no reconstruction decoder; open-set `(p, z, t)` tokens placed by the pose, a
  token memory with learned drift, `if X then Y` statements over token properties, backward chaining (the user, 2026-11-29).
- **[Card 181](experiments/181-crafter-perception-and-belief-test-bed/card.md): done, pass 3 of 3, keep.** The test bed: 100 learning and 40 test
  episodes of scripted play with 15% random actions (`runs/181/train.npz`, `test.npz`; 95,323 steps), returns of a cell to view, three belief arms.
  - Belief on true state: last seen is 99.9–100% on static kinds; on creatures it is 0.9% after 150 steps and the best answer is the ground (72%).
  - A tile encoder with no labels (`runs/181/enc_s{0,1,2}.pt`): a read-out fitted by day reads static classes at night at `98.2, 95.9, 98.6%`
    (raw pixels 32.2%, frozen DINOv2 56.1%). Tiles are tied across frames only where nothing shows they changed; a pull between frames erased cows.
  - Limits: cows at night read at 46–65%; "seen" in the bed uses the renderer's noise share (truth, scoring only).
- **[Card 182](experiments/182-open-set-token-memory-with-learned-drift/card.md): done, fail (1 of 3), decision revise.** A memory keyed by world
  cell with two tokens per cell (last calm look, last look of any clarity) and a head trained on its own re-observations.
  - Passes: creatures after 150 steps `96.5%` in three seeds (naive last seen 48%; card 181's bound 72%, beaten because the memory keeps the
    ground under the creature); calibration 0.022–0.024 (bar 0.06).
  - Fails: static kinds 51–150 steps out of view `91.4, 85.6, 93.1%` against 100% (bar: within 5); after a dark interval 80–91% against 97.8% in
    daylight. 118 of 125 wrong tokens on held-out episodes were written under light below 0.5. By day the memory is within 2.2 points of the bound.
  - Declared: the agent knows it is asleep (nothing is written then).
- **[Card 183](experiments/183-condition-statements-over-token-properties/card.md): draft, data check done, gate not run.** Seven interactions have
  30 successes and 30 failed tries (two placements, four makes, place_stone). **`collect_stone` has 1,081 successes and no failed try**, so "needs a
  pickaxe" cannot be found by contrast on this data; iron tools are never made (0 of 100 episodes).
- **[Card 184](experiments/184-backward-chaining-over-token-memory/card.md): draft, not started.**
- **This Crafter install differs from the published rules:** table 2 wood, furnace 4 stone, a felled tree becomes grass.
- **Next decisions (the user's):**
  1. Card 182's revision: fix tokens in the dark first (a perception card on card 181's encoder), or go on to 183 with the night loss stated.
  2. Card 183: add a recording that tries `do` on stone without a pickaxe, or score that condition as "untested".
- **Setup.** Crafter, `graph.py`, `index.py`: `~/.cache/pypoetry/virtualenvs/worldmodel-iVGTe5yi-py3.13/bin/python`. Capped Crafter runs:
  `bash tools/card181/run.sh <seconds> python tools/card18N/<script>.py` (8 GB of RAM, half the GPU; every run so far under 60 s).
  Craftium: `tools/card107/cprun`. `runs/172/` holds 14.5 GB of OGBench features no current card needs.
