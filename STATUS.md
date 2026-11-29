# Status

Overwritten each session. At most 40 lines.
- **Date:** 2026-11-29, `master`. Committed up to the first run of cards 181–183. Uncommitted: cards 182.1 and 184.1, cards 183 and 184 as run, `tools/card182`–`card184`,
  the corrections to cards 181 and 182, graph nodes (seven results, a principle, four abilities, `model/cr1`), ARCHITECTURE (cr1), LESSONS (pruned to 216 lines from 288) and this file.
- **World:** **Crafter** (the user, 2026-11-29); Craftium is the portability target. **Architecture:** **cr1**, the first Crafter version: cards 181–184.1, adopted by the user 2026-11-29 ("yes"); og6 is the last OGBench one.
  **Rung 7**, Roadmap steps 4–8. The series 181–184 (written by Gemini, run by Claude) is finished; two reviews by Gemini were acted on the same day.
- **[Card 181](experiments/181-crafter-perception-and-belief-test-bed/card.md): pass, keep.** Test bed (100 learning, 40 test episodes) and a label-free tile encoder.
  Corrected after review: the pair sampler no longer reads the simulator's daylight. Encoders `runs/181/enc_b_s{0,1,2}.pt` read static classes at night at
  `94.9, 92.9, 95.6%` by a day-fitted read-out (raw pixels 32%, DINOv2 56%, bar 80%; `98.2, 95.9, 98.6%` with the leak).
- **[Card 182](experiments/182-open-set-token-memory-with-learned-drift/card.md): fail, revised by [182.1](experiments/182.1-a-head-trained-on-both-tokens/card.md): fail (1 of 3), keep.**
  Two tokens per world cell and a head on its own re-observations. The review was right that the head overruled dark tokens it never trained on (up to 18 points);
  trained on both tokens it is level with naive last seen. Static kinds after a night are still `87.3, 90.0, 93.1%` (bar 95%): tokens written in the dark are
  misread, which is the encoder's. Creatures after 150 steps 96.5%; calibration 0.02. The review's "stale calm token" claim did not hold (1 of 38).
- **[Card 183](experiments/183-condition-statements-over-token-properties/card.md): fail (1 of 3, two narrowly), keep.** Effects from token changes an action
  makes 5 times as often as others; conditions by contrast in focal sets, each a linear property of a token. Precision `0.95` in three seeds, recall
  `0.86, 0.91, 0.91` (bar 0.90; true tokens 0.86); predicts success on new layouts at 0.99; F1 at 30 successes `0.95, 0.82, 0.63` (bar 0.80).
  A supplementary recording (`poke.npz`, 194 failed stone tries) lets it find "stone needs a pickaxe". Statements: `runs/183/statements_z_s*.pt`.
- **[Card 184](experiments/184-backward-chaining-over-token-memory/card.md): fail (1 of 3), revise.** Backward chaining over 183's statements, places from 182's
  memory, a forward pass on body tokens (`tools/card184/agent.py`). Remembered table: `100%` against 56% without memory. Wood pickaxe from a fresh start 96%.
  Stone pickaxe `0, 0, 100%` by seed: in two seeds 183's statement names the wood pickaxe in place of stone and wood. Forward check worth 100 points in two seeds.
  On true tokens the planner solves 98–100%. Family 4 (spoiler, drift) could not be built as a fair test in Crafter: untested.
- **[Card 184.1](experiments/184.1-statements-revised-by-the-agents-own-tries/card.md): pass 3 of 3, keep** (the user's choice of problem, with Gemini's
  second review). A statement that fires twice with its conditions met and no effect gets a new condition: the body slot whose token was never seen at
  its recorded successes and that the agent can change; the next try tests it. Stone pickaxe `100, 100, 100%` (was 0, 0, 100; oracle 100) at 7 extra
  steps; 100 of 100 added conditions are true requirements. Limits: too-strict conditions cause no surprise; world conditions are not suspected;
  revisions last one episode; the ranking by recorded failures was not needed (random suspect: 96, 96, 100%).
- **Open problems:** (1) tokens written in the dark (card 182.1); (2) no belief about a creature beyond its cell, so no test of drift or spoilers
  (card 184's family 4); (3) the limits of 184.1 above.
- **Next decision (the user's):** which open problem next. Claude suggests (2), belief about creatures beyond a cell; no card is drafted yet.
- **Declared in this series:** the pose with facing; "asleep"; which token is which body slot; a pain signal (spoiler only); walking on the true map.
- **This Crafter install differs from the published rules:** table 2 wood, furnace 4 stone, a felled tree becomes grass.
- **Setup.** Crafter, `graph.py`, `index.py`: `~/.cache/pypoetry/virtualenvs/worldmodel-iVGTe5yi-py3.13/bin/python`. Capped runs:
  `bash tools/card181/run.sh <seconds> python tools/card18N/<script>.py` (8 GB of RAM, half the GPU; every run in the series under 3 minutes).
