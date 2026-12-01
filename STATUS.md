# Status

Overwritten each session. At most 40 lines.
- **Date:** 2026-11-30, `master`. Committed up to `9c1fa40` (card 196). **Uncommitted:** card 196's later gate work, card 197 and `tools/card197/`.
- **World:** **Crafter**; Craftium is the portability target. **Architecture:** **cr5** = cr4 + card 191, adopted by the user 2026-11-30 ("adopt 191
  as cr5"). **Rung 7**, Roadmap steps 4–8. Cards 181–195 were drafted by Gemini (195 rewritten by Claude) and run by Claude; each has an "as built" table.
- **cr5 in one line:** cr4 + statements whose effect arrives late: a try ends when the agent has control again, which finds "sleep moves energy to
  full" with no label; cr4's planner and body maintenance use it unchanged. Run with `--cr5` (= cr4's flags and `--stm 191`).
- **cr5's numbers** (three seeds, 50 episodes, `runs/191/`): alive with the stone pickaxe after 600 daytime steps, every vital running: 86, 86, 88%
  (cr4 0%); cr4's ten families unchanged (stone pickaxe 92, 96, 96%; 400 daytime steps 92, 92, 94%; pursuers never removed 60, 70, 70%).
- **[Card 195](experiments/195-hazard-forecast-and-proactive-shelter/card.md) (a forecast of hazard; fill up and close in ahead): no-go at its gate; decision revise.**
  - The forecast is learned with no label from pooled encoder tokens: AUROC `0.851, 0.864, 0.879` (true daylight 0.840, 0.847, 0.866).
  - Gate (16 worlds): upper bound 9 and 5 of 16 (asked 8 and 6); agent 4 of 16 on the night family against cr5's 2 (asked 4 over). Then measured on 50 episodes,
    three seeds: night with energy held `26, 26, 32%` (cr5 12, 4, 4%; upper bound with the clock 42%); unmodified 400 steps `12, 20, 26%` (cr5 2, 0, 0%;
    upper bound 30%); 600 daytime steps 68, 74, 78% (cr5 86, 86, 88%).
  - What limits it: no room is closed in 4 of 10 nights (no place known); no lead (even true daylight reads high only after dusk begins); by day the
    forecast reads high in 6–14% of frames and a room closed for nothing costs food and drink. Behind `--fc toklag --fc-level p95`.
- **[Card 194](experiments/194-multi-vital-urgency-switching/card.md) (which body slot first): fail (1 of 3); keep, not adopted.** Slots ordered by 30-step risk, and the
  slots a sleep lowers made safe before it (added at the gate; the order alone loses 11 points). Energy starting at 2: `78, 84, 66%` (cr5 64, 84, 50%; upper
  bound 78%); two vitals low: `68, 64, 62%` (cr5 60, 64, 26%; upper bound 64%); 600 daytime steps no better. Behind `--urg 0.02 --pre`.
- **[Card 193](experiments/193-path-hazard-and-barrier-shelter/card.md) (a room the agent closes itself into): stopped at its gate.** Place stone and collect stone are
  found with no label as the statements that close and open a cell. Inside a closed room creatures hit the agent 6 times in 7,510 steps. Reacting to a
  threat with it does not carry a night (2 of 16 with and without). Its room code is what card 195 runs on. Behind `--c193`.
- **Earlier this series:** card 190 (an encoder for the night) stopped at its gate: night is lost by what the agent does, not what it sees. Card 192
  (unmodified Crafter) is the standing measure: Crafter score 9.9, 12.0, 11.8% with no goal given (ceiling 14.3% from recorded play), dead at about step 225.
- **Open problems, in the order they now limit the agent:** (1) **a place for a room wherever the agent is** (it needs stone two cells deep that it
  has seen); (2) **the body through a night**: nothing restores food or drink inside, and slots are filled only once in danger; (3) **a false alarm
  has no cost** in the agent's choice to close in; (4) body thresholds set by hand (drink started at 1 or 0); (5) nine achievements have no statement;
  (6) night perception gaps (card 190); (7) no sword is wanted before a fight; a kept condition is never removed.
- **[Card 196](experiments/196-unified-event-segments-and-condition-planner/card.md) (one planner ranked by belief; no `asleep` flag): gate failed on 5a** (status `draft`).
  Gate, seed 0, of 16 (6c, 6d, 5a, 600 days): cr5 12, 10, 14, 13; u196 13, 11, 9, 12; no world events 8, 4, 8, 11. `--u196`.
- **[Card 197](experiments/197-unified-condition-change-events-no-rollouts/card.md) (one event table, no rollouts): no-go at its gate; revise.**
  Data checks with the user's rule: creature pain 0.87/0.85, empty vital 0.81/0.785 (asked 0.80), sleep's drink at waking 88%. Gate of 16
  (6c, 6d, 5a, 600 days, 4b): cr5 12, 10, 14, 13, 16; u197 0, 0, 12, 0, 16 at 2.0 ms. Never sleeps: "stay" (~20 steps) beats "sleep, then
  stay" (~100) because chains of different spans are ranked by their belief product. Open for the user: how chains of different lengths
  are compared; whether the 5x rule (base near 0) stays. Cards 198 and 199 depend on 197 and were not started.
- **Declared:** the pose with facing; "asleep" (also the end of a try); which body slot is which; a pain signal; the true map for walking.
  **This Crafter install differs from the published rules:** table 2 wood, furnace 4 stone, a felled tree becomes grass, distances are Manhattan.
- **Setup.** Crafter, `graph.py`, `index.py`: `~/.cache/pypoetry/virtualenvs/worldmodel-iVGTe5yi-py3.13/bin/python` (`bin/prun` in front for the last two).
  Capped runs: `bash tools/card181/run.sh <seconds> python tools/card18N/<script>.py`; `CPUQ`, `MEMMAX`, `GPU_FRAC` set the caps (agent runs: 6 cores, 7 GB, no GPU, under 70 s).
