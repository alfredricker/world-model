# Status

Overwritten each session. At most 40 lines.
- **Date:** 2026-11-29, `master`. Committed up to card 184.1 and cr1. **Uncommitted:** cards 185–187 with `tools/card185/`, `card186/`, `card187/`, the changes to
  `tools/card184/agent.py` and `run.py`, `tools/card181/record.py` and `run.sh`, ARCHITECTURE (cr2), graph nodes, LESSONS and this file.
- **World:** **Crafter** (the user, 2026-11-29); Craftium is the portability target. **Architecture:** **cr2** = cr1 (cards 181–184.1) + card 185, adopted by the
  user 2026-11-29 ("adopt card 185"). **Rung 7**, Roadmap steps 4–8. Cards 181–187 were drafted by Gemini and run by Claude; each has an "as built" table.
- **cr2 in one line:** a label-free tile encoder (181) → two tokens per cell with a learned belief that each is still there (182.1) → statements found by
  contrast, conditions as properties of tokens (183) → backward chaining with a forward check (184) → a failed try names the missing condition (184.1) →
  sightings of moving tokens with a learned belief over a region (185).
- **[Card 186](experiments/186-persistent-and-world-condition-revision/card.md): fail (2 of 3), keep.** The revision of 184.1, widened: suspects among body slots
  **and tokens near the agent**, ranked by the recorded failures that resemble now; what a working retry confirms is kept and **carried across episodes**.
  - "A table near" deleted from both pickaxe statements: `94, 96, 96%` (184.1's revision 0%; oracle 98%); 213 of 213 kept world conditions true.
  - Chains of 5 worlds: surprises zero from episode 3, steps equal to the intact oracle (50), no false condition. **The miss:** episodes 2–5 average
    `0.175, 0.10, 0.075` surprises against a bar of 0.1, since a condition is found only once it is violated.
  - The world changed (a stone pickaxe needs a stone sword): `100, 100, 97%` in episodes 3–5 (no revision 0%), 70 of 70 kept conditions true, cr2's families unchanged.
- **[Card 187](experiments/187-threat-interruption-and-path-aware-danger/card.md): fail (2 of 3), keep.** A hazard field read from the pain signal, a retreat that
  interrupts the plan (System 1) and paths that pay for hazard. Three hand-set numbers, chosen on validation worlds.
  - A zombie added 5–7 cells away in an ordinary world, wood pickaxe with no health lost: `84, 80, 82%` (cr2 32%; upper bound 86%). **The miss:** the bar is 85%.
    The goal is taken up again after 107 of 108 interruptions. Retreat does not end a chase; Crafter ends it by removing zombies by day.
  - The only tree behind a zombie's yard, 18 steps through and 24 round: `98, 98, 96%` unhurt (cr2 12%). cr2's families unchanged; System 1 under 0.15 ms a step.
  - One criterion changed at the data check: 5a is scored unhurt, not alive (cr2 finishes alive in 90–96%).
- **Neither card changed `arch_version`.** cr2's revision is still 184.1's; 186's and 187's code is behind flags (`--revise world`, `--s1 on --ti 0.5 --tr 0.15 --lam 10`).
- **Found on the way:** Crafter is not repeatable from its seed (it removes a creature chosen from a set ordered by memory address). `run.py` now orders creatures
  by position, so cr2's fresh-start numbers are fixed: wood pickaxe 96%, stone pickaxe 96% in each seed (card 185 reported 100 from one run).
- **Open problems:** (1) nothing ends a chase: the agent neither fights nor loses a pursuer (a learned "strike a zombie in front" statement exists, reliability
  0.30, and nothing wants it); (2) the agent dies in long episodes: nothing keeps food, drink and sleep up; (3) tokens written in the dark (182.1);
  (4) a kept condition is never removed, and one that is too strict causes no surprise; (5) what being hurt costs against a step is set by hand;
  (6) "stone in front" and "free ground in front" cannot be suspected from learned tokens.
- **Next decision (the user's):** adopt cards 186 and 187 together as cr3? Two drafts ready: [Card 188](experiments/188-homeostatic-survival-and-goal-reweighing/card.md) (P12/P18 body-state spoilers & staying alive) and [Card 189](experiments/189-ending-a-chase-by-clearing-spoilers/card.md) (P12/P21 ending a chase by clearing spoilers).
- **Declared in this series:** the pose with facing; "asleep"; which token is which body slot; a pain signal (spoiler query and hazard kernel); walking on the true map.
- **This Crafter install differs from the published rules:** table 2 wood, furnace 4 stone, a felled tree becomes grass, distances are Manhattan.
- **Setup.** Crafter, `graph.py`, `index.py`: `~/.cache/pypoetry/virtualenvs/worldmodel-iVGTe5yi-py3.13/bin/python`. Capped runs:
  `bash tools/card181/run.sh <seconds> python tools/card18N/<script>.py` (8 GB of RAM, half the GPU; every run in the series under 3 minutes).
  `graph.py` and `index.py` need `bin/prun` in front. Result files of card 187 carry every flag and family in their names.
