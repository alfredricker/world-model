# Status

Overwritten each session. At most 40 lines.
- **Date:** 2026-11-29, `master`. Committed up to card 187 and the drafts of 188 and 189. **Uncommitted:** the cr3 adoption (ARCHITECTURE, `graph/model/cr3.md`),
  the results of cards 188 and 189 with `tools/card188/`, `tools/card189/`, the changes to `tools/card184/agent.py`, `run.py` and `tools/card181/record.py`,
  graph nodes, LESSONS and this file.
- **World:** **Crafter** (the user, 2026-11-29); Craftium is the portability target. **Architecture:** **cr3** = cr2 + cards 186 and 187, adopted by the user
  2026-11-29 ("adopt 186 and 187 as cr3"). **Rung 7**, Roadmap steps 4–8. Cards 181–189 were drafted by Gemini and run by Claude; each has an "as built" table.
- **cr3 in one line:** a label-free tile encoder (181) → two tokens per cell with a learned belief that each is still there (182.1) → statements by contrast (183)
  → backward chaining with a forward check (184) → statements revised over body and world conditions, kept across episodes (186) → sightings of moving tokens
  (185) → a hazard field from the pain signal, a retreat that interrupts the plan, paths that pay for hazard (187). Run with `--cr3`.
- **cr3, the two cards run together for the first time** (`runs/cr3/`, three seeds): table 100%; wood pickaxe 96, 96, 100%; stone pickaxe `92, 96, 96%`
  (cr2 96%: one world lower in seed 0); wood pickaxe unhurt with a zombie chasing 84, 80, 82% (cr2 32%); wood past a zombie's yard 98, 98, 96% (cr2 12%).
- **[Card 188](experiments/188-homeostatic-survival-and-goal-reweighing/card.md): pass (3 of 3) on families pinned at the gate, keep.** A scorer fitted on the
  pain signal names the body tokens that come before pain nothing nearby explains; "this slot shows a safe token" goes to the planner before the goal.
  - Held-out AUROC `0.88, 0.88, 0.87` (bar 0.85); it puts empty food, energy and drink highest with no item named.
  - 400 daytime steps, stone pickaxe made and alive: `94, 94, 94%` (cr3 0%; upper bound 94%). Food or drink starting at 2, 120 steps: `86, 90, 94%` (cr3 0%).
  - **The draft's long family, unmodified Crafter, is failed by every arm** (agent 2, 2, 0%; upper bound 2, 0, 0%): night, and no learned statement
    restores energy. The judged family holds full daylight and energy. Recorded play held too few empty vitals; a supplementary set was recorded.
- **[Card 189](experiments/189-ending-a-chase-by-clearing-spoilers/card.md): fail (2 of 3), keep.** System 1 retreats first and fires the learned statement
  that removes a flagged token in front (found with no class or combat rule) after 30 steps of retreat, when cornered, or once hurt.
  - Where no zombie is ever removed, stone pickaxe made alive: `60, 70, 70%` (cr3 38, 48, 58%; upper bound 64, 70, 74%). **The miss:** the bar is 80%, above
    the upper bound. Each zombie cleared costs a hit of 2 of 9 health.
  - Daytime evasion unchanged (unhurt 84, 78, 80% against 84, 80, 82%); cr3's other families identical. The drafted family was too easy for retreat alone
    (81%), so the judged family was changed at the gate.
- **Neither card changed `arch_version`.** Their code is behind flags: `--qb on --tb 0.05 --ts 0.17` (188) and `--clear approach --pain --kc 30` (189).
- **Open problems, in the order they now limit the agent:** (1) **night**: tokens written in the dark are noise, and no arm survives 400 unmodified steps;
  (2) **sleep**: a statement whose effect comes many steps after its action is not learned, so energy cannot be restored; (3) what a fight costs: no sword is
  wanted, health is not a condition; (4) a kept condition is never removed; (5) thresholds set by hand (hazard, retreat limit, body risk), and validation
  worlds overstated two of them; (6) "stone in front" and "free ground in front" cannot be suspected from learned tokens.
- **Next decision (the user's):** adopt cards 188 and 189 together as cr4? Then the next card: surviving a night (reading tokens in the dark), or a statement
  for sleep (an effect that arrives late).
- **Declared in this series:** the pose with facing; "asleep"; which token is which body slot; a pain signal (spoiler query, hazard kernel, body scorer);
  walking on the true map.
- **This Crafter install differs from the published rules:** table 2 wood, furnace 4 stone, a felled tree becomes grass, distances are Manhattan.
- **Setup.** Crafter, `graph.py`, `index.py`: `~/.cache/pypoetry/virtualenvs/worldmodel-iVGTe5yi-py3.13/bin/python`. Capped runs:
  `bash tools/card181/run.sh <seconds> python tools/card18N/<script>.py` (8 GB of RAM, half the GPU; every run in the series under 3 minutes; `qbody.py`
  needs `MEMMAX=12G`). `graph.py` and `index.py` need `bin/prun` in front. Result files carry every flag and family in their names.
