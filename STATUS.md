# Status

Overwritten each session. At most 40 lines.
- **Date:** 2026-12-01, `master`. Committed up to `9c1fa40` (card 196). **Uncommitted:** card 196's later gate work, card 197, `tools/card197/`, card 197.1, cards 200–207, `tools/card201/`.
- **World:** **Crafter**; Craftium is the portability target. **Architecture:** **cr5** = cr4 + card 191 (`--cr5`), standing baseline. **Rung 7**, Roadmap steps 2–8.
- **cr5's baseline numbers** (three seeds, 50 episodes, `runs/191/`): 600 daytime steps alive with stone pickaxe 86, 86, 88%; stone pickaxe 92, 96, 96%; unmodified Crafter score 9.9, 12.0, 11.8% (card 192; offline ceiling 14.3%).
- **Direction switch approved (2026-12-01): [card 200](experiments/200-post-mortem-foundational-gated-brain/card.md).** One learned state over frozen card 181 `(p, z, t)` tokens replaces the heuristic event tables; cards 201–207 drafted by Gemini.
- **[Card 201](experiments/201-gated-events-and-memory-ablation/card.md): no-go at its feasibility gate (seed 0), decision revise.** L0-gated condition slots over a token memory, two objectives head to head.
  - **Boundaries failed.** F1 on the gate's three event groups: arm B (multi-horizon contrastive) 0.32 with a gate open on 9% of steps; arm A (event-jump + change-weighted) 0.31 with a gate open on 79%; a threshold on the change of the body tokens 0.58; a gate always open 0.32. Bar: 0.15 above plain change.
  - **The test is passable:** the same backbone told the boundaries scores 0.93 (precision 0.89, a gate open on 7.6% of steps).
  - **Arm B gates weakly** (8 times as often at a listed event as on a quiet step; finds a third; cannot tell a health drop from a thirst tick). **Arm A is all or nothing** (92% of steps at an L0 weight of 0.05, 0.3% at 0.07).
  - **Kept:** the token bank with a learned read (static kinds as last seen, 99.5%; 0.47 ms a step; creatures within 4 cells AUROC 0.91 when trained with every token equal, 0.81 for the last-seen map); arm B's objective (probes of the state 0.95 ungated, one loss term).
  - **Found on the way:** a listed event is 6.8% of steps and some body token changes on 21.9%; body tokens repeat exactly and a digit moves one by 0.03–0.17; the death frame is not recorded; the table-memory measure has no room (last seen 0.99995).
  - **After the gate, on arm B's ungated state:** a probe on the frame's own tokens reads the ten conditions better than the state (0.99 against 0.95); the state predicts the next food or drink tick 0.09–0.15 above the frame. A threshold on the state's change scores F1 0.51 as a boundary detector (body-token change 0.58, the L0 gate 0.32) and is at chance (0.51) on a listed event against another body-token change.
  - GateL0RD as published shut every gate within 100 steps; four training choices were needed before a gate opened at test time (card 201, as-built table).
- **Next decision (the user):** approve, change or drop the redraft of [card 203](experiments/203-quasimetric-and-event-jump-dynamics/card.md) (draft, 2026-12-02, nothing run): one contrastive distance from (arm B's ungated state, its memory) to a goal given as one token, the episode's end included; three bars, each against the baseline that would pass it for the wrong reason. It depends on a state no card has passed (CHARTER rule 7), which needs the user's acceptance. Cards 202 and 204–207 still assume gate openings and wait for 203.
- **Earlier 193–197.1 summary:** 193 (room shelter, stop); 194 (urgency, keep not adopted); 195 (forecast, revise); 196 (unified rollout planner, gate failed); 197 (zero-rollout event table, no-go, revise); 197.1 (health slot + penalty, stopped at data checks, revise).
- **Declared in adapter (cr5 & 201+):** pose with facing; `(p, z, t)` tokens from card 181's encoder.
  **This Crafter install differs from the published rules:** table 2 wood, furnace 4 stone, a felled tree becomes grass, distances are Manhattan.
- **Setup.** Crafter, `graph.py`, `index.py`: `~/.cache/pypoetry/virtualenvs/worldmodel-iVGTe5yi-py3.13/bin/python` (`bin/prun` in front for the last two).
  Capped runs: `bash tools/card181/run.sh <seconds> python tools/card20N/<script>.py`; `CPUQ`, `MEMMAX`, `GPU_FRAC` set the caps.
  Card 201: `prep.py` (caches in `runs/201/cache/`, 3.8 GB a seed), `datacheck.py`, `gated.py --arm A|B|ub --lam <w> [--val]`, `diagnose.py`, `statecheck.py`, `collect.py`.
