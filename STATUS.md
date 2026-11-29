# Status

Overwritten each session. At most 40 lines.
- **Date:** 2026-11-29, `master`. Cards up to 176 are committed. Uncommitted: cards 177–179 (done), card 180 (abandoned), cards 181–184 (drafted),
  their scripts, seven graph nodes, and 2026-11-29 edits to ARCHITECTURE (og6), CHARTER, AGENTS, LITERATURE, LESSONS and this file.
- **World:** **Crafter** (the user, 2026-11-29: dropped Craftium draft 180 to build the portable `(p, z, t)` token-memory, property-statement and
  backward-chaining brain in Crafter first; Craftium stays as portability target, probe notes in `runs/180/ctl.json`). OGBench `visual-scene` is history (og1–og6).
  **Architecture:** **og6**, adopted 2026-11-29 at a stated loss. **Rung:** 2–6 judged on `visual-scene`; **rung 7 is next, in Crafter** (P2, P10, P12, P21, P3).
  Roadmap: first step not built is step 6 (belief over conditions), followed by steps 4–5 (property statements without fixed slots) and 7–8 (backward chaining).
- **Direction:** learned methods below, our conditions on top ([card 113](experiments/113-post-mortem-learned-stack/card.md)); no reconstruction decoder
  ([card 145](experiments/145-a-state-that-changes-only-when-the-scene-does/card.md)); open-set `(p, z, t)` pose-anchored token memory with learned drift
  and `if X then Y` backward chaining over token properties (no fixed slots, no special occlusion flags; the user, 2026-11-29).
- **og6** ([card 179](experiments/179-shut-by-two-clusters-and-a-cut-for-distant-frames/card.md), fail on 1 of 3, kept). og5 with fixture targets from the
  12-number label-free state (cards 173–176). Live tasks 1–5: `98, 84, 98, 96, 76%`, mean `90.4%` (og5 `90.4%`); reading `93.0%` (og5 `94.9%`).
  - **Known limits:** fixed-camera state, stateless single-frame reading, fixed 5 slots, hand-set places/cube tracking/written planner effects.
- **Card [180](experiments/180-a-belief-test-bed-in-craftium/card.md): abandoned** before running (the user, 2026-11-29). Control probes (`runs/180/ctl.json`)
  kept: 14.5 decisions/s, digging 7/7, Craftium 0.0.1 place key broken.
- **Active series (drafts, waiting for user approval to start Card 181):**
  - **[181](experiments/181-crafter-perception-and-belief-test-bed/card.md) (draft, active):** Crafter perception & belief test bed. Stress-tests lighting-invariant
    label-free `(p, z, t)` world tokens + decoupled HUD/body tokens (day/night, tables, mobs) and measures exact belief bounds on true visible state.
  - **[182](experiments/182-open-set-token-memory-with-learned-drift/card.md) (draft):** Open-set `(p, z, t)` token memory with self-supervised persistence/drift
    $P(\text{unchanged} \mid z, \Delta t)$ and calibrated uncertainty (P2, P10, P5); zero Crafter-specific brain code, no fixed slots or special flags.
  - **[183](experiments/183-condition-statements-over-token-properties/card.md) (draft):** Contrastive `if X then Y` condition statements over token properties
    (`∃ token near agent with q(z)` + body conditions + spoilers) with P19 sample-efficiency curve (10–300 occurrences; P12, P3, P19).
  - **[184](experiments/184-backward-chaining-over-token-memory/card.md) (draft):** Backward chaining over Card 183's statements querying Card 182's `(p, z, t)`
    memory, plus abstract forward checks (one statement at a time) for resource depletion and spoilers (P12, P21, P2, C4).
- **Next decision (the user's):** approve [card 181](experiments/181-crafter-perception-and-belief-test-bed/card.md) for Claude to run the Crafter perception + belief gate and test bed.
- **Setup.** Project `.venv` runs MiniGrid; `graph.py`, `index.py` and OGBench/Crafter use `~/.cache/pypoetry/virtualenvs/worldmodel-iVGTe5yi-py3.13/bin/python`
  (capped per CHARTER rule 5). Craftium uses `tools/card107/cprun`. `runs/172/` holds 14.5 GB of old OGBench features no current card needs.
