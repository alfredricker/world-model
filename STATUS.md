# Status

Overwritten each session. At most 40 lines.
- **Date:** 2026-11-28, `master`. Uncommitted: card 176 (done), card 175's write-up, fit and scoring scripts, five graph nodes, a correction note in
  card 174, one LITERATURE row, LESSONS. `runs/172/` holds 14.5 GB of per-step features, kept for the next card (cards 173–175 reused them).
  **Rung:** 6 tested on OGBench by card 169 (pass). **Architecture:** og5 (`90.5%` five-task mean; og4 `53.6%`), adopted by the user 2026-11-27.
  **World:** OGBench `visual-scene`. Portability tests paused. MiniGrid series (cards 161–167) complete.
- **Direction:** learned methods below, our conditions on top ([card 113](experiments/113-post-mortem-learned-stack/card.md));
  no reconstruction decoder ([card 145](experiments/145-a-state-that-changes-only-when-the-scene-does/card.md)); remove the scene
  model's hand-set rules, with the factoring learned from how the senses change, not only from touch (the user, 2026-11-27).
- **Card [168](experiments/168-consequence-trained-scene-world-model/card.md): fail (2 of 3), keep.** `SceneWNet`: five slots over
  frozen DINOv2 patches, trained on touch consequences. Mean pair accuracy `94.9%` (og4 `84.4%`). Slots and targets come from rules.
- **Card [169](experiments/169-zero-heuristic-event-bfs-on-ogbench/card.md): pass, keep (og5).** Event-level search over `SceneWNet`.
  Tasks 1–5: `98.7, 91.3, 97.3, 87.3, 78.0%`. Effects of a touch and two ordering guards are written code.
- **Card [170](experiments/170-effects-imagined-by-the-scene-model/card.md): fail at the gate, revise.** Effects taken from the model,
  no guards: short chains level with og5, locked put-away `58%` against `81%` (separate samples of 100).
- **Card [171](experiments/171-transition-head-trained-on-its-own-chains/card.md): fail at the gate, revise.** Chain training and a
  pull's end as a range: locked put-away `64%` (card 170 `57%`, og5 `75%`; under 7 points is noise). Open fault: 11–15% of
  the model-driven search's touches go to parts already at the goal (og5 `1.8%`); cause not known.
- **Cards [172](experiments/172-factors-from-sparse-change-over-time/card.md), [173](experiments/173-tight-box-sparse-change-factors/card.md): fail at the gate, revise.** A frame mapped to a few bounded numbers, trained
  only to pick the near moment of an episode, pose given; no decoder, touch or label. 172 read every variable but did not factor. 173 (the
  user's design: temperature fixed, a cost on change between steps, a small state) gave a factor per variable in one fit.
- **Card [174](experiments/174-do-the-five-factors-hold/card.md): fail, revise.** Five sizes and three seeds, each variable read through its own
  factor, 100 fresh episodes. Fits in half precision, `6.7 GB` of GPU at peak.
  - The held-out loss picked 6 coordinates (within noise). Seeds 0 and 1 meet every bar: read at AUROC `0.973–0.991` (card 168's
    slots `0.984–1.0`), `79–96%` of change in own factor. **Seed 2 lost the cube.** The loss ranks the three seeds by factoring (hint).
  - The lock factors move `10–14%` of a flip while the hand is on a button.
- **Card [175](experiments/175-a-cost-on-correlated-coordinates/card.md): fail at the gate, revise; stopped by the user.** A cost on correlation
  between coordinates, from step one, left 3 of 6 coordinates and 3 of 5 variables with a factor (4 without it). Kept: with a variable's
  factors pooled, the fits at 8, 12 and 16 coordinates give every variable a factor (one seed each). The cube's x is readable, not learned.
- **Card [176](experiments/176-every-variable-in-every-seed-at-8-or-12/card.md): pass at 12 coordinates, keep.** Six seeds each at 8 and 12, fresh episodes, pooled scoring.
  At 12 every variable has a factor in 6 of 6 seeds, mean reading `0.977–0.993` (slots `0.984–1.0`); at 8 the cube is lost in 2 of 6.
  The bars are met on the mean, not per seed. Bad fits rank worst on held-out loss at every size, by gaps too small for a threshold.
  The cube is weak because the objective gains little from it (`0.02` nats; its second axis `0.005`).
- **Next decision (the user's).** og5 and its rules stay; the label-free state is not yet used by the agent.
  1. The 12-coordinate factors in place of the slot rule in og5's `SceneWNet` (the user's option 3). Not drafted.
  2. Planner: locate card 171's needless touches. 3. CHARTER's ladder still lists rungs 3–6 as "sketch".
- **Setup.** Project `.venv` runs MiniGrid; `graph.py`, `index.py` and OGBench use
  `~/.cache/pypoetry/virtualenvs/worldmodel-iVGTe5yi-py3.13/bin/python`. OGBench runs go through `bash tools/card176/run.sh <seconds> python ...`
  (capped: 8 GB of RAM, half the GPU; not executable). EGL via `runs/143/glvnd.txt`.
