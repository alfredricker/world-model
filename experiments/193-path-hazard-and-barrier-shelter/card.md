---
id: "193"
title: path-distance hazard and barrier shelter — topological safety and enclosing against persistent threats and while asleep
rung: 7
serves: [P12, P18, C4, C5, C6]
status: done
verdict: fail
arch_version: cr5
date: 2026-11-30
---

# 193: path-distance hazard and barrier shelter

Roadmap steps 6–8, rung 7. Closes the #1 and #2 blockers exposed by Cards 190–192: on unmodified Crafter, **even an oracle with true tile classes, zombie positions, and vital counts dies in 14 of 16 nights** (`12.5%` survival, mean death at step 216) because Crafter continuously spawns zombies in the dark and retreat + striking alone cannot outlast them; and `cr5` sleeps in the open, taking the killing hit while asleep in `3–12%` of episodes. Meanwhile, `cr5` already has learned statements that place and remove solid blocks (`place stone`, `collect stone`), and nothing in the hazard model or planner knows that a closed barrier cuts a pursuer's path.

## 1. Question

If Card 187's hazard field `D(c)` is computed over **walkable path distance** (`D_path(c)`) rather than raw Euclidean/Manhattan distance—so a sealed barrier gives `D_path(c) = 0`—and the agent can use its own **learned reversible obstacle-placing statements** to enclose itself when retreat/striking fails to end a persistent threat or before committing to a long unresponsive action (`sleep`), can `cr5` survive full Crafter nights and sleep safely without any Crafter-specific shelter rules? Rung 7; serves P12, P18, C4, C5 and C6.

## 2. What changes

One component: **topological hazard and barrier-shelter response** in `tools/card184/agent.py` (extending `field()` and System 1 / pre-commit safety). Perception (Card 181), memory (182.1, 185), statement learning (183, 191), revision (186), and `q_body` (188) are unchanged.

```
before (cr5)
  D(c) = max over sighted hazards of kernel(Manhattan_dist(c, s))   [ignores walls!]
    -> even behind solid stone, D(c) > 0.5 -> agent panics instead of recognizing safety
  threat responses: (1) retreat to low D(c), (2) strike back (Card 189)
    -> neither ends a night of respawning zombies (12.5% survival, even for oracle)
  sleep (Card 191): executed wherever the agent stands -> hit while asleep

after (193)
  1. Path-distance hazard D_path(c):
     bounded BFS from each sighted hazard over the declared walkability grid F;
     apply the SAME learned distance kernel along walkable path length d_walk(c, s).
     -> unreachable cells behind a closed wall have d_walk = inf -> D_path(c) = 0.
  2. Label-free reversible barrier statements (read once from learned statements + train F):
     barrier S_bar: front_after token is unwalkable (~F) in recorded play (e.g. place stone).
     breaker S_brk: front condition matches S_bar's front_after and turns it walkable (e.g. collect stone).
  3. Shelter mode (System 1 / pre-sleep):
     - Trigger A (persistent/multi-threat): retreat + clearing fails to clear danger
       (e.g. multiple hazards in view, recurring flee/pain, or low health under threat).
     - Trigger B (pre-commit safety): before firing a multi-step unresponsive statement
       (a bracketed statement like sleep) while in open space.
     - Action: find the nearest enclosable cell c* (fewest open walkable exits to the
       outside, preferring 1–2 exit nooks next to existing walls/water/trees; fallback
       3–4 exits if material is held), step into c*, and seal its exits with S_bar
       until c* is disconnected from outside threats (D_path(c*) = 0).
     - Exit: stay/sleep while outside remains hazardous; when safe (or waking with low
       outside hazard / daylight / urgent need), clear one barrier with S_brk to leave.
```

- **Zero Crafter rules in the brain:** The agent never names "night", "zombie", "stone", or "bunker". It only knows walkability `F` (declared in `cr1`), learned hazard tokens (`q_spoil`), learned statements that turn a cell unwalkable and back (`S_bar`, `S_brk`), and whether a statement commits the agent (`asleep` bracket, Card 191).
- **Reversibility prevents self-trapping:** Preferring a barrier statement `S_bar` paired with a currently fireable breaker `S_brk` (e.g., `place stone` when holding a pickaxe) guarantees the agent can leave its shelter once danger passes.

### As built (2026-11-30, approved by the user: "run / approve 193-194")

| Drafted | Built | Why |
|---|---|---|
| `D_path`: the learned kernel applied along walking distance | The kernel stays on cr5's distance; a flagged token's hazard reaches a cell only if the token could walk there within 8 steps (16 for a remembered sighting) over cells whose material can be walked on (`--dpath`) | With no wall in the way the field is exactly cr5's, so cr5's thresholds keep their meaning. A walking-distance kernel would have changed the field on open ground |
| Closing and opening statements read from the learned statements and the walkability of recorded play | As drafted (`tools/card193/datacheck.py`): a token "cannot be walked on" when recorded moves toward a cell showing it never move the agent | |
| The nearest cell with the fewest open exits; step in and seal its exits | A room of two cells in a line: from a cell `o`, the two cells beyond are free or can be opened with the opening statement, and with `o` closed at most four cells can be walked to. The agent walks to `o`, opens the two cells where they are not free, steps to the far one and back, and closes `o` | In Crafter the agent faces a free cell only by having stepped toward it. The last opening can therefore be closed only from a cell with free room behind it. One cell cannot be closed from inside; a line of two can. The recording script builds the same room |
| Trigger A: retreat and clearing do not end the threat | While retreating: two or more flagged tokens in view, or hurt twice within 60 steps with a flagged token near (`--smulti 2 --spains 2`) | |
| Trigger B: before a statement that takes control away | As drafted, when a room can be made within 12 steps walked; otherwise the agent sleeps where it stands, as cr5 | |
| Exit when safe, or on urgent need | The agent leaves when its plan needs the way out and Trigger A's condition has not held for 10 steps. Leaving on any body slot in danger was tried first | Leaving for a slot in danger opened the room one step after it closed (39 rooms closed, 38 left, in the first run) |
| Nothing else | Tried at the gate, on by default in `--c193`, off with `--no-srest`: with nothing wanted, the agent closes itself in, after bringing its body slots to their safest tokens | The threat trigger comes after the first hits; see the gate |
| Upper bound | `--cr5 --arm oracle --c193`: true classes, zombie positions and counts, a hand-written sleep statement | |

Code: `field()`, `reach()`, `sealed()`, `site_ok()`, `find_site()`, `build()`, `leave()`, `top_up()` in `tools/card184/agent.py`, all off without the flags (cr5 reruns unchanged); `tools/card193/datacheck.py`, `unit.py`.

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Threats move along walkable paths and are blocked by solid barriers (`D_path`) | holds (mobs blocked by walls/doors) | holds (zombies blocked by stone/trees/water) | holds (walls block hazards) | holds (safety barriers/gates) | general (uses declared walkability `F`) |
| Some learned actions make a walkable cell unwalkable, and another reverses it | holds (place/break block, close/open door) | holds (`place stone` / `collect stone`) | holds (toggle barriers/doors) | holds (close/open gate) | general (read from learned statements) |
| Enclosing a cell cuts paths from outside threats and protects unresponsive intervals | holds (cave/house shelter) | holds (nook/wall shelter, safe sleep) | holds (safe room) | holds (docking/safe bay) | general (topological isolation) |

## 3. Dependencies

- **`cr5`** (`cr4` + Card 191's delayed-effect `sleep` statement adopted).
- Existing learned statements (`runs/191/statements_z_s*.pt` or `cr5`), `tools/card184/agent.py`, `run.py`, and Card 190's night family (family 19 / 8a) + Card 192's unmodified Crafter families (Mode A family 17, Mode B family 22).

## 4. Data check

Run before the gate on seed 0 (`runs/181/train.npz` + `runs/191/statements_z_s0.pt`):
1. **Automatic barrier/breaker discovery:** Check which learned statements in all 3 seeds have an unwalkable `front_after` token (`S_bar`) and which have a matching walkable-producing breaker (`S_brk`). Confirm `place stone` + `collect stone` is discovered cleanly without labels, and check whether the agent already holds stone or can collect it before the first night (~step 160).
2. **Nook availability in ordinary starts:** Across 50 fresh Crafter worlds, measure how far the nearest 1-exit or 2-exit natural nook (bounded by stone, water, or trees) is from the agent at step 120–160, and how many barrier blocks are needed to disconnect it from outside space.
3. **Path-distance vs. Manhattan `D`:** Verify that `D_path(c)` runs in `< 1 ms/step` (bounded BFS radius 4–6) and reads `0.0` inside a sealed 1-cell enclosure with zombies 1–2 cells outside.

**Result of the data check** (`runs/193/datacheck.json`, `datacheck_b.json`, `unit.json`).

1. **The closing and opening statements are found with no label, in every seed.**

| Statement | Recorded moves toward a cell showing its front-after token | Share that moved the agent |
|---|---|---|
| place stone | 126 to 134 | 0% |
| place table, place furnace | 9, 1 | 0% (under 30 moves: not counted) |
| collect stone, collect wood, eat cow, the four unnamed | 860 to 10,600 | 91 to 100% |

   - One pair comes out: place stone closes a cell, and collect stone is the one statement whose front condition accepts the closed cell's token and leaves a token that can be walked on. Collect stone also gives the item place stone uses.
2. **A place to close is near in almost every world.** From the start cell of 50 fresh worlds, on the true map: a line of two cells that can be closed lies within 20 steps walked in 49 (median 9 steps; within 10 in 32). In 36 a pocket is there already and needs one stone held; in 49 it can be dug.
3. **The hazard inside a closed room.** With a zombie one cell outside the wall, cr5's field reads 0.62 at the agent's cell and retreat starts; limited to walkable cells it reads 0. The field takes 0.10 ms against 0.02 ms.

## 5. Feasibility gate

- **Upper bound:** Oracle (`--arm oracle --cr5`) with `D_path` and barrier shelter on **Family 8a** (Card 190's 400-step nightfall family, energy held, stone pickaxe) and **Mode A** (Card 192's 400-step completely unmodified Crafter, nothing held).
- **Trivial baseline:** `cr5` without `D_path`/shelter (scored `12.5%` on 8a in Card 190 and `2, 0, 0%` on Mode A in Card 192).
- **Go or no-go (seed 0, 16 episodes per family, under 5 minutes):**
  1. On **Family 8a** (400 steps with nightfall, energy held), the oracle upper bound jumps from `12.5%` (Card 190) to **$\ge 75\%$**, and `cr5 + shelter` reaches **$\ge 60\%$**.
  2. On **Mode A** (400 unmodified steps, nothing held), `cr5 + shelter` reaches **$\ge 50\%$** (against `cr5`'s `0%` at Card 192's gate) with **$< 5\%$** of sleeps taking a creature hit.
  3. **No self-trapping:** In at least `90%` of episodes where the agent shelters, it successfully exits its shelter and resumes acting after danger clears.

**Result of the gate: no-go. The card stops here; section 6 was not run.** Seed 0, the first 16 test worlds of each family; `runs/193/g_*.log`; each run under 15 s on 6 workers, 1.0 GB, no GPU. Cells give episodes with the goal made and alive at the end.

| Arm | 8a: 400 steps with night, energy held | Mode A: 400 unmodified steps | 600 daytime steps |
|---|---|---|---|
| cr5 | 2 of 16 | 0 of 16 | 13 of 16 |
| cr5, hazard only along walkable cells | 2 | 0 | 14 |
| cr5 with the room (threat and before sleep) | **2** | **0** | 11 |
| cr5 with the room, also when nothing is wanted | 1 | 0 | 10 |
| Upper bound | 2 | 1 | 15 |
| Upper bound with the room (threat and before sleep) | **6 (38%)** | 5 (31%) | 14 |
| Upper bound with the room, also when nothing is wanted | 2 | 3 | 15 |
| Bars | upper bound 12 of 16, agent 10 of 16 | agent 8 of 16 | |

1. **8a: the upper bound reaches 6 of 16 against the 12 asked; the agent stays at 2.** 2. **Mode A: 0 of 16 against 8.** 3. **Self-trapping:** the agent was never unable to open its room, but it waited inside until it starved (below).

**What works.**
- **A closed room keeps creatures out.** Over 7,510 steps spent in closed rooms across the six arms above with a room, a creature hit the agent 6 times, each on the step it opened the room.
- The statements are found without labels, and a room is closed in 7 to 11 of 16 episodes.

**Why night is still not survived** (from the episode logs).
1. **Deaths move from creatures to hunger and thirst.** On 8a the upper bound's deaths go from 14 to creatures and 0 to an empty vital, to 8 and 2; the agent's from 5 and 8 to 7 and 7. Nothing restores food or drink inside. Two or more zombies stay in view from about step 150 to step 340, drink lasts 180 steps from full, and card 188 restores a slot only to "safe" (about 6 of 9) and only once it is in danger. Drink first comes due at about step 147, as night falls.
2. **The threat comes before the room.** The trigger fires after the first hits. Walking to the place and the six actions that close it cost 19 to 25 more hits in 16 episodes. Closing in ahead when nothing is wanted (the last rows) puts the agent inside before dusk, and it then starves there.
3. **No place is known.** In 3 to 6 of 16 episodes no room is started: the agent knows cells only where it has looked, and a line of two that can be closed is not among them.
4. **By day the learned agent waits inside for nothing.** On 600 daytime steps it waits 530 steps in 16 episodes and three die of thirst or hunger there (13 of 16 falls to 11). The room is dug into stone beside tunnels, skeletons in the tunnels stay in view, and the leave rule counts flagged tokens in view, not those that can reach the door.
5. **Sleep is rarely inside.** A room can be made within 12 steps for few sleeps; on mode A the agent's hits while asleep go from 10 to 5, on 600 daytime steps from 5 to 8.

Settings were not tuned on test worlds. On validation worlds (16, seed 0, upper bound, 8a) 18 settings of the leave delay, the trigger count and the two additions gave 0 to 7 of 16 against 5 of 16 with no room.

## 6. Success criteria and prediction

Three seeds (`cr5` + Card 193), 50 fresh episodes per live family (100 for Mode B), capped under CHARTER rule 5 (`MemoryMax=8G`, CPU-only, each run under 5 minutes).

1. **Surviving nightfall — Family 8a (`P12`, `C4`):** On 400-step Crafter episodes with full day/night cycles (energy held, stone pickaxe), `cr5 + shelter` makes the pickaxe and survives to step 400 on **$\ge 70\%$** of episodes across 3 seeds ($\ge 65\%$ in every seed), against `cr5`'s `~12%`.
2. **Unmodified Crafter — Mode A & safe sleep (`P18`, `C6`):** On Card 192's **Mode A** (400 completely unmodified steps, nothing held, stone pickaxe), `cr5 + shelter` survives and completes on **$\ge 60\%$** across 3 seeds ($\ge 55\%$ in every seed, vs `cr5`'s `2, 0, 0%`), and creature hits while asleep drop by at least **70%** compared with `cr5`.
3. **No regression & speed (`C5`, `P17`):** All `cr5` daytime families (1–3, 4a, 4b, 5a, 5b, 6a-day, 6b, 6c, 7a-long) stay within **3 points** of `cr5`, and System 1 + planning stays under **20 ms/decision**.

Reported without a bar: **Card 192 Mode B** rerun (100 unmodified open-ended episodes per seed: Crafter Score, mean steps survived, 22-achievement table, death causes); share of episodes where shelter is entered and exited cleanly; whether any remaining night deaths are due to Card 190's measured perception gaps (noisiest cells / skeletons / arrows).

**Prediction.** Replacing Manhattan `D` with `D_path` and adding reversible barrier shelter should flip night survival from `~12%` to `70–85%` in one stroke—and immediately expose whether the remaining ~15–25% of night deaths come from running out of stone/pickaxe before dark, skeletons shooting over/into open nooks, or Card 190's outer-band noise. Mode B's survival should jump well past the first night (from ~225 steps toward 500–1,000), pushing Crafter Score near the 13-statement ceiling (`14.3%`).

**Budget:** ~15 minutes total across data check, gate, and 3-seed live runs (CPU-only, `< 2 GB` RAM, `< 3` min per run).

## 7. Result

**Fail at the gate; the main run was not made.** See section 5.

| | Result (seed 0, 16 worlds) | Compared with | Gate bar |
|---|---|---|---|
| 8a, upper bound with the room | 6 of 16 (38%) | upper bound 2 of 16 | 12 of 16 |
| 8a, cr5 with the room | 2 of 16 (12%) | cr5 2 of 16 | 10 of 16 |
| Mode A, cr5 with the room | 0 of 16 | cr5 0 of 16 | 8 of 16 |
| 600 daytime steps, cr5 with the room | 11 of 16 | cr5 13 of 16 | none; reported |
| Creature hits inside a closed room | 6 in 7,510 steps, all on the step the room is opened | | |
| System 1 with the room | 0.39 ms a step, worst 6.0 ms | cr5 0.14 ms | 20 ms |

## 8. Decision

**Stop.** The card asked whether closing itself in lets cr5 survive a night and sleep safely. A closed room does keep creatures out, and the agent finds the two statements that make one with no label. That is not enough: the same agent then dies of thirst and hunger in the room, is hit while it builds it, or knows no place for it. With true perception the room takes night survival from 2 to 6 of 16; with learned tokens it stays at 2, and it costs two episodes of 16 by day. The code stays behind `--dpath` and `--shelter`, off by default.

What a night needs, in the order the gate showed it:
1. **To be inside and provisioned before the threat.** Nothing tells the agent that hazard is about to rise, and card 188 fills a slot only to "safe". A forecast of hazard from what the agent sees (the frame darkens before the zombies come) would give both the moment to close in and the reason to fill up first.
2. **A leave rule over what can reach the door**, not over what is in view.
3. **Places remembered as places:** a room made once should be found again without the search.
