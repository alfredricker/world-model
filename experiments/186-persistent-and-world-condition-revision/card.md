---
id: "186"
title: persistent and world-condition revision — online discoveries survive across episodes and cover world conditions without erasing other skills
rung: 7
serves: [P11, P14, P15, P12, C5]
status: done
verdict: fail
arch_version: cr2
date: 2026-11-29
---

# 186: persistent and world-condition revision

Roadmap steps 5 and 8, rung 7 (and directly tests **P11: Revise without erasing**). Extends Card `184.1`'s episode-local, body-only revision so the agent can (1) suspect missing **world conditions** alongside body slots, (2) **confirm and persist** discovered conditions across episodes without corrupting other statements, and (3) adapt when a world rule changes while retaining all untouched skills.

## 1. Question

When a learned statement fails live with all stated conditions met—either because Card 183 missed a **world** or **body** condition, or because a rule of the world changed—can the agent discover the missing condition online, confirm and persist it across episodes without erasing unrelated skills, and recover the per-episode search cost? Rung 7; serves P11, P14, P15, P12 and C5.

## 2. What changes

One component: **statement revision and cross-episode consolidation** (`tools/card184/support.py` and the surprise handler in `tools/card184/agent.py`). Perception (Card 181), cell and region memory (Cards 182.1, 185), Card 183's initial statements, and `cr2`'s backward-forward planner are unchanged.

```
before (184.1 / cr2)
  statement fails twice with all stated conditions met
    -> suspect body slots only (never world regions)
    -> add condition for this episode only -> discarded at episode end (pays +7 steps every episode)

after (186)
  statement fails twice with all stated conditions met
    -> suspect BOTH:
         (a) body slots outside recorded-success support that a known statement can change
         (b) world regions (front, near1, near2) whose consistent recorded-success token support
             (present in >= 90% of successes, absent now) exists in memory or can be produced
    -> add top suspect as TENTATIVE condition; planner satisfies it and retries the statement
    -> if the retry SUCCEEDS: PROMOTE condition into the persistent statement bank (kept across episodes)
    -> if the retry FAILS: ROLL BACK tentative condition and try next suspect
    -> unrelated statements are never modified
```

- **World-condition support without labels:** Just as `184.1` stores each body slot's tokens at recorded successes, each statement stores a compact token support (representative vectors within `tau`) for each spatial region (`front`, `near1`, `near2`) that was consistently present at its recorded successes (`>= 90%` coverage). A region qualifies as a suspect when none of its current view tokens match that support, and either memory holds a matching token or a known statement produces it.
- **Confirmation before persistence (P11):** A tentative condition is written to the agent's persistent statement bank *only* after a live retry with that condition satisfied actually produces the statement's effect. Unconfirmed guesses are rolled back, preventing false conditions from poisoning later episodes.
- **No Crafter rules in the brain:** Suspects are pure token supports in `Z`-space; promotion and rollback depend only on whether the statement's predicted effect occurs.

### As built (Claude, 2026-11-29; the card above is Gemini's draft, approved by the user)

| The draft | As built | Why |
|---|---|---|
| A retry that fails rolls the condition back | A condition the statement's recorded failures point at stays while the next suspect is tested; one that nothing recorded points at is taken back. A retry that works keeps the condition under test and those kept beside it | A stone pickaxe needs wood, stone and a table. With strict roll-back each was tested with the others held only by accident, and 5 of 8 stone-pickaxe episodes at the gate failed |
| Suspects from recorded-success support | The same, ranked by how many recorded failed tries lacked the suspect **among the failures that resemble now** (none lacks anything present now). A suspect needs at least one | Over all failures, food ranked above stone for the stone pickaxe (91 against 79 of 266), because most failures were for the missing table. With the table present the order is wood 8, stone 7, food 4 |
| A surprise is two fires with no effect | A surprise is as many fires without the statement's own effect as its recorded reliability makes a 1-in-10 event (two for a reliable statement) | Eating a cow takes several hits (reliability 0.67); two misses were read as a surprise and false conditions were kept |
| Fallback suspects once recorded ones are exhausted | The statement is first set aside for 15 steps, as in cr2. If it fails again, any body slot a reliable statement can change from what it shows is tested, cheapest first, one at a time | A fallback condition rests on one success, so it should take a failure that persists |
| World-condition fallback for a changed rule | Not built: the changed rule of R3 adds a body condition | |
| R3 | Making a stone pickaxe also needs a stone sword. At no recorded success was one held, so the recorded support cannot name it | A change the fallback must find |

Also found on the way: **Crafter is not repeatable from its seed.** It picks the creature to remove from a set ordered by memory address. `run.py` now orders by position (`steady`), and every number in section 7 is from repeatable runs. Earlier cards' fresh-start numbers vary by an episode or two between runs for this reason.

Code: `tools/card186/support.py`, `tools/card184/agent.py` (`suspects`, `revise_world`, `promote`), `tools/card184/run.py` (`--revise world`, families 8 and 9 are R2 and R3).

### Portability check (CHARTER rule 9; portability tests paused, AGENTS)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| Statements store token supports from recorded successes | holds | holds | holds | holds | general |
| Spatial regions (`front`, `near1`, `near2`) around the agent's pose | near-reach / view frustum | holds | adjacent / screen | workspace / near-gripper | declared (Card 183) |
| A failed try can be repeated after changing one body or world condition | holds | holds | holds unless move is final | holds unless failure breaks object | general, with that limit |
| Persistent statement bank carries across episodes | holds | holds | holds | holds | general (GOAL P11) |

## 3. Dependencies

- `cr2` (Cards 181, 182.1, 183, 184, 184.1, 185): frozen encoders (`enc_b_s{0,1,2}.pt`), statements (`statements_z_s*.pt`), cell + region memory, and backward-forward planner.
- Card 184.1 (`tools/card184/support.py`, `agent.py`): existing body-only surprise revision baseline.

## 4. Data check

Run before the gate on Card 183's recorded successes (`train.npz` + `poke.npz`) and `cr2`'s 3 seeds:
1. Check how cleanly recorded-success world-region supports (`>= 90%` coverage within `tau`) recover true world prerequisites for `make_wood_pickaxe` (`table` in `near2`), `make_stone_pickaxe` (`table` in `near2`), `collect_wood` (`tree` in `front`), `collect_stone` (`stone` in `front`), and `place_furnace` (`ground` in `front`), and check false-positive rate on irrelevant regions.
2. Pin three live evaluation families (50 fresh episodes or 10 × 5-episode chains per seed):
   - **R1 (World-condition recovery):** Delete the world condition (`table` near) from `make_wood_pickaxe` and `make_stone_pickaxe` (or test `place_furnace` with its missing `front` condition from Card 183). Starting from a fresh world, the agent must fail, suspect the missing world region, navigate to/place the table, and succeed.
   - **R2 (Cross-episode persistence):** Run 10 independent 5-episode sequences per seed starting from Card 183's raw statements (where seeds 0–1 lack stone/wood on `make_stone_pickaxe`) plus R1's missing world condition. Track episode 1 vs. episodes 2–5 success, surprises per episode, and steps to goal.
   - **R3 (P11 rule-change transfer without erasure):** Wrap Crafter's step so one crafting/collection rule requires an extra condition present in the agent's vocabulary (e.g., `make_wood_pickaxe` additionally requires `stone >= 1`, or `collect_stone` additionally requires `table` near—pinned in the data check so the extra condition is reachable and falsifiable). Run 5-episode sequences to test online adaptation, then evaluate all untouched `cr2` families (1–3, 4a, 4b) using the adapted statement bank.

**Result of the data check** (`runs/186/support_*.json`; learned tokens, three seeds).

- **Tokens present at nine in ten recorded successes:** a table within one cell for both pickaxes (cover 0.98 and 1.00, every token of the cluster a table); a tree in front for collecting wood (0.95). With the table condition deleted, 320 of 320 and 252 of 266 unexplained failed tries lack that table.
- **Not found:** stone in front for collecting stone (present by true classes; with learned tokens only "stone within two cells", 0.99) and free ground in front for the furnace (no one kind of ground reaches 0.9, by true classes either). These two cannot be suspected.
- **Irrelevant but consistent:** grass near, for every statement (cover 0.92 to 1.00). It is rarely absent, and 3 to 30 failed tries lack it against 252 to 320 for the table.
- **Families, pinned.** R1: family 2 of card 184 (wood and stone pickaxes from a fresh start) with the world conditions deleted from both pickaxe statements. R2: 10 chains of 5 fresh worlds a seed, goal a stone pickaxe, from card 183's statements with R1's deletion; confirmed conditions are carried along a chain. R3: the same chains with the changed rule and card 183's statements, 600 steps an episode; then cr2's five families in the changed world, starting from the conditions the first chain kept.

## 5. Feasibility gate

- **Upper bound:** Oracle tokens (`true classes`) with world condition deleted (R1) and rule perturbed (R3), using the proposed revision + persistence rule.
- **Trivial baseline:** `184.1` (body-only, episode-local revision).
- **Go or no-go (16 episodes / 4 sequences per family, seed 0, under 3 minutes):**
  1. On R1 (missing world condition), `184.1` scores `<= 25%` while the oracle with world-suspect revision scores `>= 85%`.
  2. On R2, episodes 2–5 with persistence drop surprises to `0` and save at least 5 steps/episode over `184.1` on `make_stone_pickaxe`.
  3. On R3 (perturbed rule), the unrevised agent scores `<= 25%` while the oracle with revision adapts to `>= 85%` by episode 2.

**Result of the gate: go** (seed 0; run before Crafter was made repeatable).

1. R1, 16 episodes: body-only revision (card 184.1) 0%, the oracle with world suspects 100%, the learned agent 100% with 40 of 40 kept conditions true.
2. R2, 4 chains: surprises by position in the chain 3.75, 1.0, 0, 0, 0. The step saving over 184.1 could not be read from 4 chains.
3. R3, 10 chains: with no revision 0%; the oracle with revision 90% in episode 1 and 100% in episode 2.

The mechanism was changed at the gate on the failures described in the table above (roll-back, ranking, what counts as a surprise).

## 6. Success criteria and prediction

Three seeds (`enc_b_s{0,1,2}.pt`, `statements_z_s*.pt`), identical test worlds across arms, capped under CHARTER rule 5 (`MemoryMax=8G`, no GPU needed for live runs, each run under 3 minutes).

1. **World-condition discovery (`P14`, `P15`):** On R1 (missing world condition), the agent succeeds on **$\ge 85\%$** of episodes in every seed (against `<= 25%` for body-only `184.1`), and **$\ge 85\%$** of promoted world conditions are true requirements by Crafter's rules.
2. **Cross-episode persistence (`P11`):** On R2 (5-episode sequences), after episode 1, episodes 2–5 average **$\le 0.1$ surprises/episode** on the revised statements, match the intact oracle's step count within **2 steps** (eliminating `184.1`'s 7-step penalty), and promote **0** false conditions.
3. **Rule-change adaptation without erasure (`P11`, `C5`):** On R3 (one rule changed), the agent reaches **$\ge 85\%$** success by episodes 3–5 across all 3 seeds, and using the same persisted statement bank retains all untouched `cr2` families (1–3, 4a, 4b) within **3 points** of `cr2`, with planning under **20 ms/decision**.

Reported without a bar: whether the same mechanism can also prune a *too-strict* condition (e.g., seed 2's 3-wood `place_table`) if explored; number of rollbacks per episode.

**Prediction.** Criteria 1 and 2 should pass cleanly—world tokens like `table` in `near2` have high coverage at crafting successes, and confirmation-before-promotion directly prevents false persistence. The subtle risk is in R3: when a *new* rule adds a condition that was *not* consistently present in the old recorded successes (e.g., `stone >= 1` for `make_wood_pickaxe`), recorded-success support alone won't name it—the agent will need to fall back to general reachable suspects (any producible body/world token that differs from the failing state) when recorded-success suspects are exhausted. The data check should verify whether R3 needs that fallback.

**Budget:** ~5 minutes total across data check, gate, and 3-seed evaluation (CPU-only, `< 1.5 GB` RAM).

## 7. Result

**Fail, 2 of 3: criterion 2 misses one of its three parts.** `runs/186/`; each run under 25 s on 8 workers, 1.0 GB of RAM, no GPU. Seeds 0, 1, 2 throughout.

| | Result | Compared with | Bar |
|---|---|---|---|
| **1. R1**, success with the table condition deleted | 94, 96, 96% | body-only revision 0, 0, 0%; oracle 98% | 85% in every seed |
| kept world conditions that are true requirements | 72 of 72, 73 of 73, 68 of 68 | | 85% |
| **2. R2**, surprises an episode in episodes 2 to 5 | **0.175, 0.10, 0.075** | episodes 3 to 5: 0, 0, 0.03 | 0.1 |
| steps to a stone pickaxe, episodes 2 to 5 | 50.4, 49.4, 49.9 | intact oracle 50.4; 184.1 without carrying 53.8, 54.6 (seed 2's statement is right: 49.7) | within 2 of the oracle |
| false conditions kept | 0 of 40, 0 of 40, 0 of 20 | | 0 |
| **3. R3**, success in episodes 3 to 5 after the rule changed | 100, 100, 97% | with no revision 0%; oracle 97% | 85% |
| cr2's families in the changed world, from the kept conditions | table 100; wood pickaxe 96; two wood 100; 4a 100, 98, 100; 4b 100 | cr2: the same in each | within 3 points |
| planning | 0.16 ms a decision | | 20 ms |

1. **World conditions are found: pass.** The deleted table condition comes back for both statements. In seeds 0 and 1 the same episode also adds stone and wood to the stone pickaxe (card 184.1's case).
2. **Carried across episodes: fail on the surprise bar, pass on steps and on false conditions.**
   - The surprises left in episode 2 are discoveries episode 1 could not make: "a table near" for the stone pickaxe is only missed the first time the agent has its stone away from a table. From episode 3 there is none.
   - Carrying removes 184.1's cost of finding stone and wood again in every episode: 3.4 and 5.2 steps here.
3. **A changed rule, with nothing erased: pass.** In episode 1 the agent finds the new requirement in 95 to 130 steps: it tests the wood sword and takes it back, then tests the stone sword and keeps it. Every kept condition is a true requirement (30 of 30, 30 of 30, 10 of 10). Episode 2 succeeds in 80, 80, 90%.
   - cr2's other families run unchanged from the kept conditions. The stone pickaxe, whose rule changed, is made in 96, 100, 96% (cr2 in the old world: 96%), 3 to 12 steps slower for the sword.
   - With the new revision in place of 184.1's and no rule changed, cr2's families score the same or better (stone pickaxe 100, 100, 96% against 96, 96, 96%).

**Reported without a bar.** Conditions taken back: none in R1 and R2; 0.22 an episode in R3. Removing a condition that is too strict was not tried.

**What this does not show.**
- **A kept condition is never removed.** One that is too strict stays, and so would a false one.
- **A condition that nothing recorded points at is kept after one success.** A coincidence would keep a false one; none occurred: the 30 conditions kept this way are all true, and 33 others were tested and taken back.
- **World conditions need a token present at nine in ten recorded successes, and a recorded failure without it.** Stone in front and free ground for the furnace are not found. A changed rule that adds a world condition was not tried.
- **The agent dies in long episodes.** The failures in R1 to R3 are deaths after 170 to 240 steps, most while exploring; nothing keeps it alive.
- "Across episodes" is a chain of 5; cr2's families started from the first chain's conditions.

## 8. Decision

**Keep.** The revision of card 184.1 is replaced by this one: suspects among body slots and world regions ranked by the recorded failures that resemble the present, a condition kept once a retry works, and kept conditions carried across episodes. The missed bar is a count of true discoveries made one episode later than the bar allowed. Whether this becomes a new version is the user's decision; `arch_version` is unchanged.
