---
id: "199"
title: online event discovery and informative exploration in unmodified crafter
rung: 7
serves: [P7, P11, P15, P18, P19, P20, C1, C5]
status: draft
verdict:
arch_version: cr5
date: 2026-11-30
---

# 199: online event discovery and informative exploration in unmodified crafter

Roadmap steps 2, 4, 5 and 8, rung 7. Third card of the zero-rollout series (197–199): replaces frozen offline scripted datasets (`train.npz`, `poke`, `revisit`, `neglect.npz`) with online event discovery, two-way condition revision, and uncertainty-driven exploration in **unmodified Crafter**.

**Why this card.** Every version from `cr1` to Card 198 learns its statements once offline from researcher-curated scripts—including custom recordings (`neglect.npz`, failed stone-mining tries) added whenever a contrast was missing. Card 192 proved the cost of that shortcut: 9 of Crafter's 22 achievements occurred fewer than 30 times in the script, capping the agent at **14.3%** (actual score **9.5–12.0%**) and **0–2%** survival past the first night in unmodified Crafter. A world model cannot be taken seriously if it relies on hand-crafted offline datasets and daytime micro-families. To satisfy [GOAL.md](../../GOAL.md) P15, P18, P19 and P20, the agent must discover new events, revise both missing and overly strict conditions, and explore uncertain interactions online from its own play.

## 1. Question

If the zero-rollout System 2 ([Card 197](../197-unified-condition-change-events-no-rollouts/card.md)) and learned System 1 ([Card 198](../198-system1-local-skills-and-avoidance/card.md)) learn their event table, spoiler preconditions, and System 1 skills **online from autonomous play** in unmodified Crafter (day and night, no scripted `neglect`/`poke` datasets, no true-map walking) using epistemic-uncertainty exploration, does the agent break Card 192's 14.3% scripted-data ceiling on Crafter's 22 achievements while passing zero-shot held-out goal and rule-change tests? Rung 7; serves P7, P11, P15, P18, P19, P20, C1 and C5.

## 2. What changes

One component—an online event-discovery and informative-exploration loop—replaces offline scripted statement learning and random exploration (`explore()`):

```
before (cards 183–198)
  Learning:     frozen offline fit on scripted train/poke/revisit/neglect recordings.
  Revision:     card 186 can only ADD a missing condition to an existing statement; never discovers
                new effects and never removes an overly strict condition.
  Exploration:  random walk to an unvisited cell (explore()).

after (card 199, online discovery + informative exploration)
  1. Online event discovery (P7, P19 — few-shot from surprising persistent changes):
       - During live play, every plateau-segmented transition (card 196 seg.py) whose persistent
         token change Δz is NOT explained by an existing event in E is stored in an episodic
         experience buffer.
       - When a cluster of distinct occurrences reaches k >= 3 (no 50-try offline minimum), a
         candidate event E_new = (trigger, preconds, before -> after, rel) is promoted into E
         by focal-set contrast against stored non-changes.
       - Covers BOTH agent actions (e.g. crafting a sword, furnace, iron pickaxe, placing barriers)
         AND autonomous world events (nightfall regime shift, skeleton/zombie pain, vital decay)
         with no separate learner (C2).
  2. Two-way online revision (P11):
       - Unexpected failure (preconds met, effect absent): narrow preconds by contrasting against
         recent successes (card 186, persisted across episodes).
       - Unexpected success (effect occurred while a putative precond was False): drop or widen
         the false precond immediately.
       - System 1 (Card 198) and the tile encoder update online from the same replay buffer so
         night-time tokens and newly discovered objects are represented honestly.
  3. Informative exploration (P15, P20 — generalizing MiniGrid v27's card 101 rule):
       - When no high-belief System 2 chain reaches the current goal (or during autonomous play
         with no supplied goal), score candidate (action, reachable_token_condition) pairs by
         epistemic uncertainty:
           U = 1 - max(P(no_change), P(change) * c_effect)
         weighted by System 1's learned proximity d_1 and discounted by learned spoiler risk
         (avoiding suicidal exploration).
       - System 2 sets the highest-scoring uncertain condition as System 1's c_target, then logs
         the outcome to update E.
```

- **Removed:** offline scripted `train.npz`/`poke`/`revisit`/`neglect` datasets for statement/risk learning, random-cell `explore()`, and Card 186's add-only revision limit.
- **Kept unchanged:** Card 197's zero-rollout unified System 2 planner and Card 198's hindsight-trained System 1 controller.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| New events are promoted from surprising, persistent plateau-segmented changes | holds | holds | holds | holds | general (P7, P19) |
| Two-way condition revision from unexpected failures and unexpected successes | holds | holds | holds | holds | general (P11) |
| Epistemic uncertainty `U * d_1` selects informative interactions without reward | holds | holds | holds | holds | general (P15, P20) |
| Autonomous online play in the unmodified environment (no bespoke offline scripts) | holds | holds | holds | holds | general (C1, P18) |
| Pose with facing (proprioception) and pain signal | holds | holds | screen coords | odometry + fault | declared in adapter (C1) |

## 3. Dependencies

- Zero-rollout unified condition-change System 2 ([Card 197](../197-unified-condition-change-events-no-rollouts/card.md), passed).
- Fast goal-conditioned System 1 skills & proximity ([Card 198](../198-system1-local-skills-and-avoidance/card.md), passed).
- Epistemic-uncertainty exploration rule (MiniGrid v27, [Card 101](../archive/101-one-rule-with-no-plan/card.md)) and Cheng 1997 causal contrast ([LITERATURE.md](../../LITERATURE.md)).

## 4. Data check

Before the main run, seed 0 on a 100k-step autonomous warm-up in unmodified Crafter (no scripted datasets):
1. **P19 sample-efficiency curve:** Report precision and recall of discovered statements (against Crafter's true rules) at **10, 30, 100, and 300** distinct occurrences per interaction (CHARTER/GOAL P19 requirement).
2. **Exploration efficiency (P15):** Verify that informative exploration (`U * d_1`) discovers at least **1.5× more distinct achievement-linked events** within 100k steps than random exploration (`explore()`) under the same System 1/2 stack.
3. **Night-token representation:** Verify that online encoder updates on autonomous day+night frames eliminate Card 182.1's dark-tile misreading (cell-memory retention across a night ≥ 85% for static tokens).

## 5. Feasibility gate

Seed 0, 100k autonomous training steps in unmodified Crafter, evaluated on 32 fresh unmodified Crafter episodes + 16 held-out rule-change episodes (`MemoryMax=16G`, 6 CPU cores + 1 GPU):
- **Upper bound:** Same agent given oracle event discovery on unmodified Crafter.
- **Trivial baselines:** (a) offline-frozen `u198` (trained only on Card 181's scripted data, no online discovery); (b) `--u199` with random exploration (`U` disabled).
- **Go:**
  1. Data checks 1–3 pass (P19 curve monotonically improves; `U * d_1` beats random exploration by ≥ 1.5× on discovered events).
  2. On unmodified Crafter (32 episodes), `--u199` beats the offline-frozen baseline and beats random exploration on both Crafter achievement score and mean survival length.
  3. On a live rule-change test (an existing crafting requirement tightened or relaxed mid-run), two-way revision adapts within 5 tries (≥ 80% success after adaptation).

## 6. Success criteria and prediction

Three seeds (`--u199`), **1M-step standard Crafter autonomous interaction budget** (no scripted datasets, no true-map walking), evaluated on 100 fresh unmodified Crafter episodes plus held-out goal and rule-change suites (capped under CHARTER rule 5, runs > 30 min handed to the user as commands):

1. **Integrated competence in an honest environment (P18, C1):** On unmodified Crafter's standard 22-achievement geometric score, `--u199` exceeds **18.0%** in the 3-seed mean—breaking Card 192's **14.3%** scripted-data ceiling and beating `cr5` (**11.2%**) and the random-exploration ablation by at least **5 points**—with mean survival past the first night (**≥ 300 steps**, vs `cr5`'s ~225).
2. **Few-shot discovery & two-way revision (P11, P19):** Discovered statements reach **≥ 0.85 precision** by 30 distinct occurrences on the P19 curve, and two-way online revision recovers **≥ 90%** success after both a newly added precondition and a relaxed (overly strict) precondition while retaining all unchanged skills (**≤ 3 points** drop on untouched goals, C5).
3. **Zero-shot goal generalization where RL fails (P12, P21, C5):** Given novel target conditions never rewarded during the 1M-step autonomous run (e.g., craft a held-out tool or reach a dual-condition state in a fresh world), System 2 + System 1 succeeds in **≥ 75%** of episodes on the first try (zero fine-tuning steps), at **≤ 2.0 ms/step** mean compute (P17).

**Prediction.** Replacing frozen scripted play with online discovery and `U * d_1` exploration will unlock the 9 missing Crafter achievements (wood/stone/iron swords, furnace, iron tools) that offline scripts barely touched, while online night exposure will fix dark-tile perception and allow the agent to learn defensive night behaviors (enclosure or armed clearing) organically. Because 1M steps of autonomous Crafter play with online updates will exceed 30 minutes per seed, the main 3-seed run will be handed to the user as a capped command per AGENTS.md.

**Budget:** Gate (100k steps, seed 0): ~25 minutes on 1 GPU + 6 CPU cores (`MemoryMax=16G`). Full 3-seed 1M-step run: ~3–4 hours per seed (handed to the user as a capped `run.sh` command per AGENTS.md).

## 7. Result

*(Pending approval and gate.)*

## 8. Decision

*(Pending.)*
