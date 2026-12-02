---
id: "203"
title: a learned distance to goals and to the episode's end, over the ungated state and its memory
rung: 7
serves: [P5, P6, P12, C2, C6]
status: draft
verdict:
arch_version: cr5
date: 2026-12-02
---

# 203: a learned distance to goals and to the episode's end, over the ungated state and its memory

Roadmap steps 4 and 5, rung 7. Third card of the series opened by [card 200](../200-post-mortem-foundational-gated-brain/card.md), redrafted on 2026-12-02 after [card 201](../201-gated-events-and-memory-ablation/card.md) failed its gate (Gemini's design with Claude's changes, for the user's review; nothing has run). Three changes from the first draft: the state is card 201's contrastive state **without** the L0 gate, read together with its memory; the event-jump predictor is left out (one component); and each bar is set against the baseline that would pass it for the wrong reason.

## 1. Question

Trained on the recordings with no label, does one contrastive distance `d(s, g)` from a state to a goal given as a single token say (1) how far a crafting goal is, beyond what the inventory already says, (2) how likely the episode is to end soon, beyond what the health digit already says, and (3) which changes of the body the agent can undo? Rung 7; serves P12 (a learned sense of how close a condition is), P6 and P5.

## 2. What changes

One component: a distance head (`tools/card203/`) on card 201's frozen state and memory bank. No planner, no policy, no transition model.

```
before (cr5; cards 197, 197.1)
  closeness:   counted statements; a body-risk score with two set constants (0.05, 0.17)
  death:       P(death before recovery | token), which followed the recording script (card 197.1)

after (card 203)
  state  s_t = ( c_t,                 card 201's arm B state with no L0 penalty, frozen (128 numbers)
                 near read,           card 201's read of the bank within 4 positions of the agent, frozen
                 wide read )          the same additive read over the 25 x 25 positions the bank is cached at;
                                      new weights, trained by the distance
  goal   g   = one token with what it is:   (a) one body slot's token, k steps on
                                            (b) one world token in view k steps on, with its offset from the agent
                                            (c) the whole state c, k steps on
                                            (d) "the episode has ended" (an early end; the frame of death is not recorded)
  distance   d(phi(s), psi(g)) on a quasimetric head, trained as a contrastive critic: the goal that did follow s
             (k drawn geometrically) against the batch's other goals. One loss term.
```

- **Why a goal is one token.** "A stone pickaxe is held" is one body slot showing one token. It says nothing of the map or of hunger, so no example state has to be chosen or averaged. P12: a goal is a condition, in the terms of experience.
- **The end of the episode is a goal like the others, and there is no separate survival head.** A contrastive critic learns the log of the discounted chance that `g` follows `s` under the behaviour that made the recordings. For (d) that is the chance of dying soon if the agent carries on as recorded, which is the quantity survival needs. The shortest possible path to death is not: it is short from everywhere.
- **Declared limit: the distance is behavioural.** For (a) to (c) it says how soon the recordings reached `g`, not how soon the agent could. TMD's terms that make the distance optimal are left out, because no recording can check them. Card 204 inherits this.
- **Body tokens repeat exactly** (card 201), so two goals in a batch are often the same token. A negative equal to the positive is masked.

### Portability check (CHARTER rule 9)

| Assumption | Craftium | Crafter | ARC-AGI-3 | Robotics | Here |
|---|---|---|---|---|---|
| A goal can be given as one token and what it is (a body slot, or a world token and where) | holds | holds | world tokens only | tokens are noisy: a goal is matched approximately | general in form; exact repetition is Crafter's |
| The recordings reach the goals asked about | holds | holds | needs play that solves levels | holds (demonstrations) | declared: an offline distance knows only what was done |
| An early end of the episode is observed | holds | holds | holds (game over) | holds (fault, reset) | general |
| The bank within 12 positions of the agent is enough for the wide read | no (3D, far sight) | holds | holds | no | a cache from card 201; the read uses offsets and ages only |
| The agent's pose is given | holds | holds | no agent in many games | holds | declared in the adapter (C1) |

## 3. Dependencies

- **Card 201's arm B state with no L0 penalty, and its bank and read** (`runs/201/B_lam0_gate_s0.pt`, `tools/card201/`). **This state has not passed a card:** card 201 failed its gate, and its later check found that the frame's own tokens read the ten probed conditions better than `c_t` (0.99 against 0.95). CHARTER rule 7 needs the user's acceptance of this. To show what `c_t` adds, the gate runs the distance once with the frame's body tokens in its place.
- TMD (`2509_20478`) for the contrastive critic on a quasimetric head; MRN (`2208_08133`) or IQE (`2211_15120`) for the head: [LITERATURE.md](../../LITERATURE.md). The head and the loss are checked against the papers before the code is written.
- Recordings `runs/181/`, card 181's frozen encoder, card 201's caches (`runs/201/cache/`).

## 4. Data check

Seed 0, held-out `test` and `neglect_test`, before the gate. Each part can change a bar below once, before any model is trained (as in card 201).

1. **Goals and stages.** For each goal (wood pickaxe held, stone pickaxe held, a table in view): held-out steps and episodes that reach it, by inventory stage (the set of items held), and the spread of recorded steps-to-goal inside a stage. A stage with under 300 steps or 10 episodes is left out.
2. **Is bar 1 passable?** A supervised fit of recorded steps-to-goal from `c_t` alone, from the full state, and from the steps since the stage began. If the full state's rank correlation is not 0.15 above `c_t`'s, bar 1 is restated.
3. **Deaths.** Card 201 counted 245 early ends in the learning recordings and 21 and 24 in `test` and `neglect_test`. Count the steps within 10 and 30 of an end; AUROC of the health digit alone, and of health and vitals, on each set.
4. **Changes undone and never undone.** For each body slot: how often a change is reversed later in the same episode, and after how many steps. A slot whose changes are never reversed anywhere in the recordings is "never undone" (expected: the pickaxes). Pairs are matched on the gap `k`.

## 5. Feasibility gate

Seed 0, held out, under 10 minutes in all (150 s a run, `MemoryMax=16G`, `GPU_FRAC=0.5`).

- **Upper bounds (labels):** the fits of data check 2; a classifier of "ends within k" on the full state; a classifier of undone against never undone from the pair of states.
- **Trivial baselines:** (1) the same distance on `c_t` alone, and steps since the stage began; (2) the health digit alone; (3) the size of the body-token change.
- **Go, all three:**
  1. **Within a stage,** rank correlation between `d(s_t, g)` and recorded steps-to-goal, mean over stages, at least **0.15** above the distance on `c_t` alone and above steps since the stage began.
  2. **Ends within 10 and within 30 steps:** AUROC of `-d(s_t, end)` above the health digit alone on the two sets pooled (95% interval of the difference over resampled episodes above 0), and not below it on either set.
  3. **Undone or not:** for a change of slot `j` between `t` and `t + k`, `d(s_{t+k}, slot j as at t)` separates never-undone from undone changes at AUROC **0.80** or more, above the size of the change.
- Reported, not a bar: the same three with the frame's body tokens in place of `c_t`.

Result of the gate, before the main run:

## 6. Success criteria and prediction

Three seeds (caches and arm B states for seeds 1 and 2 are built first, about 5 minutes a seed), held out, under 10 minutes a seed.

1. **Closeness to a goal uses the remembered layout (P12, P6):** bar 1 on every seed.
2. **Closeness to the end adds to the health digit (P5, C6):** bar 2 on the three seeds' mean, with health and vitals alone reported as the harder reference.
3. **The distance knows what can be undone (P6):** bar 3 on every seed, reported per slot.

**Prediction.** Bar 3 passes: a reversal never seen is the easiest case for a contrastive critic. Bar 2 passes narrowly: a threat in view is the main addition to the health digit, and 45 held-out ends make a wide interval. Bar 1 is the one at risk: it needs the wide read to place a remembered table or stone, and the recorded scripts walk to them in regular ways that the time since the stage began may already capture. Budget: about 40 minutes in all, no run over 10.

## 7. Result

*(Pending.)*

## 8. Decision

*(Pending.)*
