---
arch_version: cr5
---

# Architecture

Three lines of versions exist: numbers 1–27 are the MiniGrid agent;
**og1–og6** are the OGBench agent (the user, 2026-11-11); **cr1, …**
are the Crafter agent over open `(p, z, t)` tokens (the user,
2026-11-29). The three share no code.

Version cr5 (card [191](experiments/191-delayed-effect-statements/card.md),
2026-11-30, adopted by the user: "adopt 191 as cr5"; portability tests
paused) is cr4 with statements whose effect arrives late. The card
failed one criterion of three, on a success test stricter than its own
wording. Run with `--cr5`.
- **A try ends when control is back.** While the declared "asleep" is
  on, the agent has no control. The statement learner of card 183
  (`--bracket`) compares the state at the action with the state at the
  first step the agent is awake again, in place of the next step.
- **Drift is not an effect.** Over a long try a body token changes by
  itself. A change counts only when the tries make it five times as
  often as stretches of recorded play of the same length in which the
  agent kept control and did not take the action.
- **What is learned:** one new statement in every seed, "sleep moves
  energy to full" (509 recorded tries, reliability 0.98, no condition);
  it predicts the energy token at waking for all 177 held-out sleeps.
  cr4's statements are unchanged. The statement is appended to cr4's
  list (`--stm 191`), and cr4's planner and body maintenance use it
  with no change. Asleep, the agent does nothing and judges the try on
  waking.
- **Results** (three seeds, 50 episodes, `runs/191/`): alive with the
  stone pickaxe after 600 daytime steps with every vital running 86,
  86, 88% (cr4 0%; a hand-written sleep statement on true counts 82,
  86, 96%); cr4's ten families unchanged (1,498 of 1,500 episodes
  identical); planning 0.25 ms a decision.
- **Known limits:** with energy starting at 2, the goal is made with
  no health lost to any empty vital in 64, 84, 50% of episodes (upper
  bound 86, 84, 84%): the agent wakes from about 100 steps asleep with
  food and drink both low and restores one at a time (card 194: the
  most urgent slot first, with the slots a sleep lowers made safe before
  it, reaches the upper bound at 76%; kept behind `--urg 0.02 --pre`,
  not adopted). It sleeps where it stands: the statement has no
  condition, and a zombie hits a sleeper for 7 of 9 health. A room the
  agent closes itself into with its learned place and collect
  statements keeps creatures out and does not carry a night (card 193,
  stopped at its gate: 2 of 16 with and without; behind `--dpath
  --shelter`). Closing in and filling the body when a learned forecast
  of hazard reads high takes a night from 7 to 28% survived and
  unmodified 400 steps from 1 to 19%, at 13 points lost by day (card
  195, no-go at its gate, to be revised; behind `--fc`). When it sleeps depends
  on the seed (energy 4 in two seeds, about 1 in the third), because
  card 188's threshold sits inside its scorer's noise. The statement
  also carries what the wait costs (drink lost, health gained). cr4's
  limits stand, a night in the open first among them.

Version cr4 (cards [188](experiments/188-homeostatic-survival-and-goal-reweighing/card.md)
and [189](experiments/189-ending-a-chase-by-clearing-spoilers/card.md),
2026-11-29, adopted by the user: "adopt 188+189 as cr4"; portability
tests paused) is cr3 with body slots kept out of danger and a way to
end a chase. Card 188 passed on families pinned at its gate; card 189
failed one criterion of three. Run with `--cr4`.
- **Body risk** (card 188): a scorer fitted on the pain signal gives,
  for each token a body slot can show, the risk of pain that nothing
  nearby explains within 30 and within 150 steps. No slot is named;
  empty food, energy and drink come out highest.
- **Maintenance before the goal:** when a slot shows a token whose
  30-step risk is 0.05 or more, the condition "this slot shows a token
  whose 150-step risk is at most 0.17" goes to the planner before the
  goal, through the statements that change that slot. It stays until
  the slot is safe; the goal then resumes.
- **Clearing** (card 189): System 1 retreats first. After 30 of the
  last 60 steps in retreat, when no step lowers the hazard, or once
  hurt, it fires the learned statement that removes a flagged token in
  front (found with no class and no combat rule), walking up to the
  token when it is not adjacent, and strikes until the token is gone.
- **Results of the two together** (three seeds, 50 episodes,
  `runs/cr4/`): every family of cr3 as cr3 (remembered table 100%;
  wood pickaxe 96, 96, 100%; stone pickaxe 92, 96, 96%; two wood 100%;
  both yards 100%; wood past a zombie's yard 98, 98, 96%); wood
  pickaxe unhurt with a zombie chasing 84, 78, 80% (cr3 84, 80, 82%);
  stone pickaxe made alive where no zombie is ever removed 60, 70, 70%
  (cr3 38, 48, 58%; the same agent with true zombie positions 64, 70,
  74%); stone pickaxe and alive after 400 daytime steps 92, 92, 94%
  (cr3 0%; card 188 alone 94%); goal with no health lost when food or
  drink starts at 2: 86, 90, 94% (cr3 0%). System 1 0.10 ms a step;
  planning 0.25 ms a decision.
- **Known limits:** by day only: on 400 steps of unmodified Crafter
  every arm dies (2, 2, 0%), after dark or with energy empty. A night
  in the open is not survived even with true tile classes and zombie
  positions (2 nights of 16, card 190), so the limit is the response,
  not the tokens. No statement of cr4 restores energy, and the
  families above hold it (card 191 learns one for sleep: kept, behind
  `--stm 191`, not adopted). With no goal given the agent scores 9.5%
  on Crafter's 22 achievements (card 192); each zombie cleared costs a hit of 2 of
  9 health, and nothing makes the agent want a sword first; the four
  thresholds (hazard, retreat limit, two body risks) and the path
  weight are set by hand; a kept condition is never removed; walking
  reads the true map.

Version cr3 (cards [186](experiments/186-persistent-and-world-condition-revision/card.md)
and [187](experiments/187-threat-interruption-and-path-aware-danger/card.md),
2026-11-29, adopted by the user: "adopt 186 and 187 as cr3"; portability
tests paused) is cr2 with a wider revision of statements and a response
to hazards. Each card failed one of its three criteria; what is adopted
is the two together, with the limits below. Run with `--cr3`.
- **Revision that covers the world and lasts** (card 186): a statement
  that fires with every condition met and no effect, as often as its
  record makes a surprise, is revised. Suspects are body slots outside
  the tokens of its recorded successes and tokens near the agent that
  were present at nine in ten successes and are absent now, ranked by
  the recorded failures that resemble the present. One is tested at a
  time; what a working retry confirms is kept and carried to later
  episodes.
- **Hazard field** (card 187): the hazard of a cell is how often
  health fell in recorded play with a flagged token at that distance
  (1, 0.63–0.70, 0.10, 0.02–0.06 at 1 to 4 cells), for flagged tokens
  in view and, spread over where each is believed to be, for card
  185's sightings.
- **System 1:** before planning, if the hazard at the agent's cell is
  0.5 or more, the plan is interrupted and the agent takes the first
  step of the cheapest way to a cell with hazard at most 0.15; the
  plan resumes there.
- **Paths that pay for hazard:** every walk minimises steps plus 10
  times the hazard of each cell entered.
- **Results of the two together** (three seeds, 50 episodes,
  `runs/cr3/`): remembered table 100%; wood pickaxe 96, 96, 100%;
  stone pickaxe 92, 96, 96% (cr2 96% in each seed: one world lower in
  seed 0); two wood 100%; a zombie's yard seen recently 100%, seen
  long ago 100%; wood pickaxe unhurt with a zombie chasing 84, 80,
  82% (cr2 32%); wood past a zombie's yard on the short way 98, 98,
  96% (cr2 12%). Card 186 alone: a deleted world condition found
  again in 94, 96, 96% of episodes; a changed rule learned, 100, 100,
  97%. System 1 0.16 ms a step; planning 0.28 ms a decision.
- **Known limits:** retreat does not end a chase (card 189 tests a
  way); nothing keeps food, drink and energy up (card 188 tests a
  way); by day only, tokens written in the dark are not handled; the
  two thresholds and the path weight are set by hand; a kept
  condition is never removed; kept conditions start empty in every
  fresh world outside card 186's chains; walking reads the true map.

Version cr2 ([card 185](experiments/185-region-belief-for-moving-tokens-and-spoilers/card.md),
2026-11-29, adopted by the user; portability tests paused) is cr1 with
a memory of sightings for tokens that move. The encoder, the cell
memory, the statements, the planner and the revision are cr1's.
- **Region head:** one small network sees a token and the steps since
  it was seen and gives the belief that a like token is within 0, 2
  and 4 cells of that place. It is trained with no labels on 4.7
  million pairs of a look and a later look from recorded play, a
  target counting where 1.0, 0.8, 0.6 of the disk is in view.
  `tools/card185/region.py`, `runs/185/rhead_s*.pt`.
- **Sightings:** the last look at a cell whose token the head does
  not expect to stay (under 0.5 on its cell 50 steps on) is kept, at
  most 256. An earlier sighting is dropped once the view answers it:
  0.6 of the 9 × 9 cells around it are in view, or a like token is in
  view within 4 cells.
- **Danger of a place:** for each sighting the spoiler query flags,
  the belief is spread over three rings (the cell, 1–2 away, 3–4
  away) and counted by the share of each ring within 3 cells of the
  place. The value of a place is multiplied by 1 − danger, as in cr1.
- **Results** (three seeds, 50 episodes): three wood unhurt with a
  zombie's yard seen 6–14 steps ago 100, 98, 100% (cr1 56, 0, 90%;
  oracle 100%); half the episodes with the zombie seen 150+ steps ago
  and gone 100% (a sighting believed for ever 50%). Head on creatures
  within 4 cells: AUROC 0.77, calibration error 0.05. cr1's families
  unchanged; planning 0.15 ms a decision.
- **Known limits:** nothing makes the agent flee or fight a hazard
  that reaches it; danger is checked at the target, not on the way;
  the trade of danger against distance is a product, and what being
  hurt costs is not learned; the head is 20 points low on creatures
  that stay (skeletons) beyond 150 steps, through tokens written in
  the dark; the test's yard is built, a free zombie follows the
  player; by day only. The first run lost one fresh-start world a
  seed until sightings were dropped on a like token in view.

Version cr1 (cards [181](experiments/181-crafter-perception-and-belief-test-bed/card.md),
[182.1](experiments/182.1-a-head-trained-on-both-tokens/card.md),
[183](experiments/183-condition-statements-over-token-properties/card.md),
[184](experiments/184-backward-chaining-over-token-memory/card.md) and
[184.1](experiments/184.1-statements-revised-by-the-agents-own-tries/card.md);
2026-11-29, adopted by the user; portability tests paused) is the
first agent that acts in Crafter from label-free tokens. Nothing in
its planner, memory or statements names a class, an item, a count or
a rule of Crafter. Cards 182, 183 and 184 each failed criteria; what
is adopted is the stack as it stands after 184.1, with the limits
below.
- **Tokens** (card 181): each of the 62 view tiles and the 18
  inventory tiles goes through one small network (three layers, 64
  numbers out, unit length), trained with no labels and no decoder:
  the pose says which tile of another frame is the same world cell,
  that tile is the positive and every other tile of both frames a
  negative; a tile is tied across frames only where nothing shows it
  changed. A token is `(p, z, t)`: a world cell or body slot, the
  vector, the step. Weights `runs/181/enc_b_s{0,1,2}.pt`.
- **Memory** (cards 182, 182.1): per world cell, the last calm token
  and the last token of any clarity, each written when two looks in a
  row agree. Calm is a small change of the cell's pixels from the step
  before; "agree" is a distance under a cut found from the tokens. A
  head trained on the memory's own re-observations gives the belief
  that a remembered token is still there. `tools/card182/mem.py`,
  `runs/182/head_b_s*.pt`.
- **Statements** (card 183): an effect is a set of token changes one
  action makes at least five times as often as the others. Its
  conditions are found by contrast between its successes and failed
  tries in focal sets: each is a linear property of one body slot's
  token, or "a token with the property exists" in front, within one
  cell or within two. `tools/card183/learn.py`,
  `runs/183/statements_z_s*.pt`.
- **Planner** (card 184): the goal is a body slot and the tokens it
  may show. The agent chains backward from a statement that produces
  the goal: the first unmet condition decides the next move; a world
  condition is looked for in the view and then in the memory (belief
  over distance), or made by a statement whose effect produces it, or
  explored for. Before any move the chain is run forward on the body
  tokens, one statement at a time, and what a later statement will
  lack is produced first. `tools/card184/agent.py`.
- **Revision** (card 184.1): a statement that fires twice with its
  conditions met and no effect gets a new condition: a body slot
  whose token was never seen at its recorded successes and that a
  known statement can change. The next try tests it.
- **Results** (three seeds, 50 episodes a family, against the same
  planner on true classes and counts): a pickaxe at a remembered
  table 100% (without memory 56%; oracle 100%); wood pickaxe from a
  fresh start 96% (96%); stone pickaxe 100% in each seed (100%), in 54
  steps against 47; two wood for a table and a pickaxe 100% (100%;
  without the forward pass 0% in two seeds). Planning 0.11 ms a
  decision. Statements: precision 0.95, recall 0.86–0.91. Static
  kinds remembered across a night: 87–93%.
- **Given, not learned:** the pose with its facing; "asleep"; which
  token is which body slot; walking to a chosen cell on the true map;
  the goal as a slot and example tokens; a pain signal (for the
  spoiler query, which the planner does not yet use to effect).
  Exploring is a walk to a random cell.
- **Known limits:** tokens written in the dark are misread (card
  182.1). No belief about a creature beyond its cell, so drift and
  spoilers are untested (card 184's fourth family). A condition that
  is too strict is never revised; world conditions are not suspected;
  revisions last one episode. Statements with under about 50
  successes come out as proxies before revision. Nothing keeps the
  agent alive: episodes were short and by day. The learning data is
  scripted play with 15% random actions and a supplementary recording
  of failed tries on stone (C3).

Version og6 ([card 179](experiments/179-shut-by-two-clusters-and-a-cut-for-distant-frames/card.md),
2026-11-29, adopted by the user at a stated loss; portability tests
paused) is og5 with the scene model's training targets for the
fixtures read from a label-free state in place of five rules over
image patches. `SceneWNet`, its training loop, the planner, the
skills and the own-tries rule are og5's.
- **Label-free state** (cards 173–176): a frame is mapped to 12
  bounded numbers by an encoder trained only to pick the near moment
  of an episode, with the arm's pose given; no decoder, touch or
  label. Fit `runs/174/k12_s0h.pt`.
- **Targets from it** (cards 177, 179): each touched place is tied to
  the coordinates its touches move; a fixture's value is the first
  principal direction of those coordinates, carried over the stretch
  between touches; a lock's two states and "the drawer is shut" are
  each one of two clusters of the value; "two readings differ" is cut
  at 1.35 times the 94th percentile of the value's change between
  frames with no touch of the part between them.
- **Which fit:** among fits in which every slide finds its lock, the
  one whose fixture values are steadiest between touches (seed 0 of
  six).
- **Results:** live, tasks 1–5: 98, 84, 98, 96, 76%, mean 90.4% (og5
  on the same 250 episodes: 100, 90, 98, 88, 76%; 90.4%; one model
  seed, one evaluation seed). Card 168's reading test, three model
  seeds: nine pair cells 93.0% (og5 94.9%, og4 84.4%); cube hidden
  93.8% (og5 92.4%); pulls predicted 90.2% (og5 91.5%); swapping the
  lock's slot flips 97.5% of predictions (og5 97.1%).
- **Loss accepted for the general form** (AGENTS, exception for
  general forms; the margin set before the run was 5 points per cell,
  the user accepted 5.7 afterwards): the window's 4–10 cm cell 88.8%
  against og5's 94.5%; a touch that closes the drawer hides the cube
  76.9% against 82.2%; an imagined press flips a pull's prediction
  71.9% against 80.2%; task 2 six points under. To be won back.
- **Known limits:** the fit decides: with the same rules the fit
  picked by lowest held-out loss scores 64.4% live and gives up on the
  put-away tasks; the steadiness rule was written after all six fits'
  test scores were known and has ranked only those six. Still
  hand-set: the touched places, the movable group, the carried value,
  the cube's tracking, and og5's written effects and guards in the
  planner. The state needs a fixed camera and the pose.
  Code: `tools/card179/` (`fslots9.py`, `cut9.py`, `ev179.py`,
  `plan179.py`), `tools/card172/factors.py`; weights
  `runs/179/wnet_k12_s0h_0.pt`, counts
  `runs/179/live_wnet_k12_s0h_0/own.json`.

Version og5 ([card 168](experiments/168-consequence-trained-scene-world-model/card.md)
and [card 169](experiments/169-zero-heuristic-event-bfs-on-ogbench/card.md),
2026-11-27, adopted by the user; portability tests paused) replaces
og4's readings and its planner. The skills, the touch memory and the
own-tries rule are og4's.
- **Scene model (`SceneWNet`, card 168):** one network over frozen
  DINOv2 patch features (64-D PCA) gives each of five unlabelled slots
  a state vector: two slides, two locks, one movable group, with a
  position and an "in view" probability for the movable one. A
  transition head, given the slots and the touch about to be made,
  predicts whether each slot changes and whether the movable slot is
  in view afterwards. It is trained on recorded touches only: no truth
  labels, no reconstruction decoder.
- **Planner (card 169):** a breadth-first search over touches (press,
  pull, table move, put-in), up to 8 deep, in slot space. The scene
  model decides whether a touch's own slot will change (so a pull on a
  locked slide is not a step) and whether closing the drawer hides the
  cube. A goal frame without the cube in view asks for the cube put
  away.
- **Failed tries:** own-tries as og4. In addition, a pull that fails
  twice is ruled out under the lock readings it failed in until a lock
  changes, and the lock it depends on is taken as locked.
- **Skills:** og4's replayed touches, plus put-ins: remembered moves
  after which the scene model reads the cube at the drawer's interior
  height (29 in the 100 play episodes used).
- **Results** (50 episodes per task, three evaluation seeds, one
  checkpoint): tasks 1–5: 98.7, 91.3, 97.3, 87.3, 78.0%, mean 90.5%
  (og4: 100, 86, 82, 0, 0; 53.6%). Search takes 2.9 ms per decision.
  Without the condition search, tasks 2 and 4 score 0%.
- **Known limits:** what a touch does to the imagined state (a press
  sets the lock to the other prototype, a pull sets the slide to its
  target, a put-in marks the cube inside) and two ordering guards are
  written in the planner, not asked of the scene model; "the drawer
  must be open for a put-in" is a range over remembered put-ins; the
  scene model's training targets come from hand-set rules over touches;
  it predicts drawer-hides-cube at 82.2% (bar 85%) and an imagined
  press flips a pull's prediction in 80.2% of cases; 40 of 71 failed
  episodes are the agent giving up near the end of a chain, 26 of them
  in task 5; a replay still does not react to the scene while it runs.
  Taking the effects from the scene model instead (cards 170, 171, 178)
  is level on short chains and 19–21 points under on put-away chains,
  with or without the true dependences between slots; set aside.
  Code: `tools/card168/model.py`, `tools/card169/plan.py`; weights
  `runs/168/scene_wnet_0.pt`, counts `runs/169/own.json`.

Version og4 ([card 130](experiments/130-own-tries-first/card.md),
2026-11-11, adopted by the user) is og3 plus version 27's own-tries
rule, the first part shared by the two lines.
- **Own tries:** after each touch the agent reads the scene again; a
  move worked if its variable no longer differs from the goal, a press
  if the condition's state changed. A touch that failed is not
  recalled again in the episode. Among the 10 best matches the agent
  redoes the touch with the highest P = (own successes + β·p0) /
  (own tries + β), β = 1, p0 its own rate for that variable.
- **Counts** come from 150 self-made problems (626 tries of 141
  touches) and are frozen for benchmark runs.
- **Results** (50 episodes each, one seed): tasks 1–5: 100, 86, 82, 0,
  0%, mean 53.6% (og3 49.2%, og2 53.2%). Opening the drawer works in
  36–45% of tries (og3: 24–28%).
- **Known limits:** "worked" is the agent's own reading, so a window
  left 4–10 cm open counts as a success and such touches are kept
  (12 of 16 failures in tasks 2 and 3); β is not fitted; a replay
  still does not react to the scene while it runs; og3's loss on
  task 2 is not won back (86% against og2's 96%).
  Code: `tools/card130/plan.py`.

Version og3 ([card 129.2](experiments/129.2-appearance-per-place-aim-per-group/card.md),
2026-11-11, adopted by the user with a stated loss) is og2 with its
two code paths made one; nothing in it names the cube.
- **Groups:** places are joined when remembered moves run both ways
  between them ([card 129](experiments/129-one-skill-one-kind-of-variable/card.md)).
  A group says which touches are moves of the same target.
- **Two readings, switched on by tests on memory**
  ([card 129.1](experiments/129.1-two-readings-chosen-by-memory/card.md)):
  appearance, per place, where its touches change its 10 patches at
  least 5 times the general level; aim, per group, from one read-out
  asked about a group, where its held-out error is under half that of
  the place's mean contact point.
- **One skill:** every touch is its recorded path plus an offset
  (aim now − contact, aim in goal − end), zero where there is no aim.
  A move's end is where the hand next found the target.
- **Planner:** a variable differs if either reading differs; ready
  variables are taken in random order; conditions as og1.
- **Results** (50 episodes each, one seed): tasks 1–5: 84, 90, 72, 0,
  0%, mean 49.2% (og2: 84, 96, 86, 0, 0; 53.2%); random cube problems
  96%.
- **Loss accepted for the general form** (AGENTS, exception for
  general forms; the margin set before the run was 10 points, the
  user accepted 14 afterwards): task 3 is 14 points under og2, task 2
  6 under. To be won back. The failures are slide pulls (opening the
  drawer works in about a third of tries), shared with og2.
  Code: `tools/card129.1/plan.py --places 1`, `tools/card129/`.

Version og2 ([card 128](experiments/128-a-touch-moved-to-where-the-cube-is/card.md),
2026-11-11) adds to og1 a skill that adapts and the first trained part:
- **Read-out:** from a frame's patch features, where the gripper would
  close on the cube. Per patch a score and an offset; softmax over
  patches; the weighted mean of (a learned position per patch +
  offset). Trained on the agent's own cube touches, the target being
  the gripper's position at contact; no cube label. 0.49 cm median on
  held-out touches; about 9 cm outside the range of remembered grasps.
- **Shifted skill:** the remembered cube move nearest in start and end
  is followed with an offset: (cube now − its grasp point) up to
  contact, (cube in the goal frame − its release point) from release.
- **Planner:** og1's, with the cube as one more variable whose value is
  a position; it is moved first.
- **Results:** task 3 86%; all five tasks 84, 96, 86, 0, 0, mean 53.2%
  (50 episodes each, one seed). Tasks 4 and 5 (cube in a closed
  drawer) are not handled. Code: `tools/card128/`.

Version og1 ([card 127](experiments/127-plans-from-remembered-touches/card.md),
2026-11-11, adopted by the user) is a different agent in a different
world: OGBench's `visual-scene`, not MiniGrid. It shares no code with
version 27; it keeps version 27's principles (conditions from memory,
planning backward over conditions, no rollouts). Portability tests are
paused, so it was adopted without them. Nothing in it is trained.
- **Perception:** a frozen DINOv2 ViT-S/14, blocks 2 and 12 per patch,
  on 256-pixel frames (32 × 32 patches). The camera is fixed, so a
  patch is a place in the scene.
- **Events:** the contact sensor brackets a touch
  ([card 120](experiments/120-touch-brackets-events/card.md)). A touch
  is remembered as the gripper's position, the patch features just
  before it, how steady each patch was, and the recorded gripper path.
  Its after-state is the reading before the next touch.
- **Places:** k-means (10) over the gripper positions of the touches.
- **Variables:** a place's 10 patches that its touches change most
  between steady readings, relative to touches in general (kept if at
  least 5 times).
- **Conditions** (cards
  [125](experiments/125-conditions-by-contrast-over-touches/card.md),
  [125.1](experiments/125.1-conditions-read-where-steady/card.md),
  [125.2](experiments/125.2-chain-by-change-of-state/card.md)): within
  a place, the patches whose before-features differ between touches
  that changed something and touches that did not; two states by
  2-means over steady readings; the cause place is the one most
  intervals with a change of state share.
- **Skill:** redo a remembered touch: lift, move over its approach
  point, descend, follow its recorded path, closed loop on
  proprioception with a linear action-to-displacement fit.
- **Planner:** rest and read; a variable differs if (now, goal) is
  nearer a remembered change than a remembered non-change; recall the
  touch whose before matches now and whose after matches the goal; if
  its condition reads the wrong state, press at the cause place first;
  restore a condition only when no pending step needs it; read again
  after every touch.
- **Results:** OGBench scene task 1 92%, task 2 94% (50 episodes, one
  seed); 0% on task 2 without the condition check.
- **Known limits of og1:** no cube (tasks 3–5), so the five-task
  mean is 37% against the published 54.4%; needs the contact sensor,
  proprioception, a fixed camera and a goal frame; a skill is a replay
  and does not adapt to a moved target; opening the drawer works in
  35% of tries; one memory of 100 episodes, one seed. Code:
  `tools/card127/` (`know.py`, `plan.py`, `reenact.py`), not in `src/`.

The rest of this document describes version 27, the MiniGrid agent,
which the og line does not replace in code.

Version 27 ([card 101](experiments/archive/101-one-rule-with-no-plan/card.md),
2026-10-10) has one rule for acting when the planner finds no plan and
nothing unseen is left to walk to. It replaces card 095.7's inform and
card 072's trying:
- The agent acts on the (action, token, hand) whose outcome arm C knows
  least, counting this episode's own tries. The score is
  U = 1 − max(P(no change), P(change) · c). P is arm C's prediction that
  the token changes. c is how sure arm C's store is of what the token
  becomes (card 095.7's measure).
- The choice is ranked by U / (1 + walking steps), and becomes the
  intention's condition. When the agent reconsiders, the held act comes
  first while it is not made and still uncertain.
- Once the hand and facing are right, the act is made whatever arm C
  predicts. Being made is its success.
- Results:
  - tiers 1 and 2 identical to version 26;
  - tier 3 30/30 in 118.8 steps (26: 128.9);
  - fresh tier 3 seeds 100/100 (26: 98/100), with no fallback loop.
    Seeds both versions win take 146.1 steps against 141.2.

Version 26 ([card 100](experiments/archive/100-one-held-intention/card.md),
2026-10-10) keeps choices between steps in one place, the intention:
- Card 051's kept achievers and card 060's kept door are gone; the
  intention already holds both between triggers.
- Where card 074.1 breaks a tie among an achiever's needs, the intention's
  chain gives the need it pursued first. That is the chain held now, or
  the one just dropped when the agent deliberates.
- Results:
  - tier 1 200/200 and tier 2 100/100, each episode with version 25's
    steps;
  - tier 3 30/30 in 128.9 steps;
  - fresh tier 3 seeds 98/100 in 141.2 steps (version 25: 99/100 in
    144.5; no different).
- The seed it loses had been won through card 074.1's memory of a tie
  resolved earlier in the episode, outside the last chain.

Version 25 ([card 099](experiments/archive/099-version-24-without-dead-parts/card.md),
2026-10-10) is version 24 without the parts it no longer read:
- Arm C alone predicts pick up, drop and toggle. It fits on its own store
  how much this episode's tries count.
- No longer built:
  - version 20's recall for those actions (card 042's two levels, card
    049's admitted conditions, card 050's α, card 051's index, card 047's
    situations);
  - card 091's router;
  - card 085's fits;
  - card 074.1's split.
- Every episode of tiers 1–3 and of the 100 fresh tier 3 seeds is the same
  as version 24's.
- Tier 3's model setup takes 10 s (version 24: 118 s), and each step takes
  0.012 s (0.034).
- An audit of version 24's code (2026-10-10) found the MiniGrid-specific
  assumptions now listed under "Built-in priors". The most important is
  that the observation is a lookup of clean renders, not an encoding of
  the frame.

The sections from "In brief" on describe version 27. The version notes
below are history.

Version 23 is version 21 with two changes found while chasing tier 3's
failures overnight (2026-10-10, under the user's overnight authority):
- **Exploring uncertain results** (version 22, [card 095.7](experiments/archive/095.7-exploring-uncertain-results/card.md)): when
  there is no plan and nothing unseen to walk to, the agent acts on the
  nearest token whose result arm C is unsure of: the winning value's
  share of its way's neighbour weight below 0.8 (a grey box: about 1/6,
  since its key can be any of six colours). Before, boxes were opened
  only by random actions.
- **An intention held between steps** (version 23, [card 097.2](experiments/archive/097.2-running-a-skill/card.md), card
  093's design): the chosen plan's chain of conditions is kept; each
  step continues the deepest unmet condition, the met ones below it
  protected, and deliberates from the top only on a trigger (the chain
  done, a surprise, a newly seen token that can be acted on, or no plan
  for the continued condition). It removes the loop of dropping a key on
  the route to free the hand and picking it back up.

Tier 1 200/200; tier 2 100/100 in 30 steps; tier 3 **30/30** in 129 steps
(MiniGrid return 0.97); 100 fresh tier 3 seeds 99/100 (version 21:
88/100; 12 won, 1 lost).

Version 24 ([card 095.5](experiments/archive/095.5-goals-over-the-predicted-state/card.md)): the planner's candidate hands, for an
action's conditions and for "can this token be made walkable", come from
arm C's store (the hands under which the action changed a token, this
episode's own tries, card 072's guess), each judged by arm C, instead of
version 20's stored situations. Same answers at every call; version 20's
interaction stores are no longer read (still built at setup).

Version 21 is version 20 with recall's prediction for pick up, drop and
toggle replaced by card 095's state-change rule
([card 095.3](experiments/archive/095.3-state-change-in-the-agent/card.md), kept
2026-10-10 under the user's overnight authority):
- **One rule for every token** ([095.1](experiments/archive/095.1-which-tokens-change/card.md)): whether a token
  changes, and what it becomes, is arm C: a vote over stored token
  instances (arm B, Hintzman's exemplar model, on conditions admitted by
  leave-one-out gain) with arm A's network (attention over a state's
  tokens) as its prior, P = (N_c + α P_A) / (N + α). Results are
  relations per part of the vector (keep, copy from another token,
  shift, set), so "the token in front comes into the hand" holds for a
  colour of box never picked up; no literal stored result.
- **Front and hand only.** The agent asks about the token in front and
  the hand's; conditions on other places are marginalised (095.3's gate:
  no loss on held-out tries), so every query, real or imagined, is keyed
  on (action, front, hand) and cached for the run.
- **At scale** ([095.2](experiments/archive/095.2-recall-at-scale/card.md)): an exact radius index over the
  vote's metric and forgetting of stored groups that change no
  prediction.
- **Unchanged:** own tries first (this episode's tries at the same
  tokens count before the vote, version 20's β); moves (the router and
  card 087's forward prior); `templates` and `opened` (version 20's
  stored situations, which find conditions; 095.5 is to replace them).

Tier 1 200/200, 24.4 steps; tier 2 **100/100** (20: 95/100, better), 55
steps; tier 3 **24/30** (20: 14/30, better; 11 won, 1 lost, p = 0.006),
0.038 s per step (20: 1.45).

Version 20 is version 19 with two changes found while running card 092
overnight ([card 091.1](experiments/archive/091.1-router-within-identity/card.md),
kept 2026-10-09 under the user's overnight authority; the user may
revert):
- **Identity before the router.** Where stored keys share the query's
  front and held codes (forward: front code), the router's vote runs over
  those keys alone, ranked by its view similarity; over every key only
  when there are none (card 042's two levels: codes for identity,
  vectors for similarity). Version 19's vote over all 54,000 tier 3
  keys called a locked door "opens with an empty hand" at 0.27–0.53 after
  1,544 failed tries, and the agent turned in place before it.
- **Forward's prior is card 087's property network** (`WM_PROPS=1`):
  P = (N_own + β f(z)) / (|N_own| + β), f the ensemble's walkability from
  the tile's encoder vector, in place of the router's forward vote (66
  training keys; it did not separate open doors from closed ones). By
  card 091's own rule, per action whichever predicts held-out tries
  better: card 087 calls every open door walkable (0.68–1.0), every
  locked or closed door, key, ball and box blocked.

Tier 1 100% in 24.4 steps; tier 2 95% (19: 79%, better), 119 steps when
solved; tier 3 **14/30** (18: 5/30, 10 seeds won and 1 lost; 19: 0/30),
1.45 s per step.

Version 19 is version 18 with recall's prior read through a router
([card 091](experiments/archive/091-router-trained-on-diverse-worlds/card.md),
kept by the user 2026-10-08). Where a query has no tries of its own
(own tries first is unchanged, card 050), version 18's neighbour vote
over fitted weights per number is replaced by a vote over the stored
keys nearest in a learned embedding:
- **The router** reads recall's key as tokens: the front tile, the held
  tile and the believed view's tiles (at most 6), each its encoder
  vector with a role (front, hand, view), the action as an input; two
  attention layers and a mean give 32 numbers. Forward's key is the
  front tile alone.
- **The vote** is P_route = (Σ_k exp(−‖e_q − e_k‖₁/τ) C_k + α f) /
  (Σ_k exp(−‖e_q − e_k‖₁/τ) |C_k| + α) over the same action's stored keys
  in this world's memory (C_k their outcome counts, f the action's
  outcome frequencies; τ 0.85, α 0.31 learned), and P = (N_own + β P_route)
  / (|N_own| + β) with version 18's β.
- **Trained once, offline,** on the stored keys of tiers 1, 2 and the
  decoy world (never tier 3), each key predicted from the rest of its own
  world with single keys and whole (front, held) combinations hidden.
  Stored keys are embedded once per memory; an episode's new keys and
  the queries as they come (CPU).

Tier 1 100% in 24.4 steps (as version 18); tier 2 79% (version 18:
59%, better; 21 seeds won, 1 lost), 72.5 steps when solved (95.2);
tier 3 0/30 (version 18: 5/30, worse): the agent turns in place before a
door in 28 of 30 episodes, from the router's interaction predictions
(being traced). Random actions on tier 2 rose from 21% to 36% of steps.

Version 18 is version 17 with orders read from plans and two-part needs
split ([card 074](experiments/archive/074-conflicts-read-from-plans/card.md),
[074.1](experiments/archive/074.1-orders-with-ties-and-split-needs/card.md),
[074.2](experiments/archive/074.2-orders-within-time/card.md), kept 2026-10-06):
- **Orders by planning** (Koehler and Hoffmann's Definition 8, answered
  by the agent's own planner): need B comes before need A when, in the
  situation A's chain produces, the planner finds no plan for B that
  keeps A but finds one that undoes it. No list of parts is used. What a
  pending need relies on is protected the same way: an act is refused
  when, in the situation it produces, a later sibling could then be
  planned only by undoing the need just pursued.
- **Found orders are always followed.** Ties (no order found) go to the
  last step's choice, which is the need it pursued (even alone), while
  that need is unmet and still gives a plan; else to the need whose plan
  has fewer pick ups, toggles and drops, then fewer steps.
- **Two-part needs split.** A stored success that needs both the hand
  and the view changed gives two conditions: "the hand holds h" (card
  056's `has`; h the stored try's held tile) and card 043's one-part view
  need, checked with the situation's own hand and view. Card 043's
  splice is gone.
- **Caches** of recall's pair distance and of part conditions, dropped
  when what they read changes (the same actions at every step).

Decoy world with the key known 100% in every fold (version 17: 99%);
tier 1 100% in 24.4 steps (version 17: 20.8); tier 2 59% (version 17:
25%, better), 4 episodes out of time (6), 0.124 s per step.

Version 17 is version 16 with needs ordered by the states they conflict
over ([card 073](experiments/archive/073-order-needs-by-conflicting-states/card.md),
kept 2026-10-06), Koehler and Hoffmann's reasonable goal orderings tested
on recall's conditions: a condition B comes before a state A when, where
A holds, B does not and every way to B needs a part A fixes (the held
tile, the view or a tile on the map). B is looked for anywhere in a
sibling need's chain, so a blocker inside "face the door" is cleared
before the key is fetched. The states an achiever relies on that hold
now, including "this works with the hand as it is", are protected unless
so ordered. Decoy world with the key known 99% (version 16: 94%); tier 1
100% in 20.8 steps; tier 2 25% (version 16: 2%, better), 0.12 s per step.

Version 16 is version 15 with three parts of one change
([card 072](experiments/archive/072-try-the-likeliest-way/card.md), kept by the
user 2026-10-05):
- **Card 070's encoder**: card 054's recipe plus a term in which a
  key and door are judged "fits" through their relation only, on tiles
  of fresh hues ([card 070](experiments/archive/070-relation-only-fresh-hues/card.md)).
  It separates every matching pair from every other (66 of 66; 9 of 9
  for hues it never saw).
- **The relation `rel:P`**, ‖P(z_front − z_held)‖₁ with P (8 × 32) from that
  training, frozen, in place of recall's per-part relations.
- **Trying the likeliest untried way.** When no plan is found and
  exploration finds nothing, the ways recall does not predict to work
  are ranked by its probability that the action changes the tile, and
  the planner plans under the likeliest untried one as a hypothesis (its
  effect assumed until the try is made). Memory stores the outcome, so a
  failed pair predicts failure from then on.

In card 070's decoy world (a second key of another colour; the right
pair's openings removed from memory) it succeeds in 95–98% of episodes
in all six colour folds (version 15's configuration: 7%), with 0.06–0.09
wrong-key tries per episode; a version that knows the key reaches 94%
there, failing on the same layouts (the hand's conditions, below). Tier 1
100% in 20.8 steps; tier 2 2 of 100 (no different from 0%; both successes
after 16 failed tries and about 90 random steps). Memory still starts
from setup in every episode (the user, 2026-10-05: keeping it across
episodes is not worth its costs for now).

Version 15 is version 14 with walking that keeps nothing per pair of
placements ([card 067](experiments/archive/067-closeness-by-propagation/card.md),
kept 2026-10-05). For one situation and one need, every placement the
agent could stand at takes its closeness to the need from its
neighbours only (the need's placements are 0; any other is one more than
the least of the placements its three moves lead to, forward only onto a
walkable token), iterated to a fixed point; the agent takes a move that
brings it closer. When no placement of the need can be reached, tokens
memory has seen made walkable can be crossed at one step more, and the
first a least route crosses becomes the condition ("walk", j). Version
14's how-soon network and its tables over every pair of the 676
placements are gone, so the token lattice is sized to the map. On
CHARTER's MiniGrid tiers ([card 066](experiments/archive/066-minigrid-tiers/card.md)):
DoorKey-8x8 100% (200 episodes, the same steps as version 14 in 199,
2.1 ms per step against 2.9), BlockedUnlockPickup 0% as version 14 (memory
and recall stop it, not walking), ObstructedMaze-Full: memory cannot yet
be built.

Version 14 is version 13 with each stored pick up, toggle and drop
recording what the agent believed was around it (its tiles seen so far
through the 7 × 7 occluded view, placed by its own motion) instead of
the full window
([card 062](experiments/archive/062-tries-stored-as-believed/card.md); versions
11–14 kept overnight on 2026-10-05 and confirmed by the user the same day,
with card 054's encoder). With it the planner's
whole starting memory is learned from the view the agent has. The same
conditions are discovered (the switch now as "a yellow, on, switch in
view"), and acting is unchanged. Card 064: chained rooms with two doors
30/30 at 1.37 times the shortest route, the cluttered key world 100/100
at 1.27 times (full view: 1.00 and 1.06).

Version 13 is version 12 with the move model and undraw learned from the
7 × 7 occluded view instead of the whole map
([card 061](experiments/archive/061-moves-learned-from-the-small-view/card.md),
kept overnight on 2026-10-05, confirmed by the user): correspondences
are counted only where both places were observed, and one rigid
transformation per move is fitted to them by trimmed least squares;
undraw reads the tile ahead before a forward step. The same
transformations on four encoders, the same steps in every test. Pick up,
toggle and drop still store what was in the full window.

Version 12 is version 11 with MiniGrid's occlusion: walls and closed
doors hide what lies behind them
([card 060](experiments/archive/060-walls-hide-what-is-behind/card.md), kept
overnight on 2026-10-05, confirmed by the user). With no chain of
conditions it looks only at never-seen places next to places it knows
it can walk on; when there are none, it opens a door next to never-seen
places, as a condition ("walk", j) planned like any other, and keeps
that choice between steps. Familiar worlds 100% at 1.12–1.19 times the
full view's steps (version 11 with occlusion: 0–3%), chained rooms with
one door 100% at 1.61 times the shortest route.

Version 11 is version 10 seeing only MiniGrid's 7 × 7 view (six rows
ahead, three columns to each side, nothing behind) instead of a window
that always holds the map
([card 057](experiments/archive/057-view-smaller-than-the-map/card.md), kept
overnight on 2026-10-05 under the user's overnight rules; for the user
to confirm). It places each view among the placements its own action
could lead to, keeps what it has seen as tokens, stores its tries with
the believed view, and, when it has no chain of conditions, walks to the
nearest placement from which never-seen places come into view. Familiar
worlds 100% at 1.10–1.17 times the full view's steps, chained rooms with
one door 100%, no wrong remembered tile in any episode (four encoders of
card 054). Its starting memory is still learned from full views.

Version 10 is version 9 with memory indexed by situation, so the cost
per step no longer grows with memory, and a planner that keeps its
chain between steps: threats between the needs of one achiever, the
choices of the last step tried first, routes through two blocked tokens,
and the hand kept when only the view is asked for
([card 051](experiments/archive/051-planner-chains-and-rules/card.md), kept on
2026-10-04). Version 9 is version 8 with a new recall: an action's outcome is
predicted only from the conditions that changed outcomes in memory, and
a situation's own tries come before its neighbours
([card 049](experiments/archive/049-recall-through-conditions/card.md) and
[card 050](experiments/archive/050-own-tries-first/card.md), kept on
2026-10-04). Version 8 plans on the encoder's vectors, with the state
held as tokens and walking as a learned approach plus its conditions. It
was built up in cards 038–047:
- version 6 was kept with
  [card 043](experiments/archive/043-consistent-hypotheticals/card.md);
- [card 044](experiments/archive/044-state-as-tokens/card.md) made the state a
  set of tokens, each a what and a where;
- [card 045](experiments/archive/045-movement-through-conditions/card.md) made
  walking a learned approach plus its conditions;
- [card 047](experiments/archive/047-situations-from-both-levels/card.md) takes
  the situations for an action on a thing from both of recall's levels.

It follows
the direction signed off in
[card 022](experiments/archive/022-effects-post-mortem/card.md): the primitive is
the effect of an action, learned from the agent's own outcomes, and moves
are actions like any other. It also follows CHARTER.md's "Current
direction": one latent space, codes as names, recall instead of counting.

Given only "reach the goal square", it works backward through what recall
predicts at every step. In four logic-door worlds (the door opens with
the key, the switch, either, or both) it reaches the goal in 100% of 500
new layouts in 5 of 5 encoder seeds. It takes the same steps as version 5
(card 029) to within 0.8%. In unseen rooms (6 × 6, 7 × 7 and mirrored
8 × 8) it reaches the goal in 100%, at 1.01–1.11 times the shortest
route. Version 9 keeps these results (card 050: familiar worlds 100%,
steps 0.93–0.97 times card 029's) and adds robustness to tokens that do
not matter: card 048's chained rooms with one door 98% in every seed
(version 8: 46% in seed 401), and a key world cluttered with extra keys,
switches and vases 98–100% (version 8: 92–100%). Version 10 keeps the
familiar worlds at 100% with card 029's steps and reaches card 048's two
doors in 30 of 30 layouts in every seed (version 9: 0 of 30), one door
100%, the cluttered key world 99–100%; one failure is left in 1,950 test
episodes. Its time per step is 5.7–9.9 ms from base memory to +20,000
stored keys (version 9: 43–4,640 ms). It is not a passed
rung: the world is fully visible, repeats pixels exactly, and every
familiar appearance has been seen.

Version 27 runs as `runs/101/run.sh` with `NOPLAN=1`: version 26's
command without `WM_TRYING` and `WM_INFORM`, plus `WM_NOPLAN=1`. Version
26 runs as `runs/100/run.sh` with `HELD=B`: version 25's command plus
`WM_HELD=B`. Version 25 runs as `runs/099/run.sh`:
`WM_REL_ENCODER=runs/070/encoder.pt WM_TRYING=1 WM_CONFLICTS=1 WM_TIES=1
WM_CACHE=1 WM_PROPS=1 WM_STATECHANGE=1 WM_INFORM=1 WM_INTENT=1 WM_COND=1
WM_LEAN=1 bin/prun python tools/card069/run.py tiers --tier N --online 0
--memory 066`. Each card's module patches the ones below it. From the top:
- `tools/card101/act.py` (`WM_NOPLAN=1`): version 27, the act with no
  plan;
- `tools/card100/held.py` (`WM_HELD=B`): version 26;
- `tools/card099/lean.py`: version 25;
- `card095.5/conds.py`: conditions from arm C's store;
- `card097.2/intent.py`: the intention;
- `card095.7/inform.py`: since version 27 only its measure of how sure a
  result is (`certainty`); its fallback is not installed;
- `card095.3/statechange.py`: arm C, on `card095.1` and `card095.2`;
- `card087/walk.py`: forward's prior;
- `card074.2/cache.py`, `card074.1/ties.py` and `card074/conflicts.py`:
  orders between needs;
- `card072/trying.py`: not loaded since version 27;
- `card069/relation.py`: it sets the encoder;
- `card067/propagate.py`: walking;
- `card066/tiers.py`: the MiniGrid tiers, memory and the adapter;
- below these, version 14's stack:
  - `card062/believed.py`, `card061/moves.py` and `card057/partial.py`;
  - `card051/walk2.py`, which installs `commit.py` and `threats.py`;
  - `card047/situations.py`, `card045/movement.py`, `card044/tokens.py`
    and `card043/consistent.py`;
  - `card042/code_recall.py`: draw and undraw;
  - `card039/slot_planner.py` and `card038/vector_planner.py`: the planner;
  - `card028/effects.py`.

Version 5, the counted model over exact tile IDs, is in git (commit
`33f9949`).

## Memory systems (the frame, agreed with the user 2026-10-09)

The architecture is organised as four kinds of memory, as in the
complementary learning systems account of human memory (McClelland,
McNaughton and O'Reilly 1995) and Squire's division of long-term memory
into declarative and procedural: a fast store of single events, a slow
store of structure drawn out of them, a small working memory for the
task at hand, and procedural memory for practised skills. Each component
below belongs to one of them. This section
is the frame for the next cards; the model itself is unchanged.

| Memory | What it holds | Components now | Gap |
|---|---|---|---|
| **Working** (this episode, this task) | The believed scene; the goal; what the agent is doing toward it | Tokens and placement (the believed map); the goal; the held intention (card 097.2), which also breaks ties when the agent re-deliberates (card 100); the episode's own tries | The world is assumed to change only by the agent's actions; ties resolved outside the last chain are forgotten (card 100) |
| **Events** (long-term, fast) | Every stored try: action, the tokens it read → what changed | Arm C: stored token instances voted by similarity on admitted conditions, own tries first (cards 095.1–095.3, 099); forward's counts | Moves, draw and undraw keep their own recall |
| **Procedural** (long-term, practised) | Skills: from a scene and a target condition to the next action, run without recall or search (System 1) | The held intention runs a chain without re-deliberating (097.2); walking is computed (card 067) | No skill is learned: card 097.1's learned walking stopped, 097.3 moved to Crafter |
| **Structure** (long-term, slow) | What tokens do, how they relate, which conditions lead to which in a goal tree | The encoder; arm A (what an action does to tokens, as arm C's prior); card 087's property network (forward's prior) | Recall alone gives the structure where examples are many (096.1); no goal trees are kept (096.5 stopped) |

**How they work together:**
- Working memory asks the others only when its contents stop
  answering.
- A skill acts where it has predicted the agent's own experience better
  than deliberation (CHARTER, "recall and networks, each where it
  predicts better"), and hands back to deliberation when it ends, is
  surprised or cannot continue.
- Structure is the prior for event lookup. Recall backs off from the
  most specific evidence to the most general: same tokens, then similar
  tokens, then structure.
- Events are consolidated into structure, and practised goal trees into
  skills, over time. Card 052's staging (long-term memory written only
  once the encoder settles) is the timing of that step.
- **One representation (GOAL C2).** All four read and write the same
  tokens in the encoder's space; they differ in timescale and form, not
  in representation. The encoder is not a fifth memory: it is the shared
  space, and consolidation refines it.

**Structure may need no separate component** (the user, 2026-10-09).
Exemplar models of memory (Hintzman 1986, MINERVA 2) produce
category-level knowledge from recall over stored instances alone: a
query activates every trace by similarity, and what the traces share
comes out as the generalisation. Recall over stored tries may yield
structure the same way, given the right similarity and back-off; card
096 tests that before adding any separate structure component, which
would then be justified only where recall alone measurably fails.

**Episodic memory as sequences of conditions** (the user, 2026-10-09).
Event memory stores single tries; it has no order. Episodic memory
should store, per episode, the sequence of condition changes that
mattered (changes in the environment that affected the agent or that
the agent caused), each with the situation it happened in, not
sequences of frames. "Mattered" is GOAL P19's test, learned without
labels: the change was surprising, it persisted, it changed later
predictions, or it changed how likely or how soon a goal was (it met or
broke a condition). Goal trees (P12) are read from these sequences, and
so is P12's "how likely and how soon", from where each sequence started
and how long it took (C6). This is the condition-level counterpart of
models that store and imagine pixel trajectories, in line with
"conditions, not rollouts" (GOAL P21).

**Planned order** (2026-10-09), now done:
- card 094 (object files) failed;
- the 095 series gave arm C (versions 21–24);
- the 096 series found that recall alone gives the structure where examples are many (096.1); its other cards were not kept;
- from the 097 series, the held intention (097.2) was kept, learned walking (097.1) stopped, and compiled chains (097.3) moved to Crafter.

## In brief

This section and the ones below it describe version 27 as it runs.

- **What the agent observes.** MiniGrid's 13 × 13 tiles around the agent,
  turned so that the agent faces up, plus the tile it holds. Only
  MiniGrid's 7 × 7 window ahead is observed, and walls and closed doors
  hide what lies behind them.
  - Each step the adapter reads the simulator's grid. It gives each tile
    the encoder's vector of a clean render of that tile, computed once at
    setup for a catalogue of at most 255 appearances.
  - For MiniGrid's noise-free tiles this equals encoding the frame, but
    the agent never sees noise while acting.
  - The adapter computes occlusion from the tiles' names.
- **Encoder** (card 070, which is card 054's recipe plus a term that
  judges "fits" through a key–door relation on fresh hues).
  - A small convolutional network maps each 8 × 8 × 3 tile to 32 numbers
    in 4 pieces of 8.
  - It is trained once, offline, on card 052's generator of MiniGrid's
    objects, with no learned codebook. The objective has a transition
    model against an EMA target, a margin around what an action visibly
    changed, and a margin of 0.5 between tiles whose pixels differ beyond
    noise.
  - Identity codes: tiles whose pieces lie within 1.25 × the noise scale
    share a code per piece. Codes and vectors are one latent space read at
    two resolutions.
- **Belief** (cards 044, 057 and 061). The state is a set of tokens, each a
  what (a tile's vector) and a where (its offset from the agent, or the
  hand).
  - Moves are rigid transformations of where. They are fitted by trimmed
    least squares to correspondences counted in the 7 × 7 view.
  - Each view is placed among the placements its action could lead to.
  - A place keeps the last token seen there.
- **Memory.** About 3.2 million steps of random play per tier: 5,000
  episodes on tier 1, 5,555 on tier 2 and 888 on tier 3.
  - Pick up, drop and toggle are stored as token instances, with the view
    the agent believed (cards 062 and 095.1).
  - Forward tries are counted per front token.
  - The episode's own tries are added while acting. Nothing is refitted.
- **Predicting pick up, drop and toggle: arm C** (cards 095.1–095.3 and
  099). A query is an action, the token in front and the hand's token.
  - It gives P(front changes) and P(hand changes), each equal to
    (B + α·A) / (N_B + α):
    - B is a vote over stored token instances, weighted by similarity on
      the conditions admitted for that action, through an exact radius
      index over a pruned store (card 095.2).
    - A is a network that attends over the tokens (arm A). It is the
      prior, with weight α.
  - The four outcome categories are the product of the two.
  - This episode's own tries at the same tokens come first:
    P = (N_own + β P_C) / (N_own + β). Arm C fits β on its store (card 099),
    and the fit says one try decides.
  - What a changed token becomes is, in order of preference:
    - the episode's own result;
    - B's relation to the try's tokens (keep, copy from another token,
      shift or set);
    - A's result, snapped to a known token.
- **Predicting moves.**
  - Forward: the token's own stored tries, with card 087's property
    network as a prior of weight 0.001. That network gives walkability
    from the token's vector, so it decides only tokens never walked into.
  - Turns: card 038's counts.
  - What comes into view: card 042's code identity, with card 038's
    transport as the fallback.
- **Planning** (card 029's means-ends search, depth 6). It works backward
  from the goal: on tier 1 "the episode ends", on tiers 2 and 3 "hold the
  mission's object", which is read from the simulator.
  - An action achieves a condition when arm C predicts that its effect
    makes the condition true.
  - An achiever's needs are facing its token and, where arm C says the
    action works only with another hand, a condition on the hand. The
    candidate hands are those under which arm C's store saw the action
    work (card 095.5).
  - Needs are checked in the situations that predicted effects produce
    (card 043).
  - Between needs:
    - orders found by planning are followed (card 074);
    - ties go to the need the intention's chain pursued (cards 074.1
      and 100);
    - otherwise to fewer pick ups, toggles and drops, then fewer steps.
- **The intention** (card 097.2).
  - The chosen chain of conditions is kept and continued at its deepest
    unmet condition. The met conditions below it are protected.
  - The agent deliberates from the top only on a trigger: the chain is
    done, a surprise, a newly seen token it can act on, or no plan for the
    continued condition.
  - It is the only memory of choices between steps (card 100). When the
    agent deliberates, ties among an achiever's needs go to the need the
    intention's chain pursued after that condition.
- **Walking** (card 067).
  - For one situation and need, each placement takes its closeness from
    its neighbours (value iteration on the believed map). The agent takes
    a move that brings it closer, forward before left before right.
  - Tokens that arm C predicts a pick up or toggle can make walkable are
    crossable at one step more. The first one a least route crosses
    becomes the condition ("walk", j).
- **With no plan**, in this order:
  1. walk to where never-seen places next to known walkable ones come
     into view (card 057);
  2. otherwise open a door next to never-seen places (card 060);
  3. otherwise act where the outcome is least known (card 101):
     - over pick up and toggle, the non-walkable tokens in the believed
       13 × 13 window, and the empty hand, the present hand or a token a
       pick up could give;
     - U = 1 − max(P(no change), P(change) · c), with P from arm C and
       this episode's own tries, and c the store's certainty of what the
       token becomes;
     - the highest U / (1 + walking steps) of the first six that can be
       planned, the act held before coming first while it is not made
       and still uncertain;
     - the act becomes the intention's condition, and once its hand and
       facing hold it is made whatever arm C predicts;
  4. otherwise a random action.
- **Cost.** On tier 3, 14 s of setup before the first episode and 0.012 s
  per step. Tier 1 takes 0.0017 s per step and tier 2 0.0055 s.

## How the state is represented

Since card 044 the state is a set of tokens:
- **A token** is a what (a tile's vector; its codes are read from it) and a
  where: its offset from the agent (x to the right, y ahead; the place
  ahead is (0, 1)), or the hand. Every tile seen is a token, floor and
  walls included, and so is the held thing. A token exists once seen; a
  where no token holds shows the learned appearance of places entering the
  view (wall here).
- **A move** sends every where but the hand's to M_m where + b_m, fitted
  by trimmed least squares to the counted move correspondences (exact:
  quarter turns and a one-tile shift). Since a move moves every token
  alike, a situation stores the whats by token id and one transformation.
  There is no pose table.
- **Readers address tokens by where:** ahead is the token at (0, 1), held
  is the hand's.
- **Arm C reads two places** (card 095.3): the token ahead and the hand's.
  The rest of the view is marginalised (095.3's gate found no loss on
  held-out tries), so every query, real or imagined, is keyed on (action,
  front, hand) and cached for the run.
- **Codes** are discrete per tile (4 identity indices, one per piece).
  They name appearances, not things.

```mermaid
flowchart TD
    G["Simulator's grid (MiniGrid adapter)"] --> P["13 × 13 tiles around the agent, plus the held tile; the 7 × 7 window ahead observed, with occlusion"]
    P --> E["Encoder vectors of the catalogue's clean renders: 32 numbers per tile; codes read from them"]
    E --> O["Placing: the placement whose predicted view is nearest (L1), among those the action could lead to"]
    O --> FA["Tokens: a what per token, one transformation giving every where"]
    X["Random play: about 3.2 million steps per tier"] --> AC["Arm C: stored token instances voted by similarity, arm A as prior, own tries first"]
    X --> FW["Forward: counts per front token, card 087's prior"]
    AC --> S["Means-ends search over conditions, checked in produced situations"]
    FA --> S
    S --> I["Intention: the chain kept, continued until a trigger"]
    I --> WK["Walking: closeness propagated over placements; crossable tokens become conditions"]
    FW --> WK
    FA --> WK
    S -->|"no plan"| NP["No plan: unseen places, a door next to them, else the act whose outcome is least known"]
    AC --> NP
    NP --> I
    WK --> A["Action: 1 of 6"]
    I --> A
```

## Data structures

| Name | Type and size | What it holds | How it is obtained |
|---|---|---|---|
| Tile vector | float[32], 4 pieces of 8 | One tile's appearance; each distinct vector is stored once (a handle) | The encoder (card 070) |
| Code tuple | 4 ints | Which identity class each piece falls in | Leader clustering within 1.25 × the per-piece noise scale (card 054) |
| Catalogue map | simulator code → handle, at most 255 (uint8) | The vector each tile gets | The encoder on clean renders of the catalogue, at setup (card 066's adapter) |
| View | 182 handles: 169 wheres within 6 tiles, plus the held row | What the agent sees now | The catalogue map on the simulator's grid; unobserved places marked |
| Move transformation | Per move: M (2 × 2), b (2) | How a move changes every where | Trimmed least squares on correspondences counted in the 7 × 7 view (card 061) |
| Placement | One transformation, of those reachable by composing the moves' within the lattice (676 at 12 tiles; 3,364 at 20) | Where every token is relative to the agent | Composed from the move transformations |
| Tokens, situation | A handle per token id ("absent" where none seen); (tokens, placement, ended) | Belief, real or imagined | Placed views, written in by where |
| Arm C's store | Per action: stored token instances (place, handle, the admitted conditions' columns), whether each changed; changed instances merged with what they became | What pick up, drop and toggle did to tokens | Cards 095.1–095.2 from memory: admission by leave-one-out gain, forgetting of groups that change no prediction; one file per tier |
| Arm A | A network over a state's tokens | P(token changes) and its vector after, per token | Card 095.1, trained offline on tiers 1 and 2 and the decoy world |
| α, β | Per action and tier | Arm A's weight in the vote (α); this episode's own tries against arm C (β) | Leave-one-try-out likelihood: α in card 095.1, β in card 099 |
| Own tries | (action, front, hand) → category counts and what the tokens became | This episode's pick ups, drops and toggles | Added after each try |
| Forward memory | Per front token: counts of moved, blocked, ended | Walkability | Random play and this episode's tries |
| Condition | ("end"), ("has", h), ("walk", j), ("face", a, u, j), ("part", hand, a, u, j, c) | What must hold for an action to have an effect | Means-ends search on arm C (card 095.5) |
| Intention | The chain of conditions, the tokens it could act on when chosen, the expected pose, front and hand | What the agent is doing; on re-deliberation, which need goes first among tied ones | Card 097.2; ties read from the chain (card 100) |
| Closeness field | Per standing placement of one situation: steps to the need's placements | How close each placement is to a need | Propagated from the need's placements over the reverse moves (card 067); memoised for the step |

## Learning

Once, offline:
1. **The encoder** (card 070), on card 052's generator of MiniGrid's
   objects in six colours plus fresh hues.
2. **Arm A** (card 095.1), on stored tries of tiers 1 and 2 and the decoy
   world (never tier 3).
3. **Card 087's property network**, on property play: MiniGrid rooms
   with card 068's play starts, nine kinds in fresh hues.

Per tier, at setup:
1. **Memory:** random play, replayed with the views the agent believed
   (card 062).
2. **Move transformations:** card 061's counted correspondences, fitted
   by trimmed least squares.
3. **Arm C's store** (card 095.2): conditions admitted per action by
   leave-one-out gain, then forgetting. It is built once per tier and kept
   on disk.
4. **β** for the own tries (card 099) and forward's prior weight (card
   087), each by leave-one-try-out likelihood.

While acting, the episode's tries are added to the own tries and to the
forward counts. Nothing is refitted. Memory starts from setup in every
episode (the user, 2026-10-05).

## Acting

At every step:
1. **Place the view.** Take the placement whose predicted view is
   nearest the real one (L1 over vectors, only observed places), among
   those the last action could lead to. The tokens in view take the
   view's whats.
2. **Store the last try.** For pick up, drop and toggle, it goes into the
   own tries. For forward, it goes into the counts.
3. **Continue or deliberate.** If an intention is held and no trigger
   fired, plan only its deepest unmet condition (card 097.2). Otherwise
   deliberate from the goal:
   - the achievers of a condition are the actions whose predicted effect
     makes it true;
   - an achiever's needs are its conditions on the hand (card 095.5),
     then facing its token;
   - a need counts as met in the situation that imagining an achiever's
     effect on the present produces (card 043);
   - between needs, found orders, then the need the intention's chain
     pursued, then fewer acts and steps (cards 074, 074.1 and 100).
4. **Walk** to a placement facing the need's token, by the closeness
   field (card 067), crossing tokens that can be made walkable as
   conditions.
5. **With no plan**, take the fallbacks in the order given in "In brief".

## Present but not used by the agent

- **Card 072's trying and card 095.7's inform** (version 27): replaced by
  card 101's rule. Trying is not loaded. Inform's module is imported for
  its certainty measure only.
- **Card 051's kept achievers and card 060's kept door** (version 26):
  `commit` reads empty, and the kept door is no longer preferred.
- **Version 20's recall for pick up, drop and toggle** is still in the
  code but is not built since version 25: card 042's two levels, card
  049's admitted conditions, card 050's α, card 051's index and card
  047's situations. Moves, draw and undraw still go through card 042's
  kind factory.
- **Card 069's relation rel:P.** Its module still sets the encoder (card
  070's) and counts wrong predictions; nothing reads the relation.
- **Card 074.2's pair-distance cache** has no caller.
- Card 040's relations by attention over things as tokens
  (`tools/card040/`, stopped).
- Version 5's counted tables and rule lists (`tools/card028`, `card029`),
  used for comparison only.

## Components

| Component | What it does | Input → output | Source (see LITERATURE.md) | Borrowed vs changed |
|---|---|---|---|---|
| Encoder and codes | Tiles to vectors and their identity codes | Pixels → 32 numbers, 4 identity codes | `1711_00937`, `1803_03382`, C-SWM (Kipf et al. 2020), cards 031–036, 052–054, 070 | No codebook: transition model, EMA target, visibility margin and a margin between visibly different tiles; identity up to noise |
| Arm C | What pick up, drop and toggle do to the front and the hand | (action, front, hand) → P(each changes), what each becomes | Hintzman 1986 (MINERVA 2), Nosofsky's GCM, cards 095.1–095.3, 099 | An exemplar vote over token instances on admitted conditions, with a network prior; results as relations; own tries first |
| Forward recall | Whether forward moves the agent onto a token | Token → moved, blocked, ended | Card 087 | Own counts first, the property network as a weak prior |
| Tokens and placements | What the agent has seen and where it is now | View → (tokens, placement) | Card 016; `1905_12006`; transformer patch tokens (Dosovitskiy et al. 2020); `1812_02230`; card 044; least trimmed squares (Rousseeuw 1984, not in papi); cards 057, 061 | Moves as fitted transformations of where, learned from the 7 × 7 view by a trimmed fit; matching by L1 over observed places |
| Subgoals | Which condition to pursue next, down to an action | Facts, arm C → action | `strips`, `cs_9401101`; Koehler and Hoffmann's goal orderings; cards 029, 043, 074, 095.5 | Conditions from arm C's store, checked in produced situations; orders read from plans |
| Intention | Keeps the chosen chain between steps; the default when reconsidering | Chain, triggers → continue or deliberate | Bratman 1987; cards 093, 097.2, 100 | Reconsidered only on four triggers; its chain breaks ties among needs |
| Looking | What to do when no chain of conditions exists | Tokens, arm C → move, ("walk", j) or an act to make | Frontier exploration (Yamauchi 1997, not in papi); cards 060, 095.7, 101 | Frontier, then a door next to never-seen places, then the act whose outcome arm C knows least (own tries counted), held by the intention |
| Walking | Reach a placement facing a target | Tokens, placements, forward recall → move | Value iteration (Bellman 1957); `1602_02867` (VIN); card 067 | Propagated on the agent's own believed map, not learned end to end; crossable tokens become conditions |

## Built-in priors and supplied information

- **The adapter (MiniGrid).**
  - The observation is a lookup: the simulator's tile codes go to the
    encoder's vectors of clean renders, from a catalogue of at most 255
    appearances. The agent does not encode frames while acting, so it
    sees no noise.
  - The view turns with the agent, the front is fixed at (0, 1), only
    the 7 × 7 window ahead is observed, and occlusion is computed from
    the tiles' names.
  - Which random-play steps are stored is decided by changes in the
    simulator's full grid, and arm C's "changed" labels come from the
    true view.
  - Six action ids are fixed: left, right, forward, pick up, drop,
    toggle.
- **Declared forms:**
  - "in front" and "held" are the where-values that arm C's query reads;
  - wheres lie on the view's grid, and the token lattice is sized per
    tier in advance (12, 14 and 20 tiles);
  - a tile is 4 pieces of 8 numbers, and identity is within 1.25 × the
    noise scale per piece;
  - interactions change only the front and the hand (four categories);
  - a changed token's result is chosen among four written relations
    (keep, copy from another token, shift, set). This is a supplied
    vocabulary of change (recorded 2026-10-13);
  - arm C's results snap to tokens of the catalogue;
  - an outcome is acted on when its probability is at least one half;
  - the no-plan score U = 1 − max(P(no change), P(change) · c), divided
    by 1 + walking steps, over at most six planned candidates;
  - a view is placed only among the placements its action could lead to,
    and a never-seen place shows the unseen appearance;
  - a move correspondence counts where both places were observed in at
    least 50 rows and vary, and the fit is trimmed until every
    correspondence lies within half a place;
  - the planner's condition forms are written by hand: end, has(h),
    walk(j), face(a, u, j) and part(a, u, j, c), and so is the achiever
    template (at most two needs: a carried-token need, then facing). What
    fills them is learned (recorded 2026-10-13, from the paper's review);
  - forward has three declared outcomes. A try counts as "moved" when the
    view changed and "blocked" when it did not, and "ended" is the
    environment's flag. Memory's forward labels compare the adapter's
    13 × 13 grid, including cells the agent could not see.
- **The world is assumed static except for the agent.** A remembered
  token stays as last seen. An imagined step changes only the agent's
  pose, the front and the hand. Any change at the front or the hand is
  credited to the action.
- **The procedures are designed, not learned:**
  - the means-ends search, its depth (6) and up to 12 re-plans per step;
  - ties broken by fewer acts, then steps;
  - walking's propagation (card 067's declared exception: computed, not
    a trained System 1) and its order among equal moves (forward, left,
    right);
  - the intention's four triggers;
  - an act chosen with no plan is made without checking its prediction;
  - the order of the fallbacks.
- **Offline networks trained in MiniGrid:** the encoder, arm A and card
  087's property network.
  - Card 087's network is trained on labels read from the simulator:
    whether `agent_pos` changed, and whether the carried and front tiles
    changed. The data comes from designed property play.
  - This breaks C1's "simulator state is for the evaluator" (recorded
    2026-10-13). Its weight is 0.001, so it decides only appearances
    never walked into.
- **Goal and experience.**
  - On tier 1 the goal is the episode's end. On tiers 2 and 3 it is
    holding the mission's object, written in as its tile from the
    simulator.
  - Experience is about 3.2 million steps of random play per tier.
  - Each episode has a time cap: 300 s on tiers 1 and 2, 3,600 s on tier 3.
- **The evaluator** reads the simulator for checks only.

## Known limits

- **The adapter is MiniGrid's.** Crafter needs tokens from real frames
  every step (card 098's), a view that does not turn, facing read from
  the agent's tile, 17 actions, an inventory of counts in place of one
  hand, and goals other than "the episode ends". In Crafter, lava ends
  the episode.
- **A static world.** Belief and the crediting of changes assume that
  only the agent changes the world. Crafter's creatures, saplings and
  night break this (card 098.1: a cow walking into the front tile reads
  as the action's effect).
- **Moves are outside arm C.** Forward, turns and what comes into view
  have their own recall (cards 028, 038, 042, 087), so arm C's one rule
  covers only pick up, drop and toggle. Card 095.4, which was to move
  them in, was abandoned.
- **The intention has not been tested on being wrong.** The surprise
  trigger fired 0 times on every tier. It compares only planned acts, on
  which arm C was right. Tier 3's 59 wrong predictions fell, as far as
  traced, on steps without a held intention.
- **A drop that blocks the plan's own route.** The goal's plan chooses
  where to drop without seeing that the dropped key blocks its route: the
  walking field counts the key as crossable, but crossing needs the hand
  the plan has just emptied. On fresh seed 1003160 this looped in
  versions 25 and 26. Version 27 wins it only because the held act
  carries the agent past the cell before the plan drops the key again.
- **Long stretches with no plan.** Version 27 has no fallback loop, but
  fresh seed 1003184 spends 1,735 of its 1,856 steps acting with no plan
  (80 acts made, 82 random actions) before the goal's plan returns.
- **Ties resolved outside the last chain are forgotten** (version 26). The
  fresh seed version 26 lost this way, 1003184, is won by version 27's
  no-plan rule, not by remembering the tie.
- **The decoy world is not held out from arm C.** Arm C's store and arm A
  are built from all of memory 066, so a decoy fold's held-out opening
  tries are still known to them. A fair fold needs both rebuilt without
  them (card 101).
- **Ties ranked by acts before steps.** A far need with no pick up,
  toggle or drop beats a near one with one, so tier 1 routes are 17%
  longer than version 16's (24.3 steps against 20.8).
- **Chance.** An outcome is acted on only when its probability is at least
  one half, so an action that works some of the time in the same
  situation reads as not working (the user, 2026-10-01: later).
- **New colours.** Colour transfer is paused by the user until Crafter.
  Each piece of the encoder's vector carries a tile's kind and colour
  alike (cards 069–071), so "a key of an unseen colour fits its door" is
  found by trying, not predicted.
- **A lattice sized in advance.** Tokens live on a grid set per map; a map
  whose size is not known in advance needs the lattice to grow.

## Change log

| arch_version | Date | Card | Change |
|---|---|---|---|
| 1 | 2026-09-27 | 017 | User-authorized shared map and nonspatial context; condition/readiness heads and walking forward path implemented; four structural tests pass, component fitting waits for adequate class coverage |
| 2 | 2026-09-27 | 017 | Replace only readiness's radius-one readout with radius six after exact input collisions; retain the shared map, context, conditions and walking recurrence |
| 3 | 2026-09-28 | 019–020 | Share local spatial feature updates across distance; conditions and readiness use the same processor. Controlled test: both 99.61%; full-tree and learned walking gates remain pending |
| 4 | 2026-09-28 | 022–028 | Direction change signed off with card 022; kept with card 028. Replace the neural spatial learner with counted kinds (027) and a counted model of every action's effects (028); conditions, walking, tree growth and targets computed on it, nothing read from the simulator. 100% in both worlds, the simulator's moves exactly |
| 5 | 2026-09-28 | 029 | Subgoals worked backward through the learned rules (means-ends analysis, recomputed every step) replace the evidence-grown tree and the target rule for acting. 100% in four worlds (key, switch, either, both), 1.03–1.11 times the shortest route, 6–9 conditions per move |
| 6 | 2026-10-01 | 038–043 | Plan on encoder vectors: recall over stored tries replaces the counted tables; the view as a set (039); recall in two levels, equal codes for the same thing and vectors for similar things (042); conditions checked only in situations the learned effects produce (043). Kept by the user with card 043: 100% in all four worlds in 5 of 5 seeds, effects exact, card 029's steps |
| 7 | 2026-10-01 | 044 | The state as tokens: every tile and the held thing a what and a where (offset from the agent, or the hand); moves as least-squares transformations of where, fitted to the counted correspondences (exact); no pose table. Kept by the user with card 044: the same decisions as version 6 in every familiar world, 5 of 5 seeds; 12% slower per layout |
| 8 | 2026-10-01 | 045–047 | Walking through conditions (045): a how-soon network fitted on the move transformations (System 1), the route's tokens walkable as its conditions, waypoint chains and doors as conditions (System 2), no imagined step. Situations for an action on a thing from both of recall's levels, each judged by recall (047, after 046 used the levels as a switch). Kept by the user with card 047: the same results in the familiar worlds, 100% in unseen rooms at 1.01–1.11 times the shortest route; new-colour switch tests 40% (version 7: 31%); 31–77% slower than card 046 |
| 9 | 2026-10-04 | 049–050 | Recall through the conditions that matter: for pick up, toggle and drop, only conditions admitted by their leave-one-out gain (front and held parts, front–held relations, code tuples in view) are compared, so tokens that never changed an outcome cannot veto a memory (049); a query's own situation first, neighbours as its prior, so one failed try corrects recall (050). Kept by the user with card 050: familiar worlds 100% in 5 of 5 seeds, chained rooms with one door 98% (version 8: 46% in seed 401), cluttered key world 98–100%; new-colour switch door 76% with card 049 (version 8: 40%) |
| 10 | 2026-10-04 | 051 | Memory indexed by situation (exact: the same decisions as version 9, per-step time flat from base memory to +20,000 stored keys, 5.7–9.9 ms against version 9's 43–4,640 ms); threats between the needs of one achiever; the chain's choices kept between steps; routes through two tokens made walkable; the hand kept when only the view is asked for. Two doors 30/30 in 5 of 5 seeds (version 9: 0/30), one door 100% (98%), cluttered 99–100%, familiar worlds 100% with card 029's steps. Kept by the user on Claude's overnight runs |
| 11 | 2026-10-05 | 057 | A view smaller than the map: MiniGrid's 7 × 7 view; views placed among the placements the action could lead to (only observed places count); online tries stored with the believed view; frontier exploration when there is no chain. Familiar worlds 100% at 1.10–1.17 times the full view's steps (random when stuck: about 1.7 times), chained rooms with one door 100% at 1.16 times the shortest route, no wrong remembered tile; four encoders of card 054. Kept overnight by Claude under the user's overnight rules; confirmed by the user 2026-10-05 |
| 12 | 2026-10-05 | 060 | Occlusion (MiniGrid's walls and closed doors hide what is behind them): exploration looks only at never-seen places next to known walkable tokens; when there are none, a door next to never-seen places becomes the condition ("walk", j), kept between steps. Familiar worlds 100% at 1.12–1.19 times the full view's steps (version 11 under occlusion: 0–3%), chained rooms with one door 100% at 1.61 times the shortest route (after the declared revision; 71% without keeping the door), no wrong remembered tile; seed 399. Kept overnight by Claude under the user's overnight rules; confirmed by the user 2026-10-05 |
| 13 | 2026-10-05 | 061 | The move model and undraw learned from play seen through the 7 × 7 occluded view: card 028's correspondences counted only where both places were observed and the place varies there, card 044's transformation fitted by least squares trimmed to the correspondences that agree (16 for turns, 35 for forward; residual 0); undraw from the agent on X after a forward step and X ahead before. The same transformations as the full window on four encoders; undraw the same on every tile stepped off, and exact on the goal where the full window had imagined it; acting unchanged (familiar worlds 100%, card 060's steps; chained rooms 100%). Kept overnight by Claude under the user's overnight rules; confirmed by the user 2026-10-05 |
| 14 | 2026-10-05 | 062 | Stored tries of pick up, toggle and drop record what was in view in the agent's belief at that step (tiles seen so far in the episode through the 7 × 7 occluded view, placed by its own motion, never-seen places as the unseen appearance), from a replay of the stored play checked row by row against it. 92–96% of stored tries changed their in-view set; conditions discovered on four encoders (key world: relation or hand; switch world: a yellow switch in view, formerly a grey one); familiar worlds 100% at card 061's steps, chained rooms 100%. Kept overnight by Claude under the user's overnight rules; confirmed by the user 2026-10-05 |
| 14 | 2026-10-05 | 054 | The user adopts card 054's encoder (no learned codebook; identity up to noise; margin 0.5), on which versions 11–14 ran; behaviour unchanged |
| 15 | 2026-10-05 | 067 | Walking by a closeness propagated over the believed map per situation and need, in place of the how-soon network and the tables over every pair of placements; crossable tokens become conditions in one field, in place of single and paired token searches. MiniGrid tier 1 200/200 (as version 14), tier 2 0/100 (as version 14); setup 21 s against 47 |
| 16 | 2026-10-05 | 072 | Card 070's encoder, the relation `rel:P` (P frozen) and trying the likeliest untried way when no plan is found. Decoy folds 95–98% (version 15's configuration 7%; a known key 94%); tier 1 200/200, 20.8 steps; tier 2 2/100 (no different from 0/100) |
| 18 | 2026-10-06 | 074–074.2 | Orders read from plans (Definition 8 answered by the planner; no list of parts), found orders always followed and ties kept as the last step's pursued need, else fewer acts then steps; two-part needs split into "hold h" and the view need, card 043's splice removed; recall's pair distance and part conditions cached (the same actions). Decoy world with the key known 100/100 per fold; tier 1 200/200, 24.4 steps (17: 20.8); tier 2 59/100 (17: 25/100, better), 4 out of time; decoy folds with trying no different |
| 20 | 2026-10-09 | 091.1, 087 | The router's vote within the same front and held codes first (identity before similarity); forward's prior from card 087's property network. Tier 1 200/200, 24.4 steps; tier 2 95/100 (19: 79/100, better); tier 3 14/30 (18: 5/30, better; 10 won, 1 lost), 1.45 s per step |
| 19 | 2026-10-08 | 091 | Recall's prior read through a router: an attention network over recall's key as tokens (front, hand, believed view; encoder vectors with roles) embeds each key, and the prior is a kernel vote over the same action's stored keys nearest in that embedding, with the action's frequencies at a learned weight, in place of the neighbour vote over fitted weights per number; trained offline on tiers 1, 2 and the decoy world's keys. Tier 1 200/200, 24.4 steps; tier 2 79/100 (18: 59/100, better); tier 3 0/30 (18: 5/30, worse; turning in place before a door), kept by the user before tier 3 |
| 24 | 2026-10-10 | 095.5 | Conditions and "can be made walkable" from arm C's store, not version 20's stored situations; every episode identical to version 23's (tiers 1–3, fresh seeds); version 20's interaction stores unread |
| 23 | 2026-10-10 | 097.2 | An intention held between steps: the chosen chain of conditions continued at its deepest unmet condition (met ones below protected), deliberation from the top only on card 093's four triggers. Tier 1 200/200; tier 2 100/100, 30 steps; tier 3 30/30 (22: 24/30, 6 won, 0 lost), 129 steps; fresh seeds 99/100 (21: 88/100, p = 0.003) |
| 22 | 2026-10-10 | 095.7 | With no plan and nothing unseen to walk to, act on the nearest token whose result recall is unsure of (P15). Tier 1 200/200; tier 2 100/100 in 30.7 steps (21: 55); tier 3 24/30 (5 won, 5 lost), 264 steps (21: 1,677) |
| 21 | 2026-10-10 | 095.1–095.3 | Recall's prediction for pick up, drop and toggle by one rule over tokens (arm C: an exemplar vote over stored token instances with a network prior; results as relations), asked about the front and the hand only, through a radius index over a pruned store; the router's interaction prior retired. Tier 1 200/200; tier 2 100/100 (20: 95, better), 55 steps; tier 3 24/30 (20: 14/30, better; 11 won, 1 lost), 0.038 s per step (20: 1.45) |
| 17 | 2026-10-06 | 073 | Needs ordered by the states they conflict over (reasonable goal orderings on recall's conditions, at any depth of the chain), and the states an achiever relies on protected unless so ordered, in place of card 051's threats. Decoy world with the key known 99/100 per fold (version 16 94); tier 1 200/200, 20.8 steps; tier 2 25/100 (version 16 2/100, better); decoy folds with trying no different |
| 25 | 2026-10-10 | 099 | Version 24 without the parts it no longer read: arm C alone for pick up, drop and toggle, with its own fit of β; version 20's recall for them, card 091's router, card 085's fits and card 074.1's split not built. Every episode the same as version 24's (430 of 430); tier 3 setup 10 s (118), 0.012 s per step (0.034) |
| 26 | 2026-10-10 | 100 | The intention the only memory of choices between steps: card 051's kept achievers and card 060's kept door removed, card 074.1's ties read from the intention's chain. Tiers 1–2 the same steps as version 25; tier 3 30/30 in 128.9; fresh seeds 98/100 in 141.2 (25: 99/100 in 144.5, no different). Arm A (no tie memory) took 25% more steps on tier 2 |
| 27 | 2026-10-10 | 101 | One rule for acting with no plan and nothing unseen to walk to, in place of card 095.7's inform and card 072's trying: the (action, token, hand) whose outcome arm C knows least (own tries counted), ranked by uncertainty over walking steps, held by the intention and made whatever is predicted. Tiers 1–2 identical; tier 3 30/30 in 118.8 steps (26: 128.9); fresh seeds 100/100 (26: 98/100, no different), 146.1 steps on seeds both win (141.2); no fallback loop (26: two) |
| og1 | 2026-11-11 | 127 | A new agent for OGBench `visual-scene` (no shared code with 27): frozen DINOv2 patches, a memory of touches, conditions by contrast (125–125.2), skills as remembered touches redone, a planner backward over conditions. Nothing trained. Task 1 92%, task 2 94%, 0% without the condition check; no cube. Adopted by the user without portability tests (paused) |
| og2 | 2026-11-11 | 128 | og1 plus a read-out of the cube's position trained on the agent's own touches (0.49 cm) and a remembered cube move shifted to it. Task 3 86%; five-task mean 53.2%. Versions named og1, og2 from here (the user); og1 was first written as 28 |
| og3 | 2026-11-11 | 129.2 | og2 with one skill and one comparison with the goal: groups of places from two-way moves, appearance per place and aim per group switched on by tests on memory; nothing names the cube. Tasks 1–3: 84, 90, 72% (og2: 84, 96, 86); adopted by the user with the task 3 loss stated |
| og4 | 2026-11-11 | 130 | og3 plus version 27's own-tries rule: a failed touch is not recalled again in the episode; the agent's own success counts choose among the 10 best matches. Tasks 1–3: 100, 86, 82%; five-task mean 53.6%. |
| og5 | 2026-11-27 | 168, 169 | og4's four scene readings replaced by one consequence-trained network (`SceneWNet`), and `know.npz` with the one-step rule replaced by a search over chains of touches through it; five-task mean 90.5% against 53.6%. Two components at once, adopted by the user; portability tests paused |
| og6 | 2026-11-29 | 179 | og5 with the scene model's fixture targets read from a label-free 12-coordinate state (cards 173–176) in place of five patch rules and the hand-set bands for "shut"; planner unchanged. Five-task mean 90.4% against og5's 90.4% on the same episodes; reading test 93.0% against 94.9%, one cell 5.7 points under. Card verdict fail (2 of 3); adopted by the user at the stated loss; portability tests paused |
| cr1 | 2026-11-29 | 181–184.1 | First Crafter agent over label-free `(p, z, t)` tokens: a tile encoder tied by the pose, a two-token memory per world cell with a learned persistence head, statements by contrast over token properties, backward chaining with a forward pass on body tokens, and statements revised by the agent's own tries. Remembered table 100% (56% without memory); wood pickaxe 96%, stone pickaxe 100% in three seeds (oracle 96%, 100%). Cards 182, 183 and 184 failed criteria; adopted by the user after 184.1 passed; portability tests paused |
| cr2 | 2026-11-29 | 185 | cr1 plus sightings of tokens that move, each with a learned belief that a like token is within 0, 2, 4 cells, read by the spoiler check. A zombie's yard seen 6–14 steps ago: 100, 98, 100% safe against 56, 0, 90%; seen 150+ steps ago and gone: 100% against 50% without drift. cr1's families unchanged. Adopted by the user; portability tests paused |
| cr3 | 2026-11-29 | 186, 187 | cr2 plus statements revised over body and world conditions with what is confirmed carried across episodes, a hazard field read from the pain signal, a retreat that interrupts the plan and paths that pay for hazard. Wood pickaxe unhurt with a zombie chasing 84, 80, 82% against 32%; wood past a zombie's yard 98, 98, 96% against 12%; stone pickaxe 92, 96, 96% against 96%. Both cards failed one criterion of three; adopted by the user; portability tests paused |
| cr4 | 2026-11-29 | 188, 189 | cr3 plus body slots kept out of danger (a scorer fitted on the pain signal names the body tokens that come before pain nothing nearby explains; "this slot shows a safe token" goes to the planner before the goal) and clearing (System 1 fires the learned statement that removes a flagged token in front once retreat has not ended a chase, when cornered or once hurt). 400 daytime steps with the stone pickaxe made 92, 92, 94% against 0%; pursuers never removed 60, 70, 70% against 38, 48, 58%; cr3's families unchanged. Card 188 passed on families pinned at its gate, card 189 failed one criterion of three; adopted by the user; portability tests paused |
| cr5 | 2026-11-30 | 191 | cr4 plus statements whose effect arrives late: a try ends at the first step the agent has control again (the declared "asleep"), and a body change over a long try counts only when the tries make it five times as often as stretches of the same length without the action. One statement is added in every seed, "sleep moves energy to full". Alive with the stone pickaxe after 600 daytime steps, every vital running, 86, 86, 88% against 0%; cr4's families unchanged. The card failed one criterion of three (energy starting at 2, on a success test stricter than its wording: 64, 84, 50% against an upper bound of 86, 84, 84%); adopted by the user; portability tests paused |
