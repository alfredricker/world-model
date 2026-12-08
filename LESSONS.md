# Lessons

Durable lessons, each backed by evidence. At most three pages: merge or delete
rather than append. Pruned 2026-11-29 from 288 lines (and 2026-11-17 from
371); the longer evidence is in the cards named and in git history.

`old:` is `~/Projects/demilabs/experiments/research/trajectories/`; "phwm
record" is `old:phwm/docs/05-experimental-record.md`.

## Designing a test

- **Check that the events a test depends on are common in training, and
  that the answer can be known from what the model sees.** Unlocks were
  0.018% of transitions; card 143 had 2 frames of the cube in the drawer;
  card 183's script never faced stone without a pickaxe (0 failed tries
  in 1,081); a script that keeps itself fed recorded 13 losses to an
  empty vital, none to thirst (188: record the neglect on purpose); it
  did 9 of Crafter's 22 achievements under 30 times, so no statement
  exists for them and the score cannot pass 14.3% (192, bar 15%).
  *Evidence:* old:gamma; cards 001, 143, 183, 188, 192.
- **Measure the upper bound and the trivial baseline in the test world,
  under the scoring rule itself.** 100% was taken as the bound where
  knowing the key gives 94% (072); random answers scored F1 0.33 on dense
  events matched in time alone (115); a chain's bound is every step from
  the truth, not one step (171: 65.6%, not 83.8%). Two agents share
  problems only if the generator has its own random stream (170, 171).
  Pairs chosen by truth hide the one-variable changes that sort variables
  onto coordinates (172, 173). Run the upper bound on the drafted family
  first (188: 0 of 16 through a night; 190: with perception solved it
  scores as the baseline, so the encoder was not retrained); 16 worlds do
  not fix a level (189: 19% and 88% read 48% and 69% on 50; 195: 7 of 16
  on validation worlds, 1 of 16 on test, 19% on 150).
- **Check that a test's hazard or contrast bites before building on it.**
  A penned skeleton hurt 0 of 16 oracle runs; a zombie chases from beyond
  view; a memoryless agent found a table 56% of the time by wandering.
  Run the arm with no check at all: it shows the hazard hurts (16 of 16)
  where the baseline only fails by turning back and forth. Check the
  baseline leaves room under the bar's own measure (cr2 finished alive
  in 96% where the bar asked for 25 points more; retreat alone finished
  81% of a family meant to defeat it). *Evidence:* cards 184, 185, 187, 189.
- **Run a baseline given every input except the cue under test, and test
  the cue counterfactually.** Actions alone were right on 95–98.5% of
  locked pulls. *Evidence:* cards 114, 114.1.
- **Score against the simulator, never against the model's own codes**
  (052: 40 of 40 against 0 of 40); check offline gains live; split a
  calibration test by what the input shows, never by the outcome (110).
- **Verify that held-out cases are held out, and report each case apart**
  (PHWM's first held run left 98% of queries in support; card 027).
- **Check a truth label's timing against the sensor.** 24% of lock flips
  fall 1–5 frames before contact is sensed. *Evidence:* cards 125–127, 143.
- **Build a memory test with an exact best possible answer, and score
  apart the cases only the past can help.** A longer context is not
  memory; the past must be necessary. *Evidence:* cards 135–136.1, 181.
- **Check an explanation before building on it.** Wrong ones each cost a
  card (138–140, 142, 144), and card 182 blamed the encoder for a loss
  that was partly its own head's (182.1). A check that names a "likely
  cause" needs the arm that tests it.

## Reading objects from frozen features (OGBench)

- **A position read by soft arg-max over patches needs a bounded
  per-patch correction over a low-order map** (3.32 cm → 1.21; 128–144).
  Places joined by remembered moves both ways are one variable (127–130).
- **A frozen ViT loses where a change is with depth** (F1 0.63 on block 2,
  0.30 on block 12), and slots trained to reconstruct keep the background:
  the loss weights by area, not consequence. *Evidence:* cards 116.1, 119, 145.
- **A factored state from a loss over moments:** fix the temperature; a
  variable worth little to the loss is the one lost (the cube: 1 seed of
  3 at 6 coordinates); of several seeds keep the one whose values are
  steadiest between touches (og5's live 90.4% against 64%). A state that
  reads every variable at AUROC 0.98 can still fail the agent: judge it
  on the frames the agent needs. *Evidence:* cards 172–177, 179.

## Generalisation

- **In one fixed world a lookup table and a general rule fit equally
  well; only the task distribution or the model's form can prefer the
  rule.** PHWM's tier rule stayed at 0.16–0.23 until new fillers per task
  made it the only solution (0.98). *Evidence:* phwm §5.4; 069, 070, 102.1.
- **"No loss in this world" narrows the model into the world's shape.**
  Version 27's planner ended with five hand-written condition forms that
  do not cover Crafter. *Evidence:* cards 087, 095.3, 095.4.
- **Nothing in a reconstruction or effect objective lines an attribute up
  across kinds** (hue: R² 0.96–0.99 within a kind, 33–53 of 66 pairs
  across). *Evidence:* cards 031, 032, 070, 088–090.

## Conditions and acting

- **Contrast successes with failures; one smooth distance cannot mark
  conditions.** Memory's contrasts found Crafter's conditions (0.97–1.0),
  and over label-free tokens 95% of those found are right (183). Compute
  significance in log space. What never varied in memory is experiment's
  to find. *Evidence:* cards 001–010, 111–112, 183.
- **A condition found by contrast can predict recorded tries and still be a
  proxy,** where two conditions never vary apart (whoever holds stone holds
  the pickaxe that mined it). Prediction passes it and chaining on it
  stalls: score a statement by acting on it. A live failure with every
  condition met repairs it: suspect what was at every recorded success and
  is absent now (a body slot's token, or one near the agent), and try again
  (stone pickaxe 0, 0, 100% → 100%; a deleted "table near" found, 0 → 95%).
  Rank suspects by the recorded failures that resemble the present, count a
  surprise against the statement's reliability, and carry a confirmed retry
  across episodes (99% after one). A condition is found only once it is
  violated; one that is too strict causes no surprise and stays. A network
  over the tokens round a sleeper took "dug into stone" for "walled in";
  given the same room open and sealed it learns the wall from pain (some
  5,000 sleeps). A random change sealed 5 of 1,527: choose it. *Evidence:*
  cards 178, 183–184.1, 186, 211, 211.1.
- **Check a condition only in a situation the learned effects produce.**
  493 of 501 false conditions came from states the world cannot make.
  Doubt should lead to a try. *Evidence:* cards 042, 043, 105.4, 106, 110.
- **Conditions read from a model inherit the errors of its training
  targets** (precision 0.23–0.31 with misplaced views, 0.95–0.97 placed
  by the pose). *Evidence:* cards 105.4, 105.10.
- **Choose what to act on by the action's effect on its parent condition,
  and keep a choice while it still gives a plan** (71–73% → 100%). Check
  a chain forward on every move, not only when acting (184: the agent
  walked between two wants). *Evidence:* cards 027, 029, 058, 074, 184.
- **Split event selection (System 2) from execution within a segment
  (System 1), and hold the expected event so a failed try can revise.**
  Flat TD cannot separate multi-event chains (0 of 40); the split solves
  98.3% of fresh MiniGrid layouts. Search the frontier in the same
  event-level search (93.1% under a 7×7 view against 25.5%).
  *Evidence:* cards 163, 164, 167.
- **A hazard needs a response where the agent stands and a cost on the
  way, not only a check at the target.** A field read from the pain
  signal, a retreat along a short path (the least-hazard neighbour
  corners the agent) and paths that pay for hazard: unhurt 32 → 82%
  under a chasing zombie, 12 → 97% past its yard. Retreat ends no chase;
  a learned statement that removes the flagged token does (48 → 67%
  where no zombie is ever removed, the upper bound). What a response
  costs matters more than where the hazard is: each zombie cleared costs
  a hit, and striking back only once hurt gave 14 of the 19 points.
  Settings picked on validation did not hold (94–96% read 82%).
  Neither lasts a night in the open, even with true perception (2 of
  16). A room closed with learned statements keeps creatures out, and
  the agent is hit while it builds, starves inside, or knows no place
  (4 nights in 10). A forecast of hazard from the tokens is as good as
  daylight allows and gives no lead; acting on it: 7 → 28% of nights,
  13 points lost by day. *Evidence:* cards 187, 189, 190, 193, 195.
- **A need is a body token that comes before pain nothing nearby
  explains; hand "this slot shows a safe token" to the planner already
  in place.** Fit every slot together at two horizons: danger soon
  starts it, safe for long stops it. 400 daytime steps survived with
  the goal made, 0 → 94%. One slot at a time loses health when two come
  due (66%); the most urgent first, with the slots a sleep lowers made
  safe before it, reaches the upper bound (76%). The risk says how often
  pain followed, not how soon. *Evidence:* cards 188, 191, 194.
- **An effect that arrives late is found by ending the try when control
  is back**; a slow drift is told from an effect by stretches of play of
  the same length without the action. Sleep: energy at waking predicted
  for every held-out sleep, 600 daytime steps survived 0 → 87%. It needs
  a declared "no control" signal. *Evidence:* card 191.
- **Edges that prediction needs are not the edges an imagined action
  needs.** A head that sums every slot's message lets a part that cannot
  matter move a prediction; leaving a slot out fails when one slot shows
  another's state. *Evidence:* card 178.

## Networks and objectives

- **A loss must neither drop rare certain changes nor forecast random
  ones; score the next code by its likelihood** (83–87% and 94–96%).
  Train each place's source where the content changed (32% → 92%).
  Over Crafter's tokens a squared error fails both ways: changed targets
  averaged apart forecast a change on 93% of steps with none; weighted
  alike, moves are learned (arrival AUROC 0.999, blocked moves 98–99%)
  and a hit on a cow or zombie, whose outcome the state does not decide,
  is blurred into a change (25%; labels 9%). The likelihood of the next
  code learns the changes (90%) and a calibrated chance at a cow, but a
  squared-error term left beside it is drowned: blocked moves 99% → 43%,
  and 99.4% on three seeds once the pose has its own learned spread.
  Make every term a likelihood. Draw batches evenly over actions, a
  weighting by the input (`place` 55% → 82%). Codes close together leak
  probability to each other (a zombie's 13 points high). Set a false-change bar from the label-told fit and
  an arrival bar above "every move goes through" (0.97). *Evidence:*
  cards 005, 006, 102.4, 105.2, 105.7, 105.8, 208–208.3.
- **Query a network only in the form it was trained on.** A transition
  model fed its own predicted vectors gave chains that held in
  imagination and not in the scene (43%; recalling remembered vectors,
  67%). A head that judged remembered tokens, trained on clear looks
  only, overruled a third of the tokens written in the dark and fell
  below plain last-seen: compare a learned belief with last-seen in each
  condition. *Evidence:* cards 096.1, 106, 170, 182, 182.1.
- **Latent self-prediction erases what actions change; test action
  sensitivity before training.** *Evidence:* GRL-105–108; cards 001, 052.
- **Softmax attention must spend its weight, so it learns from tokens
  that explain nothing** (42% on walls). An additive set encoder with
  warmed L1 and failed tries sampled against observed effects gave 97.1%
  live. Keep what a token is apart from where it lies (75 of 75 untried
  headings); factor traversability from relative offsets and propagate
  to a fixed point. *Evidence:* cards 102.1, 162, 165, 166.

- **A penalty on gate openings does not find the events that matter, and
  its weight is one more sensitive constant.** Over Crafter's tokens an
  L0-gated state opened on a third of the listed events and as readily on
  a thirst tick (F1 0.32; a threshold on body-token change 0.58; the gate
  told the boundaries 0.93); one objective went from open on 92% of steps
  to 0.3% within a factor of 1.4 of the weight. A shut gate trains neither
  itself nor its candidate: hold gates open first. Count how many changes
  a test's event list leaves out before asking a detector for precision
  (2.2 unlisted body-token changes per listed one). *Evidence:* card 201.
- **A policy cloned from a teacher that reads the map copies its single
  actions and not its walks; action accuracy on recordings says nothing
  about living.** 87% of a script's actions predicted, held out, gave 12
  to 28% of worlds alive at step 300 (the script 76 to 92%, random 0%).
  Relabelling the learner's own states with the teacher's answers
  (DAgger) raised agreement there from 38 to 53% and survival not at all.
  Reading the memory as a map through convolutions, in place of a sum
  over entries, moved the crafting chain (wood pickaxe in 18–30% of
  worlds to 70%) at the same offline accuracy. Each walk to a target
  loses a quarter to a half of the worlds, the policy ignores a goal
  token, and it lives as long with its memory cleared: test a policy by
  running it, link by link. A read of memory fitted on 424 worlds
  memorises the episodes; a contrastive distance to "the episode ended"
  does read a night in the open from a night closed in (AUROC 0.99 on
  dark steps, health 0.95). *Evidence:* cards 202, 203.
- **A contrastive closeness says what the recorded play went on to do, not
  what can be reached, and cannot rank two moves** (its preferred move
  brought a seen token nearer on 46% of steps, chance 46%; told the answer,
  99.6%). Gate a learned distance on the choice it must make, beside a
  labelled fit of the same inputs. A closeness by propagation orders states
  by distance but, read from an action's name, hardly separates one state's
  moves (47 to 57%). Learn the action's one-step effect on tokens densely
  and apart, then score an action by the closeness of the state the model
  imagines for it: 96 to 98% in view. Match the goal against the map before
  the read (after it: 66%). Read an imagined state only where the model had
  a target. Swap in the truth before repairing a part. A value learned from
  memory floats (0.6) on a bootstrap nothing anchors: compute a located
  goal's worth over the remembered map (the discount times the best
  neighbour), 98% reached out of view from 77%. Read what stops a step from
  the one-step model's answer about moves: standing still then loses with no
  cost term. For a goal nowhere in memory, the sources are the remembered
  positions where standing may show it, read from the tokens around each and
  fitted in hindsight: found in 92.5% of trials from 37.5%, no exploring
  mode. End a trial on its goal, not on passing a rival (2.3 points "lost"
  were routes). *Evidence:* cards 202.1, 202.2, 209 to 209.3, 210 to 210.2,
  211.

## Perception in moving-view worlds (Crafter, Craftium)

- **Appearance cannot tell look-alikes apart; correspondence needs a
  prediction of where each will be.** Trackers lose a cow once out of
  view (13% kept); a belief in the world's frame with the pose brings it
  back. *Evidence:* cards 098.6–098.8, 103.5, 104.
- **Place a view by the agent's own motion, not by matching alone**
  (learned view motion misplaced 15–24% of blocked moves; 102.5–105.9).
- **Tie a tile to the same place in another frame only where nothing
  shows it changed.** A pull between a place's tokens across frames read
  static classes at night and erased cows, each tied to the grass it
  left. Scale a read-out by one number, not per dimension. A sampler may
  use the frame's own brightness; the simulator's daylight is a leak.
  *Evidence:* cards 181, 182.1.
- **Tokens written in the dark are the memory's errors** (97.8% by day,
  83–91% after a night); four changes to the memory did not move it: it
  is the encoder's. On exact cells a creature can only be forgotten (a
  cow is on its cell 26% of the time two steps later): one head on "a
  like token within 0, 2, 4 cells later" keeps a zombie's region for 50
  steps and lets it go by 150 (safe completion 99% against 49%). A
  sighting needs a rule for when the view answers it, or a creature in
  view leaves a trail. *Evidence:* cards 181–182.1, 184, 185.

## Memory

- **Recall needs a space where shared properties are near and new things
  far, and crisp identity at a second level, mixed with it.** A failed
  try rules out its situation, not the object. *Evidence:* 033, 042–047, 091.
- **One flat key over everything reads memory badly; compare the touched
  object's own record first** (57.9% → 90.3% and 95.3%). Store "nothing
  happened" as an event; do not empty a record when the episode ends.
  *Evidence:* cards 132–134.1, 136–138.
- **Memory cannot recover what changed unseen; it can say when to look
  again** (74% of the loss recovered for 0.38 looks per pull; card 135).
- **Recall that compares by a network's context cannot see a condition
  the network has not learned;** train also on memory as it stood
  earlier. *Evidence:* cards 102.1, 108–110.

## Process

- **Change pass/fail criteria at most once; then open a new experiment.**
  Log every loss term separately, time a change under the run's own load,
  profile before a long run, wait on a file a run writes (074.2, 092, 105.1).
  Budget a fit in iterations: the same 400 s gave 6,900 to 14,000 (208.1, 208.2).
- **A script that resets its arguments loses flags read later** (three
  times in cards 182–188: read every flag at the top). Put every flag and
  family in a result's file name (four overwrites in cards 185–193), and
  check an ablation does something (188's first ran no maintenance), and
  write a family's success test in the card's own words before the gate
  (191 reused another family's, stricter, and failed on it). GPU
  fits are not repeatable to the last digit, and Crafter is not repeatable
  from its seed until creatures are ordered by position (card 186).
