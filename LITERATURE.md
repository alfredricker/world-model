# Literature

Full text and notes live in paperpipe; use the `papi` name to look them up.

## Current focus

The papers agents should work from until the user changes or requests a change to this section. Read these (via `papi`) before proposing designs for the listed cards.

- **Cards / rung:** card 114 and the cards after it on the learned stack
  (CHARTER Roadmap steps 1–4). Set 2026-10-31 by the user's approval, in
  the thinking session after card
  [113](experiments/113-post-mortem-learned-stack/card.md). The last six
  rows were added 2026-11-01 at the user's request, for event segmentation
  (Roadmap step 2, card 115), and the segmentation review below the same
  day.
- **Why these:** perception, System 1 and skills now come from published
  learned methods; these are the ones chosen, with what each says about
  OGBench `visual-scene`. The project's own part, conditions and backward
  search, draws on the last four rows.
- **Until:** the user changes it.
- **Note, 2026-11-29:** the judged world moved to Crafter, with Craftium
  as the portability target (the user; CHARTER, Current world). The rows
  below were chosen for `visual-scene` and stay until the user sets the
  focus for Crafter; `ogbench` is no longer the main world.
- **Note, 2026-12-06:** the user set the focus of the next few cards: a
  general abstraction model, portable, that discovers conditions not
  fixed to a visual token (CHARTER, Current direction). Proposed with
  draft card [211](experiments/211-conditions-read-from-the-memory-around-a-position/card.md),
  for the user to confirm; none is in `papi`, and each is cited from
  memory, not re-read: Konidaris, Kaelbling and Lozano-Pérez 2018,
  "From skills to symbols" (a symbol is a classifier of the states in
  which an action succeeds); Fanselow 2000 and Rudy and O'Reilly 2001
  (a context is learned as a configuration of cues and takes on what
  happens in it); Lever et al. 2009 (boundary cells); Klein 2000
  (inhibition of return); Lee et al. 2019, Set Transformer (a reader
  over a set of tokens, no grid). Already here: Cheng 1997. Card 211
  ran (fail, revise): the reader as the closeness's sources is kept for
  the revision; the sleep condition came out as a proxy. Draft card
  211.1 proposes, cited from memory and not yet read: Schulz and
  Bonawitz 2007 (play when evidence is confounded), Gopnik et al. 2004
  and Pearl 2000 (causes by intervention). The
  user's earlier notes on abstraction are in
  `~/Projects/machine-learning/experiments/research/trajectories/`.

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| `ogbench` (Park, Frans, Eysenbach and Levine 2024, arXiv 2410.20092; code github.com/seohongpark/ogbench) | **The main world.** `visual-scene`: a UR5e arm, a cube, a drawer, a window and two buttons; button 0 locks the drawer, button 1 the window, and a locked button and its handle are painted red, unlocked white (`scene_env.py`, `_apply_button_states`). A lock is a damping of 1e6 on the slide joint (2.0 unlocked), so a locked drawer barely moves. The pixel observation is only the 64 × 64 × 3 frame; `info` carries proprioception (`proprio/*`) and the evaluator's object states (`privileged/*`, `button_states`), and the dataset stores `qpos`, `qvel` and `button_states` with `add_info=True`. `visual-scene-play-v0`: 1,000 episodes of 1,001 steps (1.8 GB compressed; 100 validation episodes) from open-loop keyframe plans with correlated noise (0.1). The drawer oracle never checks the lock, so the data holds real failed pulls (about a quarter of drawer attempts by the task weights; to be counted). Tasks need 2, 6, 4, 4 and 8 atomic behaviours; tasks 2–5 need an unlock; success ignores the arm. Published success on pixels, tasks 1–5: HIQL 80 / 81 / 61 / 20 / 3 (49 overall), GCIVL 84 / 24 / 16 / 0 / 0, CRL 52 / 1 / 0 / 1 / 0; reference agents (JAX, IMPALA encoder) take 5–12 h per run on an A5000 |
| `dino-wm` (Zhou, Pan, LeCun and Pinto 2024, arXiv 2411.04983) | **The encoder and System 1.** Frozen DINOv2 ViT-S/14 patch features (14 × 14 × 384 at 196 × 196 input; the paper also says 224 in places) and a ViT predictor (depth 6, about 19M parameters) of the next frame's patches, the action embedded and joined to every patch, frameskip 5, teacher-forced squared error. Patches beat the CLS vector by 30–46 points of planning success (Wall 0.96 against 0.58, Push-T 0.90 against 0.44). Never tested on 64 × 64 renders or OGBench's scene; upsampling 64 → 196 is outside DINOv2's training. CEM planning takes 53 s per plan, which a prediction test does not need |
| `leworldmodel` (Maes et al. 2026, arXiv 2603.19312) | **The encoder not chosen first.** A ViT-Tiny trained end to end with a Gaussian-matching regulariser (SIGReg), no EMA, 15M parameters, a few hours on one GPU; on OGBench Cube 74% (68 re-evaluated). Its latent is one CLS vector, its surprise missed colour changes, and it struggles on low-diversity data: all point to losing a small lock cue. The fallback if frozen features fail, with patch tokens kept |
| `temporal-distance-jepa` (Bai and Xiong 2026, arXiv 2607.25337) | A directed temporal cost mined from step order within trajectories improves a LeWM planner on Cube (82.2 against 68.0). Evidence that temporal structure shapes a JEPA's space |
| `2509_20478` (Myers, Zheng, Eysenbach and Levine 2025, TMD) | **The form of closeness.** A contrastive critic learns the log of discounted future occupancy (the successor form); TMD keeps it on a quasimetric network and adds invariance terms so the distance becomes optimal and stitches. At the optimum, closeness is γ to the power of the steps, so "graded" and "counted" differ mainly as behavioural against optimal. On `scene_noisy` 19.6 against CRL's 1.2; no `visual-scene` results. A condition given by example frames: closeness as a logsumexp of exp(−d) over its examples (our derivation, untested) |
| `hiql` (Park, Ghosh, Eysenbach and Levine 2023); `2304_01203` (QRL, Wang et al. 2023) | Step-count values. HIQL's subgoals (a latent of a state k steps ahead, chosen by advantage) are why it alone scores above zero on scene's tasks 4–5; with the same value and no subgoals (GCIVL) the long tasks score 0. A hierarchy is needed; ours is backward search over memory. QRL scores 10% on `visual-scene` |
| `2103_12656` (Eysenbach, Levine and Salakhutdinov 2021, recursive classification of examples); `disco-rl` (Nasiriany et al. 2021) | **Goals given as examples.** RCE learns the probability of future success from success examples by TD; it is biased unless the examples are drawn like the data, and miscalibrated on images. DisCo fits a Gaussian to the examples' latents, whose covariance says which dimensions matter; a single goal image "focused on moving the hand". For us: a condition's examples should differ in the arm, so the arm drops out |
| `from-skills-to-symbols-learning-symbolic-representations-for` (Konidaris, Kaelbling and Lozano-Pérez 2018, JAIR); `2205_02092` (James, Rosman and Konidaris 2022) | **Conditions of skills.** A precondition is a classifier of where an option can run (an RBF SVM with Platt scaling over start states, 4,000 executions), an effect a density over end states, and a mask the variables an option changes. A plan is feasible when each effect lies inside the next precondition (Theorem 1). It assumes options are given and the state is a vector of variables; image preconditions are its open problem (§7.2). For us: positives and negatives come from outcomes (the drawer's patches changed or not), and the mask is the patches that change |
| `1906_05253` (Eysenbach, Salakhutdinov and Levine 2019, search on the replay buffer) | **Backward search over memory.** A graph over remembered states, edges weighted by a learned distance and cut above a maximum, Dijkstra to waypoints for a goal-conditioned policy. Wrong short distances ("wormholes") break it; a distributional critic and an ensemble of 3 independent critics were essential. For us: preconditions filter edges, so a locked state cannot jump to "drawer open" |
| Zacks, Speer, Swallow, Braver and Reynolds 2007, "Event perception: a mind–brain perspective" (Psychological Bulletin); Kurby and Zacks 2008 (not in papi) | **Conditions as event segmentation** (the user, 2026-11-01). The mind tracks features and perceives a boundary when a salient one changes unpredictably. Sensory features (colour, motion) are segmented bottom-up; conceptual ones (cause and effect, goals) top-down, from stored knowledge. Our split: pretrained perception and the predictor's surprise below, the conditions layer above |
| Baldassano et al. 2017, "Discovering event structure in continuous narrative perception and memory" (Neuron) (not in papi) | Cortical activity holds stable patterns within an event and shifts at boundaries; higher areas segment into longer events. The biological form of conditions as stable states between boundaries |
| `2502_11831` (Garrido et al. 2025) | **Surprise from a pretrained predictor.** V-JEPA's prediction error in its own representation space (average or maximum over a clip) flags physically impossible events zero-shot (object permanence, shape constancy); pixel predictors and language models are near chance. The precedent for card 115's surprise, and its pretrained alternative (`v-jepa-2`), untested at 64 × 64 |
| `2206_02042` (Gumbsch et al. 2022); THICK: Gumbsch, Sajid, Martius and Butz 2024, ICLR spotlight, OpenReview TjCDNssXKU (not in papi: the PDF refuses scripted download) | **Sparsely changing latents as events.** A recurrent latent whose gate is penalised for opening (an L0 cost) changes only at events, in a simulated manipulator; a higher level predicts when and how it changes next. THICK puts this under a world model: the high level jumps to the next context change. Forward thinking in condition jumps, not latent steps; its contexts are not named or checked |
| `sam-2` (Ravi et al. 2024, arXiv 2408.00714) | **Objects for the perceptual segmenter.** Masks and their correspondence through a video from a prompt (GOAL C1 allows it). Card 104: swaps among look-alike cows and misses at 7 pixels; `visual-scene` has a fixed camera and no look-alikes, but 64 × 64 frames. MuJoCo's segmentation render scores it for free |
| `v-jepa-2` (Assran et al. 2025) | A self-supervised video encoder and predictor; its action-conditioned variant plans robot reaching from images. The pretrained surprise arm if our predictor's surprise is too weak |
| Bengio, Vinyals, Jaitly and Shazeer 2015, scheduled sampling (arXiv 1506.03099); Ross, Gordon and Bagnell 2011, DAgger (arXiv 1011.0686); Hansen, Wang and Su 2022, TD-MPC (arXiv 2203.04955) (none in papi) | **Train a predictor on the states it will be handed** (card [171](experiments/171-transition-head-trained-on-its-own-chains/card.md), added 2026-11-27 with the user's approval of that card). A model trained only from true states meets its own outputs at test time and its errors compound. Scheduled sampling feeds it its own predictions during training; DAgger gathers the states the learner itself reaches and labels them with the truth; TD-MPC trains a latent transition model over several steps of its own rollout against the encoder's reading of each real next state. Card 171 does the last, one step per touch, with the imagined state completed by recall |
| Koenker and Bassett 1978, "Regression quantiles" (Econometrica); Körding and Wolpert 2004, "Bayesian integration in sensorimotor learning" (Nature) (not in papi) | **An outcome that varies is predicted as a range** (card 171). The pinball loss fits a chosen percentile of the outcome with no assumed shape, which suits a pull that mostly reaches the stop and sometimes falls short. Körding and Wolpert: people learn the spread of their own movements' outcomes and weigh it in judging where the hand is; the counterpart of testing "arrived" against the pull's own spread |

**Segmentation review** (2026-11-01, at the user's request after card 115:
"finding a versatile object and event segmentation method"). Three reviews
(objects; events; both together), arXiv IDs checked. The rows say what
each gives this project. Card 115 found the predictor's surprise no better
than plain change, with false alarms on the arm. The reviews agree on why:
a competent action-conditioned model predicts the changes the agent
causes, and conditions are defined by stability, not by error spikes.

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| `2412_14295` (SlotContrast, Manasyan et al., CVPR 2025) | **Objects, learned.** Slot attention over frozen DINOv2 features, each frame's slots started from the last, plus a contrastive loss between a slot and itself across time. No labels (C1 holds). Video FG-ARI 69 to 83 on MOVi. It trains only a small module on features we already store (hours, not the GPU-days that ruled out SAVi). Fails on long full occlusions |
| `2608_12078` (Nazirjonov et al. 2026, "Better Slots, Better Worlds") | SlotContrast slots in a world model on OGBench Cube: planning success rises with slot quality (FG-ARI, mBO) and levels off. With well-bound slots, proprioception input and masking tricks were unnecessary. DINO-WM stays competitive under distribution shift |
| `2606_08775` (WorldDP, Goswami et al. 2026) | DINOv2 slots trained with SAM 2 masks separate robot, background, drawer, window, two buttons and cube in a Scene variant at 224 px (their own 2M-frame play data and tasks). Object-aware planning 68 against DINO-WM's 20 on single-change goals. A contact predictor of unclear supervision. Its mask loss: Tversky (α 0.99 on misses, β 0.01 on extras), small objects weighted by (1/size)^0.2; but each slot is fixed in advance to a named object, a class label. Card 116.2 takes the loss with SAM 2's unlabelled masks matched to slots per frame by the Hungarian algorithm, as DETR matches unordered targets (Carion et al. 2020, not in papi) |
| `2603_04553` (LPWM, Daniel et al., ICLR 2026) | Particles (keypoint, mask, appearance, latent action each) learned from pixels; run on OGBench Scene at 64 × 64 with 24 particles. About 100M parameters and days of A100: too costly unless cut down |
| `sam-2`; `2411_17576` (DAM4SAM, Videnovic et al. 2025) | **Objects, supplied (the reference arm).** SAM 2 with a memory aware of look-alikes, training-free; best tracker on 10 of 13 benchmarks. Single target per run. Every tracker loses identical look-alikes that leave view (SAM 3 reaches 60 J&F on MOSEv2); that belongs to belief, not perception. SAM 3 fails C1 (its encoder is trained with text) |
| `2106_03443` (CAI, Seitzer, Schölkopf and Martius 2021); `2505_03172` (NCII, Chuck et al. 2025); `2510_02484` (ACF, Rodriguez-Sanchez, Allen and Konidaris 2025) | **Influence, not surprise.** CAI: how much the action changes an object's predicted next state, here and now; it is non-zero only in contact. NCII: object A affects B if removing A changes B's prediction. ACF: controllable factors are those each action changes alone. The self is the object every action always influences (the brain's attenuation of self-caused sensation). The situations where the action influences the drawer at all (gripper at the handle, lock white) are its precondition |
| `2606_13222` (Chen et al. 2026) | Finds the robot's own body among segmented bodies by matching joint-state signals to mask motion over time, without labels or a kinematic model |
| SEM-2: Nguyen, Bezdek, Gershman, Bobick, Braver and Zacks 2024 (PNAS Nexus); Nguyen et al. 2025 (eLife) (not in papi) | **Uncertainty, not error, marks boundaries.** Switching among event models when prediction *uncertainty* (spread across dropout samples) rises fits human boundaries better than error (0.46 against 0.32), and in fMRI. Error-gating gives flurries of boundaries. Each event model's ID recurs: a reusable condition code |
| `2110_15949` (GateL0RD, Gumbsch, Butz and Martius 2021); `2206_02042`; THICK (above) | **Conditions as sparse latent change.** A context vector updated only through a gate penalised for opening (L0): the gate is the boundary, the value between gates the condition, and the arm's continuous motion is pushed out of it. THICK's high level predicts which context comes next, and when. The end-to-end form, after boundaries are shown |
| `2406_03234` (FCDL, Hwang et al. 2024); `2511_02225` (FIOC-WM, Feng, Lippe and Magliacane 2025) | **Contexts with their dependency graphs.** FCDL: a codebook in which each code is a region of state and action with the object-to-object dependencies that hold inside it ("lock white: arm → drawer"). FIOC-WM does this on DINOv2 slots from pixels and plans by choosing the next interaction graph as a subgoal (0.81 against 0.58 without the hierarchy, LIBERO) |
| `2401_01123` (Ahmetoglu, Oztop and Ugur 2025); DeepSym (`2012_02532`) | **Operators from discovered symbols.** A binary bottleneck trained on effects gives symbols only where they predict an outcome; learned rules export to PDDL for ordinary forward and backward search |
| `2404_01518` (ASOT, Xu and Gould 2024) | Stable segments clustered into codes shared across videos by optimal transport with a temporal-consistency prior, in seconds. How boundaries become recurring conditions |
| `2506_07744` (GAS, Baek et al. 2025) | Subgoals by shortest path over clustered temporal-distance states: 54.4% on `visual-scene-play` against HIQL's 47.9%. The bar for a planner over conditions |

Previous focus (series 105, set 2026-10-13 overnight when card 104 stopped,
until card 113 on 2026-10-31): one transition model over vector states, its
conditions read by intervention.

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| `swin-transformer-v2` (Liu et al. 2022, arXiv 2111.09883) | A continuous relative position bias: a small network of log-spaced differences, sign(d)·log2(1 + abs(d))/log2(8), bounded in the released code by 16·sigmoid. The paper gives it for transfer across window sizes; card 105.6 found it also trains in every seed where the unbounded form did not (105.1) |
| Snell, Swersky and Zemel 2017, prototypical networks (not in papi) | Class probabilities as a softmax of negative squared distances to prototypes. Card 105.8 scores the predicted vector by the likelihood of the next code this way: a proper scoring rule in the encoder's own space, so random changes are not forecast and rare certain ones are not ignored |
| Pearl 2009; Woodward 2003 (not in papi) | A cause is what, intervened on, changes the effect. Card 105.4 reads conditions by replacing one token at a time; the truth is the world's rule under the same replacement |
| Rao and Ballard 1999; Friston 2005 (not in papi) | Perception as inference under the model's predictions. Card 105.9: the view's motion is placed under the transition model's expectation, not the action's habit |
| Lakshminarayanan, Pritzel and Blundell 2017, deep ensembles; McClelland, McNaughton and O'Reilly 1995, complementary learning systems (not in papi) | Disagreement between independently trained copies marks what a model does not know. Replay in sleep consolidates. Card 106 reads conditions in sleep from remembered events and counts an intervention only where two seeds agree (Crafter's make precision 0.77–0.84 → 0.99); copies share blind spots on states neither saw |
| Guo, Pleiss, Sun and Weinberger 2017, "On calibration of modern neural networks"; Sun, Ming, Zhu and Li 2022, "Out-of-distribution detection with deep nearest neighbors" (not in papi) | Temperature scaling, one parameter fitted on held-out data, calibrates a network's probabilities; expected calibration error measures the gap. The distance from a network's (normalised) features to their k nearest training features flags inputs out of distribution, with no assumption on their density. Card 110: the temperature, and familiarity by recall on System 1's last-layer token vectors |
| Cheng and Novick 1990, focal sets; Cheng 1997, causal power; Tarone 1990, a modified Bonferroni method for discrete data; Terada, Okada-Hatakeyama, Tsuda and Sese 2013, LAMP (PNAS); Winston 1970, near misses (none in papi) | A condition is a contrast of outcomes with and without a fact, computed within the cases that share the facts already kept (a focal set); power is that contrast divided by the failures left to explain. With discrete tests, facts whose smallest possible p cannot pass do not count toward the Bonferroni divisor, which keeps small sets of cases testable (LAMP uses this to find significant combinations). A failure that differs from a success in few facts points at the missing condition. Cards 111 and 111.1 |
| Settles 2009, active learning literature survey; Schmidhuber 1991, curious model-building control systems; Pathak, Agrawal, Efros and Darrell 2017, curiosity-driven exploration (arXiv 1705.05363) (none in papi) | Ask for the label, or take the action, where the learner's current model is least sure (uncertainty sampling). Curiosity rewards experience the model cannot yet predict, and a pure novelty bonus is drawn to noise it can never learn. Card 112 tries an action where memory's answer is open, never twice in the same state |
| `samurai` (Yang et al. 2024, arXiv 2411.11922) | SAM 2 with motion-aware memory selection for look-alike distractors. Tried in card 104 (memory selection only): no gain; SAM's swaps among identical cows need a prediction of where each will be |
| Teed and Deng 2020, RAFT (arXiv 2003.12039; torchvision `raft_large`); Karaev et al. 2024, CoTracker3 (arXiv 2410.11831) (not in papi) | Pretrained motion: RAFT gives dense flow between two frames; CoTracker3 tracks a grid of points over a window. Card 104.1 (stopped) tried them as the evidence for the view's motion. On Crafter's repeated tiles both read motion as none: an exact one-tile shift is found at 33% (RAFT) and 18% (CoTracker3) of points, against 100% on noise, and 4–5% of real moves. In Craftium's 3D pasture (smoke test, 2026-10-13), CoTracker3 online keeps a prompted cow 78% of the time while the cow stays in view, but only 13% after it has left and come back |
| Malagón et al. 2025, Craftium (ICML; arXiv 2407.03969) (not in papi) | Gymnasium environments on the Luanti engine (formerly Minetest); its open world runs VoxeLibre, a Minecraft clone, with mobs, day and night. Reports the agent's position, yaw and pitch each step, and a voxel observation. In lockstep (sync mode) it runs at real time, about 58 steps per second per environment; the paper's ~2,700 steps per second come without lockstep, where a step advances almost no game time. The frame returned at a step is drawn from the previous step's pose. Card 107's world |
| Lin et al. 2025, Depth Anything 3 (arXiv 2511.10647; ICLR 2026) (not in papi) | Depth and rays from any number of views on a plain DINO-style transformer, with or without their camera poses. On Craftium's renders (smoke test) the shape is right (12–18% error with each frame's scale fixed), but the scale drifts by ±0.17–0.32 from frame to frame. Its Umeyama step fails when the cameras lie on a line. Card 107 tunes the single-frame metric model's depth head |
| Godard et al. 2019, Monodepth2 (arXiv 1806.01260); Zhou et al. 2017, SfMLearner (not in papi) | Depth learned without labels: each frame, moved by its predicted depth and the camera's motion, should reproduce its neighbours. The photometric loss is SSIM with L1, the smaller of two sources per pixel, and a mask that keeps only pixels the warp explains better than no motion. Card 107 uses it with the pose known, so depth comes out in the pose's units |

Previous focus (card 104, set 2026-10-13 when the user amended GOAL C1, until
104's stop the same night): SAM 2.1 for correspondence.

  Set 2026-10-13, when the user amended GOAL C1: a declared, pretrained
  perception front end with no language or class labels may supply objects'
  outlines and their correspondence across frames.
- **Why these:** series 103 solved the view's motion but not identity
  (IDF1 0.62–0.64 against 0.934 on the true state). A promptable video
  segmenter carries masks through motion and occlusion; what the agent still
  has to supply is where to point and which tracks to keep.
- **Until:** card 104's decision.

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| Ravi et al. 2024, SAM 2 (arXiv 2408.00714; SAM 2.1 checkpoints, 2024-09) (not in papi) | A promptable segmenter for images and video. A point, box or mask on one frame gives a mask, and a memory of recent frames and the prompted ones carries it forward. An occlusion score says when the object is absent. Card 104's smoke test: pointed at a Crafter creature at 16 px per tile, its top answer has IoU 0.81 (cows), 0.86 (zombies) and 0.55–0.62 (skeletons) with the true outline, by day and night; at the stored 7 px its top answer misses cows (0.07). Its "everything" mode fails on Crafter (texture pieces win) |
| Cheng et al. 2023, DEVA, "Tracking anything with decoupled video segmentation" (not in papi) | Image-level proposals and class-agnostic propagation kept apart. New objects are taken only where the propagated masks leave the frame unexplained. Card 104's births |
| Savvy, "Toward open-world video segmentation over long horizons" (arXiv 2606.15632, 2026) (not in papi) | SAM 2 propagation with discovery in uncovered regions, deferred admission (a candidate is kept only after repeated agreement), a returning track checked against its own appearance memory, and stale memory pruned. It beats DEVA+SAM on long videos (VPQ 18.4 against 11.5 on ScanNet) at 1.3 frames per second. Card 104 takes its admission and pruning, not its proposer |
| Zhang et al. 2025, OC-STORM, "Objects matter" (arXiv 2501.16443) (not in papi) | A frozen pretrained video segmenter tracks objects marked in a few frames, and per-object vectors feed a world model, which beats its pixel-only baseline on Atari and Hollow Knight. The precedent for a pretrained front end; card 104 discovers objects instead of having them marked |
| Karaev et al. 2024, CoTracker3; TAPNext++ (CVPR 2026 Findings) (not in papi) | Dense point tracking: where each pixel went, with no notion of object. The alternative not chosen (2026-10-13), kept in case masks fail on a world |

Previous focus (series 103, set 2026-10-12 after a review of object-centric
video models and tracking, until 2026-10-13 when the user chose a pretrained
front end): the world and camera layers, object files as sprites, evidence
per independent observation, and 098.6's files level on sprites.

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| SAVi, SAVi++ (Kipf et al. 2022; Elsayed et al. 2022); STEVE (Singh et al. 2022); VideoSAUR (Zadaianchuk et al. 2023); `object-centric-learning-with-slot-attention` (not the rest in papi) | Slots carried by a predictor need first-frame cues or pretrained features and GPU-days: SAVi 78 FG-ARI with cues, 48 without; with a moving camera 19 → 3. Not used: cost and priors |
| SCALOR (Jiang et al. 2020), SILOT (Crawford and Pineau 2020), `axiom` (Heins et al. 2025) | Propagation plus discovery: each object carried forward with explicit presence, new ones only from what the tracked ones leave unexplained; dozens of sprites in minutes (SCALOR MOTA 84.6% at ~90 objects). All assume a fixed camera. Card 103.2's structure |
| SPACE + MOC (Delfosse et al. 2023); `2203_10159`, `2303_15555` (Bao et al.); `2205_08515` (EISEN, Chen et al. 2022) | Motion as the teacher, not an input: Atari detection 4 → 95 (MOC), TRI-PD 10 → 51 (DOM); subtracting the known mover finds what it moves (EISEN). Card 103.3 subtracts files from the view's evidence |
| Jojic and Frey 2001, flexible sprites; Wang and Adelson 1994 (not in papi) | A layer is an appearance, a mask and a transformation; occlusion by layer order. Card 103.2's files |
| Meister et al. 2018 (UnFlow); Jonschkowski et al. 2020 (UFlow); Stone et al. 2021 (SMURF) (not in papi) | Robust photometric matching with occlusion masked out and edge-aware smoothness; census beat brightness constancy by ~35%. Card 103.1's robust likelihood |
| Engel, Koltun and Cremers 2017, DSO (not in papi) | Direct odometry models exposure: a global brightness change between frames. Card 103.1's offset |
| Zhou et al. 2017, SfMLearner; Partsey et al. 2022 (not in papi) | An explainability mask leaves out pixels that do not move with the camera; an action embedding in visual odometry +8 points of navigation success |
| Bian et al. 2022, MS-CRW; Tokmakov and Jabri 2022, RAM; Sarlin et al. 2020, SuperGlue (not in papi) | A random walk has no way to place occluded content (EPE 17.4; 3.9 with a smoothness regressor); a "no match" bin or memory nodes give hidden content a continuation. Card 098.8's failure named |
| Bewley et al. 2016, SORT; Zhang et al. 2022, ByteTrack; Cao et al. 2023, OC-SORT (not in papi) | Better detections matter most (+18.9% in SORT); low-confidence detections kept for existing tracks (IDF1 76.9 → 79.3); re-updating across a gap. Card 103.2's files lose most where detections are missing |
| Varin, Reid and Firth 2011, composite likelihood; Grünwald 2012, Safe Bayes; Holmes and Walker 2017, calibrating the power of a likelihood (not in papi) | A likelihood that treats dependent observations as independent is overconfident; raising it to a power (a learning rate) corrects it, and the power can be chosen from the data. Card 103.4's τ, chosen by the agent's own self-consistency |
| Bar-Shalom and Tse 1975, PDA; Mušicki, Evans and Stanković 1994, IPDA; Koch 2004, negative information (not in papi) | A track's evidence is its predicted detection against the density of false matches in its gate; a miss where the object could be seen lowers its existence by the detection probability and removes those places from where it may be. Card 103.5: clutter per gate replaced a world drift rate, and night's false files went from 1,083 to 18 detections |
| Spelke 1995; Xu and Carey 1996; Scholl and Pylyshyn 1999 (not in papi) | Infants individuate objects by spatiotemporal continuity before features; tracking survives occlusion only at an occluding edge. The series' priors |

Previous focus (series 102, set 2026-10-11 when the user started the series,
until card 102.8's decision): relations between any tokens, objects as what
moves together, short-term memory, the self as what actions control.

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| Battaglia et al. 2016, interaction networks (not in papi); `1706_01427` (Santoro et al. 2017, Relation Networks) | One pair function shared over every pair of objects, its messages summed per object: card 102.1's arm A. A relation network on raw object pairs can learn shortcuts that do not carry (26.5% on held-out images, via `2206_05056`), which breaking world 1 tests |
| `1110_2211` (Pasula, Zettlemoyer and Kaelbling 2007) | Rules name only the objects they need, by their relation to the action's target (deictic references, chained from the action's arguments); scored by likelihood minus 0.5 per literal. Without deictic references the planner "did not attempt to act at all". Card 102.1 revision 2's locus; card 102.6 when the target is given |
| `neural-production-systems` (Goyal et al. 2021); SPARTAN (Lei, Schölkopf and Posner 2025, arXiv 2411.06890, not in papi) | Sparse interactions with a closed default: each change reads one context token or none (NPS: ARI 0.3553 against 0.2632 with more balls at test; its parallel variant did worse than dense). Hard edges, the fewest open subject to the dense model's loss; a fixed high penalty collapses (SPARTAN: error rise when non-causal objects are removed, Pong 24.5% against 1140.2% for a transformer). Card 102.1 revision 2 |
| `2206_13452` (CDL); `2406_03234` (FCDL); `elden`; `2107_10098` | Sparse causal graphs carry to unseen positions (FCDL: reward 4.81 against 1.10 with the box at unseen positions; λ insensitive over 1e-4 to 1e-2). Penalising soft attention or input masks directly was at chance (ELDEN); a fixed penalty drops rare dependencies (CDL) |
| Louizos, Welling and Kingma 2018, hard-concrete L0 gates; Rezende and Viola 2018, GECO (not in papi) | Gates that close exactly, trained by reparameterisation; a constraint on the loss in place of a fixed penalty weight. Card 102.1 revision 2 |
| `1803_02155` (Shaw et al. 2018); Csordás, Irie and Schmidhuber 2021; Ontañón et al. 2022; Sanchez-Gonzalez et al. 2020, GNS (not in papi) | Relative positions generalise where absolute ones fail (SCAN length split, Universal Transformer 0.21 → 1.00), but fixed context gives position back: GNS clips wall distances at its radius "to maintain spatial translation invariance" (card 102.1 revision 1: 42% of a lamp's weight on walls) |
| Hill et al. 2020 (arXiv 1910.00571); `2309_00889`; Finney, Gardiol, Kaelbling and Oates 2002 (not in papi) | Positions measured from where the action happens generalise: an agent-centred view 0.60 against 0.40 for a fixed one; coordinates from the object acted on carry across positions. Anchor only on what the action fixes, never on a focus the model moves |
| Choi et al. 2019, contingency-aware exploration (arXiv 1811.01483, not in papi) | The agent's cell found without labels by attention in an inverse-dynamics model (typically 1–2 cells off on 9 × 9): how card 102.5 can find the locus |
| Wertheimer 1923, common fate; Spelke 1990, cohesion and boundedness (not in papi) | Parts that move together are one object; infants group by motion before appearance. Card 102.2's grouping |
| Wang and Adelson 1994, layered motion (not in papi) | A change explained as a few layers, each moved by one transformation; the unchanged middle of a moved bar is grouped with its ends (the aperture problem). Card 102.2 |
| Bohg et al. 2017, interactive perception (not in papi) | Acting on a scene is how a robot finds its objects and their joints; grouping from the effects of one's own actions |
| Luck and Vogel 1997; Cowan 2001 (not in papi) | Visual short-term memory holds about four objects, each with its features bound; a reference for card 102.3's capacity, not a target |
| Watson 1966; Gergely and Watson 1999 (not in papi) | Infants find their own body by perfect contingency between action and motion, and other agents by imperfect contingency. Card 102.5 |
| Vinyals, Fortunato and Jaitly 2015, pointer networks; Finn, Goodfellow and Levine 2016, motion by moving pixels (not in papi) | Output by pointing at an input, not drawing it; a video model that moves pixels by learned transformations rather than synthesising them. Card 102.4's copy way |
| Rissanen 1978, minimum description length; Hinton and Zemel 1994; Alemi et al. 2017, variational information bottleneck (not in papi) | Prefer the explanation with the shortest code: copying a token costs its source's index, drawing it the information of its content (a Gaussian's KL to a broad prior). Card 102.4 revision 1 |
| Horn and Schunck 1981, optical flow (not in papi) | The aperture problem is solved by a smoothness term: a uniform region takes its neighbours' motion. The untried remedy for 102.4's one-colour middles |
| Torr and Zisserman 2000, MLESAC (not in papi) | Robust matching as a mixture: each correspondence is an inlier at the noise scale or an outlier from a broad distribution. Card 102.5's placing, with each code's learned stillness as the mixing weight |

Previous focus (cards 098.5–098.8 and 098.4, set 2026-10-10 when the
user moved work to Crafter): object files and tracking (Kahneman,
Treisman and Gibbs 1992; Bewley et al. 2016; IPDA and PMBM; `1703_04264`;
Wald 1945), what moves by itself (`flowmo-wm`; `2303_15555`; `axiom`;
Premack 1990), kernel width by held-out likelihood (Duin 1976), the
contrastive random walk (Jabri, Owens and Efros 2020) and causal power
(Cheng 1997), until the user started series 102 (098.8 stop; 098.4 still
a draft).

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| Kahneman, Treisman and Gibbs 1992; Pylyshyn and Storm 1988 (not in papi) | An object file keeps a thing's identity through motion; it is taken up again by where it is expected, its features second. Card 098.5's files |
| Bewley et al. 2016, SORT (not in papi); Ristani et al. 2016, IDF1 (not in papi) | Predict each track's position, then assign what is seen by cost; tracks are born and die. IDF1 scores identity over each object's whole time in view |
| `flowmo-wm` (Jiang et al. 2026) | Separates the motion an action drives from drift the world adds by itself, with a residual over a zero-context transition |
| Cheng 1997, causal power; Pearl 1999, probabilities of causation (not in papi) | What a cause adds is the contrast with its absence; the share of an observed outcome the cause was necessary for is (P(y \| a) − P(y \| no a)) / P(y \| a) |
| `2106_03443` (Seitzer et al. 2021) | An action influences a part where it changes that part's predicted distribution; they contrast with the average over actions, card 098.4 with doing nothing |
| `2203_10159` (Bao et al. 2022); Jabri, Owens and Efros 2020, contrastive random walk; Wang, Jabri and Efros 2019, cycle-consistency of time (not in papi) | Card 098.8's encoder: motion as the signal that groups an object, and a walk forward through frames and back as training pairs without labels |
| `1203_2995` (Williams 2015); `1703_04264` (García-Fernández et al. 2018, PMBM); Mušicki, Evans and Stanković 1994, IPDA (not in papi) | Each track keeps a probability that its object exists, raised by hits and lowered by misses; objects not yet detected are a Poisson intensity (098.5's unseen-object density). A false event costs one tentative track, not a kind |
| Wald 1945, SPRT; van Keuk 1998; Bar-Shalom, Campo and Luh 1990 (not in papi) | Confirm or delete by a running log-likelihood ratio, with thresholds from stated error rates. Confirming on one event over thousands of views makes a false confirmation certain (098.5's first rule) |
| Mušicki and Evans 2004, clutter maps; Mahler, Vo and Vo 2011, CPHD with unknown clutter (not in papi) | Learn the false-event rate as its own population and test against it, not against a rate that includes real movers; a per-kind rate is a clutter map indexed by kind |
| `2303_15555` (MoTok, Bao et al. 2023); `1612_06370` (Pathak et al. 2017); `guess-what-moves` (Choudhury et al. 2022) | Movability learned from sparse, noisy motion evidence as a function of appearance; it carries to still members and new objects. Motion-shaped codebooks separate categories a plain codebook mixes (098.5's iron and zombie code) |
| `axiom` (Heins et al. 2025); `2006_16225` (SCOFF, Goyal et al. 2021) | Types from appearance share dynamics, state stays per object. One event creates provisional structure that a Bayesian evidence test keeps or merges |
| Blom and Bar-Shalom 1988, IMM; Wolpert and Kawato 1998, MOSAIC; Heald, Lengyel and Wolpert 2021, COIN (not in papi) | Several predictors run per track, weighted by how well each just predicted: "which predicts better" per situation at no extra cost. A new model is inferred only when none fits |
| Daw, Niv and Dayan 2005; Lengyel and Dayan 2007; `1606_04460`; Sprechmann et al. 2018, MbPA; McClelland et al. 1995 and Kumaran et al. 2016, complementary learning systems (not in papi) | Recall serves the unfamiliar and few-example cases; networks take over as data accumulate, trained by replay of stored episodes. Logan 1988: practised performance is itself retrieval, so recall's cost is indexing, not principle |
| He, Neubig and Berg-Kirkpatrick 2021, efficient kNN-LM (not in papi) | A gate trained on held-out error skips half of recall's lookups at no loss in familiar text, 10% in unfamiliar: the closest published form of CHARTER's "each where it predicts better" |
| Keane and Pylyshyn 2006; Iordanescu et al. 2009; Zago et al. 2004 (not in papi) | Ordinary tracking predicts little (last position wins after a blank); prediction pays where look-alikes crowd; strong priors persist rather than switch |
| Yu and Dayan 2005; Zacks et al. 2007; Gershman, Blei and Niv 2010 (not in papi); `axiom` | Slow updates run on surprise measured against expected noise, not every step; a new latent cause (new dynamics) when the best existing one predicts worse than an empty one |
| Kemp, Perfors and Tenenbaum 2007, overhypotheses (not in papi) | How much individuals of a kind differ is learned along with the kinds: 098.6's share of tokens needing memory of their own, with a beta prior of one episode's weight over each one's move rate |
| Duin 1976; Habbema, Hermans and van den Broek 1974; Silverman 1986, ch. 3 (not in papi) | A kernel's width chosen by leave-one-out likelihood: each stored case predicted from the others, the width that predicts best wins. Card 098.7's "like this" in place of the identity radius |
| Premack 1990; Markson and Spelke 2006; Luo, Kaufman and Baillargeon 2009; Saxe, Tenenbaum and Carey 2005; Rakison 2005; Uttal et al. 2000 (not in papi) | Infants learn "moves by itself" per kind from appearance–motion pairings and extend it to still members; standing still is no evidence against it. An inert thing that seems to move is put down to a hidden cause, not a new kind. The evidence is motion with no visible cause, coherent over time |

Previous focus (card 096, set overnight 2026-10-10 by the agent):
structure memory by consolidation (Hintzman 1986; Erickson and Kruschke
1998; Griffiths et al. 2007; McClelland, McNaughton and O'Reilly 1995;
`1511_05952`; Kurby and Zacks 2008; `dreamcoder-2`; `1606_04460`), until
card 096.2's decision (fail).

Previous focus (card 094, set 2026-10-09 with the user): object files
and a layout (Kahneman, Treisman and Gibbs 1992; Pylyshyn and Storm
1988; `2112_04035`; object-vector cells; `1911_07141`; `neural-map`;
`1803_02155`; slot attention), until card 094.2's decision (stop).

Previous focus (card 093, set 2026-10-09; set aside by the user):
working memory as an intention held between steps (Fikes, Hart and
Nilsson 1972; Bratman 1987; `rao-georgeff-bdi`; `kinny-georgeff-commitment`;
complementary learning systems). Taken up as card 097.2.

Previous focus (cards 091–092, set 2026-10-08): recall's prior through a
learned router and recall queried by the effect a goal needs (Pritzel et
al. 2017, neural episodic control; Wu et al. 2022, memorizing
transformers; STRIPS; hindsight experience replay; Hammond 1989), until
card 092's decision (revise, 2026-10-09).

Previous focus (cards 087–089, set 2026-10-08): properties as learned
action effects (Gibson; Montesano et al.; deep ensembles; Achille and
Soatto; Fisher's discriminant; invariant causal prediction; Webb et
al.; Gatys et al.; Tenenbaum and Freeman), until card 089's decision.

Previous focus (card 082, set 2026-10-06):

- **Card / rung:** [card 082](experiments/archive/082-reasoning-over-recalled-tries/card.md),
  a network that reasons over recalled tries. Rung 6 (P3), with P10 and
  P21. Set with the user on 2026-10-06, after cards 076–081: recall
  compares the query with each stored try separately and votes, so it
  cannot induce "in every opening the door and key were alike in
  colour" from its memory; hand-built inputs (roles, "on the way", card
  070's projection) each passed one test only. CHARTER now judges recall
  and networks by held-out prediction of the agent's own experience.
- **Why these:** networks that read a set of stored examples and predict
  a new one (in-context), relations as comparisons that keep identity
  out, retrieval trained with the reasoning stage, and what training
  data makes a network reason over its context rather than memorise.
- **Until:** card 082 has a decision.

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| `2106_02584` (Kossen et al. 2021, Non-Parametric Transformers) | The whole dataset is the input; attention alternates between rows (datapoints) and within a row (attributes). Trained on one dataset by masking targets and predicting them from other rows: our setting. Lookup task: correct on 99.9% where k-NN and deep kernels are at chance (RMSE 5.2–6.4 against NPT's 0.24–0.75); predictions follow labels changed at test time. Shuffling the other rows at test time shows whether a dataset's predictions use them. Never tested on a held-out attribute value. O(n²) in rows |
| `1901_05761` (Kim et al. 2019, Attentive Neural Processes); `1807_01622` (Garnelo et al. 2018, Neural Processes) | Reading a context set of (input, outcome) pairs: averaging the set into one vector underfits; self-attention among context pairs and cross-attention from the query fix it. Dot-product attention can collapse to nearest neighbour. Both meta-train on many separate functions, which we do not have |
| `2112_10510` (Müller et al. 2021, Prior-Data Fitted Networks) | A transformer trained on millions of synthetic datasets from a hand-written prior does Bayesian inference in context (matches the exact GP posterior; transfers to 20 real tabular sets). Its quality is the prior's; a hand-written prior is the engineering CHARTER rules out |
| `2304_00195` (Altabaa et al. 2023, Abstractor) | Relational cross-attention: attention scores from inner products of the objects' projections, values from symbols (positions or roles), so object features never reach the output. Several heads, separate query and key projections for asymmetric relations; all pairs. The diagonal leaks single-object information |
| `2012_14601` (Webb et al. 2021, ESBN) | A memory that passes only similarities and a confidence to its controller, never the vectors: 95–100% on four relational tasks with 95 of 100 images withheld (Transformer 67–80%). Needs normalisation over the context (50% without it). Tested on sameness of whole images only |
| `2206_05056` (Kerg et al. 2022, CoRelNet); `1706_01427` (Santoro et al. 2017, Relation Networks) | All-pairs similarity matrices as the only input carry to unseen relations (83–100%), but fail (≈58%) when training lacks the base patterns, drop to ≈55% when raw features are added beside the relations, and are fooled by a spurious shared feature without regularisation. A relation network on raw object pairs learns shortcuts and does not carry (26.5% on held-out images) |
| `2202_08417` (Goyal et al. 2022, retrieval-augmented RL) | A learned retrieval (keys and queries from the agent's own encoder, top-k) followed by attention over the retrieved items, trained end to end with the agent; retrieved items re-encoded each update, so no stale keys. Querying with the plain state was no better than no retrieval; a learned query was (+11% Atari; BabyAI 45% to 74%). The router-then-reasoner design |
| `2203_08913` (Wu et al. 2022, Memorizing Transformers) | k-nearest-neighbour retrieval from a large memory into one attention layer, top 32; approximate retrieval is tolerated, normalised keys handle staleness; gains come from rare items |
| `2205_05055` (Chan et al. 2022) | When a network reasons in context and when it memorises in its weights: few classes, no variation within a class and fixed meanings give memorisation (100 classes: in-context at chance); many rare classes, variation and meanings that change between contexts give in-context learning. One world with one fixed relation is the memorising regime unless the outcome cannot be read from the query alone |

Previous focus (cards 049–050, set 2026-10-03):

- **Card / rung:** [card 049](experiments/archive/049-recall-through-conditions/card.md),
  recall through the conditions that matter, and
  [card 050](experiments/archive/050-own-tries-first/card.md), own tries first
  (kept as version 9, 2026-10-04). Before rung 1. Set with the user on
  2026-10-03, after tracing card 048's failures. In both, a token in view
  that does not matter to the action (a second door; a key missing from
  the floor) dropped every matching stored try's weight to zero. Recall
  compares the whole view, and its similar-thing level is off (β ≈ 0 in
  all five seeds). The aim is memory queried through the conditions that
  matter for each action, generative and preventive, so that irrelevant
  tokens cannot veto a memory and new but similar situations can query
  old ones.
- **Why these:** which cues enter a query (contrast, default exclusion,
  cue competition); conditions matched one way, from the stored try to
  the present; references relative to the target and the hand; relations
  as distances within one part; conditions from few contrasting tries.
- **Until:** the user sets the focus for card 051 (the planner).

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| Cheng 1997, causal power (not in papi); Cheng and Novick 1991 (not in papi) | A cue's generative and preventive power come from the contrast in outcomes with and without it. A cue that never varied has no measurable power: it is background (an enabling condition), not a mismatch |
| Griffiths and Tenenbaum 2005, causal support (not in papi) | Whether a cue matters at all is a model comparison, "matters" against "does not", decided from few tries. Exclusion is the default |
| `1110_2211` (Pasula, Zettlemoyer and Kaelbling 2007) | Rules name only the objects they need, by their relation to the action's target, with a penalty on rule size and a noise outcome for rare exceptions |
| `2406_03234` (Hwang et al. 2024) | Which inputs matter changes with the situation: a learned codebook over (state, action), each code with its own sparse dependencies |
| `2007_02863` (Pitis et al. 2020, CoDA) | Interactions are local, so tokens outside an action's local dependencies should not affect a match. Its dependencies come from query–key attention, which LESSONS warns against |
| `2106_03443` (Seitzer et al. 2021); `elden` (Hu et al. 2023) | Whether a token mattered in one try, scored by how much the model's prediction changes with it |
| `2103_00589` (Silver et al. 2021); `2105_14074` (NSRTs, Chitnis et al. 2022); `schema-networks-zero-shot-transfer-with-a-generative-causal` (Schema Networks); DOORMAX (Diuk et al. 2008) | Group tries by effect, keep what every success shares, add a condition only when a failure forces it; stored conditions are matched one way, so extra objects cost nothing. Their attributes are given, ours are learned |
| Rescorla and Wagner 1972; Kamin 1969; Kruschke 2001, EXIT (none in papi) | Cue competition: a cue earns weight only by predicting what the others leave unexplained (blocking). Attention fast and specific to the situation |
| Kruschke 1992, ALCOVE; Nosofsky 1986; Medin and Schaffer 1978 (none in papi) | Recall's present base. Similarity multiplied over dimensions lets one mismatch veto a memory, unless attention on irrelevant dimensions is near zero |
| `the-relational-bottleneck-as-an-inductive-bias-for-efficient` (Webb et al.); Gentner et al. 1993; Hummel and Holyoak 1997, LISA | Relations as similarities between two objects in one part, never their attributes: what carries "same colour" to a new colour |
| Gopnik and Sobel 2000; Mitchell, Keller and Kedar-Cabelli 1986; Love et al. 2004, SUSTAIN (none in papi) | One success and one failure differing in one token can settle a condition; a surprising outcome stores a new case or re-indexes old ones |
| `1501_01332` (Peters, Bühlmann and Meinshausen 2016, invariant causal prediction) | A true condition predicts the outcome alike in every room or layout; a distractor does not |
| `neural-production-systems` | A rule binds one primary slot and one context slot. Its selection is query–key attention, the failure in LESSONS |

Previous focus (cards 036–037, set 2026-09-29):

- **Card / rung:** [card 036](experiments/archive/036-fresh-codes/card.md), fresh
  codes for new things, then [card 037](experiments/archive/037-recall-in-the-planner/card.md),
  recall in the planner. Before rung 1. Set with the user on 2026-09-29,
  after card 035 stopped. Recall on the encoder's vectors replaces the
  counted lookup behind the planner's entries, and novelty is judged per
  action by the vote's weight. Card 036 first gives each new tile a name
  of its own.
- **Why these:** exemplar recall as the source of predictions, with a
  learned metric per action and its weight as doubt.
- **Until:** card 037 has a decision.

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| `1703_01988` (Pritzel et al. 2017, Neural Episodic Control) | Predictions from a kernel-weighted sum over stored experiences in a slowly changing embedding; it latches onto a success as soon as it is seen. Card 037's entries are this over the planner's stored tries |
| Nosofsky 1986, the generalized context model (not in papi) | A new item is judged by a similarity-weighted vote of stored items, with learned attention per dimension: recall's k and λ |
| Kruschke 1992, ALCOVE (not in papi) | Attention per dimension learned from error; it shifts to the dimensions that tell outcomes apart. Card 037 learns λ per world and action |
| `1604_02354` (Bayesian NCA; restates Goldberger et al. 2004) | Leave-one-out prediction as the objective for the metric: card 037's λ fit |
| `1703_05175` (Snell et al. 2017, prototypical networks) | Distance to a prototype as doubt; card 035's radius and card 036's fresh codes |
| MacKay and Peto 1995, "A hierarchical Dirichlet language model" (not in papi) | A context's own counts are smoothed toward a shared back-off distribution through a Dirichlet prior whose strength α is fitted by leave-one-out likelihood. Card 038's recall (revision agreed with the user on 2026-09-30): a key's own tries with the neighbours' vote as the prior, α fitted per world and action |

Previous focus (card 035, stopped 2026-09-29):

- **Card / rung:** [card 035](experiments/archive/035-novelty-from-own-tiles/card.md),
  novelty from a code's own tiles: card 034's recall-trained codes, read
  with a new rule. A tile is "new" in a codebook only when it lies
  farther from its nearest code than α times that code's own spread, with
  α set by leave-one-out on familiar tiles. Before rung 1. Approved by the
  user on 2026-09-29 ("get the novelty signal working"), under CHARTER.md's
  new point "One latent space". It was first drafted as a sparsity
  penalty on recall's weights; that probe placed the failure in the
  novelty rule.
- **Why these:** a code as a prototype with a radius, and choosing that
  radius without the test; the sparsity papers were read for the first
  draft.
- **Until:** card 035 has a decision (stopped; see its section 8).

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| `2107_10098` (Lachapelle et al. 2022, mechanism sparsity) | Latent factors are recovered, up to permutation, when each mechanism depends on few of them, the learned dependency graph is penalised for its edges, and the data vary enough (a graph connectivity condition). Binary masks with a penalty on their expected count; synthetic data only. Card 035's first draft used the continuous analogue on recall's weights, one group per part |
| Yuan and Lin 2006, "Model selection and estimation in regression with grouped variables" (not in papi) | The group lasso: a Euclidean norm per group of weights, summed, sets whole groups to zero. Card 035's first draft grouped recall's weights by the part a codebook quantises |
| `1811_12359` (Locatello et al. 2019) | Without declared biases nothing identifies factors, and seeds matter as much as methods: fixed settings, many seeds, no selection by the test |
| `1703_05175` (Snell et al. 2017, prototypical networks) | A class is a prototype, and a query's distance to it is the doubt. Card 035's code is a prototype whose radius comes from its own training tiles |
| `1604_02354` (Bayesian NCA; restates Goldberger et al. 2004) | Leave-one-out prediction on the training set as the selection signal: card 035 chooses α this way, on familiar tiles only |
| Kruschke 1992, ALCOVE (not in papi) | An exemplar model that learns attention per dimension by error-driven learning; attention shifts to the dimensions that tell the categories apart. Recall's per-action weights are this attention |

Previous focus (card 034, stopped 2026-09-29):

- **Card / rung:** [card 034](experiments/archive/034-recall-teaches-the-encoder/card.md),
  recall teaches the encoder: card 033's recall term trains card 031's
  encoder, with room in the codebooks, so that things that act alike share
  codes and a new appearance falls in with them. Before
  rung 1. Set with the user on 2026-09-29, after card 033 stopped (its
  section 8, and CHARTER.md's "Current direction"). Kinds are distributed
  across the codebooks, never merged. The user's fallback is to build
  outline and appearance as separate parts of the encoder.
- **Why these:** the direction's second layer needs encoder features in
  which a kind's members agree. Card 031's encoder has none (card 033,
  section 8).
- **Until:** card 034 has a decision (stopped at its gate; see its section 8).

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| `1802_02745` (Feinman & Lake 2018) | A small convolutional network trained to name objects by shape, with colour and texture random, learns to generalise by shape. Doing so for a new colour of a trained category (first order) takes less data than for a new category (second order). Second order reaches 0.7 at 6 examples of 8 categories, 3 of 32, or 12 of 4. We have 4 kinds with several members, 3 members each: the edge of that range. L2 regularisation and small random shifts mattered |
| `1706_08606` (Ritter et al. 2017) | ImageNet-trained one-shot models prefer shape to colour, but the strength varies greatly across seeds of equal accuracy: report many seeds |
| `1811_12231` (Geirhos et al. 2019) | ImageNet networks judge by texture, not shape. Training on style-transferred images makes them judge by shape, so the bias comes from the data |
| `2004_11362` (Khosla et al. 2020, supervised contrastive) | The kind term of the drafting probes: each item is pulled toward the others with its label and away from the rest (temperature 0.1). Hard labels; card 034 uses recall's graded, per-action similarity instead |
| `1703_05175` (Snell et al. 2017, prototypical networks) | A class is the mean of its members; a new item is classed by its distance to the means. This is the second layer's "which kind is this new appearance", with distance as doubt |
| Smith et al. 2002, "Object name learning provides on-the-job training for attention" (not in papi) | Toddlers taught four categories organised by shape start to extend new names by shape: the shape bias is learned |

Previous focus (card 033, stopped 2026-09-29):

- **Card / rung:** [card 033](experiments/archive/033-relation-codes/card.md),
  relation codes: recall of door tries, compared in card 031's encoder,
  predicts a door of a never-seen colour; "fits" becomes a code when it
  explains the tries more cheaply than one rule per colour. Before rung 1.
  Drafted with the user, 2026-09-29, after card 032 was stopped.
- **Why these:** the user's direction, counting → recall → weights. Recall
  is fast and nonparametric; replay trains the encoder slowly. The
  comparison must be computed, never looked up, to reach a new colour.
  Card 030's reading on relations, Plotkin and description length (below)
  still applies.
- **Until:** card 033 has a decision (stopped; see its section 8).

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| `1703_01988` (Pritzel et al. 2017, Neural Episodic Control) | A slowly changing encoder writes every experience to a memory; a lookup is a kernel-weighted sum over the p nearest keys (p = 50). It learns significantly faster than DQN and A3C, and latches onto a success as soon as it is experienced. Card 033's recall is this with one neighbour and our comparison as the key |
| `1606_04460` (Blundell et al. 2016, Model-Free Episodic Control) | Nearest-neighbour memory over a VAE's 32 numbers learns one-shot and faster than parametric learners early on, and may be overtaken later: the case for recall first, weights later |
| Shepard 1987, "Toward a universal law of generalization" (not in papi) | Generalisation falls off exponentially with distance in a psychological space: card 033's vote weight exp(−distance) |
| Nosofsky 1986, the generalized context model (not in papi) | Exemplar model: a new item is classed by a similarity-weighted vote of stored items, with learned attention weights per dimension; card 033's λ |
| `1604_02354` (Bayesian NCA; restates Goldberger et al. 2004) | Neighbourhood components analysis learns a metric by leave-one-out nearest-neighbour prediction: each point is predicted from the others. Card 033's objective, with unnormalised weights and a prior so that distance shows as doubt |
| `2012_14601` (Webb et al. 2021, ESBN) | A memory binds entity embeddings to abstract variables, retrieved by comparison; rules carry to withheld entities (at least 95% with 95 of 100 images withheld). Labelled tasks |
| `the-relational-bottleneck-as-an-inductive-bias-for-efficient`, `2304_00195` | Processing that sees only comparisons between objects transfers to new objects |

Previous focus (card 032, stopped 2026-09-29):

- **Card / rung:** [card 032](experiments/archive/032-fewest-codes/card.md),
  fewest codes: card 031's encoder must describe the tiles with as few
  codes as it can. [Card 031](experiments/archive/031-codes-from-pixels/card.md)
  (codes from pixels; revise) found that learned codes lose nothing but
  name tiles arbitrarily. Before rung 1. Changed with the user,
  2026-09-29, when card 030 was stopped.
- **Why these:** the user's direction (card 031, appendix B): tile, later
  a segment → vector → several codebooks → rules and goals over codes. The
  codebooks must not repeat each other, and what each code means must not
  be engineered; principled mathematics should make them useful. The
  papers cover how discrete codes are learned, and what does and does not
  identify separate factors without labels.
- **Until:** card 032 has a decision.

**What the reading found** (2026-09-29, read in full; papi's automatic
summaries failed for lack of a Gemini key):

1. **Nothing identifies factors from single images** (`1811_12359`).
   Infinitely many entangled codes fit the data equally well. Across
   more than 12,000 models, the seed and the regularisation strength
   mattered more than the method, and choosing a model by a label-based
   score is supervised selection. So: declare the biases, fix the
   settings in advance, report many seeds, and never tune on the test.
2. **Changes identify factors**, when each change touches few of them and
   which ones changes varies:
   - Pairs sharing all but a few factors (`2002_02886`): median DCI
     score (a disentanglement measure) on Shapes3D 94.6% against 70.9%
     for the best unsupervised method. A partial failure on SmallNORB.
   - A Laplace prior on changes between frames (`2007_10930`): dSprites
     MCC 58.8 against 46.0 and 41.6 for two earlier methods (Ada-GVAE,
     PCL). MCC is the mean correlation between matched true and learned
     factors. No gain on Natural Sprites, where shape never changes
     within a pair.
   - Sparse masks on what each latent and action depends on
     (`2107_10098`): MCC about 0.97 against about 0.58 unregularised, on
     synthetic 20-number data only. No gain with linear transitions.
3. **In our world these separate only what changes.**
   - Toggling changes only a door's state; stepping into a doorway
     changes only the agent drawn there.
   - Colour never changes apart from the kind of thing (pick up and drop
     change both), so no paper's condition holds for colour.
   - An attribute that never changes is separated only by capacity
     (codebooks too small to name every tile) and by the encoder's
     structure.
   - No guarantee covers discrete codes, or inputs outside the training
     data.
4. **Several codebooks** (`1803_03382`): cutting the encoder's output into
   slices, each quantised against its own codebook, avoids index collapse
   (only a few codes in use). Two slices were best for translation. The
   paper says nothing about factors.
5. **Pitfalls.**
   - Pairs in which the thing leaves its place (a key picked up leaves
     floor) share nothing, and pair methods then force false sharing.
   - A codebook large enough to name every tile leaves the others free to
     go unused.
   - Counting dependencies alone can favour one merged kind × colour
     code.

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| `1811_12359` (Locatello et al. 2019) | No factors without declared biases; seeds matter more than methods; fixed settings, many seeds, no selection by the test. Names interaction, grouping and time as sources of bias |
| `2002_02886` (Locatello et al. 2020) | Pairs that share all but k factors identify them (continuous, invertible, varied sharing). Ada-GVAE estimates which factors changed with a threshold; paired reconstruction is a label-free selection score. Our door toggles and doorways fit (k = 1); pick up and the vase breaking share nothing |
| `2007_10930` (Klindt et al. 2021, SlowVAE) | An absolute-value (Laplace) prior on changes identifies factors up to permutation; no help for factors that never change within a pair |
| `2102_08850` (Zimmermann, Sharma, Schneider, Bethge and Brendel 2021, "Contrastive learning inverts the data generating process") | A contrastive loss whose score is a distance recovers the generating variables. With the latent space a convex body (a box is one), a uniform marginal and an Lα distance with α ≥ 1, α ≠ 2 matching the true conditional, the encoder identifies them up to permutation and sign (their second theorem on convex bodies); on a sphere only up to rotation. Empirically either the box or the matching distance was enough. Synthetic data and small image sets only. Card [172](experiments/172-factors-from-sparse-change-over-time/card.md) uses the box and the L1 distance (added 2026-11-27) |
| `2103_03230` (Zbontar et al. 2021, Barlow Twins) and `2105_04906` (Bardes et al. 2022, VICReg) | A cost on the squared off-diagonal entries of the embedding's correlation (Barlow Twins) or covariance (VICReg) matrix removes redundancy between coordinates. Both use it against collapse of wide embeddings, not to find factors: it removes linear redundancy only, and any rotation of a decorrelated code is still decorrelated, so the axes must come from elsewhere (here, the L1 distance and the cost on change). Card 175 adds the correlation form to card 173's loss |
| `2107_10098` (Lachapelle et al. 2022) | Sparse masks on what each latent and action depends on. In counts: each entry reads as few codebooks as possible. Synthetic vectors only |
| `1803_03382` (Kaiser et al. 2018) | Sliced vector quantisation: several codebooks for one vector, avoiding index collapse |
| `1711_00937` (VQ-VAE) | Nearest-code quantisation, straight-through gradients, codebook and commitment terms |
| `1705_00154` (Asai and Fukunaga 2018, LatPlan) | Discrete latent propositions learned from pixels, so that a classical planner can test them exactly. Card 042: codes give recall the identity a planner needs; a weighting of continuous vectors could not |
| `1802_04942` (Chen et al. 2018, β-TCVAE) | The total correlation (the sum of each latent's entropy minus their joint entropy) is the term that measures latents sharing information; penalising it favours factorial codes. Card 032: with tiles kept distinct the joint entropy is fixed, so penalising the sum of codebook entropies penalises it exactly (Barlow's minimum entropy codes, 1989) |
| `1802_05983` (Kim and Mnih 2018, FactorVAE) | The same penalty estimated with a discriminator; better trade-off of rebuilding against disentanglement than β-VAE. We compute it directly: codes are discrete and there are 20 tiles |

Previous focus (card 030, stopped 2026-09-29; still the reading for the
card on rules with a shared variable):

- **Card / rung:** the transfer card, to be drafted from
  [card 029's appendix B](experiments/archive/029-subgoals-from-the-model/card.md):
  attributes found as recurring differences, rules over relations, a
  withheld colour as the test. Before rung 1. Changed with the user,
  2026-09-28.
- **Why these:** the user's framing. An attribute is any respect in which
  things can be alike or differ, found by general pattern matching, and
  shape is as much an attribute as colour. The evidence should choose
  which attribute a rule uses (the goal "get a key" is about shape; the
  door's condition is a colour match), and compression should favour
  rules that apply to new objects. The papers cover four things:
  - what an attribute is, and how to test one;
  - finding attributes and relations by comparison;
  - rules over relations, and compression;
  - how far to generalise, and how to test it.
- **Until:** the transfer card has a decision.

**What the review found** (21 papers added to papi on 2026-09-28 and read
in full; papi's automatic summaries failed for lack of a Gemini key):

1. **No paper finds the attributes themselves from raw pixels without
   labels.** DORA and SME are given features and dimensions. ARC solvers,
   PrAE, the Abstractor and the neuro-symbolic concept learner are given
   attribute slots, values or words. Methods that learn everything from
   data collapse on values held out: PGM's held-out shape–colour split
   fell to 12.5%, which is chance. The discovery step is ours to design.
2. **They agree on the rest:**
   - **An attribute is a transformation that recurs.** It commutes with
     the others (Higgins: factors are subgroups of the world's
     symmetries), and it can be checked against the model (Ravindran: a
     symmetry is a relabelling that leaves the dynamics unchanged;
     nothing has to perform it). Swapping red and blue across keys and
     doors together leaves every learned rule unchanged. Swapping only
     the keys breaks the door rule, so the model forces colour to line
     up across shapes.
   - **Once an attribute exists, "same along it" is a generic relation**
     (DORA 2022: same, more or less on any dimension). A match needs a
     shared variable (Plotkin: the same pair of differing terms becomes
     the same variable); otherwise the result is "any key opens any
     door".
   - **Compression favours the relational rule only when it pays.** In
     DreamCoder's terms, one colour never pays and three can. So score
     the attributes and the rules together.
   - **The agent's own play cannot tell "same colour, for all colours"
     from "one rule per colour seen".** Both fit, and only the prior
     (description length) separates them (Tenenbaum & Griffiths, weak
     sampling). The withheld-colour test measures that prior.
   - **Which attribute a rule uses is identified only by contrasts**, for
     example a wrong-colour key held at a door (Hill et al.; DORA).
3. **Pitfalls.**
   - A relational rule carries to an unseen colour only if attribute
     values are computed from pixels, not looked up. Relational-model
     clusters, the Apperception Engine's invented facts and learned
     symbols all give an unseen colour no value.
   - Building the answer in: a hand-split palette, or a special colour
     atom, makes a pass measure us, not the agent.
4. **Our tiles** (checked 2026-09-28):
   - One substitution of pixel values (red values to blue values) turns
     every red key and door into the blue one, and each object's outline
     is identical across colours. Colour is exactly a recurring
     difference.
   - But a key and its closed door share no pixel value: the key uses
     reds 255, 226, 198, 170 and 85; the door uses 192, 161 and 114. So
     "same colour" cannot be pixel equality. It has to be the
     correspondence the substitutions define. The open door shares
     shades with the key, and toggling links the open door to the closed
     one.
5. **Test design the papers suggest:**
   - PGM's graded splits: a withheld pair (blue key and blue door seen,
     never used together), a withheld colour (blue never seen), and a new
     shape.
   - A near miss: a wrong key at the withheld door stays shut.
   - A permuted world (each key opens a door of another colour), where
     the match rule must not win.
   - Training on 1, 2 and 3 colours, to show the break-even point.
   - A record of what we built in (Chollet).

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| `1812_02230` (Higgins et al. 2018) | Factors as subgroups of symmetry transformations. A factoring test: two families of transformations commute, each changing only its own part (red key → blue key → blue door equals red key → red door → blue door). Assumes the group is given |
| `an-algebraic-approach-to-abstraction-in-reinforcement-learni` (Ravindran 2004) | A symmetry is a relabelling that leaves the dynamics unchanged. It confirms a candidate attribute against our model and aligns colour across shapes. The same-colour orbit of (held, door) pairs (every pair a colour swap can reach) is the relational atom. Bayesian choice among candidate transformations needs a floor on exact models |
| `1904_00243` (Caselles-Dupré et al. 2019) | Still images cannot fix a transformation; transitions can. With exact pixels a substitution is explicit, and checking it against the effects model supplies the interaction. Its factoring was built by hand |
| `2002_11963` (van der Pol et al. 2020) | "Transform, then step" equals "step, then transform", as a working test. Negatives prevent collapse (our evidence penalty). Equivariance under actions gives structure within an object, not the key–door correspondence |
| `equivalence-notions-and-model-minimization-in-markov-decisio` (Givan et al.) | Our kinds are bisimulation groups: they group things, never pair members of one group with members of another. Colour is that pairing |
| `1412_2309` (Chalupka et al.) | An attribute is a difference that makes a difference to a given outcome: colour matters for opening, not for picking up. "X in view" atoms can be spurious correlates |
| `a-theory-of-the-discovery-and-predication-of-relational-conc` (DORA 2008) | Predicates are what survives intersection across compared pairs. Our kinds and rule outcomes can supply the comparison schedule DORA leaves open. Given features and dimensions |
| `1910_05065` (Doumas et al. 2022) | Same, more or less, read off any dimension as a generic relation; zero-shot transfer from Breakout to Pong by analogy. Its pixel front end codes x, y, size and RGB by hand |
| `gentner-structure-mapping` (1983), `gentner-markman-analogy-similarity` (1997), `structure-mapping-engine` (1989) | Alignment: an attribute is an alignable difference between things otherwise in correspondence. Candidate inferences are the transfer step (a 25-month-old with coloured keys and doors asks "Where the white door?"). All on hand-coded predicates |
| `2102_10717` (Mitchell 2021) | Survey of analogy in AI: every method is given its vocabulary. Shortcut warnings (a ResNet scores about 90% on RAVEN from the answer panels alone) |
| `1902_00120` (Hill et al. 2019) | Which relation a rule uses is identified only by contrasts that differ in that relation alone |
| `the-relational-bottleneck-as-an-inductive-bias-for-efficient`, `2304_00195`, `2012_14601` | Processing that sees only comparisons between objects transfers to new objects: ESBN is at least 95% correct with 95 of 100 images withheld. One relation per attribute. All trained on labelled tasks |
| `plotkin-inductive-generalization` (Plotkin 1970) | Least general generalisation: the same pair of differing terms becomes the same variable, which is how a match arises: opens(door(X)) ← held(key(X)). On atomic appearance names it gives "any key opens any door". It also runs on pixel arrays, where pixels differing only by a (red, blue) pair become one colour variable |
| `2008_07912` (ILP at 30), `2005_02259` (Popper) | Predicate invention scored by compression; a bias that bans constants. Popper is an offline check that size alone favours the relational rule once attribute facts exist. Background knowledge supplied and noise-free |
| `1910_02227` (Apperception Engine) | The cheapest unified theory, with rules that contain no constants. Groups of mutually exclusive invented predicates are formal attributes. Invented values are facts about each object, so an unseen colour gets none. The follow-up on raw pixels (Sokoban, 2021) is not in papi |
| `schema-networks-zero-shot-transfer-with-a-generative-causal`, `an-object-oriented-representation-for-efficient-reinforcemen` | Our current learner's relatives. DOORMAX's merge is a propositional generalisation: given a "held colour = front colour" term, it learns the match after three colours. Discovering the term is the problem |
| `kemp-structural-form`, `learning-systems-of-concepts-with-an-infinite-relational-mod` | A grid is a product of two forms, scored against a flat partition (shape × colour). The clique form says "the relation holds within clusters" for the whole form. The infinite relational model allows one partition per type and cannot state "diagonal" |
| `tenenbaum-griffiths-generalization` (2001) | Generalise widely along dimensions where examples vary, narrowly where they do not. Under weak sampling (the agent's own play), only the prior separates the relational rule from per-colour rules |
| `lake-bpl` (Lake et al. 2015) | How much a kind may vary is learned from other kinds. A new outline gets a modest prior of being a key, settled by one pick up |
| `dreamcoder` | Library abstraction by compression. The relational rule pays only with enough colours; score the factoring and the rules together |
| `2103_14230` (PrAE) | A rule's probability sums over the value assignments it allows, so rules can teach attributes. No attribute labels, but the attribute slots are given |
| `1807_04225` (PGM), `bongard-logo`, `1911_01547` (Chollet), `2210_09880` (ARGA) | Test designs: graded held-out splits (held-out shape–colour fell from 59.1% to 12.5%, chance 12.5%), near-miss negatives, a record of what was built in. ARGA's dynamic parameter binding is our match rule, over given attributes |

Earlier focus (cards 001–002, until card 002 has a decision):

- **Cards / rung:** 001 (architecture selection, before rung 1) and 002
  (rare-event sampling, rung 1).
- **Why these:** each is the source of a mechanism one of card 001's five
  candidates or card 002's samplers uses; the cards say which. Both cards
  serve the first part of GOAL.md's main insight: how close a goal is.
- **Until:** card 002 has a decision.

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| `2304_01203` (QRL) | Hub H's structure: encoder, latent transition, quasimetric d, actions scored by d(T(z, a), g); goals as sets of states; its transition loss in the learned quasimetric (round 2). Random-policy MountainCar: 85.5 ± 3.6 vs Q-learning 22.1, 5 seeds |
| `2208_08133` (MRN) | H's quasimetric head, by its Proposition 1; distance to a goal set is the minimum over members. Its RL results are weak evidence |
| `2211_15120` (IQE) | Better-evidenced quasimetric head, used by QRL; the alternative to MRN |
| `2402_15567` (HILP) | H's objective: action-free lower-expectile regression toward 1 + d on hindsight goals, EMA target |
| `ogbench` | Why expectile over QRL: GCIVL holds up on noisy and pixel data where QRL falls to near 0; E's Q-function expectile method is strong on noisy manipulation |
| `1707_01495` (HER) | Hindsight goals from later in the same trajectory ("future"); its goal space was supplied, which we do not do |
| Ross, Gordon and Bagnell 2011 (DAgger; not in `papi`) | A cloned policy drifts to states the demonstrator never showed; the demonstrator labels the learner's own states and the fit is repeated. Card 202's `dagger.py`. It did not help there: the script's moves come from a map the learner lacks, so its answers stay ambiguous from tokens (agreement 38% to 51%, survival unchanged) |
| Fujimoto, Conti, Ghavamzadeh and Pineau 2019 (discrete BCQ; not in `papi`) | Bootstrapped values learned from recorded data over-estimate actions the data never took; the maximum in the target is restricted to actions a cloned behaviour model gives enough probability. Card 202.2's target takes its maximum over actions the support head gives 2% or more |
| Stachenfeld, Botvinick and Gershman 2017, "The hippocampus as a predictive map" (Nature Neuroscience; not in `papi`) | Place cells encode the discounted states that follow, learned from one transition at a time. The biological form of card 202.2's closeness by propagation (the user, 2026-10-31: give the brain's counterpart) |
| Johnson and Redish 2007, "Neural ensembles in CA3 transiently encode paths forward of the animal at a decision point" (Journal of Neuroscience; not in `papi`) | At a choice point the hippocampus sweeps a short way down each option in turn before the animal commits. The biological form of card 209's acting rule: each action's one imagined next state is valued, and the closest is taken |
| Sutton 1991, Dyna (SIGART Bulletin 2(4)); Ball, Smith, Kostrikov and Levine 2023, "Efficient Online Reinforcement Learning with Offline Data" (RLPD, arXiv 2302.02948); Wolpert, Miall and Kawato 1998, "Internal models in the cerebellum" (Trends in Cognitive Sciences); Schultz, Dayan and Montague 1997 (Science) (none in `papi`) | **The agent's own play in training** (draft card [209.1](experiments/209.1-own-play-in-training/card.md)). Dyna: the model of what actions do is learned from the agent's own transitions. RLPD: when prior data and own experience are learned from together, each batch draws a fixed share from the agent's own (half there, a quarter in card 209.1). The brain's counterparts: a forward model corrected by the error between the predicted and the felt result of one's own movement, and the value of a choice corrected by what it led to |
| Kostrikov, Nair and Levine 2021, implicit Q-learning (arXiv 2110.06169); Kumar, Fu, Tucker and Levine 2019, BEAR (arXiv 1906.00949); Morris, Nevet, Arkadir, Vaadia and Bergman 2006, "Midbrain dopamine neurons encode decisions for future action" (Nature Neuroscience); Dabney et al. 2020, "A distributional code for value in dopamine-based reinforcement learning" (Nature) (none in `papi`) | **A value target from the data's own actions** (card [209.3](experiments/209.3-closeness-target-from-the-datas-own-actions/card.md), which missed: calibrated in view, 58.6% from memory against the maximum's 72.5%, because the recordings never walk back to a remembered token). BEAR: a target that takes the best over actions the data never took copies their unchecked, over-rated values and spreads them backward. Implicit Q-learning: fit the value at an upper expectile of what the data's own next actions gave, so no action outside the data is ever queried; `ogbench`'s goal-conditioned form (GCIVL) holds up on noisy and pixel data. The brain's counterpart: dopamine neurons signal the prediction error for the action the animal went on to take (Morris), and differ in how they weigh good against bad surprises, some learning an optimistic, upper-expectile value (Dabney) |
| Andrychowicz et al. 2017, hindsight experience replay (arXiv 1707.01495); Lanka and Wu 2018, ARCHER (arXiv 1809.02070); Schramm, Deng, Granados and Boularias 2022, USHER (CoRL); Sarel, Finkelstein, Las and Ulanovsky 2017, "Vectorial representation of spatial goals in the hippocampus of bats" (Science); Charnov 1976, "Optimal foraging, the marginal value theorem" (Theoretical Population Biology) (none in `papi`) | **Hindsight only for what the state holds** (card [210](experiments/210-hindsight-only-for-what-the-state-holds/card.md): the rule lowers the value of an unlocated goal from 0.67–0.69 to 0.51–0.60; the target's maximum holds up the rest). Relabelling a trajectory with a goal it went on to meet is sound where the outcome follows from the state and actions; where it does not (chance, or a part of the world not seen), only the goals that arrived are drawn and their value reads too high (ARCHER, USHER). Here an unlocated goal is valued 0.6 against a met rate of 0.01 to 0.12. The brain's counterpart: a goal whose place is known is held as a direction and a distance, also when hidden from view (Sarel); food not yet located is judged by the habitat's average rate of encounter, learned from the forager's own searching (Charnov) |
| Tamar, Wu, Thomas, Levine and Abbeel 2016, value iteration networks (arXiv 1602.02867); Foster and Wilson 2006, "Reverse replay of behavioural sequences in hippocampal place cells during the awake state" (Nature); Pfeiffer and Foster 2013, "Hippocampal place-cell sequences depict future paths to remembered goals" (Nature) (none in `papi`) | **Closeness carried across the remembered map** (card [210.1](experiments/210.1-closeness-carried-across-the-remembered-map/card.md), kept). A value iteration network computes a value map inside the network by repeating one local step, each position from its neighbours, so what is learned near the goal holds at any distance; only the local quantities (reward, whether a step is possible) are learned. With nothing fitted this form reaches 91.3% of card 209's validation trials (76.8% for the closeness learned through time); fitted, 98.0% of remembered tokens on test worlds (77.0%). The brain's counterpart: place cells replay a path backward from a reward (Foster and Wilson), and sweep ahead to a remembered goal before the animal moves (Pfeiffer and Foster) |
| Solstad et al. 2008, "Representation of geometric borders in the entorhinal cortex" (Science); Lever et al. 2009, "Boundary vector cells in the subiculum of the hippocampal formation" (J. Neurosci.); Widloski and Foster 2022, "Flexible rerouting of hippocampal replay sequences around changing barriers" (Neuron); Niv, Daw, Joel and Dayan 2007, "Tonic dopamine: opportunity costs and the control of response vigor" (Psychopharmacology) (none in `papi`; cited from memory, not re-read) | **The map knows what stops a step** (card [210.2](experiments/210.2-passability-from-what-moves-do/card.md), kept). Border and boundary-vector cells fire where movement is stopped, and replayed paths bend around a barrier soon after it appears: obstacles are part of the map, learned from being stopped. Niv et al.: time has a cost, so doing nothing is never free. For us: passability is the move action's effect per token (CHARTER, properties as learned action effects), and the discount is the cost of a lost step. Data check: the token where a move leads decides the outcome on 99.98% of recorded moves; the one-step model is wrong on a quarter of untried moves onto stone |
| Yamauchi 1997, "A frontier-based approach for autonomous exploration" (CIRA); Chaplot, Gandhi, Gupta and Salakhutdinov 2020, "Object goal navigation using goal-oriented semantic exploration" (NeurIPS); Ramakrishnan et al. 2022, PONI, "Potential functions for ObjectGoal navigation with interaction-free learning" (CVPR); Torralba, Oliva, Castelhano and Henderson 2006, "Contextual guidance of eye movements and attention in real-world scenes" (Psych. Review); Võ and Wolfe 2013 (scene grammar in search); Intraub and Richardson 1989 (boundary extension); Tse et al. 2007, "Schemas and memory consolidation" (Science) (none in `papi`; cited from memory, not re-read) | **What an unknown place is worth** (draft card [210.3](experiments/210.3-what-an-unknown-position-is-worth/card.md)). Yamauchi: explore toward the boundary between known and unknown space. Chaplot et al. and PONI: weight that boundary by a learned guess of where the wanted object is, from the map built so far; PONI learns the guess from maps alone, with no interaction. The brain's side: search is guided by where a scene's context says the object should be, and a scene is remembered as extending past its edges. For us: an unknown map position is a weak source for the goal, worth the chance its token is there. Data check: with every unknown position alike, 89.3% of validation trials find a forgotten kind (random moves 15.5%; no prior 36.8%); the known map predicts water well (AUROC 0.98 beside a known position) and trees weakly (0.76) |
| `2110_09514` (LEXA) | Frames of other trajectories as far goals; learned temporal distance beats latent similarity when goals involve objects. Its on-policy distance does not transfer to random-action data |
| `leworldmodel` | H's transition loss: latent prediction with SIGReg, AdaLN action input; weak on low-diversity data |
| `dreamerv3` | Candidate A: pixel reconstruction carries the representation; recurrent state-space model for rung 2 |
| `latent-actions` | Candidate D: per-location discrete change codes with a decoder that sees the current state |
| `schema-networks-zero-shot-transfer-with-a-generative-causal` | Candidate D: persistence by default, sparse causes of change; not its supplied entities |
| `1711_00937` (VQ-VAE) | Candidate D: discrete codebook for event codes |
| `disco-rl` | Candidate D: a goal as a distribution fitted to examples; per-factor precision as agreement weights (it used 30–50 supplied examples) |
| `hiql` | Candidate C: a high-level head that outputs a latent subgoal (the encoding of the state k steps later), trained by advantage-weighted regression on one action-free goal value; k = 3 on pixel Procgen Maze, 25–50 elsewhere. Also candidate E's value. Its action-free value is unbiased only under deterministic dynamics |
| `universal-value-function-approximators` (UVFA) | Candidate E: one goal-conditioned value over states and goals |
| `1511_05952` (prioritised replay) | Card 002: sampling transitions by priority. Arms B and C are our priorities, not its TD error; we drop its importance correction |

## Energy modules and binding: review of 2026-11-19

Not the current focus. The direction was tried in cards 146–160 and set
aside by the user on 2026-11-23; what it showed is in
[the series' note](experiments/energy-modules/README.md). Collected
in a thinking session on the user's proposal
([theory/thousand_brains_energy_formulation.md](theory/thousand_brains_energy_formulation.md)):
layers of energy modules whose attractor states hold features at the
bottom, objects and concepts in the middle and the computation that picks
an action at the top, with memory inside the modules. Searched to
2026-11-19. Every row was checked against the paper's abstract or text
unless it says "not read".

**What the review found.** No paper shows all three levels in one system.
Settling on an energy works well where the variables are given (puzzle
grids). Nothing shows it on variables a network had to find in images.
Finding them, binding, is still done by slot or particle models trained by
reconstruction, which lose small objects, as ours did (cards 116.1, 119,
145; card 116.2 added SAM 2's masks and could not be interpreted). Two different problems are both called binding: deciding which
patches make one object (slots, synchrony), and tying an identity to a
place or role in memory (Tolman-Eichenbaum Machine, Monty, Hopfield
networks). The energy papers address the second.

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| **Reasoning by settling, variables given** | |
| `energy-based-reasoners` (arXiv 2611.08977, Chen, Gladstone, Li, Ji and Du 2026) | A looped reasoner whose update is gradient descent on a learned energy over a latent state. Sudoku-Extreme 99.4% from one sample (TRM 87.4%); replacing the energy's gradient with a learned update gives 60.1% against 99.0%. The energy also says when to stop and which of several answers to keep. Trained by backpropagation through the last descent steps (second derivatives, custom GPU kernels) with solution labels. Its authors leave planning in world models open |
| `2611_17309` (CRAM, Hoover, Blayney and Whittington 2026) | A Hopfield–Tank energy of pairwise costs between cells, trained by pseudolikelihood: each cell predicted from all the others at the labelled solution, with no backpropagation through the settling. Sudoku-Extreme 100.00% after 42 ms of training; 98% from 30 puzzles where EBR needs 700; an L1 penalty leaves exactly the 810 true constraint pairs. Full backpropagation through the settling, equilibrium propagation and implicit differentiation fail to train the same energy on Sudoku. **Limit:** a pairwise energy over given cells cannot compute a hidden quantity; for Maze-Hard the authors designed the hidden layer by hand (App. F) and call learning one an open problem. Hand-set energies with one to three weights solve every benchmark, so these puzzles say little about harder reasoning |
| `equilibrium-reasoners` (arXiv 2605.21488, Huang, Geng and Kolter, ICML 2026) | Reasoning as task-conditioned attractors: random starts and noise on the update make good fixed points easier to reach; depth must be enough to settle before more restarts help. Sudoku-Extreme over 99% |
| `2609_36126` (Etcheverry et al. 2026, neural cellular automata); arXiv 2610.18649 (Tiny Recursive Message Passing); arXiv 2605.12466 (Attractor Models, not read) | Strictly local, asynchronous cells solve mazes, Sudoku and ARC-AGI-1 when trained with replay and noise; a 16k-parameter message-passing net reaches about 99% on Sudoku-Extreme. More evidence that the top level can be small and local once the variables exist |
| **Which patches make one object** | |
| `2510_24709` (Li, Salehi, Ungar and Kording, NeurIPS 2025) | Whether two patches belong to the same object can be read from frozen ViT patch features with a probe (over 90% at best; DINO, CLIP and supervised ViTs, much weaker in MAE). The frozen features we already use carry a binding signal |
| `2610_00006` (Singal 2026); arXiv 2604.09942 (Tartaglini and Lepori 2026) | That signal is local: it decays with the distance between patches to a floor above zero, weakens on large objects and between two objects of one class, and rests partly on contour continuity. It is spatial coherence, not a segmentation |
| `2606_08775` (WorldDP) and `2603_04553` (LPWM), both in the segmentation review above; arXiv 2511.06136 (Ferraro et al. 2025) | WorldDP states the fault we met: **small objects such as cubes cover few patches and merge into the robot or the background** under reconstruction; its answer was a pretrained segmenter's masks, which card 116.2 tried here without an interpretable result. LPWM's particles (an explicit position, scale and appearance vector each) are the nearest published form of a "what" and a "where" per module. Ferraro et al.: policies on such particle latents fall below DreamerV3 because the latents drift when objects interact |
| `dual-state-slot-attention` (arXiv 2606.12601, Tran et al. 2026); arXiv 2606.23436 (UniSlot); arXiv 2603.22758 (SlotCurri, CVPR 2026) | This year's repairs to slots. Split each slot into per-frame appearance and a slowly updated identity; split appearance from a pose that uses depth; start with few slots and add one where reconstruction error stays high. None is an energy or attractor formulation |
| `causal-jepa` (arXiv 2602.11389, Nam et al., ICML 2026) | Masking whole object slots and predicting them from the others makes a world model learn interactions (about 20 points on counterfactual questions; planning with 1% of the features). It takes its slots from a frozen object-centric encoder: binding is assumed |
| `2207_00787` (Chang, Griffiths and Levine 2022) | Slot attention is a fixed-point iteration, so a slot is already an attractor of a settling process; training through the fixed point by implicit differentiation is steadier than unrolling. The existing bridge between slots and settling |
| `2410_13821` (AKOrN, Miyato, Löwe, Geiger and Welling, ICLR 2025); arXiv 2604.07904 (KoPE, ICML 2026) | Binding by synchrony: neurons as coupled oscillators that settle; competitive with slots on object discovery, and the same dynamics solve Sudoku. The one published mechanism used for both binding and reasoning. KoPE adds a phase state to ViTs and reports better data efficiency |
| **Modules with a place and an identity** | |
| `thousand-brains-systems` (Monty, arXiv 2507.04494, Leadholm, Clay, Knudstrup, Lee and Hawkins, Neural Computation 2026); `2507_05888` (Thousand Brains Theory 2.0); the project's two-year report (September 2026, not in papi) | The one working system built from repeated modules, each storing features at places in an object's own frame, voting, and since 2026 stacked so a higher module stores lower modules' objects as parts. YCB objects: 88.1% under noise and unseen rotations, about 50% after one view. **Limits it states:** sensors give depth and surface patches, the models are static with no time dimension, and object behaviours and acting on the world are future work. Learning is explicit storage, not a trained energy |
| Whittington et al. 2020, Tolman-Eichenbaum Machine (Cell); Whittington et al. 2025, "A tale of two algorithms" (Neuron) (not in papi) | A location code moved by a learned map per action, bound to what is sensed there in a fast Hebbian attractor memory; the structure carries over to new worlds. The source of the per-action maps in the proposal. Its inputs are given symbols on a graph with discrete actions, so it does not address binding from pixels |
| **Levels of attractors** | |
| `2609_12079` (Cowsik and Sriram 2026); `hopfield-networks-is-all-you-need` | Theory: in a dense Hopfield network storing memories with hierarchical correlations, the prototype of each level of the hierarchy becomes an energy minimum under stated conditions (checked on Fashion-MNIST). Retrieval from such a network is attention over stored patterns. No learned perceptual hierarchy of attractors was found in the search |
| `2606_08374` (Bullo 2026) | Hierarchical predictive coding is proximal gradient descent on one energy, and each level's prior sets its nonlinearity. A sparse prior gives a soft threshold, which sets small changes exactly to zero: the mathematics behind expecting an L1 cost on change, minimised by inference, to remove card 145's small corrections. Untested here |
| **Levels in time and action** | |
| `2512_04219` (PARSE, Chen, Lin and Aakur 2025) | A stack of recurrent predictors, each at its own time scale; boundaries are peaks in each level's prediction error and come out nested, fine inside coarse, on cooking and assembly video. Support for segmenting events at every level |
| `2604_03208` (Hierarchical Planning with Latent World Models, Zhang et al., CoRL 2026); arXiv 2609.03294 (LEAP) | World models at several time scales in one latent space, the slow one's predictions serving as subgoals: real pick-and-place 70% against 0% for one level. LEAP plans by descending an energy through a frozen world model (77.5 → 94.8% over four domains, OGBench Cube among them). Hierarchy and descent help action without attractor modules; the scales are fixed, not events |
| **Sequences from energy models (looked up 2026-11-19; none in papi yet)** | |
| Energy-Based Transformers (arXiv 2507.02092, Gladstone et al., ICLR 2026) | The recurrent form: each next token is found by descending an energy given the tokens so far, then joins the context. An energy inside each step, an ordinary append between steps; trained by backpropagating through the descent steps. Nothing is revised once written |
| Sompolinsky and Kanter 1986; Kleinfeld 1986; Long Sequence Hopfield Memory (arXiv 2306.04532, Chaudhry, Zavatone-Veth, Krotov and Pehlevan 2023); arXiv 2605.24611 (2026); arXiv 2603.03201 (Betteti, Baggio and Zampieri 2026) | Sequence memory in attractor networks: asymmetric couplings (pattern k pulls toward pattern k+1), often on a slower time scale, carry the state from one attractor to the next. With asymmetric couplings there is no energy that the transition descends; the energy describes the stay in each attractor. The 2026 papers give capacity and the conditions for self-sustained transitions |
| Tolman-Eichenbaum Machine (above); arXiv 2501.13997 (Dong, Peng and Wu 2025) | The output moves the state: in TEM the action shifts the location code and memory is then retrieved by settling; Dong et al. describe an energy-based recurrent state-space model with a continuous attractor memory that predicts the observation after an action (abstract only read) |
| EBR and CRAM (above); Diffuser (Janner et al. 2022) | The other form: one energy over the whole answer, every step settled together, so early steps can change in the light of later ones. The length is fixed in advance. In EBR and CRAM "recurrent" means the settling loop, not a sequence of outputs |
| **Modular energy models (looked up 2026-11-19; none in papi yet)** | |
| Hinton 2002 (products of experts); LeCun et al. 2006 (energy tutorial, factor graphs); Du, Li and Mordatch 2020 (compositional energy models) | Energies add: a module is a term in a sum and inference minimises the total. Card 148's energy is this, one term per object sharing the action token |
| Krotov 2021 (hierarchical associative memory); "Modern Methods in Associative Memory" (arXiv 2507.06211, the HAMUX framework); Energy Transformer (Hoover et al. 2023); arXiv 2604.25470 (hierarchical Hopfield models, 2026); arXiv 2608.12398 (Varma 2026, abstract only) | Layers of neurons joined by coupling blocks, every block a term of one total energy, so levels settle jointly with feedback. The alternative is stacked Hopfield layers that each retrieve in one step and pass the result up, with no total energy. None of these learns the variables between levels by a local rule from experience |
| Rao and Ballard 1999; Scellier and Bengio 2017 (equilibrium propagation); Yamashita and Tani 2008 (multiple-timescale recurrent network); the JAX libraries PCX (arXiv 2407.01163) and JPC (arXiv 2412.03676) | Layers that all update at once and continuously, each from the states of its neighbours: predictive coding passes states up and predictions down with local learning; equilibrium propagation learns a layered energy from two settled phases; slower time constants in upper layers give them longer-lasting states. What passes between layers is always a state, never the scalar energy. CRAM reports that equilibrium propagation failed to train its energy |

## Body set points (card 197.1)

| Paper (papi name) | What to take from it |
| ----------------- | -------------------- |
| Keramati and Gutkin 2014, "Homeostatic reinforcement learning for integrating reward collection and physiological stability" (eLife); Sterling 2012, "Allostasis: a model of predictive regulation" (Physiology and Behavior); Hull 1943, drive reduction (none in papi) | **A body state's value is its distance from a set point.** The drive is how far the internal state is from where survival is likely, and an outcome is rewarding to the degree it reduces that distance; acting before a predicted deviation (allostasis) follows from the same quantity. Card 197.1: health is a body slot, each of its tokens carries a penalty learned from how often the episode's end follows it, and "the slot at its least penalised token" is a standing goal |

## Baselines

| Paper | Used for |
|---|---|
| Schulman, Wolski, Dhariwal, Radford and Klimov 2017, "Proximal policy optimization algorithms" (arXiv 1707.06347; not in papi) | The ordinary model-free baseline of card [160](experiments/energy-modules/160-minigrid-goals-against-ordinary-baselines/card.md), with the settings of the reference MiniGrid implementation (Willems, `rl-starter-files`): 16 environments, 128 steps, 4 epochs, batches of 256, learning rate 0.001. My implementation, `tools/card160/ppo.py`, solves DoorKey-5x5 in 100,000 frames and DoorKey-6x6 in 200,000 |
| Chevalier-Boisvert and others 2023, "Minigrid and Miniworld" (NeurIPS Datasets and Benchmarks; not in papi) | The benchmark GOAL.md names first. DoorKey, Unlock, UnlockPickup, BlockedUnlockPickup and KeyCorridor are its standard tasks; success and step limits are MiniGrid's own |

**What and where in the effect network (card 162).** Attention with keys and values (Vaswani et al. 2017), with keys
from where a token lies and values from what it is; the role and filler view of binding (Smolensky 1990); the brain's
separate pathways for what and where (Ungerleider and Mishkin 1982) and the Tolman-Eichenbaum Machine above. None in
papi; established methods.

## High Level Papers

These are papers to guide the architecture to adhere to the goal. It is useful to read these when thinking about candidate components or direction changes.

| Paper (papi name) | Component or test it shaped | What we borrowed | What we changed or did not take |
| ----------------- | --------------------------- | ---------------- | ------------------------------- |
| `dream-rsi` | Not yet; long-term self-improvement | Discovery history reused as a replay simulator to improve exploration cheaply | An LLM coding-agent setting; relevance to a pixel world model is still to be worked out |
| `temporal-distance-jepa` | The reachability head in card 001; later goal and planning rungs | Directed temporal cost as a planning signal; rollout-consistency loss (Push-T 85.3 → 60.0 without it, 3 seeds) | Needs expert demonstrations for its step-count labels; small gains over LeWM on most tasks |
| `2606_19594` (Saulus et al. 2026, *Unsupervised Causal Abstractions Discovery*) | Not yet; condition and object discovery | A high-level variable is a narrow point through which a group of low-level variables causes another group; "anchors" (low-level variables tied to one high-level variable only) make it identifiable | Needs supplied low-level variables, the number of high-level variables, and intervention regimes; tested on synthetic models and a small network, not pixels or agents |
| Gentner, *Structure-Mapping* (1983) | Not yet; relation transfer (rung 6) | | Not in papi; needs the PDF |
| McGovern & Barto, *Automatic Discovery of Subgoals in RL using Diverse Density* (2001) | Not yet; a skill's conditions from its successes and failures (rung 3) | Subgoals are the states common to successful trajectories and absent from failed ones: the second part of the main insight | Not in papi; needs the PDF |
| `rudder` (RUDDER) | Not yet; a skill's conditions from its successes and failures (rung 3) | Credit a delayed success to the steps that caused it, by return decomposition | Built on rewards; we would decompose reaching a goal condition instead |
| `align-rudder` | Not yet; conditions from demonstrations (rung 3, P16) | Align a few demonstrations to find the shared steps that lead to success (it mined a diamond in Minecraft, though rarely) | Its alignment runs on clustered states; ours would need learned states |
| `1602_02867` (VIN, Tamar et al. 2016) | Card 067's walking (version 15) | Value iteration as local updates on a map: each place's value from its neighbours, iterated to a fixed point | Not learned end to end: run on the agent's own believed map, walkability from recall and neighbours from the learned moves; only placements next to a changed one are updated |
| `1906_05253` (SoRB) | Not yet; deliberation (rung 5) | Plan over waypoints from the replay buffer, using a learned distance as edge weights: reasoning over a few states, not many simulated steps | Its waypoints are states, not conditions |
| Quinlan, *Learning Logical Definitions from Relations* (FOIL, 1990) | Card 005's condition finder | FOIL's gain for choosing the next condition of a rule: kept successes × gain in log precision, tolerant of a few wrong labels | Our atoms are variable values, one rule per way of succeeding; not in papi |
| `s-parse-autoencoders-f-ind-h-ighly-i-nter-pretable-f-eatures` (Cunningham et al. 2023) | Card 006: splitting a learned state into parts | A sparse autoencoder turns a vector into a few active directions from a large dictionary | Built for language models; papi has the title only, the text needs adding (arXiv 2309.08600) |
| `1511_01644` (Letham, Rudin, McCormick & Madigan, Bayesian rule lists, 2015) | Card 010's condition finder | A decision list whose rules are admitted by Bayesian evidence, each rule with a Beta-Bernoulli success rate | Our rules are over conditions of an attempted action; greedy search with look-ahead instead of their sampler |
| `2203_09634` (predicate invention) | Not yet; deliberation over conditions (rung 5) | Learned predicates and operators with preconditions and effects, planned over abstractly (bilevel planning): the "if A, then B, then goal" of P21 | Predicates come from a grammar over supplied object features, and goals are supplied predicates; both conflict with C1 |
| `strips` (Fikes & Nilsson 1971), `cs_9401101` (Nilsson, teleo-reactive programs) | Card 029's subgoals | Means-ends analysis: an operator's unmet preconditions become subgoals; re-evaluate from the top at every step | Operators counted from the agent's own pixels (card 028), not written by hand |
| `1106_0243` (Koehler and Hoffmann 2000, reasonable goal orderings) | Card 073's orders between needs | B is ordered before A when, once A holds, B cannot be reached without at least temporarily destroying A (Definition 8); a sufficient test on conditions alone: every action that achieves B has a precondition that cannot hold while A holds (Definition 10) | Their goals are STRIPS atoms and "cannot hold together" comes from planning-graph analysis; here the needs are recall's conditions, judged in the situation A's chain produces, at every depth of the chain |
