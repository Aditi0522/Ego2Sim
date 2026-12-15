# Ego2Sim

**From egocentric human video to bimanual robotic simulation**

Ego2Sim is a research-oriented pipeline for assessing egocentric manipulation data, studying hand-pose estimation and world-frame stability, extracting interaction cues, and evaluating bimanual manipulation policies in simulation.

The project is organized as a sequence of phases:

1. **Stage 1 — Data audit:** establish whether candidate EgoDex clips are technically and visually suitable for hand-trajectory analysis.
2. **Stage 2 — Data harvesting and selection:** combine audit evidence into provenance-aware metadata, apply explicit filters, score clips, and select a diverse subset.
3. **Stage 3 — Hand-model benchmarking:** evaluate MediaPipe and HaMeR outputs against available reference annotations while preserving the distinction between model predictions and reference tracking.
4. **Stage 4A — World-frame stability:** validate coordinate transforms, compare camera- and world-frame wrist trajectories, and investigate visual-odometry limitations.
5. **Stage 4B — Interaction analysis:** derive hand-motion and finger-aperture signals and investigate heuristic manipulation phases.
6. **Stage 5 — Bimanual simulation:** provide a policy-agnostic ALOHA TransferCube harness and a privileged scripted oracle baseline.
7. **Stage 6 — Reporting and packaging:** consolidate reproducibility instructions, results, limitations, and a technical handoff.

> **Status and scope.** Stages 1 and 2 have documented outputs. Stage 3 has hand-model inference/evaluation work, but the available HaMeR run evidence includes a partial sharded run; do not describe a complete comparative benchmark unless the final merged outputs and metric reports are verified. Stage 4A and 4B have implemented analysis components, with important reference/scale/contact caveats. Stage 5 has a scripted oracle that passed five seeded end-to-end episodes and a deterministic replay test. A larger statistical evaluation and learned-policy comparison remain separate work. Stage 6 is the documentation and packaging activity represented by this file set.

## Research question and pipeline

The project asks how reliably egocentric manipulation footage can support downstream hand-motion analysis, and how a simulation benchmark can expose the gap between human-hand observations and bimanual robot control.

The pipeline has two connected but distinct strands:

- **Video/data analysis:** audit and select clips; benchmark hand models; analyze coordinate frames and interaction signals.
- **Simulation/control evaluation:** execute policies in ALOHA TransferCube and report phase-level outcomes.

The video-analysis pipeline does **not** train the ACT policy. Its contribution is data-quality methodology, hand-model analysis, interaction-phase context, and world-frame analysis. Human-hand-to-robot-gripper retargeting remains an open research problem. The scripted oracle uses privileged simulator state and must not be presented as a vision-based policy.

## Repository map

```text
Ego2Sim/
├── benchmark/                 # Hand-model and policy evaluation code
├── data_audit/egodex/
│   ├── audits/                # Stage 1 audit artifacts
│   └── selection/             # Clip metadata and selection artifacts
├── docs/
│   └── phases/                # Phase-wise technical documentation
├── harvest/
│   └── output/                # Stage 2 selection and provenance artifacts
├── models/                    # Model-related assets/configuration
├── motion_analysis/
│   ├── camera_motion/         # Stage 4A camera motion / VO analysis
│   ├── interaction/           # Stage 4B interaction signals
│   └── output/                # Derived analysis outputs
├── scripts/                   # Data preparation and audit scripts
└── simulation_harness/
    ├── config/                # Task specifications
    ├── envs/                  # Environment adapter
    ├── policies/              # Policy interface, kinematics, oracle
    ├── evaluation/            # Evaluation and reporting components
    └── tests/                 # Regression and end-to-end tests
```

The exact contents of generated data directories depend on local dataset availability and completed runs. EgoDex data files are not included in this documentation bundle.

## Phase documentation

| Document | Scope |
|---|---|
| [Stage 1 — Data audit](docs/phases/01-stage-1-data-audit.md) | Sampling, visual/reference checks, audit findings, limitations |
| [Stage 2 — Harvesting and selection](docs/phases/02-stage-2-data-harvesting.md) | Metadata, hard filters, scoring, provenance, diversity |
| [Stage 3 — Hand-model benchmark](docs/phases/03-stage-3-hand-model-benchmark.md) | MediaPipe/HaMeR inference, reference alignment, metrics and shard caveats |
| [Stage 4A — World-frame stability](docs/phases/04a-stage-4a-world-frame-stability.md) | Transform conventions, ARKit reference trajectories, VO diagnostics |
| [Stage 4B — Interaction analysis](docs/phases/04b-stage-4b-interaction-analysis.md) | Aperture, speed, acceleration, heuristic phase labels |
| [Stage 5 — Bimanual simulation](docs/phases/05-stage-5-bimanual-simulation.md) | ALOHA adapter, policy interface, IK, scripted oracle, evaluation |
| [Stage 6 — Reporting and handoff](docs/phases/06-stage-6-reporting-and-handoff.md) | Reproducibility, evidence requirements, remaining work |

## Key methodological principles

1. **Do not conflate provenance classes.** Dataset labels, device tracking, human review, model predictions, measured quantities, and derived features must remain distinguishable.
2. **Treat ARKit as a reference, not independent motion-capture ground truth.** Its transforms and confidence values are useful but require semantic and scale checks.
3. **Do not infer physical contact from proximity alone.** Finger aperture and wrist deceleration are interaction cues, not proof of contact.
4. **Separate privileged and observation-based policies.** The scripted oracle reads simulator state; a learned image policy must be evaluated and reported separately.
5. **Report uncertainty and coverage.** Partial model runs, missing frames, unavailable confidence, and limited seed counts must remain visible in results.
6. **Separate successful execution from statistical reliability.** Five successful episodes establish a useful functional milestone, not a high-confidence estimate of general success probability.

## Reproduction environment

The Stage 5 simulation work was isolated in `.venv-stage5` using Python 3.12.3. The recorded package versions were:

- LeRobot 0.7.1
- gym-aloha 0.1.5
- Gymnasium 1.4.0
- MuJoCo 3.8.1
- PyTorch 2.15.0+cu132

The machine used for development was CPU-only; CUDA was unavailable. The Stage 5 environment was kept separate from the older Python 3.13 environment because the robotics stack was not available/compatible there.

A representative oracle validation command is:

```bash
python -m simulation_harness.tests.test_scripted_baseline --full
```

The recorded full run covered seeds 1000–1004, reported native task success in all five episodes, and verified identical replay actions for seed 1000. See the Stage 5 document for interpretation and limitations.

## Dataset and licensing

The project uses a 50-clip subset of Apple EgoDex. The dataset is licensed **CC BY-NC-ND 4.0**. Dataset files are not redistributed in this documentation package; obtain them from the original source and comply with its terms. The repository's code licence should be specified independently.

## Current limitations

- The dataset slice is limited to 50 clips from one source; selection thresholds and weights are task-specific heuristics.
- Device tracking is not independent mocap ground truth.
- Hand-model inference coverage and final merged benchmark metrics must be checked before claiming complete Stage 3 results.
- Monocular visual odometry has scale ambiguity and can drift; segment-wise estimates are not a globally consistent trajectory without additional constraints.
- Interaction phases are heuristic and cannot establish contact in the absence of object geometry, depth, or tactile evidence.
- The scripted oracle is privileged and is not evidence that an image-based policy can solve the task.
- The current oracle result is five successful seeds, not the planned 100+ paired rollouts or a statistically mature benchmark.
- Simulation success does not establish real-world transfer.

## Suggested next steps

1. Verify that the repository's current Stage 3 output tables are fully merged and that metric definitions match their implementation.
2. Complete a larger seeded oracle evaluation and report confidence intervals and failure categories.
3. Run the learned ACT policy through the same policy interface, keeping privileged and image-based results separate.
4. Add perturbation sweeps and paired-seed comparisons.
5. Prepare the final research report with explicit methods, results, uncertainty, and limitations.
