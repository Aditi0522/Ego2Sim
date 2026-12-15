# Stage 5 — Bimanual Simulation Harness and Scripted Oracle

## 1. Objective

Stage 5 implements a policy-agnostic simulation harness for the ALOHA TransferCube task. It is intended to support controlled comparison between a privileged scripted oracle and observation-based learned policies such as ACT.

The primary engineering objective was to establish a reproducible environment interface, task specification, policy contract, kinematics utilities, evaluation hooks, and a working end-to-end manipulation baseline.

## 2. Environment and dependency isolation

The simulation work was isolated in `.venv-stage5` using Python 3.12.3. The recorded versions were:

- LeRobot 0.7.1
- gym-aloha 0.1.5
- Gymnasium 1.4.0
- MuJoCo 3.8.1
- PyTorch 2.15.0+cu132

The development machine was CPU-only; CUDA was unavailable. The existing Python 3.13 environment did not contain the required robotics stack, so a separate environment was created rather than destabilizing the earlier data-analysis environment.

## 3. Environment adapter and action semantics

The adapter wraps:

```text
gym_aloha/AlohaTransferCube-v0
```

It exposes a policy-agnostic interface and diagnostics while retaining the upstream environment for stepping.

The ALOHA action vector is 14-dimensional:

| Slice | Meaning |
|---|---|
| 0:6 | Left arm joint targets |
| 6 | Left gripper command |
| 7:13 | Right arm joint targets |
| 13 | Right gripper command |

Arm commands are absolute joint targets; gripper commands are normalized, with 0 representing close and 1 representing open. The upstream Gym action-space declaration did not correctly represent the mixed arm/gripper semantics, so the adapter constructs an explicit action space from actuator control ranges.

One adapter `step()` corresponds to one environment control step: 10 MuJoCo substeps × 0.002 seconds = 0.020 seconds, or a 50 Hz policy rate.

Diagnostics include cube pose, gripper positions/distances, per-finger contacts, cube-table contact, non-finger cube contacts, arm-arm contact, and native task reward.

## 4. Native reward semantics and evaluation caution

The upstream task reward is contact/state based. In the inspected implementation, reward milestones correspond to right-side contact, right-side contact with cube lifted, left-side contact, and successful left-side retention after the cube is no longer supported by the table. The native task does not require a right-gripper release as a separate reward condition.

Therefore, a reported native success must be accompanied by phase/event diagnostics if the research question includes an explicit handover and release. Reaching a controller phase named `HOLD` alone is not sufficient evidence unless the cube state and contact conditions are also checked.

## 5. Policy interface and kinematics

The harness uses a shared policy interface so that policies can be reset and queried consistently. The kinematics implementation provides:

- Forward kinematics for each arm.
- Position and orientation Jacobians.
- Damped least-squares updates.
- Joint-limit enforcement.
- Offline IK solved on a private MuJoCo data state, avoiding mutation of the live simulation during planning.
- TCP offsets so target positions refer to a defined tool-centre point rather than an ambiguous gripper-link origin.

The TCP convention is important for grasp geometry. The implemented oracle uses a point along the gripper-link x-axis between the finger pads. A measured offset of 0.135 m was selected for the scripted baseline configuration. This was a geometry-informed choice, not a universal property of all grippers.

## 6. Scripted oracle architecture

The oracle is explicitly **privileged**: it reads simulator cube pose and contact diagnostics. It is a control/environment baseline, not an image-only or vision policy.

The phase machine includes:

1. `REACH`
2. `DESCEND`
3. `CLOSE`
4. `LIFT`
5. `TRANSPORT`
6. `LEFT_APPROACH`
7. `LEFT_CLOSE`
8. `RIGHT_RELEASE`
9. `RIGHT_RETREAT`
10. `HOLD`
11. `FAILED`

The controller plans joint-space or Cartesian trajectories on phase entry and streams one absolute joint target per control step. Phase transitions are based on trajectory completion, TCP tracking error, and finger-contact diagnostics. Timeouts lead to an explicit failed state rather than silently advancing.

A key correction was to use a consistent TCP definition. Earlier controller iterations used a finger-mesh centroid that did not correspond to the effective collision-pad region. The final documented configuration uses `tcp_offset = (0.135, 0, 0)` and a 60-degree pick pitch. The geometry comments explain that this places the cube in the distal pad region while keeping the fingertips above the table.

## 7. Debugging progression

The oracle was developed through staged diagnostics rather than treating a failed episode as a single undifferentiated problem.

The earlier controller exhibited slow Cartesian convergence because it repeatedly re-anchored small updates to the actual joints; the position servos could not realize the full commanded increment in one 20 ms control period. This produced velocity starvation and an approach phase that consumed almost the entire 300-step episode horizon.

A second issue was the grasp-point definition: the finger-mesh centroid did not align with the effective collision-pad geometry, creating a substantial offset at the chosen wrist pitch.

A third issue was a mismatch between the controller's expected contact-diagnostic key and the adapter's actual diagnostic schema. The CLOSE-to-LIFT transition therefore could not be triggered until the diagnostic key was corrected.

The implementation then moved toward offline IK planning and precomputed trajectories, reducing dependence on incremental online Cartesian updates. The phase machine also used explicit per-finger contact diagnostics.

## 8. Recorded end-to-end result

The latest full command was:

```bash
python -m simulation_harness.tests.test_scripted_baseline --full
```

The recorded output covered seeds 1000–1004:

| Seed | `success@` step | Episode steps | Reach | Grasp | Lift | Transfer | Release | Final phase | Held by left |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1000 | 192 | 300 | 68 | 81 | 84 | 192 | 194 | HOLD | True |
| 1001 | 191 | 300 | 68 | 81 | 84 | 192 | 194 | HOLD | True |
| 1002 | 191 | 300 | 68 | 81 | 84 | 192 | 194 | HOLD | True |
| 1003 | 192 | 300 | 68 | 81 | 83 | 192 | 194 | HOLD | True |
| 1004 | 191 | 300 | 68 | 81 | 84 | 192 | 194 | HOLD | True |

The test also replayed seed 1000 and reported identical actions over 300 steps.

The test summary reported native task success in 5/5 episodes and passed the scripted oracle test. The `success@` field is the step at which native success was first reported; it is not a Boolean success value or a normalized score. The phase timings were highly consistent across the five seeds.

**Interpretation:** this is strong functional evidence that the scripted controller can execute the configured transfer sequence under the tested seeds. It is not yet a statistically mature reliability estimate.

## 9. Caveats and limits

1. **Privileged state:** the oracle reads MuJoCo cube pose and contact state. It cannot be compared directly to an image-only ACT policy as if both had the same information.
2. **Small seed count:** 5/5 is an encouraging functional result, not proof of 100% reliability. Larger seeded evaluation and confidence intervals remain necessary.
3. **Native reward semantics:** the native task reward does not independently prove every desired controller event. Report phase events and final physical state as well.
4. **Simulation-to-real gap:** successful MuJoCo execution does not establish real-world robustness.
5. **Perturbations not yet established:** the planned perturbation gap and paired 100+ rollout evaluation should not be claimed complete based on the five-seed run.
6. **Learned policy comparison:** ACT integration/evaluation is a separate work item. The oracle is a baseline and debugging instrument.
7. **Determinism scope:** identical replay actions for one seed establish deterministic behavior for that test path; they do not prove determinism across hardware, dependency versions, or all seeds.

## 10. Recommended exit criteria

Before freezing Stage 5 as a research baseline:

- Run a larger seed set (at least 20–50 for an initial reliability characterization; 100+ if following the original benchmark plan).
- Record Wilson confidence intervals for binary success.
- Validate cube lift height, transfer location, left-hand retention, right-hand release, and absence of unintended collisions from physical state/contacts.
- Categorize failures by phase and reason.
- Preserve per-episode logs and, where practical, videos.
- Run ACT through the same policy interface and report it separately from the privileged oracle.
- Add perturbation sweeps only after nominal behavior and evaluation semantics are stable.

## 11. Research contribution

Stage 5 establishes a working bimanual control and evaluation substrate. The oracle is valuable because it provides a privileged reference for environment integration, task reachability, phase timing, and diagnostic correctness. It should be described as an oracle/control baseline, not as a learned or vision-based solution.
