# Selection report

Clips evaluated: **50**

## Outcome

- selected: 43
- not_selected: 0
- rejected: 7

## Rejections by reason

| reason | clips |
|---|---|
| extreme_blur | 6 |
| no_hands | 1 |

1 rejection(s) depend on a MediaPipe prediction (`no_hands`); a detector miss is not proof of no hands.

## Soft flags on kept clips

| flag | clips |
|---|---|
| low_finger_conf | 28 |
| low_hand_visibility | 2 |
| short_clip | 1 |

## Per task

| task | total | rejected | selected |
|---|---|---|---|
| arrange_topple_dominoes | 2 | 0 | 2 |
| assemble_disassemble_furniture_bench_chair | 2 | 0 | 2 |
| assemble_disassemble_furniture_bench_drawer | 2 | 0 | 2 |
| assemble_disassemble_legos | 2 | 0 | 2 |
| assemble_disassemble_structures | 2 | 0 | 2 |
| basic_fold | 2 | 0 | 2 |
| basic_pick_place | 2 | 2 | 0 |
| clean_surface | 2 | 0 | 2 |
| fold_stack_unstack_unfold_cloths | 2 | 0 | 2 |
| insert_remove_airpods | 2 | 1 | 1 |
| insert_remove_tennis_ball | 2 | 0 | 2 |
| insert_remove_usb | 2 | 0 | 2 |
| load_dispense_ice | 2 | 0 | 2 |
| play_reset_connect_four | 2 | 0 | 2 |
| pour | 2 | 0 | 2 |
| scoop_dump_ice | 2 | 0 | 2 |
| set_up_clean_up_chessboard | 2 | 0 | 2 |
| stack | 2 | 0 | 2 |
| stack_unstack_plates | 2 | 2 | 0 |
| stock_unstock_fridge | 2 | 0 | 2 |
| thread_unthread_bead_necklace | 2 | 0 | 2 |
| use_rubiks_cube | 2 | 1 | 1 |
| vertical_pick_place | 2 | 1 | 1 |
| wipe_kitchen_surfaces | 2 | 0 | 2 |
| wrap_unwrap_food | 2 | 0 | 2 |

Scores and thresholds are tunable heuristics, not ground truth. See `score_config.json` and `filter_config.json`.