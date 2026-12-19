# Results desk by desk (Qwen2.5-1.5B + LoRA, overnight run)

*Maya right* = Maya's own pick was approved first time. *Right only because the model chose* = our plan was approved first time on a task where Maya's pick was not, so the answer can only have come from the model.


## VALIDATION (held-out train desks), full

| desk | family | habit | tasks | escalations | Maya right | Ours right | right only because the model chose | missed |
|---|---|---|---|---|---|---|---|---|
| D001 | civilian | cheapest | 40 | 3 | 20 | 40 | 20 |  |
| D002 | civilian | fewest_hours | 40 | 5 | 17 | 39 | 22 | D002-T016 |
| D005 | civilian | most_rested | 40 | 5 | 16 | 40 | 24 |  |
| D010 | civilian | best_fit | 40 | 13 | 40 | 40 | 0 |  |
| D013 | civilian | most_senior | 40 | 6 | 20 | 40 | 20 |  |
| D031 | defence | fewest_hours | 40 | 7 | 19 | 40 | 21 |  |
| TOTAL | | | 240 | | 132 (55.0%) | 239 (99.6%) | 107 | |

## DEV, full

| desk | family | habit | tasks | escalations | Maya right | Ours right | right only because the model chose | missed |
|---|---|---|---|---|---|---|---|---|
| D037 | civilian | cheapest | 30 | 10 | 14 | 30 | 16 |  |
| D038 | civilian | cheapest | 30 | 5 | 10 | 30 | 20 |  |
| D039 | civilian | most_senior | 30 | 6 | 24 | 30 | 6 |  |
| D040 | civilian | most_senior | 30 | 4 | 9 | 30 | 21 |  |
| D041 | civilian | fewest_hours | 30 | 6 | 14 | 30 | 16 |  |
| D042 | civilian | most_rested | 30 | 6 | 14 | 30 | 16 |  |
| D043 | defence | most_rested | 30 | 6 | 15 | 30 | 15 |  |
| D044 | defence | fewest_hours | 30 | 3 | 11 | 29 | 18 | D044-T020 |
| TOTAL | | | 240 | | 111 (46.2%) | 239 (99.6%) | 128 | |

## DEV, on

| desk | family | habit | tasks | escalations | Maya right | Ours right | right only because the model chose | missed |
|---|---|---|---|---|---|---|---|---|
| D037 | civilian | cheapest | 30 | 10 | 14 | 27 | 13 | D037-T013, D037-T021, D037-T041 |
| D038 | civilian | cheapest | 30 | 5 | 10 | 30 | 20 |  |
| D039 | civilian | most_senior | 30 | 6 | 22 | 28 | 6 | D039-T017, D039-T025 |
| D040 | civilian | most_senior | 30 | 4 | 7 | 24 | 17 | D040-T024, D040-T025, D040-T033, D040-T034 ... |
| D041 | civilian | fewest_hours | 30 | 6 | 13 | 26 | 13 | D041-T017, D041-T035, D041-T037, D041-T042 |
| D042 | civilian | most_rested | 30 | 6 | 12 | 25 | 13 | D042-T019, D042-T023, D042-T025, D042-T033 ... |
| D043 | defence | most_rested | 30 | 6 | 14 | 26 | 12 | D043-T015, D043-T033, D043-T037, D043-T039 |
| D044 | defence | fewest_hours | 30 | 3 | 10 | 27 | 17 | D044-T020, D044-T022, D044-T031 |
| TOTAL | | | 240 | | 102 (42.5%) | 213 (88.8%) | 111 | |

## DEV, off

| desk | family | habit | tasks | escalations | Maya right | Ours right | right only because the model chose | missed |
|---|---|---|---|---|---|---|---|---|
| D037 | civilian | cheapest | 30 | 10 | 9 | 22 | 13 | D037-T013, D037-T020, D037-T021, D037-T023 ... |
| D038 | civilian | cheapest | 30 | 5 | 5 | 16 | 12 | D038-T013, D038-T017, D038-T018, D038-T020 ... |
| D039 | civilian | most_senior | 30 | 6 | 12 | 15 | 3 | D039-T015, D039-T017, D039-T019, D039-T020 ... |
| D040 | civilian | most_senior | 30 | 4 | 7 | 12 | 6 | D040-T014, D040-T016, D040-T017, D040-T019 ... |
| D041 | civilian | fewest_hours | 30 | 6 | 10 | 17 | 7 | D041-T014, D041-T016, D041-T017, D041-T019 ... |
| D042 | civilian | most_rested | 30 | 6 | 10 | 22 | 12 | D042-T014, D042-T015, D042-T019, D042-T023 ... |
| D043 | defence | most_rested | 30 | 6 | 15 | 22 | 7 | D043-T015, D043-T022, D043-T024, D043-T028 ... |
| D044 | defence | fewest_hours | 30 | 3 | 6 | 20 | 15 | D044-T017, D044-T019, D044-T020, D044-T021 ... |
| TOTAL | | | 240 | | 74 (30.8%) | 146 (60.8%) | 75 | |

## Our misses compared with a perfect reader of the same prompt

| Setting | Ours missed | Perfect reader missed | Missed only by us |
|---|---|---|---|
| full | 1 | 0 | 1 (D044-T020) |
| on | 27 | 26 | 1 (D044-T020) |
| off | 94 | 94 | 0 |
| validation, full | 1 | 0 | 1 (D002-T016) |

Both genuine slips are 3-person requests. Every other miss at *on* and *off* is a task the perfect reader also misses: the information needed is hidden at that setting.
