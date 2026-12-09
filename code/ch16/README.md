# Chapter 16: Gripper-retry heuristic

The chapter finds every grasp in the LIBERO-Goal demonstrations and derives the closure table the paper describes but
the code does not ship. Only 12 of 428 demonstrations contain a second closure; every closure that squeezed the fingers
below 2.5 mm was a failed grasp followed by a retry. A "never closed in this task at this stage" table fires on none of
those six (they happen where grasping is normal); the finger width alone catches all six and no successful grasp. On
held-out demonstrations neither rule fires falsely, with the true stage or with chapter 14's tracked stages.

### Main chapter code

- [book chapter](../../book/chapters/16-gripper-retry.qmd) and its notebook
  [`notebooks/system2/16-gripper-retry.ipynb`](../../notebooks/system2/16-gripper-retry.ipynb)
- [`src/minivla/ch16.py`](../../src/minivla/ch16.py): `gripper_opening`, `gripper_closures`, `closure_table`,
  `gripper_retry_rule`
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): the width threshold chosen on training closures only, and
  tables with 2, 4 and 8 stages (none sees a failed grasp)

### Optional code

- [`gripper_report.py`](gripper_report.py): closures, table, rule firings and the chapter 10 policy's command at each
  failed grasp; writes [`artifacts/minivla/ch16_gripper.json`](../../artifacts/minivla/ch16_gripper.json), which the
  chapter reads
- [`test_ch16.py`](test_ch16.py): tests (`pytest code/ch16`)
