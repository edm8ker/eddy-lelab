---
title: Motor ID setup
type: subsystem
created: 2026-12-28
updated: 2026-12-28
sources:
  - code: leLab-main/lelab/scripts/setup_motor_ids.py
  - code: leLab-main/lelab/claw_follower.py
  - code: leLab-main/tests/test_setup_motor_ids.py
verified_at: cdf7283
---

# Motor ID setup

New Feetech STS3215 servos all ship as ID 1. On a new arm, six servos answer at once,
their replies collide, and calibration reports "No motors are answering".
`leLab-main/lelab/scripts/setup_motor_ids.py` gives each servo its own ID. The ID is stored
in the servo, so this is done once per servo. How to run it is in the root `README.md`.

| Device | IDs |
|---|---|
| Arm, base to gripper | 1 to 6 |
| Standalone claw | 7 |

## How the arm is set up

Servos that share an ID can't be told apart over the cable, so the script builds the chain
back up from the base. With the cables between the servos unplugged, each one plugged in
brings one new servo, which gets the next ID. At the end each joint is moved by hand, to
catch cables plugged in out of order (`leLab-main/lelab/scripts/setup_motor_ids.py:301`).

> ⚠️ The base servo waits on ID 10 (`PARKING_ID`) until the end. Its final ID is 1, which is
> also what every new servo arrives on. Giving it ID 1 straight away makes it collide with
> the next servo.

> ⚠️ The claw is on ID 7, not 6, on purpose. ID 6 is the arm's gripper, so a claw session on
> ID 6 could connect to a whole arm (`leLab-main/lelab/claw_follower.py:43`). The earlier
> `set_claw_motor_id.py` still wrote 6; it was removed.

> ⚠️ One successful reply doesn't prove there is only one servo on an ID. Two can answer
> closely enough to pass once, so the script reads the position five times
> (`STABLE_READS`) before it trusts a servo.

> ⚠️ Don't replace `assign_id` with lerobot's `setup_motor()`. That writes to whichever servo it
> finds first, and only to a motor's final ID, so parking the base wouldn't work.

## Tests

From `leLab-main`: `pytest tests/test_setup_motor_ids.py`. They use simulated servos; no run
on a real arm or claw is recorded here (unverified).
