# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""One-time motor ID setup for a new SO-101 arm or standalone claw.

Feetech STS3215 servos ship from the factory as ID 1. A new arm therefore has
six servos all on ID 1: their replies collide, and calibration fails with
"No motors are answering". Anything sent to ID 1 reaches all six at once, so
they can't be told apart over the cable -- each one has to be separated
physically while it gets its own ID:

    arm:   shoulder_pan 1, shoulder_lift 2, elbow_flex 3,
           wrist_flex 4, wrist_roll 5, gripper 6
    claw:  gripper 7 (claw_follower.CLAW_MOTOR_ID)

The arm is set up by building its servo chain back up from the base: with
every cable between the servos unplugged, each one plugged back in brings
exactly one new servo onto the bus, which gets the next ID. The base waits on
PARKING_ID meanwhile, because every new servo arrives on ID 1, the base's
final ID. At the end, moving each joint by hand confirms its servo has the
right ID. The claw is a single servo and is set up on its own.

The new ID and the bus's 1 Mbps baud rate are stored in the servo itself, so
this is done once per servo, not once per computer.

Usage:
    python -m lelab.scripts.setup_motor_ids --device arm --port /dev/tty.usbmodemXXXX
    python -m lelab.scripts.setup_motor_ids --device claw --port COM8

    # Read-only: report which IDs answer, without changing anything.
    python -m lelab.scripts.setup_motor_ids --device arm --port COM8 --check
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from contextlib import suppress

import scservo_sdk as scs

from lelab.claw_follower import CLAW_MOTOR_ID
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.motors.motors_bus import get_address

MODEL = "sts3215"
# Same IDs as lerobot's SOFollower and LeLab's claw_follower, base to gripper.
DEVICE_MOTOR_IDS = {
    "arm": {
        "shoulder_pan": 1,
        "shoulder_lift": 2,
        "elbow_flex": 3,
        "wrist_flex": 4,
        "wrist_roll": 5,
        "gripper": 6,
    },
    "claw": {"gripper": CLAW_MOTOR_ID},
}
# Every ID either device uses, to spot servos that shouldn't be on the bus.
SCAN_IDS = (1, 2, 3, 4, 5, 6, CLAW_MOTOR_ID)
# Where the arm's base servo waits while the rest of the chain is set up.
# Not an ID either device uses.
PARKING_ID = 10
# Servos sharing an ID sit at different positions, so their replies to a
# position read collide. A single servo answers every one of these cleanly.
STABLE_READS = 5
# An STS3215 turn is 4096 steps; a joint moved by hand must turn its servo at
# least this far (about 9 degrees) to count.
TICKS_PER_TURN = 4096
MOVE_THRESHOLD = 100


class SetupError(RuntimeError):
    """A problem the person at the board can fix, worded for them."""


def make_bus(port: str, device: str) -> FeetechMotorsBus:
    motors = {
        name: Motor(motor_id, MODEL, MotorNormMode.RANGE_M100_100)
        for name, motor_id in DEVICE_MOTOR_IDS[device].items()
    }
    return FeetechMotorsBus(port=port, motors=motors)


def reads_cleanly(bus: FeetechMotorsBus, motor_id: int) -> bool:
    addr, length = get_address(bus.model_ctrl_table, MODEL, "Present_Position")
    for _ in range(STABLE_READS):
        _, comm, _ = bus._read(addr, length, motor_id, raise_on_error=False)
        if not bus._is_comm_success(comm):
            return False
    return True


def broadcast_ids(bus: FeetechMotorsBus) -> list[int] | None:
    """IDs answering a broadcast ping at the bus's current baud rate, or None
    when the replies keep colliding (servos sharing an ID)."""
    for _ in range(3):
        ids_status, comm = bus._broadcast_ping()
        if comm == scs.COMM_SUCCESS:
            return sorted(ids_status)
        if comm == scs.COMM_RX_TIMEOUT:
            return []
    return None


def scan_servos(bus: FeetechMotorsBus) -> tuple[list[tuple[int, int]], bool]:
    """(baud rate, ID) of every servo answering at any baud rate, and whether
    some replies collided. Leaves the bus at its default baud rate."""
    servos: list[tuple[int, int]] = []
    collided = False
    try:
        for baudrate in bus.model_baudrate_table[MODEL]:
            bus.set_baudrate(baudrate)
            ids = broadcast_ids(bus)
            if ids is None:
                collided = True
            else:
                servos += [(baudrate, motor_id) for motor_id in ids]
    finally:
        bus.set_baudrate(bus.default_baudrate)
    return servos, collided


def shares_an_id(bus: FeetechMotorsBus, baudrate: int, motor_id: int) -> bool:
    bus.set_baudrate(baudrate)
    try:
        return not reads_cleanly(bus, motor_id)
    finally:
        bus.set_baudrate(bus.default_baudrate)


def find_single_servo(bus: FeetechMotorsBus) -> tuple[int, int]:
    """Return (baud rate, ID) of the one servo on the bus, or raise
    SetupError if there are none or more than one."""
    unplug = "Unplug every servo cable from the board except the one you're setting up."
    servos, collided = scan_servos(bus)
    if collided:
        raise SetupError(f"Several servos are answering at once. {unplug}")
    if not servos:
        raise SetupError("No servo answered. Check its cable is plugged into the board and the power is on.")
    if len(servos) > 1:
        ids = ", ".join(str(motor_id) for _, motor_id in servos)
        raise SetupError(f"{len(servos)} servos are answering (IDs {ids}). {unplug}")
    baudrate, motor_id = servos[0]
    if shares_an_id(bus, baudrate, motor_id):
        raise SetupError(f"More than one servo seems to be on ID {motor_id}. {unplug}")
    return baudrate, motor_id


def find_new_servo(bus: FeetechMotorsBus, known_ids: list[int], next_name: str) -> tuple[int, int]:
    """Return (baud rate, ID) of the one servo answering besides `known_ids`
    (the servos already set up, on the default baud rate), or raise
    SetupError."""
    only_next = f"Make sure the cable going on from '{next_name}' to the next servo is unplugged."
    servos, collided = scan_servos(bus)
    if collided:
        raise SetupError(f"Several new servos are answering at once. {only_next}")
    known = {(bus.default_baudrate, motor_id) for motor_id in known_ids}
    missing = sorted(motor_id for baudrate, motor_id in known - set(servos))
    if missing:
        raise SetupError(
            f"Servos already set up stopped answering (IDs {', '.join(map(str, missing))}). Check the cables "
            "between them are still plugged in."
        )
    new = [servo for servo in servos if servo not in known]
    if not new:
        raise SetupError(
            f"The '{next_name}' servo didn't answer. Check the cable you just plugged in is pushed all the way in."
        )
    if len(new) > 1:
        ids = ", ".join(str(motor_id) for _, motor_id in new)
        raise SetupError(f"{len(new)} new servos are answering (IDs {ids}). {only_next}")
    baudrate, motor_id = new[0]
    if shares_an_id(bus, baudrate, motor_id):
        raise SetupError(f"More than one new servo seems to be on ID {motor_id}. {only_next}")
    return baudrate, motor_id


def assign_id(bus: FeetechMotorsBus, baudrate: int, current_id: int, new_id: int) -> None:
    """Move the servo at (baudrate, current_id) to new_id on the default baud
    rate. The same writes as lerobot's setup_motor(), which can't be used
    here: it writes to whichever servo it finds first, and only to a motor's
    final ID."""
    bus.set_baudrate(baudrate)
    try:
        # Torque off, and unlock the settings memory so the ID is kept.
        bus._disable_torque(current_id, MODEL)
        addr, length = get_address(bus.model_ctrl_table, MODEL, "ID")
        bus._write(addr, length, current_id, new_id)
        addr, length = get_address(bus.model_ctrl_table, MODEL, "Baud_Rate")
        bus._write(addr, length, new_id, bus.model_baudrate_table[MODEL][bus.default_baudrate])
    finally:
        bus.set_baudrate(bus.default_baudrate)
    if bus.ping(new_id, num_retry=2) is None:
        raise SetupError(
            f"The servo didn't answer on its new ID {new_id}. Power-cycle the board and try again."
        )
    print(f"Servo ID {current_id} -> ID {new_id}.")


def check(bus: FeetechMotorsBus) -> bool:
    """Report which of the device's IDs answer at the default baud rate.
    Returns True when every expected servo answers cleanly and nothing else
    does."""
    bus.set_baudrate(bus.default_baudrate)
    expected = {motor.id: name for name, motor in bus.motors.items()}
    ok = True
    for motor_id in SCAN_IDS:
        answers = bus.ping(motor_id, num_retry=2) is not None
        name = expected.get(motor_id)
        if answers and not reads_cleanly(bus, motor_id):
            print(f"  ID {motor_id}: garbled replies -- more than one servo is on this ID")
            ok = False
        elif name and answers:
            print(f"  ID {motor_id} ({name}): OK")
        elif name:
            print(f"  ID {motor_id} ({name}): not answering")
            ok = False
        elif answers:
            print(f"  ID {motor_id}: answering, but this device has no servo with that ID")
            ok = False
    if not ok and servos_collide(bus):
        print(
            "  Several servos are replying on the same ID (new servos all ship as ID 1). Run this "
            "without --check to give each one its own ID."
        )
    return ok


def servos_collide(bus: FeetechMotorsBus) -> bool:
    ids = broadcast_ids(bus)
    if ids is None:
        return True
    return any(not reads_cleanly(bus, motor_id) for motor_id in ids)


def read_positions(bus: FeetechMotorsBus) -> dict[int, int]:
    addr, length = get_address(bus.model_ctrl_table, MODEL, "Present_Position")
    positions = {}
    for motor in bus.motors.values():
        value, comm, _ = bus._read(addr, length, motor.id, num_retry=2, raise_on_error=False)
        if not bus._is_comm_success(comm):
            raise SetupError(f"Couldn't read servo ID {motor.id}. Check the arm's cables are all plugged in.")
        positions[motor.id] = value
    return positions


def turned(before: int, after: int) -> int:
    """Steps between two positions, the short way round the turn."""
    steps = abs(after - before) % TICKS_PER_TURN
    return min(steps, TICKS_PER_TURN - steps)


def moved_servo(before: dict[int, int], after: dict[int, int]) -> int | None:
    """The ID that turned the most, or None if nothing turned far enough."""
    moves = {motor_id: turned(before[motor_id], after[motor_id]) for motor_id in before}
    motor_id = max(moves, key=moves.get)
    return motor_id if moves[motor_id] >= MOVE_THRESHOLD else None


def step(prompt: str, action: Callable[[], object]) -> bool:
    """Ask for a physical step, then run `action`, offering a retry on
    failure. Returns False if the person quits."""
    while True:
        input(f"\n{prompt}\nThen press Enter.")
        try:
            action()
            return True
        except (SetupError, RuntimeError, ConnectionError) as exc:
            print(f"That didn't work: {exc}")
            if input("Press Enter to try again, or type q to quit: ").strip().lower() == "q":
                return False


def setup_claw(bus: FeetechMotorsBus) -> bool:
    def action() -> None:
        print("Looking for the servo (this takes a few seconds)...")
        baudrate, current_id = find_single_servo(bus)
        assign_id(bus, baudrate, current_id, CLAW_MOTOR_ID)

    if not step("Connect ONLY the claw's servo to the board -- unplug every other servo cable.", action):
        return False
    print("\nChecking the servo:")
    return check(bus)


def setup_arm(bus: FeetechMotorsBus) -> bool:
    names = list(bus.motors)  # base to gripper
    known_ids: list[int] = []

    def park_base() -> None:
        print("Looking for the base servo (this takes a few seconds)...")
        baudrate, current_id = find_single_servo(bus)
        assign_id(bus, baudrate, current_id, PARKING_ID)
        known_ids[:] = [PARKING_ID]

    if not step(
        f"Leave the cable from the board to the base ('{names[0]}') servo plugged in, and unplug the "
        f"{len(names) - 1} cables between the servos, so only the base servo is connected.",
        park_base,
    ):
        return False

    for previous, name in zip(names, names[1:], strict=False):

        def add_next(name: str = name) -> None:
            print(f"Looking for the '{name}' servo (this takes a few seconds)...")
            baudrate, current_id = find_new_servo(bus, known_ids, name)
            assign_id(bus, baudrate, current_id, bus.motors[name].id)
            known_ids.append(bus.motors[name].id)

        if not step(f"Plug in the cable from the '{previous}' servo to the '{name}' servo.", add_next):
            return False

    # Every servo has left ID 1 now, so the base can take it.
    try:
        assign_id(bus, bus.default_baudrate, PARKING_ID, bus.motors[names[0]].id)
    except (SetupError, RuntimeError, ConnectionError) as exc:
        print(f"Couldn't move the base servo to its ID: {exc}")
        return False

    print("\nChecking the servos:")
    if not check(bus):
        return False
    try:
        return check_by_movement(bus)
    except SetupError as exc:
        print(f"Couldn't check the joints: {exc}")
        return False


def check_by_movement(bus: FeetechMotorsBus) -> bool:
    """Have each joint moved by hand and check its own servo is the one that
    turned -- catches a cable plugged in out of order."""
    print("\nLast, check each joint is on the right servo. Its motor is off, so it moves freely by hand.")
    ok = True
    for name, motor in bus.motors.items():
        while True:
            before = read_positions(bus)
            input(f"\nMove the '{name}' joint by hand (a good part of a turn), then press Enter.")
            moved = moved_servo(before, read_positions(bus))
            if moved is None:
                print("No joint moved far enough. Try again with a bigger move.")
                continue
            if moved == motor.id:
                print(f"'{name}' is ID {motor.id}: OK")
            else:
                print(
                    f"Moving '{name}' turned servo ID {moved}, not ID {motor.id}: the servo cables were "
                    "plugged in out of order. Run this setup again."
                )
                ok = False
            break
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", required=True, choices=sorted(DEVICE_MOTOR_IDS), help="What to set up.")
    parser.add_argument("--port", required=True, help="The controller board's serial port, e.g. COM8.")
    parser.add_argument("--check", action="store_true", help="Only report which IDs answer; change nothing.")
    args = parser.parse_args(argv)

    bus = make_bus(args.port, args.device)
    try:
        bus.connect(handshake=False)
    except Exception as exc:
        print(f"Could not open {args.port}: {exc}")
        return 1
    try:
        if args.check:
            print(f"Servos on {args.port} ({args.device}):")
            ok = check(bus)
        elif args.device == "arm":
            ok = setup_arm(bus)
        else:
            ok = setup_claw(bus)
    except KeyboardInterrupt:
        print("\nStopped.")
        ok = False
    finally:
        with suppress(Exception):
            bus.port_handler.is_using = False
            bus.port_handler.closePort()

    if ok:
        print(f"\nThe {args.device} is ready. Start Calibration should work now.")
        return 0
    print(f"\nThe {args.device} isn't ready yet -- see above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
