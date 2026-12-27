from __future__ import annotations

import pytest
import scservo_sdk as scs

from lelab.scripts import setup_motor_ids as smi
from lerobot.motors.feetech.tables import MODEL_BAUDRATE_TABLE, MODEL_CONTROL_TABLE
from lerobot.motors.motors_bus import get_address

DEFAULT_BAUD = 1_000_000


class FakeBus:
    """Just enough of FeetechMotorsBus for the single-servo search.

    `servos` maps baud rate -> IDs answering there. `colliding` is a set of
    IDs whose replies collide (several servos share them)."""

    model_ctrl_table = MODEL_CONTROL_TABLE
    model_baudrate_table = MODEL_BAUDRATE_TABLE
    default_baudrate = DEFAULT_BAUD

    def __init__(self, servos: dict[int, list[int]], colliding: frozenset[int] = frozenset()) -> None:
        self.servos = servos
        self.colliding = colliding
        self.baudrate = DEFAULT_BAUD

    def set_baudrate(self, baudrate: int) -> None:
        self.baudrate = baudrate

    def _broadcast_ping(self) -> tuple[dict[int, int], int]:
        ids = self.servos.get(self.baudrate, [])
        if not ids:
            return {}, scs.COMM_RX_TIMEOUT
        if self.colliding & set(ids):
            return {}, scs.COMM_RX_CORRUPT
        return dict.fromkeys(ids, 0), scs.COMM_SUCCESS

    def _read(self, _addr: int, _length: int, motor_id: int, **_kwargs) -> tuple[int, int, int]:
        clean = motor_id in self.servos.get(self.baudrate, []) and motor_id not in self.colliding
        return 0, scs.COMM_SUCCESS if clean else scs.COMM_RX_CORRUPT, 0

    @staticmethod
    def _is_comm_success(comm: int) -> bool:
        return comm == scs.COMM_SUCCESS


def test_finds_the_one_factory_servo_and_restores_the_default_baud() -> None:
    bus = FakeBus({DEFAULT_BAUD: [1]})

    assert smi.find_single_servo(bus) == (DEFAULT_BAUD, 1)
    assert bus.baudrate == DEFAULT_BAUD


def test_finds_a_servo_on_another_baud_rate() -> None:
    bus = FakeBus({115_200: [3]})

    assert smi.find_single_servo(bus) == (115_200, 3)
    assert bus.baudrate == DEFAULT_BAUD


def test_refuses_when_nothing_answers() -> None:
    with pytest.raises(smi.SetupError, match="No servo answered"):
        smi.find_single_servo(FakeBus({}))


def test_refuses_several_servos_on_different_ids() -> None:
    with pytest.raises(smi.SetupError, match="2 servos are answering"):
        smi.find_single_servo(FakeBus({DEFAULT_BAUD: [1, 2]}))


def test_refuses_several_servos_on_different_baud_rates() -> None:
    with pytest.raises(smi.SetupError, match="2 servos are answering"):
        smi.find_single_servo(FakeBus({DEFAULT_BAUD: [1], 500_000: [1]}))


def test_refuses_servos_sharing_an_id_when_the_broadcast_collides() -> None:
    with pytest.raises(smi.SetupError, match="Several servos are answering at once"):
        smi.find_single_servo(FakeBus({DEFAULT_BAUD: [1]}, colliding=frozenset({1})))


def test_refuses_servos_sharing_an_id_when_only_the_reads_collide(monkeypatch: pytest.MonkeyPatch) -> None:
    # A collided broadcast can still parse as one clean reply; the position
    # reads must catch it.
    bus = FakeBus({DEFAULT_BAUD: [1]}, colliding=frozenset({1}))
    monkeypatch.setattr(
        bus,
        "_broadcast_ping",
        lambda: ({1: 0}, scs.COMM_SUCCESS) if bus.baudrate == DEFAULT_BAUD else ({}, scs.COMM_RX_TIMEOUT),
    )

    with pytest.raises(smi.SetupError, match="More than one servo seems to be on ID 1"):
        smi.find_single_servo(bus)
    assert bus.baudrate == DEFAULT_BAUD


def test_device_ids_match_the_arm_and_claw() -> None:
    from lelab.claw_follower import CLAW_MOTOR_ID

    assert list(smi.DEVICE_MOTOR_IDS["arm"].values()) == [1, 2, 3, 4, 5, 6]
    assert smi.DEVICE_MOTOR_IDS["claw"] == {"gripper": CLAW_MOTOR_ID}


class ChainBoard:
    """A simulated arm: servos daisy-chained from the board, the first
    `linked` of them connected. Writes reach every connected servo on the
    addressed ID, like the real bus."""

    model_ctrl_table = MODEL_CONTROL_TABLE
    model_baudrate_table = MODEL_BAUDRATE_TABLE
    default_baudrate = DEFAULT_BAUD

    def __init__(self, joints: list[str], start_id: int = 1, start_baud: int = DEFAULT_BAUD) -> None:
        # `joints` is the joint each servo in the chain drives, board side first.
        self.chain = [{"joint": joint, "id": start_id, "baud": start_baud, "pos": 2048} for joint in joints]
        self.linked = len(joints)
        self.baudrate = DEFAULT_BAUD
        self.motors = smi.make_bus("fake", "arm").motors

    def _on(self, motor_id: int) -> list[dict]:
        return [s for s in self.chain[: self.linked] if s["baud"] == self.baudrate and s["id"] == motor_id]

    def set_baudrate(self, baudrate: int) -> None:
        self.baudrate = baudrate

    def _broadcast_ping(self) -> tuple[dict[int, int], int]:
        ids = [s["id"] for s in self.chain[: self.linked] if s["baud"] == self.baudrate]
        if not ids:
            return {}, scs.COMM_RX_TIMEOUT
        if len(ids) != len(set(ids)):
            return {}, scs.COMM_RX_CORRUPT
        return dict.fromkeys(ids, 0), scs.COMM_SUCCESS

    def _read(self, _addr: int, _length: int, motor_id: int, **_kwargs) -> tuple[int, int, int]:
        servos = self._on(motor_id)
        if len(servos) == 1:
            return servos[0]["pos"], scs.COMM_SUCCESS, 0
        return 0, scs.COMM_RX_CORRUPT if servos else scs.COMM_RX_TIMEOUT, 0

    def ping(self, motor_id: int, **_kwargs) -> int | None:
        return 777 if len(self._on(motor_id)) == 1 else None

    def _disable_torque(self, motor_id: int, _model: str) -> None:
        pass

    def _write(self, addr: int, _length: int, motor_id: int, value: int, **_kwargs) -> None:
        id_addr, _ = get_address(MODEL_CONTROL_TABLE, smi.MODEL, "ID")
        bauds = {v: k for k, v in MODEL_BAUDRATE_TABLE[smi.MODEL].items()}
        for servo in self._on(motor_id):
            if addr == id_addr:
                servo["id"] = value
            else:
                servo["baud"] = bauds[value]

    @staticmethod
    def _is_comm_success(comm: int) -> bool:
        return comm == scs.COMM_SUCCESS

    def person(self, prompt: str = "") -> str:
        """Stands in for input(): does what the prompt asks."""
        if "unplug the" in prompt:
            self.linked = 1
        elif "Plug in the cable" in prompt:
            self.linked += 1
        elif "Move the '" in prompt:
            joint = prompt.split("'")[1]
            next(s for s in self.chain if s["joint"] == joint)["pos"] += 600
        return ""


ARM_JOINTS = list(smi.DEVICE_MOTOR_IDS["arm"])


def test_factory_arm_gets_ids_one_to_six_by_building_the_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    board = ChainBoard(ARM_JOINTS)
    monkeypatch.setattr("builtins.input", board.person)

    assert smi.setup_arm(board) is True
    assert [(s["joint"], s["id"], s["baud"]) for s in board.chain] == [
        (joint, motor_id, DEFAULT_BAUD) for joint, motor_id in smi.DEVICE_MOTOR_IDS["arm"].items()
    ]


def test_servos_on_another_baud_rate_are_moved_to_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    board = ChainBoard(ARM_JOINTS, start_baud=115_200)
    monkeypatch.setattr("builtins.input", board.person)

    assert smi.setup_arm(board) is True
    assert {s["baud"] for s in board.chain} == {DEFAULT_BAUD}


def test_movement_check_catches_a_chain_wired_out_of_order(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The elbow's servo sits where the shoulder_lift's should be in the chain.
    joints = ["shoulder_pan", "elbow_flex", "shoulder_lift", "wrist_flex", "wrist_roll", "gripper"]
    board = ChainBoard(joints)
    monkeypatch.setattr("builtins.input", board.person)

    assert smi.setup_arm(board) is False
    assert "Moving 'shoulder_lift' turned servo ID 3, not ID 2" in capsys.readouterr().out


def test_new_servo_is_found_besides_the_ones_already_set_up() -> None:
    board = ChainBoard(ARM_JOINTS)
    for servo, motor_id in zip(board.chain, [smi.PARKING_ID, 2, 1], strict=False):
        servo["id"] = motor_id
    board.linked = 3

    assert smi.find_new_servo(board, [smi.PARKING_ID, 2], "elbow_flex") == (DEFAULT_BAUD, 1)


def test_new_servo_search_refuses_when_the_rest_of_the_chain_is_still_plugged_in() -> None:
    board = ChainBoard(ARM_JOINTS)
    board.chain[0]["id"] = smi.PARKING_ID
    board.linked = 4  # three factory servos on ID 1 come online together

    with pytest.raises(smi.SetupError, match="Several new servos"):
        smi.find_new_servo(board, [smi.PARKING_ID], "shoulder_lift")


def test_new_servo_search_reports_a_servo_already_set_up_dropping_off() -> None:
    board = ChainBoard(ARM_JOINTS)
    board.linked = 1

    with pytest.raises(smi.SetupError, match="stopped answering"):
        smi.find_new_servo(board, [smi.PARKING_ID], "shoulder_lift")


def test_turned_takes_the_short_way_round() -> None:
    assert smi.turned(4090, 10) == 16
    assert smi.turned(100, 700) == 600
