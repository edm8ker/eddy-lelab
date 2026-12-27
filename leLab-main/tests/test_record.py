# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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
"""Tests for lelab.record — request schemas and handler entry points."""

from __future__ import annotations

import pytest


def test_recording_request_rejects_missing_required_fields() -> None:
    from pydantic import ValidationError

    from lelab.record import RecordingRequest

    with pytest.raises(ValidationError):
        RecordingRequest()


def test_recording_status_handler_exposes_state_fields() -> None:
    from lelab.record import handle_recording_status

    result = handle_recording_status()
    assert isinstance(result, dict)
    # Pinning the exact keys so a rename in handle_recording_status surfaces here.
    assert "recording_active" in result
    assert "current_phase" in result
    assert "session_ended" in result
    assert "available_controls" in result


def test_handle_stop_recording_when_idle_returns_dict(tmp_lerobot_home) -> None:
    from lelab.record import handle_stop_recording

    result = handle_stop_recording()
    assert isinstance(result, dict)


def test_create_record_config_pins_dshow_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """On Windows, recording must use the DSHOW backend so a camera_index opens
    the same device /available-cameras enumerated (via pygrabber, DSHOW order).
    """
    import lelab.record as record
    from lerobot.cameras.configs import Cv2Backends

    monkeypatch.setattr("platform.system", lambda: "Windows")
    monkeypatch.setattr(record, "setup_calibration_files", lambda leader, follower: ("leader", "follower"))

    request = record.RecordingRequest(
        leader_port="COM_LEADER",
        follower_port="COM_FOLLOWER",
        leader_config="leader",
        follower_config="follower",
        dataset_repo_id="user/dataset",
        single_task="pick up the cube",
        cameras={"wrist": {"type": "opencv", "camera_index": 0, "width": 640, "height": 480, "fps": 30}},
    )

    config = record.create_record_config(request)
    assert config.robot.cameras["wrist"].backend == Cv2Backends.DSHOW


def test_build_camera_configs_uses_default_backend_when_unset() -> None:
    from lelab.record import _build_camera_configs
    from lerobot.cameras.configs import Cv2Backends

    cameras = {"cam": {"type": "opencv", "camera_index": 0, "width": 640, "height": 480, "fps": 30}}
    configs = _build_camera_configs(cameras, Cv2Backends.AVFOUNDATION)

    assert configs["cam"].backend == Cv2Backends.AVFOUNDATION
    assert configs["cam"].fourcc is None
    assert configs["cam"].index_or_path == 0


def test_build_camera_configs_passes_fourcc_through() -> None:
    from lelab.record import _build_camera_configs
    from lerobot.cameras.configs import Cv2Backends

    cameras = {"cam": {"type": "opencv", "camera_index": 0, "fourcc": "MJPG"}}
    configs = _build_camera_configs(cameras, Cv2Backends.ANY)

    assert configs["cam"].fourcc == "MJPG"


def test_build_camera_configs_explicit_backend_overrides_default() -> None:
    from lelab.record import _build_camera_configs
    from lerobot.cameras.configs import Cv2Backends

    cameras = {"cam": {"type": "opencv", "camera_index": 0, "backend": "V4L2"}}
    configs = _build_camera_configs(cameras, Cv2Backends.AVFOUNDATION)

    assert configs["cam"].backend == Cv2Backends.V4L2


def test_build_camera_configs_invalid_backend_raises() -> None:
    from lelab.record import _build_camera_configs
    from lerobot.cameras.configs import Cv2Backends

    cameras = {"cam": {"type": "opencv", "camera_index": 0, "backend": "NOPE"}}
    with pytest.raises(KeyError):
        _build_camera_configs(cameras, Cv2Backends.ANY)


def test_build_camera_configs_skips_non_opencv_type() -> None:
    from lelab.record import _build_camera_configs
    from lerobot.cameras.configs import Cv2Backends

    cameras = {"cam": {"type": "realsense", "camera_index": 0}}
    configs = _build_camera_configs(cameras, Cv2Backends.ANY)

    assert configs == {}


TASKS = ["blue to blue", "blue to orange", "orange to blue", "orange to orange"]


def tasks_request(**changes):
    from lelab.record import RecordingRequest

    fields = {
        "follower_port": "COM_FOLLOWER",
        "follower_config": "follower",
        "dataset_repo_id": "user/dataset",
        "single_task": TASKS[0],
        "episode_tasks": TASKS,
        "num_episodes": len(TASKS),
    }
    return RecordingRequest(**{**fields, **changes})


@pytest.fixture
def tasks_session(monkeypatch: pytest.MonkeyPatch):
    """record.py as it is while a session with four commands records, without
    an arm. `save()` is what the recording thread does for a kept episode."""
    import lelab.record as record

    monkeypatch.setattr(record, "recording_active", True)
    monkeypatch.setattr(record, "recording_events", {})
    monkeypatch.setattr(record, "recording_config", tasks_request())
    monkeypatch.setattr(record, "current_phase", "recording")
    monkeypatch.setattr(record, "current_episode", 1)
    monkeypatch.setattr(record, "saved_episodes", 0)
    monkeypatch.setattr(record, "kept_episode_indices", [])
    monkeypatch.setattr(record, "deleted_episode_indices", set())
    monkeypatch.setattr(record, "pending_task_slots", [0, 1, 2, 3])
    monkeypatch.setattr(record, "kept_task_slots", [])
    return record


def save_episode(record) -> str:
    """Record one episode; returns the instruction it got."""
    task = record.next_episode_task("fallback")
    record.keep_episode(len(record.kept_episode_indices) + len(record.deleted_episode_indices))
    return task


def test_episode_tasks_follow_their_order(tasks_session) -> None:
    assert [save_episode(tasks_session) for _ in TASKS] == TASKS
    status = tasks_session.handle_recording_status()
    assert status["saved_task_slots"] == [0, 1, 2, 3]
    assert status["task_slot"] is None
    assert status["saved_episodes"] == 4


def test_episode_task_stays_until_the_episode_is_kept(tasks_session) -> None:
    assert tasks_session.next_episode_task("fallback") == TASKS[0]
    assert tasks_session.next_episode_task("fallback") == TASKS[0]
    assert tasks_session.handle_recording_status()["task_slot"] == 0


def test_deleted_episode_task_is_recorded_again(tasks_session) -> None:
    save_episode(tasks_session)
    save_episode(tasks_session)
    assert tasks_session.handle_delete_episode(1)["success"] is True

    status = tasks_session.handle_recording_status()
    assert status["saved_task_slots"] == [1]
    # The episode being recorded keeps its instruction.
    assert status["task_slot"] == 2
    assert [save_episode(tasks_session) for _ in range(3)] == [TASKS[2], TASKS[3], TASKS[0]]
    assert sorted(tasks_session.kept_task_slots) == [0, 1, 2, 3]


def test_saved_task_slots_are_reported_after_the_session(
    tasks_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_episode(tasks_session)
    monkeypatch.setattr(tasks_session, "recording_active", False)
    monkeypatch.setattr(tasks_session, "current_phase", "completed")
    assert tasks_session.handle_recording_status()["saved_task_slots"] == [0]


def test_without_episode_tasks_every_episode_gets_the_single_task(
    tasks_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tasks_session, "recording_config", tasks_request(episode_tasks=[]))
    monkeypatch.setattr(tasks_session, "pending_task_slots", [])
    assert save_episode(tasks_session) == "fallback"
    assert tasks_session.handle_delete_episode(1)["success"] is True
    status = tasks_session.handle_recording_status()
    assert status["task_slot"] is None
    assert status["saved_task_slots"] == []


@pytest.mark.parametrize(
    "changes", [{"num_episodes": 5}, {"episode_tasks": ["blue to blue", " "], "num_episodes": 2}]
)
def test_episode_tasks_must_cover_every_episode(changes: dict) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        tasks_request(**changes)
