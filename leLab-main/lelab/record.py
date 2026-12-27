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

import logging
import re
import shutil
import threading
import time
import traceback
from datetime import datetime
from typing import Any

from pydantic import BaseModel, model_validator

from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.datasets import LeRobotDataset
from lerobot.robots.so_follower import SO101FollowerConfig

# Import the main record functionality to reuse it
from lerobot.scripts.lerobot_record import RecordConfig
from lerobot.teleoperators.so_leader import SO101LeaderConfig
from lerobot.utils.constants import HF_LEROBOT_HOME

from .dataset_repair import DatasetRepairError, repair_local_dataset
from .datasets import list_local_datasets
from .gamepad_teleop import GamepadSO101Teleop, GamepadSO101TeleopConfig
from .utils.config import setup_calibration_files, with_lelab_tag
from .utils.devices import (
    check_plugged_in_device,
    connect_bus_with_fault_recovery,
    make_bus_io_resilient,
    safe_disconnect_device,
    sync_goal_to_present,
)

logger = logging.getLogger(__name__)

# Global variables for recording state
recording_active = False
recording_thread: threading.Thread | None = None
# Live SO101Follower for the active session, set once the robot connects so the
# /camera-feed endpoint can peek its cameras' latest frames. Reset to None on
# teardown. Always gated behind `recording_active` by readers.
current_robot = None
# Live teleoperator (gamepad or leader) for the active session, set once it
# connects so /recording-status can surface gamepad connectivity the same way
# /teleoperation-status does. Reset to None on teardown.
current_teleop = None
recording_events = None  # Events dict for controlling recording session
recording_config = None  # Store recording configuration
recording_start_time = None  # Track when recording started
session_end_elapsed_seconds = None  # Final session duration after the run ends
current_episode = 1  # Track current episode number
saved_episodes = 0  # Track how many episodes have been saved (kept ones only)
# Dataset episode indices saved this session, in recording order, minus the
# ones the user deleted (see handle_delete_episode). Deletions are applied to
# the files when the session ends -- lerobot can only edit a finalized dataset.
kept_episode_indices: list[int] = []
deleted_episode_indices: set[int] = set()
# With episode_tasks: which of them (by position) are still to record, the
# current episode's first, and which one each kept episode got. A deleted
# episode's goes back to the end of the queue, so every instruction still ends
# up recorded as often as asked.
pending_task_slots: list[int] = []
kept_task_slots: list[int] = []
# Guards the episode counters above between the recording thread and the
# delete request.
episode_lock = threading.Lock()
# False from the start of a session until its cameras are disconnected again.
# Camera previews (camera_preview.py) are only refused while this is False --
# not for the whole session, which also covers finalizing and the Hub upload
# (minutes) with the cameras already free.
cameras_released = True
current_phase = "preparing"  # Track current phase: "preparing", "recording", "resetting", "completed"
phase_start_time = None  # Track when current phase started
last_recording_info: dict[str, Any] | None = (
    None  # Snapshot of the most recently completed dataset (for /dataset-info)
)
# Guards the start path so two concurrent POST /start-recording calls cannot
# both pass the active-flag check.
_state_lock = threading.Lock()

# Stand-in for "no time limit" -- see create_record_config()'s use of this.
UNLIMITED_TIME_S = 86400  # 24h


class RecordingRequest(BaseModel):
    input_mode: str = "leader"  # "leader" or "gamepad"
    leader_port: str = ""
    follower_port: str
    leader_config: str = ""
    follower_config: str
    dataset_repo_id: str
    single_task: str
    # Optional instruction for each episode, in order (Challenge 7 records four
    # commands in one session). Empty: every episode uses single_task.
    episode_tasks: list[str] = []
    num_episodes: int = 30
    # These two only take effect when timed_sessions=True; see
    # create_record_config()'s UNLIMITED_TIME_S handling otherwise.
    episode_time_s: int = 120
    reset_time_s: int = 30
    # False (default): episodes/resets have no time limit -- the session
    # always ends via the user's own End Episode / Start Next Episode
    # control, same as the original standalone kinesthetic/gamepad recording
    # scripts this app's recording flow is modeled on. True: episode_time_s /
    # reset_time_s below are enforced as real countdown limits.
    timed_sessions: bool = False
    fps: int = 30
    video: bool = True
    push_to_hub: bool = False
    tags: list[str] = []
    private: bool = False
    resume: bool = False
    streaming_encoding: bool = True
    cameras: dict = {}
    test_mode: bool = False  # Skip robot connection for testing

    @model_validator(mode="after")
    def _episode_tasks_cover_every_episode(self) -> "RecordingRequest":
        if self.episode_tasks and (
            len(self.episode_tasks) != self.num_episodes
            or not all(task.strip() for task in self.episode_tasks)
        ):
            raise ValueError("episode_tasks needs one instruction for each of num_episodes.")
        return self


def next_episode_task(default: str) -> str:
    """The instruction of the episode being recorded: its episode_tasks entry,
    else the session's single task."""
    with episode_lock:
        if not pending_task_slots:
            return default
        return recording_config.episode_tasks[pending_task_slots[0]]


def keep_episode(dataset_index: int) -> None:
    """Count the episode just saved, and take its instruction off the queue."""
    global saved_episodes, current_episode

    with episode_lock:
        kept_episode_indices.append(dataset_index)
        if pending_task_slots:
            kept_task_slots.append(pending_task_slots.pop(0))
        saved_episodes += 1
        current_episode += 1


class UploadRequest(BaseModel):
    dataset_repo_id: str
    tags: list[str] = []
    private: bool = False


class DatasetInfoRequest(BaseModel):
    dataset_repo_id: str


def _platform_backend():
    """Pin the OpenCV backend per-platform so the index→camera mapping matches
    what the /available-cameras thumbnails were captured with. cv2.CAP_ANY can
    pick different backends across calls on macOS, silently reordering cameras
    between the modal preview and the recording."""
    import platform

    from lerobot.cameras.configs import Cv2Backends

    system = platform.system()
    if system == "Darwin":
        return Cv2Backends.AVFOUNDATION
    if system == "Linux":
        return Cv2Backends.V4L2
    if system == "Windows":
        # DirectShow, matching the order /available-cameras enumerates (via
        # pygrabber) so a camera_index always opens the previewed device.
        return Cv2Backends.DSHOW
    return Cv2Backends.ANY


def _build_camera_configs(cameras: dict, default_backend) -> dict:
    """Convert the frontend camera dict into OpenCVCameraConfig objects.

    `backend` (a Cv2Backends name) and `fourcc` (a 4-char code) are optional per
    camera; when omitted they fall back to `default_backend` and auto-detect.
    """
    from lerobot.cameras.configs import Cv2Backends
    from lerobot.cameras.opencv import OpenCVCameraConfig

    camera_configs: dict = {}
    for camera_name, camera_data in cameras.items():
        if camera_data.get("type") != "opencv":
            logger.warning(
                f"⚠️ CAMERA CONFIG: Unsupported camera type '{camera_data.get('type')}' for {camera_name}"
            )
            continue

        backend_name = camera_data.get("backend")
        backend = Cv2Backends[backend_name] if backend_name else default_backend
        fourcc = camera_data.get("fourcc") or None

        camera_configs[camera_name] = OpenCVCameraConfig(
            index_or_path=camera_data.get("camera_index", 0),
            backend=backend,
            fps=camera_data.get("fps"),
            width=camera_data.get("width"),
            height=camera_data.get("height"),
            fourcc=fourcc,
        )
        logger.info(
            f"✅ CAMERA CONFIG: {camera_name} -> OpenCVCameraConfig("
            f"index={camera_data.get('camera_index')}, backend={backend.name}, "
            f"{camera_data.get('width')}x{camera_data.get('height')}@{camera_data.get('fps')}fps, "
            f"fourcc={fourcc})"
        )
    return camera_configs


def create_record_config(request: RecordingRequest) -> RecordConfig:
    """Create a RecordConfig from the recording request"""
    gamepad_mode = request.input_mode == "gamepad"

    # Setup calibration files. Gamepad mode has no leader arm -- ignore
    # request.leader_config even if it's non-empty (e.g. a robot that was
    # leader-configured before being switched to gamepad mode still has a
    # stale leader_config on its record), so a leader calibration file that
    # was never created for this robot can't block a recording session.
    leader_config_name, follower_config_name = setup_calibration_files(
        "" if gamepad_mode else request.leader_config, request.follower_config
    )

    # Convert the frontend camera dict into OpenCVCameraConfig objects. Backend
    # defaults to the platform pin unless the request overrides it per camera.
    camera_configs = _build_camera_configs(request.cameras, _platform_backend())

    # Create robot config
    robot_config = SO101FollowerConfig(
        port=request.follower_port,
        id=follower_config_name,
        cameras=camera_configs,
    )

    # Create teleop config. Gamepad mode has no leader arm/port.
    teleop_config = (
        GamepadSO101TeleopConfig()
        if request.input_mode == "gamepad"
        else SO101LeaderConfig(port=request.leader_port, id=leader_config_name)
    )

    # Create dataset config. `root` must be explicit when resuming --
    # LeRobotDataset.resume() raises if root is None (it would otherwise have
    # to write into the revision-safe Hub snapshot cache, which resume()
    # refuses to do). $HF_LEROBOT_HOME/<repo_id> is the same location a fresh
    # (non-resumed) recording already lands in by default, so this is a no-op
    # for the non-resume path and the fix resume() actually needs.
    dataset_config = DatasetRecordConfig(
        repo_id=request.dataset_repo_id,
        single_task=request.single_task,
        root=str(HF_LEROBOT_HOME / request.dataset_repo_id) if request.resume else None,
        num_episodes=request.num_episodes,
        # lerobot's record_loop() does `while timestamp < control_time_s`,
        # which raises TypeError against None despite control_time_s being
        # typed `int | None` -- so a real "no limit" mode isn't actually
        # supported upstream. Substitute a 24h ceiling instead when the user
        # didn't ask for timed sessions; in practice the loop always ends via
        # the user's own control button long before that, this only exists
        # to avoid the crash.
        episode_time_s=request.episode_time_s if request.timed_sessions else UNLIMITED_TIME_S,
        reset_time_s=request.reset_time_s if request.timed_sessions else UNLIMITED_TIME_S,
        fps=request.fps,
        video=request.video,
        push_to_hub=request.push_to_hub,
        # Upstream typing: tags is `list[str] | None`. None when push is off
        # keeps the lerobot default.
        tags=with_lelab_tag(request.tags) if request.push_to_hub else None,
        private=request.private,
        streaming_encoding=request.streaming_encoding,
    )

    # Create the main record config
    record_config = RecordConfig(
        robot=robot_config,
        teleop=teleop_config,
        dataset=dataset_config,
        resume=request.resume,
        display_data=False,  # Don't display data in API mode
        play_sounds=False,  # Don't play sounds in API mode
    )

    return record_config


def handle_start_recording(request: RecordingRequest) -> dict[str, Any]:
    """Handle start recording request by using the existing record() function"""
    global \
        recording_active, \
        recording_thread, \
        recording_events, \
        recording_config, \
        recording_start_time, \
        session_end_elapsed_seconds, \
        current_episode, \
        saved_episodes, \
        current_phase, \
        phase_start_time, \
        last_recording_info

    from . import rollout as _rollout, teleoperate as _teleoperate

    if not request.resume and "/" not in (request.dataset_repo_id or ""):
        return {
            "success": False,
            "message": (
                "Dataset name is missing a namespace (expected 'username/dataset_name'). "
                "Log into Hugging Face in the app before recording."
            ),
        }

    # Claim the active flag under the lock so two concurrent starts can't both
    # pass the precondition check.
    with _state_lock:
        if recording_active:
            return {"success": False, "message": "Recording is already active"}
        if _teleoperate.teleoperation_active:
            return {"success": False, "message": "Teleoperation is currently active. Stop it first."}
        if _rollout.inference_active:
            return {"success": False, "message": "Inference is currently active. Stop it first."}
        recording_active = True
        recording_thread = None
        recording_events = None
        recording_config = None
        recording_start_time = None
        session_end_elapsed_seconds = None
        current_episode = 1
        saved_episodes = 0
        current_phase = "preparing"
        phase_start_time = None
        last_recording_info = None

    try:
        # Sanitize the dataset name so push_to_hub never rejects a finished
        # recording over an invalid character. HF repo names allow only
        # [A-Za-z0-9._-]; everything else becomes "_".
        if request.dataset_repo_id:
            if "/" in request.dataset_repo_id:
                namespace, name = request.dataset_repo_id.split("/", 1)
                name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
                request.dataset_repo_id = f"{namespace}/{name}"
            else:
                # No namespace supplied (e.g. not logged in to Hugging Face) --
                # fall back to a "local/" namespace rather than leaving this
                # slash-less, which crashes lerobot's own
                # sanity_check_dataset_name() downstream (it assumes every
                # repo_id is "namespace/name"). Matches the "local/..." repo_id
                # convention already used elsewhere for on-disk-only datasets.
                name = re.sub(r"[^A-Za-z0-9._-]", "_", request.dataset_repo_id)
                request.dataset_repo_id = f"local/{name}"
        # Stamp the repo_id with a timestamp (matches lerobot-record CLI behavior),
        # so each session lands in a unique directory and the frontend gets the
        # final id back in the response and status payload.
        if not request.resume and request.dataset_repo_id:
            request.dataset_repo_id = f"{request.dataset_repo_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        logger.info(f"Starting recording for dataset: {request.dataset_repo_id}")
        logger.info(f"Task: {request.single_task}")

        recording_config = request
        recording_events = {
            "exit_early": False,  # Right arrow key -> "Skip to next episode" button
            "stop_recording": False,  # ESC key -> "Stop recording" button
            "rerecord_episode": False,  # Left arrow key -> "Re-record episode" button
        }

        record_config = create_record_config(request)

        def recording_worker():
            global \
                recording_active, \
                recording_start_time, \
                session_end_elapsed_seconds, \
                current_phase, \
                phase_start_time, \
                current_episode, \
                saved_episodes, \
                last_recording_info
            recording_start_time = time.time()
            with episode_lock:
                current_episode = 1
                saved_episodes = 0
                kept_episode_indices.clear()
                deleted_episode_indices.clear()
                pending_task_slots[:] = range(len(request.episode_tasks))
                kept_task_slots.clear()

            try:
                logger.info(
                    "Recording session started: dataset=%s task=%r episodes=%d",
                    request.dataset_repo_id,
                    request.single_task,
                    request.num_episodes,
                )

                # Give the frontend's camera streams time to release the
                # underlying devices before lerobot tries to open them.
                if request.cameras:
                    logger.info(
                        "Waiting for camera resources to be released (cameras: %s)",
                        list(request.cameras.keys()),
                    )
                    time.sleep(2.0)

                dataset = record_with_web_events(record_config, recording_events)
                if dataset is None:
                    logger.info("Recording completed -- every episode was deleted, nothing kept")
                    last_recording_info = None
                else:
                    logger.info(f"Recording completed successfully. Dataset has {dataset.num_episodes} episodes")
                    last_recording_info = {
                        "success": True,
                        "dataset_repo_id": request.dataset_repo_id,
                        "num_episodes": dataset.num_episodes,
                        "single_task": request.single_task,
                        "fps": dataset.fps,
                        "features": list(dataset.features.keys()),
                        "total_frames": dataset.num_frames,
                        "robot_type": getattr(dataset.meta, "robot_type", "Unknown robot"),
                    }
            except Exception as e:
                # lerobot's init_logging() installs a root formatter that only
                # renders the message, so logger.exception() would drop the
                # traceback. Fold it into the message instead.
                logger.error("Recording session failed: %s\n%s", e, traceback.format_exc())
                current_phase = "error"
                if recording_start_time:
                    session_end_elapsed_seconds = int(time.time() - recording_start_time)
                # Episodes already saved survive the failure (it can happen in
                # the reset phase, in finalize, or in the Hub push), so keep the
                # count: the frontend still offers them for upload.
                last_recording_info = {
                    "success": False,
                    "error": str(e),
                    "dataset_repo_id": request.dataset_repo_id,
                    "saved_episodes": saved_episodes,
                }
            finally:
                if current_phase != "error":
                    current_phase = "completed"
                if recording_start_time:
                    session_end_elapsed_seconds = int(time.time() - recording_start_time)
                recording_active = False
                recording_start_time = None
                phase_start_time = None
                current_episode = 1
                saved_episodes = 0
                logger.info("Recording session ended")

        recording_thread = threading.Thread(target=recording_worker, name="recording-worker", daemon=True)
        recording_thread.start()

        return {
            "success": True,
            "message": "Recording started successfully",
            "dataset_id": request.dataset_repo_id,
            "num_episodes": request.num_episodes,
        }

    except Exception as e:
        recording_active = False
        logger.error(f"Failed to start recording: {e}")
        return {"success": False, "message": f"Failed to start recording: {str(e)}"}


def handle_stop_recording() -> dict[str, Any]:
    """Handle stop recording request - replaces ESC key"""
    global current_phase, phase_start_time

    if not recording_active or recording_events is None:
        return {"success": False, "message": "No recording session is active"}

    recording_events["stop_recording"] = True
    recording_events["exit_early"] = True
    current_phase = "stopping"
    phase_start_time = None
    logger.info("Stop recording triggered from web interface")
    return {
        "success": True,
        "message": "Recording stop requested successfully",
        "session_ending": True,
    }


def handle_exit_early() -> dict[str, Any]:
    """Handle exit early request - replaces right arrow key"""
    if not recording_active or recording_events is None:
        return {"success": False, "message": "No recording session is active"}
    recording_events["exit_early"] = True
    # Tracking flag that record_loop won't reset, so the worker can tell
    # "user pressed skip" from "control_time_s elapsed naturally".
    recording_events["_exit_early_triggered"] = True
    logger.info("Exit early triggered (current phase: %s)", current_phase)
    phase_name = "recording phase" if current_phase == "recording" else "reset phase"
    return {
        "success": True,
        "message": f"Exit early triggered successfully for {phase_name}",
        "current_phase": current_phase,
        "events_state": dict(recording_events),
    }


def handle_delete_episode(episode: int) -> dict[str, Any]:
    """Delete an already-saved episode of the running session (1-based, as
    shown: episode 3 = the third kept one). Later episodes move up one, and the
    session records one more to still reach its target. The files are edited
    when the session ends (see _apply_deleted_episodes)."""
    global saved_episodes, current_episode

    if not recording_active or recording_events is None:
        return {"success": False, "message": "No recording session is active"}
    if current_phase not in ("recording", "resetting"):
        return {"success": False, "message": "Episodes can only be deleted while recording or resetting"}
    with episode_lock:
        if not 1 <= episode <= len(kept_episode_indices):
            return {"success": False, "message": f"Episode {episode} hasn't been saved (yet)"}
        index = kept_episode_indices.pop(episode - 1)
        deleted_episode_indices.add(index)
        if kept_task_slots:
            pending_task_slots.append(kept_task_slots.pop(episode - 1))
        saved_episodes -= 1
        current_episode -= 1
    logger.info("🗑️ Episode %d (dataset index %d) marked for deletion", episode, index)
    return {"success": True, "message": f"Episode {episode} deleted", "saved_episodes": saved_episodes}


def _gamepad_recording_command(command: str) -> None:
    """A recording command pressed on the gamepad (see gamepad_mapping.py)."""
    if command == "end_episode" and current_phase in ("recording", "resetting"):
        logger.info("🎮 End episode pressed on the gamepad (phase: %s)", current_phase)
        handle_exit_early()
    elif command == "rerecord_episode" and current_phase == "recording":
        logger.info("🎮 Re-record episode pressed on the gamepad")
        handle_rerecord_episode()


def handle_rerecord_episode() -> dict[str, Any]:
    """Handle rerecord episode request - replaces left arrow key"""
    if not recording_active or recording_events is None:
        return {"success": False, "message": "No recording session is active"}
    recording_events["rerecord_episode"] = True
    recording_events["exit_early"] = True
    logger.info("Re-record episode triggered")
    return {
        "success": True,
        "message": "Re-record episode requested successfully",
        "events_state": dict(recording_events),
    }


def handle_recording_status() -> dict[str, Any]:
    """Handle recording status request"""
    # If recording is not active and phase is completed or error, indicate session has ended
    session_ended = not recording_active and current_phase in ["completed", "error"]

    # Log when session has ended to help debug frontend polling.
    # logger.info() only (no print()) here: a raw print() of this line's emoji
    # crashes with UnicodeEncodeError on a Windows console using the legacy
    # cp1252 codepage (colorama's console wrapper doesn't re-encode to UTF-8),
    # which took the whole request down with a 500 instead of just logging.
    if session_ended:
        if current_phase == "error":
            logger.info(
                "📡 RECORDING STATUS REQUEST: Session failed with error - frontend should stop polling"
            )
        else:
            logger.info("📡 RECORDING STATUS REQUEST: Session has ended - frontend should stop polling")

    status = {
        "recording_active": recording_active,
        "current_phase": current_phase,  # "preparing", "recording", "resetting", "completed"
        "session_ended": session_ended,  # New field to indicate session completion
        "available_controls": {
            "stop_recording": recording_active,  # ESC key replacement
            # Right arrow key replacement; nothing to finish once all
            # episodes are recorded and the dataset is being saved.
            "exit_early": recording_active and current_phase in ("recording", "resetting", "preparing"),
            "rerecord_episode": recording_active
            and current_phase == "recording",  # Only during recording phase
        },
        "message": "Recording session failed with error - check logs"
        if current_phase == "error"
        else (
            "Recording session has ended - stop polling"
            if session_ended
            else "Recording status retrieved successfully"
        ),
    }

    # Always echo the stamped dataset id whenever a config exists, so the frontend
    # can read the actual on-disk repo_id (post stamp) for upload navigation.
    if recording_config:
        status["dataset_repo_id"] = recording_config.dataset_repo_id

    # Always there, so a page can tell that this LeLab knows episode_tasks, and
    # also after the session ended, as the page counts what it recorded.
    with episode_lock:
        status["task_slot"] = pending_task_slots[0] if pending_task_slots else None
        status["saved_task_slots"] = list(kept_task_slots)

    if recording_active and isinstance(current_teleop, GamepadSO101Teleop):
        events = current_teleop.get_teleop_events()
        name = None
        if events["gamepad_connected"] and current_teleop._joystick is not None:
            try:
                name = current_teleop._joystick.get_name()
            except Exception:
                name = None
        status["gamepad"] = {
            "connected": events["gamepad_connected"],
            "name": name,
            "running": events["running"],
        }

    # Carry the failure reason and how much of the session survived it, so the
    # frontend can offer a partial dataset for upload and only send the user
    # home when nothing was saved.
    if current_phase == "error" and last_recording_info:
        status["error"] = last_recording_info.get("error", "Unknown error")
        status["saved_episodes"] = last_recording_info.get("saved_episodes", 0)

    # Add episode information if recording is active
    if recording_active and recording_config:
        status["current_episode"] = current_episode
        status["total_episodes"] = recording_config.num_episodes
        status["saved_episodes"] = saved_episodes  # Track completed (kept) episodes
        status["deleted_episodes"] = len(deleted_episode_indices)
        # Drives whether the frontend shows a countdown/progress bar or just
        # an elapsed-time readout. Deliberately not inferred from
        # phase_time_limit_s's magnitude (which is UNLIMITED_TIME_S, an
        # internal workaround, when this is False) -- see create_record_config().
        status["timed_sessions"] = recording_config.timed_sessions
        # Names of the cameras the user configured for this session. The frontend
        # renders a live /camera-feed/{name} preview for exactly these — nothing
        # else — so only configured cameras are ever shown.
        status["cameras"] = list(recording_config.cameras.keys())

        # Add session start time if available
        if recording_start_time:
            status["session_start_time"] = recording_start_time
            status["session_elapsed_seconds"] = int(time.time() - recording_start_time)

        # Add phase timing information
        if phase_start_time:
            status["phase_start_time"] = phase_start_time
            status["phase_elapsed_seconds"] = int(time.time() - phase_start_time)

            # Add phase time limits
            if current_phase == "recording":
                status["phase_time_limit_s"] = recording_config.episode_time_s
            elif current_phase == "resetting":
                status["phase_time_limit_s"] = recording_config.reset_time_s
    elif session_end_elapsed_seconds is not None:
        status["session_elapsed_seconds"] = session_end_elapsed_seconds

    return status


def camera_feed_frames(cam_key: str, fps: float = 15.0):
    """Yield multipart-MJPEG chunks of one recording camera's latest frames.

    Reads via the camera's non-blocking `read_latest()` peek, so it shares the
    record loop's lock-protected frame buffer with zero device contention (never
    `async_read()`, which would consume the new-frame event and could disturb
    record timing). Streams only while a session is live and the named camera
    exists; ends cleanly otherwise so the browser <img> stops. Capped well below
    the record fps so it stays a passive observer.
    """
    import cv2

    interval = 1.0 / fps
    # The session sets `current_robot` only after the robot connects (which is
    # preceded by a ~2s camera-release wait), so give it a moment to appear.
    deadline = time.time() + 15.0
    while recording_active and current_robot is None and time.time() < deadline:
        time.sleep(0.1)

    while recording_active:
        # Snapshot the module global once per iteration. The recording teardown
        # clears current_robot before it disconnects the cameras, so reading it
        # a single time avoids dereferencing a robot that went away between the
        # check and the access.
        robot = current_robot
        if robot is None:
            break
        cam = robot.cameras.get(cam_key)
        if cam is None:
            # Unknown/removed camera — nothing to stream.
            break
        try:
            # read_latest() returns an RGB frame (OpenCVCamera default color
            # mode); may raise if the camera hasn't produced a fresh frame yet.
            frame = cam.read_latest()
        except (TimeoutError, RuntimeError):
            time.sleep(interval)
            continue
        except Exception as e:
            logger.warning("camera-feed %s: unexpected read error: %s", cam_key, e)
            break

        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr)
        if not ok:
            time.sleep(interval)
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        time.sleep(interval)


def _dataset_tasks(meta) -> list[str]:
    """The task texts recorded in a dataset. This lerobot keeps them in
    meta.tasks (a table indexed by the task text); there is no
    meta.single_task, so reading that always gave "Unknown task", and the AI
    run then got that as its instruction instead of the real task."""
    tasks = getattr(meta, "tasks", None)
    try:
        if hasattr(tasks, "index"):
            return [str(task) for task in tasks.index]
        if isinstance(tasks, dict):
            return [str(task) for task in tasks.values()]
    except Exception:
        pass
    return []


def _dataset_task(meta) -> str:
    tasks = _dataset_tasks(meta)
    return tasks[0] if tasks else getattr(meta, "single_task", None) or "Unknown task"


def handle_get_dataset_info(request: DatasetInfoRequest) -> dict[str, Any]:
    """Return dataset metadata — from the most recent session if it matches,
    otherwise by loading the local LeRobot cache copy."""
    if last_recording_info and last_recording_info.get("dataset_repo_id") == request.dataset_repo_id:
        return last_recording_info

    try:
        from lerobot.datasets import LeRobotDataset

        repair_local_dataset(request.dataset_repo_id)

        dataset = LeRobotDataset(request.dataset_repo_id)
        return {
            "success": True,
            "dataset_repo_id": request.dataset_repo_id,
            "num_episodes": dataset.num_episodes,
            "single_task": _dataset_task(dataset.meta),
            "tasks": _dataset_tasks(dataset.meta),
            "fps": dataset.fps,
            "features": list(dataset.features.keys()),
            "total_frames": dataset.num_frames,
            "robot_type": getattr(dataset.meta, "robot_type", "Unknown robot"),
        }
    except DatasetRepairError as e:
        logger.warning(f"Could not repair local dataset {request.dataset_repo_id}: {e}")
        return {"success": False, "message": str(e)}

    except Exception as e:
        logger.warning(f"Could not load local dataset {request.dataset_repo_id}: {e}")
        return {
            "success": False,
            "message": f"Dataset {request.dataset_repo_id} not found locally",
        }


def handle_list_local_datasets() -> dict[str, Any]:
    """List datasets saved on local disk, for the "Continue a paused dataset"
    picker. Any local dataset is a valid resume target -- lerobot's own
    LeRobotDataset.resume() has no notion of "incomplete", it just appends
    more episodes to whatever's already there -- so this is deliberately not
    filtered down to some guessed-at "unfinished" subset.
    """
    try:
        return {"success": True, "datasets": list_local_datasets()}
    except Exception as e:
        logger.error(f"Failed to list local datasets: {e}")
        return {"success": False, "message": str(e), "datasets": []}


def handle_delete_dataset(request: DatasetInfoRequest) -> dict[str, Any]:
    """Remove a recorded dataset's directory from local disk."""
    global last_recording_info
    from pathlib import Path

    repo_id = request.dataset_repo_id
    root = Path(HF_LEROBOT_HOME).resolve()
    target = (root / repo_id).resolve()

    # Reject path traversal: target must stay strictly inside HF_LEROBOT_HOME.
    if target == root or root not in target.parents:
        return {"success": False, "message": "Invalid dataset path"}

    if not target.exists():
        return {"success": False, "message": f"Dataset not found on disk: {repo_id}"}

    try:
        shutil.rmtree(target)
    except Exception as e:
        logger.error(f"Failed to delete dataset {repo_id}: {e}")
        return {"success": False, "message": f"Failed to delete dataset: {e}"}

    if last_recording_info and last_recording_info.get("dataset_repo_id") == repo_id:
        last_recording_info = None

    logger.info(f"Deleted dataset directory {target}")
    return {"success": True, "message": f"Deleted {repo_id}"}


def handle_upload_dataset(request: UploadRequest) -> dict[str, Any]:
    """Handle dataset upload to HuggingFace Hub"""
    try:
        # Import LeRobotDataset to load and upload the dataset
        from lerobot.datasets import LeRobotDataset

        repair_local_dataset(request.dataset_repo_id)

        logger.info(f"Loading dataset {request.dataset_repo_id} for upload")

        # Load the dataset from local storage
        dataset = LeRobotDataset(request.dataset_repo_id)

        logger.info(f"Dataset loaded with {dataset.num_episodes} episodes")
        tags = with_lelab_tag(request.tags)
        logger.info(f"Uploading to HuggingFace Hub with tags: {tags}, private: {request.private}")

        # Upload dataset to HuggingFace Hub
        dataset.push_to_hub(tags=tags, private=request.private)

        logger.info(f"Dataset {request.dataset_repo_id} uploaded successfully to HuggingFace Hub")

        return {
            "success": True,
            "message": f"Dataset {request.dataset_repo_id} uploaded successfully to HuggingFace Hub",
            "dataset_url": f"https://huggingface.co/datasets/{request.dataset_repo_id}",
            "num_episodes": dataset.num_episodes,
        }

    except DatasetRepairError as e:
        logger.error(f"Cannot upload {request.dataset_repo_id}: {e}")
        return {"success": False, "message": str(e)}

    except Exception as e:
        logger.error(f"Error uploading dataset {request.dataset_repo_id}: {e}")
        logger.error(f"Full traceback: {traceback.format_exc()}")

        err_text = str(e).lower()
        looks_like_auth = any(
            m in err_text
            for m in ("401", "you must be authenticated", "authentication required", "huggingfacehub_token")
        )
        if looks_like_auth:
            return {
                "success": False,
                "message": "You're not logged into the Hugging Face Hub. Run `hf auth login` in your terminal, then retry.",
                "docs_url": "https://huggingface.co/docs/huggingface_hub/en/quick-start#authentication",
            }
        return {"success": False, "message": f"Failed to upload dataset: {str(e)}"}


def _apply_deleted_episodes(dataset, deleted: list[int]):
    """Remove the episodes deleted during the session from the finalized
    dataset on disk, renumbering the rest. lerobot's delete_episodes writes an
    edited copy; it replaces the original in place. Returns the edited
    dataset, or None when every episode was deleted (the dataset is removed)."""
    from pathlib import Path

    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.dataset_tools import delete_episodes

    root = Path(dataset.root)
    repo_id = dataset.repo_id
    total = dataset.meta.total_episodes
    deleted = [index for index in deleted if 0 <= index < total]
    if not deleted:
        return dataset
    if len(deleted) >= total:
        logger.info("🗑️ Every episode was deleted -- removing dataset %s", repo_id)
        shutil.rmtree(root, ignore_errors=True)
        return None

    logger.info("🗑️ Removing %d deleted episode(s) from %s: %s", len(deleted), repo_id, deleted)
    source = LeRobotDataset(repo_id, root=root)
    edited_root = root.parent / f"{root.name}__edited"
    old_root = root.parent / f"{root.name}__before_delete"
    for leftover in (edited_root, old_root):
        shutil.rmtree(leftover, ignore_errors=True)
    delete_episodes(source, episode_indices=deleted, output_dir=edited_root, repo_id=repo_id)
    del source
    root.rename(old_root)
    edited_root.rename(root)
    shutil.rmtree(old_root, ignore_errors=True)
    edited = LeRobotDataset(repo_id, root=root)
    logger.info("✅ Dataset now has %d episodes", edited.num_episodes)
    return edited


def record_with_web_events(cfg: RecordConfig, web_events: dict) -> LeRobotDataset:
    """
    Implement recording with phase tracking - exactly mirrors original record() function behavior
    """
    import time

    from lerobot.common.control_utils import (
        sanity_check_dataset_name,
        sanity_check_dataset_robot_compatibility,
    )
    from lerobot.datasets import LeRobotDataset
    from lerobot.processor import make_default_processors
    from lerobot.robots import make_robot_from_config
    from lerobot.scripts.lerobot_record import record_loop
    from lerobot.teleoperators import make_teleoperator_from_config
    from lerobot.utils.feature_utils import hw_to_dataset_features
    from lerobot.utils.utils import log_say

    global current_phase, phase_start_time, current_episode, saved_episodes, current_robot, current_teleop
    global cameras_released

    robot = make_robot_from_config(cfg.robot)
    if isinstance(cfg.teleop, GamepadSO101TeleopConfig):
        teleop = GamepadSO101Teleop(cfg.teleop)
    else:
        teleop = make_teleoperator_from_config(cfg.teleop) if cfg.teleop is not None else None
    gamepad_mode = isinstance(teleop, GamepadSO101Teleop)

    teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()

    action_features = hw_to_dataset_features(robot.action_features, "action", cfg.dataset.video)
    obs_features = hw_to_dataset_features(robot.observation_features, "observation", cfg.dataset.video)
    dataset_features = {**action_features, **obs_features}

    if cfg.resume:
        num_cameras = len(robot.cameras) if hasattr(robot, "cameras") else 0
        dataset = LeRobotDataset.resume(
            cfg.dataset.repo_id,
            root=cfg.dataset.root,
            batch_encoding_size=cfg.dataset.video_encoding_batch_size,
            rgb_encoder=cfg.dataset.rgb_encoder,
            depth_encoder=cfg.dataset.depth_encoder,
            streaming_encoding=cfg.dataset.streaming_encoding,
            encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
            encoder_threads=cfg.dataset.encoder_threads,
            image_writer_processes=cfg.dataset.num_image_writer_processes if num_cameras > 0 else 0,
            image_writer_threads=cfg.dataset.num_image_writer_threads_per_camera * num_cameras
            if num_cameras > 0
            else 0,
        )
        sanity_check_dataset_robot_compatibility(dataset, robot, cfg.dataset.fps, dataset_features)
    else:
        sanity_check_dataset_name(cfg.dataset.repo_id, None)
        dataset = LeRobotDataset.create(
            cfg.dataset.repo_id,
            cfg.dataset.fps,
            root=cfg.dataset.root,
            robot_type=robot.name,
            features=dataset_features,
            use_videos=cfg.dataset.video,
            image_writer_processes=cfg.dataset.num_image_writer_processes,
            image_writer_threads=cfg.dataset.num_image_writer_threads_per_camera * len(robot.cameras),
            batch_encoding_size=cfg.dataset.video_encoding_batch_size,
            rgb_encoder=cfg.dataset.rgb_encoder,
            depth_encoder=cfg.dataset.depth_encoder,
            streaming_encoding=cfg.dataset.streaming_encoding,
            encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
            encoder_threads=cfg.dataset.encoder_threads,
        )

    # Bring the devices up in the same order as teleoperation: buses, then
    # calibration, then cameras and motor configuration.
    #
    # `robot.connect()` can't be used here. It prompts on stdin when the motors
    # disagree with the calibration file (EOFError under the server), and it
    # ends with configure(), which leaves torque enabled — writing the
    # calibration registers afterwards corrupts the bus a few seconds into the
    # recording loop.
    # Start with episode 1 - but track it properly
    current_episode = 1
    saved_episodes = 0  # Track how many episodes we've actually saved

    # Setup runs inside the same try as the recording loop: a failure partway
    # through it still leaves buses and cameras open, and the teardown below is
    # what frees them for the next attempt (see issue #50).
    try:
        try:
            logger.info("🔧 ROBOT CONNECTION: Attempting to connect robot...")
            cameras_released = False
            check_plugged_in_device(robot.bus, "arm", logger)
            connect_bus_with_fault_recovery(robot.bus, logger)
            # One glitched read would otherwise end the whole recording.
            make_bus_io_resilient(robot.bus, logger)
            logger.info("✅ ROBOT CONNECTION: Robot bus connected successfully")
        except Exception as e:
            logger.error(f"❌ ROBOT CONNECTION: Failed to connect robot: {e}")
            raise

        if gamepad_mode:
            try:
                logger.info("🔧 TELEOP CONNECTION: Attempting to connect gamepad...")
                teleop.connect()
                # End / re-record episode from the controller (when mapped in
                # the K12 lessons' Reconfigure): same as the page's buttons.
                teleop.set_command_handler(_gamepad_recording_command)
                logger.info("✅ TELEOP CONNECTION: Gamepad connected successfully")
            except Exception as e:
                logger.error(f"❌ TELEOP CONNECTION: Failed to connect gamepad: {e}")
                raise
        elif teleop is not None:
            try:
                logger.info("🔧 TELEOP CONNECTION: Attempting to connect teleoperator...")
                teleop.bus.connect()
                logger.info("✅ TELEOP CONNECTION: Teleoperator bus connected successfully")
            except Exception as e:
                logger.error(f"❌ TELEOP CONNECTION: Failed to connect teleoperator: {e}")
                raise

        # Torque is still disabled at this point, which is what writing the
        # calibration registers requires.
        logger.info("Writing calibration to motors...")
        robot.bus.write_calibration(robot.calibration)
        if teleop is not None and not gamepad_mode:
            teleop.bus.write_calibration(teleop.calibration)
        sync_goal_to_present(robot.bus, logger)

        try:
            logger.info("🔧 CAMERA CONNECTION: Connecting cameras...")
            for cam in robot.cameras.values():
                cam.connect()
            logger.info("✅ CAMERA CONNECTION: Cameras connected successfully")
        except Exception as e:
            logger.error(f"❌ CAMERA CONNECTION: Failed to connect cameras: {e}")
            logger.error("💡 Make sure frontend camera streams are released before recording")
            raise

        logger.info("Configuring motors...")
        robot.configure()
        if teleop is not None:
            teleop.configure()
        if gamepad_mode:
            # The gamepad has no position of its own; seed its target from
            # wherever the follower currently is so the first tick doesn't jump it.
            teleop.seed(robot)
        logger.info("✅ Devices ready")

        # Expose the connected robot so /camera-feed can stream its cameras'
        # latest frames during the session (cleared in the finally below). Set
        # only after the cameras are connected so the feed never peeks a
        # half-open device.
        current_robot = robot
        # Exposed so /recording-status can surface gamepad connectivity the
        # same way /teleoperation-status does.
        current_teleop = teleop

        while saved_episodes < cfg.dataset.num_episodes:
            # RECORDING PHASE - with dataset (matches original record.py exactly)
            current_phase = "recording"
            phase_start_time = time.time()
            logger.info(f"Starting recording phase for episode {current_episode}")
            logger.info(f"Events state at start of recording phase: {web_events}")
            logger.info(
                f"🎬 Starting recording phase for episode {current_episode}/{cfg.dataset.num_episodes}"
            )

            log_say(f"Recording episode {current_episode}", cfg.play_sounds)

            # Add a tracking flag that won't be reset by record_loop
            web_events["_exit_early_triggered"] = False
            logger.info(f"Recording phase - calling record_loop with events: {web_events}")

            record_loop(
                robot=robot,
                events=web_events,
                fps=cfg.dataset.fps,
                teleop_action_processor=teleop_action_processor,
                robot_action_processor=robot_action_processor,
                robot_observation_processor=robot_observation_processor,
                teleop=teleop,
                dataset=dataset,
                control_time_s=cfg.dataset.episode_time_s,
                single_task=next_episode_task(cfg.dataset.single_task),
                display_data=cfg.display_data,
            )

            logger.info(f"Recording phase completed - events state: {web_events}")

            # Stop pressed DURING an episode: keep what was recorded (that's
            # what "Stop Recording" means to someone mid-episode) and end the
            # session. Without this, the branch below read the stop as a
            # timeout -> "re-record": the episode was discarded and a reset
            # phase started that, in untimed sessions, never ends (it doesn't
            # watch stop_recording) -- the session hung, holding the arm and
            # cameras.
            if web_events.get("stop_recording"):
                if dataset.has_pending_frames():
                    logger.info(f"🛑 Stop pressed mid-episode -- saving episode {current_episode}")
                    dataset.save_episode()
                    keep_episode(dataset.meta.total_episodes - 1)
                else:
                    logger.info("🛑 Stop pressed before any frames were recorded -- nothing to save")
                    dataset.clear_episode_buffer()
                break

            # Episode ended by "Finish Episode" (exit_early) or by its timer
            # running out -- both keep it, like the lerobot CLI. Timing out
            # used to count as "re-record", which threw away every episode of
            # a timed session that wasn't ended by hand.
            if web_events.get("_exit_early_triggered", False):
                logger.info("🟡 RECORDING PHASE INTERRUPTED BY EXIT_EARLY - proceeding to save episode")
                web_events["_exit_early_triggered"] = False
            elif not web_events["rerecord_episode"]:
                logger.info("⏰ Episode time limit reached - saving episode")

            # Handle rerecord logic first (before saving)
            if web_events["rerecord_episode"]:
                log_say("Re-record episode", cfg.play_sounds)
                logger.info(
                    f"Re-recording episode {current_episode} (episode number stays the same)"
                )
                web_events["rerecord_episode"] = False
                web_events["exit_early"] = False
                dataset.clear_episode_buffer()

                # Go through reset phase before re-recording (don't increment episode counters)
                # RESET PHASE - without dataset (matches original record.py exactly)
                current_phase = "resetting"
                phase_start_time = time.time()
                logger.info(f"Starting reset phase for re-record of episode {current_episode}")
                logger.info(f"Events state at start of reset phase: {web_events}")

                log_say("Reset the environment", cfg.play_sounds)

                # Reset exit_early flag at the start of each phase
                web_events["exit_early"] = False
                logger.info(f"Reset phase - calling record_loop with events: {web_events}")

                record_loop(
                    robot=robot,
                    events=web_events,
                    fps=cfg.dataset.fps,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                    teleop=teleop,
                    # NOTE: NO dataset parameter here - matches LeRobot CLI exactly
                    # This means NO recording happens during reset phase
                    control_time_s=cfg.dataset.reset_time_s,
                    single_task=cfg.dataset.single_task,
                    display_data=cfg.display_data,
                )

                logger.info(f"Reset phase completed - events state: {web_events}")

                # Check if reset was interrupted by exit_early
                if web_events["exit_early"]:
                    logger.info("🟡 RESET PHASE INTERRUPTED BY EXIT_EARLY during re-record")
                    web_events["exit_early"] = False

                # Check if stop recording was requested during re-record reset phase
                if web_events["stop_recording"]:
                    logger.info("🛑 STOP RECORDING requested during re-record reset phase - ending session")
                    break

                # Don't increment current_episode or saved_episodes - we're re-recording the same episode
                continue

            # Save episode immediately after recording phase (matches expected flow)
            logger.info(f"💾 Saving episode {current_episode}...")
            dataset.save_episode()
            logger.info(f"✅ Episode {current_episode} saved successfully")

            # Increment episode counters after successful save
            keep_episode(dataset.meta.total_episodes - 1)

            # Check if we should stop recording
            if web_events["stop_recording"]:
                logger.info("🛑 Recording manually stopped by user")
                break

            # Check if we've completed all episodes
            if saved_episodes >= cfg.dataset.num_episodes:
                break

            # Execute reset phase to prepare for next episode
            # Skip reset for the last episode that was just saved
            if saved_episodes < cfg.dataset.num_episodes:
                # RESET PHASE - without dataset (matches original record.py exactly)
                current_phase = "resetting"
                phase_start_time = time.time()
                logger.info(f"Starting reset phase for next episode {current_episode}")
                logger.info(f"Events state at start of reset phase: {web_events}")

                log_say("Reset the environment", cfg.play_sounds)

                # Reset exit_early flag at the start of each phase
                web_events["exit_early"] = False
                logger.info(f"Reset phase - calling record_loop with events: {web_events}")

                record_loop(
                    robot=robot,
                    events=web_events,
                    fps=cfg.dataset.fps,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                    teleop=teleop,
                    # NOTE: NO dataset parameter here - matches LeRobot CLI exactly
                    # This means NO recording happens during reset phase
                    control_time_s=cfg.dataset.reset_time_s,
                    single_task=cfg.dataset.single_task,
                    display_data=cfg.display_data,
                )

                logger.info(f"Reset phase completed - events state: {web_events}")

                # Check if reset was interrupted by exit_early
                if web_events["exit_early"]:
                    logger.info("🟡 RESET PHASE INTERRUPTED BY EXIT_EARLY - proceeding to next episode")
                    web_events["exit_early"] = False

                # Check if stop recording was requested during reset phase
                if web_events["stop_recording"]:
                    logger.info("🛑 STOP RECORDING requested during reset phase - ending session")
                    break

        # All episodes recorded. The dataset still has to be finished (and
        # maybe uploaded) before the session really ends, which can take a
        # while: report "saving" so the app doesn't look stuck on the last
        # episode. "completed" is set once everything is done.
        current_phase = "saving"
        phase_start_time = None
        logger.info("🏁 Recording session completed - all episodes finished, saving the dataset")
        log_say("Stop recording", cfg.play_sounds, blocking=True)

    finally:
        # Stop the camera-feed endpoint from reading before tearing the cameras
        # down, so it can't peek a half-disconnected device.
        current_robot = None
        current_teleop = None
        try:
            # Writes the parquet footers for meta/episodes/. Without it the
            # dataset is invalid on disk, so reopening it (upload,
            # /dataset-info) misses meta/episodes and falls back to downloading
            # from the Hub — which 404s for a dataset that was never pushed.
            dataset.finalize()
        finally:
            # safe_disconnect_device force-releases the serial port / cameras if
            # a normal disconnect fails, so a flaky teardown can't leave the
            # device busy and block the next recording session (see issue #50).
            # Nested so a failed finalize can't strand the hardware.
            safe_disconnect_device(robot, logger, context="recording cleanup")
            cameras_released = True
            if teleop:
                safe_disconnect_device(teleop, logger, context="recording cleanup")

    if deleted_episode_indices:
        current_phase = "saving"
        dataset = _apply_deleted_episodes(dataset, sorted(deleted_episode_indices))

    if cfg.dataset.push_to_hub:
        if dataset is not None and dataset.num_episodes > 0:
            current_phase = "uploading"
            dataset.push_to_hub(tags=cfg.dataset.tags, private=cfg.dataset.private)
        else:
            logger.warning("No episodes saved — skipping push to hub")

    log_say("Exiting", cfg.play_sounds)
    return dataset
