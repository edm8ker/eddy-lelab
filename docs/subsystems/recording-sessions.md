---
title: Recording sessions
type: subsystem
created: 2026-12-28
updated: 2026-12-28
sources:
  - code: leLab-main/lelab/record.py
  - code: leLab-main/lelab/browser_recording.py
  - code: leLab-main/tests/test_record.py
  - code: leLab-main/tests/test_browser_recording.py
verified_at: cdf7283
---

# Recording sessions

LeLab records a dataset in one of two ways, depending on where the arm is plugged in.

- **Local:** the arm and cameras are on the computer running LeLab. `POST /start-recording`
  starts one session that drives the arm, and the page follows it by polling
  `GET /recording-status`. Code: `leLab-main/lelab/record.py`.
- **Browser:** the arm is on the student's computer and the browser sends every frame over
  `/ws/browser-recording`. This is what a hosted server uses. Code:
  `leLab-main/lelab/browser_recording.py`. The message list is in the docstring at
  `leLab-main/lelab/browser_recording.py:388`.

Local state is a set of module globals, so there is one session at a time. Each browser
connection has its own `BrowserRecording`, so several can run at once.

## One instruction per episode

A session normally gives every episode the same task. Challenge 7 in eddy-fe records four
commands in one session, so each episode can have its own.

- **Local:** `episode_tasks` in the start request holds one instruction per episode, in
  order. The session works through their positions, called slots
  (`leLab-main/lelab/record.py:140`). A re-recorded episode keeps its slot. A deleted
  episode's slot goes to the back of the queue, so each instruction is still recorded as
  often as asked (`leLab-main/lelab/record.py:521`).
- **Browser:** the page keeps the order itself and sends `set_task` before an episode
  (`leLab-main/lelab/browser_recording.py:261`).

Slots are positions, not texts, because the page also has to know which side each cube is
on, and two episodes can share the same text.

> ⚠️ `task_slot` and `saved_task_slots` must stay in every `/recording-status` reply, also
> when no session runs. eddy-fe checks for `task_slot` to tell whether this LeLab knows
> `episode_tasks`; without the key it refuses to record Challenge 7.

> ⚠️ Once a local session completes, `/recording-status` no longer has `saved_episodes`. It is
> only sent while recording or after an error. `saved_task_slots` is still there. A page that
> needs the final count can't rely on `saved_episodes`.

> ⚠️ `set_task` is refused, and the session ends, if a frame of the next episode has already
> arrived. A browser that sends one late frame after `save_episode` triggers this. eddy-fe
> drops such frames in `datasetRecorder.js`.

> ⚠️ An unknown message on `/ws/browser-recording` ends the session. Deploy LeLab before an
> eddy-fe version that sends a new message type.

## Ending a session

Deleting an episode only marks it. lerobot can edit a dataset only once it is finalized, so
the files change when the session ends (`leLab-main/lelab/record.py:878`). If every episode
was deleted, the dataset is removed.

In browser mode, `finish` saves the remaining frames as a last episode, then uploads the
dataset as private. An upload error is reported in the `finished` message and the recording
stays on the server. Closing the socket without `finish` keeps the saved episodes, drops the
unfinished one and uploads nothing.

> ⚠️ Keep `streaming_encoding=False` in browser mode. The streaming encoder drops a frame when
> its queue is full, and frames can arrive in bursts after a slow network. A dropped frame
> puts the video out of step with the joints.

> ⚠️ Episode numbers in requests count from 1 and only cover kept episodes. Dataset indices
> count from 0 and include deleted ones until the session ends. `kept_episode_indices` maps
> one to the other.

## Tests

From `leLab-main`: `pytest tests/test_record.py tests/test_browser_recording.py`. They don't
use an arm or cameras.
