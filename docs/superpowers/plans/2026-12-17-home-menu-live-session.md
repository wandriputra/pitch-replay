# Home menu & semi-live session Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A pygame home menu that opens videos/clips, calibrates, extracts, views and shows stats without the CLI, plus a macOS semi-live session that records the screen in chunks and processes them in the background.

**Architecture:** New package `src/pitch_replay/app/`. Pure logic modules (library, session, recorder command building, job queue, aggregation, calibration helpers) are tested without a display. `ui.py` holds widgets; `home.py` runs one pygame loop that hands the display to the existing `run_viewer` / `_run_calibrate` and re-creates its window when they return. Recording is a bundled-FFmpeg subprocess (avfoundation + segment muxer); extraction runs one chunk at a time in a `python -m pitch_replay.app.worker` subprocess.

**Tech Stack:** Python 3.11+, pygame-ce, imageio-ffmpeg's FFmpeg, existing pitch_replay extract pipeline, pytest.

**Spec:** `docs/superpowers/specs/2026-12-17-home-menu-live-session-design.md`

## Global Constraints

- No new Python dependency; never a GPL/AGPL Python import.
- Existing CLI subcommands keep their behaviour; `pitch-replay` with no subcommand and `pitch-replay home` open the menu.
- Recording is macOS only (`sys.platform == "darwin"`); elsewhere the live button is disabled with a message.
- Recording output is constant 25 fps, no audio, default chunk length 300 s.
- Extract dependencies stay optional: without them the menu still lists and views clips, and extract/calibrate/live buttons show `uv pip install -e ".[dev,extract]"`.
- Session layout: `build/live/<YYYY-MM-DD_HHMM>/session.json`, `chunk_NNN.mp4`, `chunk_NNN/calibration.json`, `chunk_NNN/tracking/`, `chunk_NNN/stats.json`. Opened videos: `build/videos/<video stem>/calibration.json`, `tracking/`, `stats.json`. Video list folder: `videos/` at the repo root (added to `.gitignore`).
- `session.json` is written atomically (temp file + `os.replace`).
- Combined stats are team-level only; a chunk whose teams cannot be aligned by kit colour is excluded and marked.
- The menu loop never blocks on extraction, recording or stats work.

## Review Focus

- FFmpeg fails to start (Screen Recording permission denied, no screen device): the menu shows a readable message naming System Settings › Privacy & Security › Screen Recording, and does not crash — test in Task 4.
- App closed or crashed mid-session, then "Resume": completed chunks are found from disk, a half-written last chunk not in the segment list is ignored, interrupted extracts are re-queued — test in Task 3.
- Calibration closed half-done: chunk stays `needs_calibration` with the reason from `CalibrationError` — test in Task 6.
- Worker subprocess crashes or prints a traceback: chunk becomes `failed` with the last stderr line, queue moves on — test in Task 5.
- Dropped file that is not a readable video: message, no crash — test in Task 2.

---

### Task 1: Entry point and package skeleton

**Files:**
- Create: `src/pitch_replay/app/__init__.py` (empty docstring)
- Modify: `src/pitch_replay/cli.py` (`_parser`, `main`)
- Modify: `.gitignore` (add `videos/`)
- Test: `tests/app/test_entry.py`

**Interfaces:**
- Produces: `cli.main([])` and `cli.main(["home"])` call `pitch_replay.app.home.run_home(root: Path = Path.cwd())`.

- [ ] **Step 1: Failing test** — monkeypatch `pitch_replay.app.home.run_home` with a recorder; assert `main([]) == 0` and `main(["home"]) == 0` each call it once with `Path.cwd()`; assert `main(["stats", ...])` still behaves as before (existing tests cover it).
- [ ] **Step 2: Run** `uv run --no-editable --extra extract pytest tests/app/test_entry.py -q` → FAIL.
- [ ] **Step 3: Implement** — subparsers `required=False`; add `home` subparser; in `main`, `if args.command in (None, "home")`: lazy-import `run_home` and call it. Create `app/home.py` with a stub `run_home(root)` raising `NotImplementedError` (replaced in Task 8).
- [ ] **Step 4: Run** the test and the full suite → PASS.
- [ ] **Step 5: Commit** `feat(app): home entry point`.

### Task 2: Library — videos, clips, workspaces

**Files:**
- Create: `src/pitch_replay/app/library.py`
- Test: `tests/app/test_library.py`

**Interfaces:**
- Produces:
  - `VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".m4v", ".avi")`
  - `find_videos(folder: Path) -> list[Path]` (sorted, suffix filter, case-insensitive; missing folder → `[]`)
  - `find_clips(build: Path) -> list[Path]` (folders containing `match.json`, recursive, excluding any path containing `.cache` or `.staging`, sorted by mtime newest first)
  - `video_workspace(root: Path, video: Path) -> Path` = `root/"build"/"videos"/video.stem`
  - `check_video(path: Path) -> str | None` — `None` if readable, else a message; uses `VideoReader` when extract deps exist, otherwise only suffix/existence.
  - `extract_available() -> bool` (wraps `pitch_replay.extract.require_extract`, catching its error).

- [ ] **Step 1: Failing tests** — `test_find_videos_filters_and_sorts` (`a.MP4`, `b.mov`, `notes.txt` → `[a.MP4, b.mov]`); `test_find_clips_skips_cache` (`x/match.json`, `x/.cache/y/match.json` → `[x]`); `test_video_workspace`; `test_check_video_rejects_text_file` (a `.mp4` file containing text → message string).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** the functions above.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(app): video and clip library`.

### Task 3: Live session model and persistence

**Files:**
- Create: `src/pitch_replay/app/session.py`
- Test: `tests/app/test_session.py`

**Interfaces:**
- Produces:
  - `class ChunkState(str, Enum)`: `RECORDING="recording"`, `NEEDS_CALIBRATION="needs_calibration"`, `QUEUED="queued"`, `EXTRACTING="extracting"`, `READY="ready"`, `FAILED="failed"`, `SKIPPED="skipped"` (sticky: `refresh` never changes it; `unskip` returns it to derivation).
  - `@dataclass Chunk`: `index: int`, `state: ChunkState`, `progress: float = 0.0`, `message: str | None = None`; properties need the session dir, so paths come from the session.
  - `@dataclass LiveSession`: `folder: Path`, `crop: tuple[int, int, int, int]` (x, y, w, h in screen pixels), `screen: int`, `chunk_s: float = 300.0`, `fps: float = 25.0`, `every_s: float = 6.0` (keyframe interval for live calibration), `chunks: list[Chunk]`.
    - `video(i) -> Path` = `folder/f"chunk_{i:03d}.mp4"`; `chunk_dir(i)`, `calibration(i)`, `tracking(i)`, `stats(i)` paths per Global Constraints.
    - `save() -> None` (atomic JSON; states stored as strings), `@classmethod load(folder) -> LiveSession`, `@classmethod create(root: Path, crop, screen, chunk_s=300.0, now: datetime | None = None) -> LiveSession` (folder `root/build/live/<%Y-%m-%d_%H%M>`, suffix `_2`, `_3` if taken).
    - `completed_indices() -> list[int]` — reads FFmpeg's `folder/"segments.csv"` (one `chunk_NNN.mp4,...` per finished segment); unknown/missing → `[]`.
    - `refresh(calibration_ready: Callable[[Path, Path], tuple[bool, str | None]]) -> None` — reconciles `chunks` with disk: a finished segment gets a `Chunk` if missing; for each non-`EXTRACTING` chunk derive state: `tracking/match.json` and `stats.json` exist → `READY`; else calibration ready → `QUEUED` (unless `FAILED` and unchanged); else `NEEDS_CALIBRATION` with the reason. Chunks listed only as recording stay `RECORDING`.
  - `list_sessions(root: Path) -> list[Path]` (folders under `build/live` with `session.json`, newest first).

- [ ] **Step 1: Failing tests** — `test_create_and_reload_roundtrip`; `test_save_is_atomic` (monkeypatch `os.replace` to raise → old `session.json` unchanged); `test_completed_indices_from_segment_list` (csv with two lines → `[0, 1]`; a third `chunk_002.mp4` on disk but not in csv is not completed); `test_refresh_derives_states` (fake ready function; folders for READY / calibration-ready / not-ready chunks → `READY`, `QUEUED`, `NEEDS_CALIBRATION` with message); `test_refresh_requeues_interrupted_extract` (loaded session with `EXTRACTING`, no tracking → `QUEUED` after `load` + `refresh`); `test_create_avoids_existing_folder`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** `load` maps a persisted `EXTRACTING` to `QUEUED` (no worker survives a restart).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(app): live session model`.

### Task 4: Screen recorder

**Files:**
- Create: `src/pitch_replay/app/recorder.py`
- Test: `tests/app/test_recorder.py`

**Interfaces:**
- Produces:
  - `ffmpeg_exe() -> str` (`imageio_ffmpeg.get_ffmpeg_exe()`).
  - `parse_screens(stderr: str) -> list[int]` — indices from lines `[N] Capture screen M`.
  - `list_screens(exe: str | None = None) -> list[int]` — runs `-f avfoundation -list_devices true -i ""` (non-zero exit is expected), parses stderr.
  - `has_encoder(name: str, exe=None) -> bool` (parse `-encoders`).
  - `record_command(exe, screen: int, crop, fps: float, chunk_s: float, folder: Path, encoder: str) -> list[str]` — exact args:
    `[exe, "-hide_banner", "-loglevel", "error", "-f", "avfoundation", "-capture_cursor", "0", "-framerate", "30", "-i", f"{screen}:none", "-vf", f"crop={w}:{h}:{x}:{y},scale=trunc(iw/2)*2:trunc(ih/2)*2,fps={fps:g}", "-c:v", encoder, *enc_opts, "-pix_fmt", "yuv420p", "-force_key_frames", f"expr:gte(t,n_forced*{chunk_s:g})", "-f", "segment", "-segment_time", f"{chunk_s:g}", "-reset_timestamps", "1", "-segment_list", str(folder/"segments.csv"), "-segment_list_type", "csv", "-segment_list_flags", "+live", str(folder/"chunk_%03d.mp4")]`
    with `enc_opts = ["-b:v", "8M"]` for `h264_videotoolbox`, `["-preset", "veryfast", "-crf", "20"]` for `libx264`.
  - `screenshot_command(exe, screen: int, out: Path) -> list[str]` — one frame to PNG.
  - `grab_screen(screen: int, out: Path, exe=None, timeout=15.0) -> Path` — runs it; raises `RecorderError(permission_hint)` on failure or empty output.
  - `class RecorderError(RuntimeError)`; `PERMISSION_HINT` text: "Screen recording failed. Allow the terminal (or Python) in System Settings › Privacy & Security › Screen Recording, then restart it."
  - `class Recorder`: `__init__(session: LiveSession, exe=None, popen=subprocess.Popen)`, `start() -> None` (stdin PIPE, stderr to `folder/"ffmpeg.log"`; after 1.5 s, if the process already exited, raise `RecorderError` with the log tail + hint), `running: bool`, `elapsed_s: float`, `stop(timeout=10) -> None` (write `b"q"`, wait, kill on timeout).
- Retina note: crop is in captured-frame pixels; Task 8 converts the drag rectangle from the screenshot's pixel size, which equals capture size, so no extra scale factor is needed.

- [ ] **Step 1: Failing tests** — `test_parse_screens` (the device listing captured in brainstorming: `[2] Capture screen 0` → `[2]`); `test_record_command_videotoolbox` asserts the exact list for crop `(10, 20, 1280, 720)`, screen 2, fps 25, chunk 300; `test_record_command_libx264_options`; `test_recorder_start_reports_early_exit` (fake popen whose `poll()` returns 1, log containing "not authorized" → `RecorderError` whose message contains "Screen Recording"); `test_recorder_stop_sends_q` (fake process records stdin writes → `b"q"`).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** Encoder choice: `h264_videotoolbox` if `has_encoder`, else `libx264`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Manual check (macOS):** `uv run --no-editable python -c` script: create a session in the scratchpad with `chunk_s=5`, crop a 640×360 region, record 12 s, stop; expect `segments.csv` with 2 lines, three mp4 files, each readable by `VideoReader` at 25 fps. If permission is denied, record that outcome.
- [ ] **Step 6: Commit** `feat(app): avfoundation screen recorder`.

### Task 5: Background job queue and worker

**Files:**
- Create: `src/pitch_replay/app/jobs.py`, `src/pitch_replay/app/worker.py`
- Test: `tests/app/test_jobs.py`, `tests/app/test_worker.py`

**Interfaces:**
- Consumes: `cli.main(["extract", ...])`, `aggregate.chunk_stats` (Task 7; worker imports lazily).
- Produces:
  - `worker.main(argv) -> int`: `python -m pitch_replay.app.worker VIDEO CALIBRATION OUT_DIR STATS_JSON` → runs `cli.main(["extract", VIDEO, "-o", OUT_DIR, "--calibration", CALIBRATION])`, non-zero → return it; then loads the clip, writes `aggregate.chunk_stats(clip)` atomically to `STATS_JSON`, prints `stats: 1/1`.
  - `parse_progress(line: str) -> tuple[str, int, int] | None` for `stage: i/n`.
  - `@dataclass Job`: `key: str`, `argv: list[str]`, `on_progress: Callable[[str, int, int], None]`, `on_done: Callable[[int, str | None], None]` (exit code, last stderr line).
  - `class JobQueue`: `__init__(popen=subprocess.Popen)`, `submit(job)`, `busy_key: str | None`, `stage: str | None` (current stage name), `pending_keys() -> list[str]`, `wait_idle(timeout) -> bool` (tests), `close()` (terminate running process, stop thread). A daemon thread runs jobs FIFO one at a time and calls callbacks from that thread, so the queue advances while the menu loop is blocked inside the viewer or calibration window; callers guard shared state with a lock.
  - `worker_argv(video, calibration, out_dir, stats_json) -> list[str]` = `[sys.executable, "-m", "pitch_replay.app.worker", ...]`.
- Progress shown in the UI is the current stage name plus elapsed seconds (the pipeline prints only `stage: 0/n` at start and `stage (Xs): n/n` at end; `parse_progress` must accept both).

- [ ] **Step 1: Failing tests** — `test_parse_progress` (`"detect: 0/12"` → `("detect", 0, 12)`; `"detect (3.2s): 12/12"` → `("detect", 12, 12)`; `"hello"` → `None`); `test_queue_runs_jobs_in_order` (fake popen writing `detect: 1/2` lines; poll until done; progress callbacks and `on_done(0, None)` in submit order, second job starts only after first); `test_queue_failed_job_reports_last_stderr_line` (`on_done(1, "CalibrationError: ...")`, next job still runs); `test_worker_writes_stats_after_extract` (monkeypatch `cli.main` to write a synthetic clip with `save_clip(synthetic_clip(), out)` and return 0 → stats json exists with `possession_frames`).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** Use real subprocess in one test with `[sys.executable, "-c", "print('detect: 1/1')"]` to prove the pipe reader works.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(app): background extract queue`.

### Task 6: Calibration helpers

**Files:**
- Create: `src/pitch_replay/app/calib.py`
- Test: `tests/app/test_calib.py`

**Interfaces:**
- Produces:
  - `calibration_ready(calibration: Path, video: Path) -> tuple[bool, str | None]` — missing file → `(False, "not calibrated")`; else `KeyframeFlowMapper(load_calibration(path))` and an fps check against the video (`VideoReader`); `CalibrationError`/`ValueError` → `(False, str(exc))`.
  - `seed_from_previous(video: Path, out: Path, previous: Path, every_s: float = 4.0) -> bool` — only when `out` does not exist and `previous` exists: build `CalibrationSession(info, every_s)`, copy the last keyframe's confirmed points of `previous` into keyframe 0 with `confirmed=[]`, save via `save_calibration`. Returns whether it seeded.
  - `open_calibration(video: Path, out: Path, every_s: float = 4.0) -> None` — `VideoReader(video)` + `_run_calibrate(reader, out, every_s)`.

- [ ] **Step 1: Failing tests** — `test_ready_false_when_missing`; `test_ready_reports_unconfirmed_keyframe` (calibration with one keyframe, points but `confirmed=[]` → `False`, message mentions "keyframe"); `test_ready_true_for_valid_calibration` (four-plus confirmed points from an existing test fixture's synthetic broadcast — reuse `tests/extract/synthetic_broadcast.py`); `test_seed_copies_last_points_unconfirmed` (seeded file: keyframe 0 has the previous last keyframe's points, `confirmed == []`, and as many keyframes as a fresh `CalibrationSession` would create); `test_seed_skips_existing`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(app): calibration readiness and seeding`.

### Task 7: Chunk stats and combined aggregation

**Files:**
- Create: `src/pitch_replay/app/aggregate.py`
- Test: `tests/app/test_aggregate.py`

**Interfaces:**
- Consumes: `stats.summary`, `stats.possession`, `stats.sprints`, `colours` helpers for hex→CIELAB (use the existing conversion in `colours.py` if present, else `skimage`-free formula).
- Produces:
  - `chunk_stats(clip: Clip) -> dict` with keys: `colours: {"home": hex, "away": hex}`, `possession_frames: {"home": int, "away": int}`, `passes: {"home": int, "away": int}`, `teams: {role: summary teams[role]}` (means and frame counts as in `summary()`), `sprints: {role: int}` (sum over tracks of that role), `frames: int`.
  - `is_fallback(chunk: dict) -> bool` — colours equal `DEFAULT_TEAM_COLOURS` (case-insensitive).
  - `align(reference: dict, chunk: dict, min_margin: float = 10.0) -> bool | None` — CIELAB ΔE of same vs swapped pairing; `False` = same order, `True` = swapped, `None` when `|cost_same − cost_swapped| < min_margin`.
  - `combine(chunks: list[tuple[int, dict]]) -> dict` — `(chunk index, chunk_stats)` pairs; the reference is the first non-fallback chunk; fallback-coloured chunks go to `excluded`; returns `{"included": [i...], "excluded": [i...], "possession_share": {...}, "passes": {...}, "teams": {role: {mean_width_m, mean_length_m, mean_area_m2, mean_line_height_m, mean_space_share}}, "sprints": {...}}` with each mean weighted by its own frame count (`frames_measured` for width/length/area, `line_frames`, `space_frames`); `None` when total weight is 0.

- [ ] **Step 1: Failing tests** — `test_chunk_stats_on_synthetic_clip` (keys present, possession frames sum ≤ frames); `test_align_detects_swap` (reference home red/away blue; chunk home blue/away red → `True`); `test_align_ambiguous_returns_none` (both near grey); `test_combine_weights_by_frames` (two hand-built chunk dicts: widths 40 over 100 frames and 50 over 300 → 47.5); `test_combine_skips_fallback_reference` (first chunk fallback-coloured → reference is the second, first in `excluded`); `test_combine_swaps_and_excludes` (swapped chunk's home possession counted as away; ambiguous chunk listed in `excluded`).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(app): team-level stats aggregation`.

### Task 8: UI widgets and home app

**Files:**
- Create: `src/pitch_replay/app/ui.py`, replace stub `src/pitch_replay/app/home.py`
- Modify: `src/pitch_replay/viewer.py` (`run_viewer(..., display: int = 0)` passed to `set_mode`), `src/pitch_replay/extract/calibrate_ui.py` (`_run_calibrate(..., display: int = 0)`), `src/pitch_replay/app/calib.py` (`open_calibration(..., display=0)`)
- Test: `tests/app/test_home_smoke.py`

**Interfaces:**
- Consumes: everything above; `run_viewer`, `load_clip`, `RenderOptions`.
- Produces:
  - `ui.Button(rect, label, enabled=True)` with `hit(pos) -> bool`, `draw(surface, font)`; `ui.draw_text(surface, font, text, pos, colour)`; palette constants matching the renderer's dark pitch style.
  - `home.App(root: Path, popen=subprocess.Popen)` with `screen_name: str` in `{"home", "video", "live", "region", "stats", "message"}`, `handle(event) -> None`, `update() -> None` (polls jobs, refreshes session every 1 s), `draw(surface) -> None`, and `pending_action: Callable[[], None] | None` — viewer/calibrate are run by the loop *outside* event handling: loop calls `pygame.display.quit()`, runs the action, then re-inits display, font and window.
  - `home.run_home(root: Path, max_frames: int | None = None) -> None`.
- Screens (per spec): Home (Open video list from `root/videos` + drop area, saved clips from `find_clips(root/"build")`, Start live session, Resume session list); Video (Calibrate, Extract with progress, View, Stats); Live (REC timer, Stop, chunk rows with state and per-state buttons, combined summary line with excluded count); Region (screenshot scaled to window, drag rectangle, Enter to confirm, Esc cancels; crop scaled back to screenshot pixels and rounded to even sizes); Stats (single clip: possession, passes, team means; live: `combine()`); Message (text + OK).
- Displays: with ≥2 pygame displays, Region first asks which screen to record (one button per `list_screens()` entry, labelled "Screen M"); the app window, viewer and calibration then open on the first pygame display index ≠ M. With one display, Region shows the warning "Only one screen: app windows over the selected area will be recorded."
- Live rows: `needs_calibration` → [Calibrate] [Skip]; `skipped` → [Unskip]; `ready` → [View] [Stats]; `failed` → message + [Retry]. Live calibration uses `session.every_s`.
- Live flow: Start → `list_screens()` → `grab_screen` → Region → `LiveSession.create` → `Recorder.start` → Live. On each `update`, `session.refresh(calibration_ready)`; new `NEEDS_CALIBRATION` chunk with a previous chunk → `seed_from_previous`; each `QUEUED` chunk not yet submitted → `JobQueue.submit`. Stop → `Recorder.stop()` then one refresh. Quitting the app while recording asks to stop first (Message screen) and stops the recorder on exit. Resume opens a saved session in Live without recording (no Stop button).
- Calibration window: on return, `refresh` immediately so the row updates.

- [ ] **Step 1: Failing test** — with `SDL_VIDEODRIVER=dummy`, `run_home(tmp_path, max_frames=3)` returns; `App` unit checks: drop event (`pygame.DROPFILE` with a text file named `.mp4`) → `screen_name == "message"`; drop of a synthetic video written with `cv2.VideoWriter` → `screen_name == "video"`; clicking a saved clip's View sets `pending_action`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `ui.py` and `home.py`.
- [ ] **Step 4: Run** the smoke test and the full suite → PASS.
- [ ] **Step 5: Commit** `feat(app): pygame home menu and live session screens`.

### Task 9: End-to-end check and docs

**Files:**
- Modify: `README.md` (new "Home menu" section: how to open, live session steps, Screen Recording permission, latency expectation, limits)
- Create: `docs/home.md` only if the README section exceeds ~40 lines.

- [ ] **Step 1: Full suite** `SDL_VIDEODRIVER=dummy uv run --no-editable --extra extract pytest -q` → all pass.
- [ ] **Step 2: Real run** — `uv run --no-editable --extra extract pitch-replay` opens the menu; open `build/demo` in the viewer and return; record a short live session with `chunk_s` lowered via a debug env var `PITCH_REPLAY_CHUNK_S` (read in `LiveSession.create` default) of 20 s, stop, confirm chunks appear with `needs_calibration`. Report what could and could not be verified without a human at the keyboard.
- [ ] **Step 3: ruff format** the new files (`uvx ruff format src/pitch_replay/app tests/app`).
- [ ] **Step 4: Commit** `docs: home menu and live session`.
