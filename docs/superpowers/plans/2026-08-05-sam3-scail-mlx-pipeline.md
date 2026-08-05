# SAM3 to SCAIL-MLX Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local UI and CLI that create one- or two-role SAM3 correspondence masks, validate them, and run the existing SCAIL-MLX generator.

**Architecture:** A small FastAPI orchestration package runs under the SCAIL virtual environment while SAM3 runs in its own subprocess and virtual environment. Projects persist inputs, normalized annotations, masks, previews, validation, logs, and outputs so jobs are reproducible and independently retryable.

**Tech Stack:** Python 3.12, FastAPI, Uvicorn, standard-library `unittest`, NumPy, Pillow, OpenCV in the SAM3 worker, FFmpeg/FFprobe, vanilla HTML/CSS/JavaScript, SAM3, and MLX SCAIL-2.

## Global Constraints

- Do not modify `/Users/kashyap/AI/sam3` or `/Users/kashyap/AI/scail-2-mlx`.
- Default SAM3 Python is `/Users/kashyap/AI/sam3/.venv/bin/python`.
- Default SCAIL Python is `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python`.
- Default SCAIL weights are `/Users/kashyap/AI/scail-2-mlx/weights/mlx`.
- Default tokenizer is `/Users/kashyap/AI/scail-2-mlx/weights/umt5-tokenizer`.
- Mask colors are black background; white for single-role; red and green for two-role.
- Target width and height must be positive multiples of 32.
- Torch/SAM3 and MLX generation must not load in the server process.
- GPU-heavy jobs run one at a time.
- All subprocess commands use argument arrays, never shell interpolation.
- Server tests must not load SAM3 or SCAIL weights.

## File Map

- `pyproject.toml`: package metadata and console entry point.
- `scail_pipeline/config.py`: configurable external paths and data root.
- `scail_pipeline/models.py`: project, annotation, artifact, validation, and job data structures.
- `scail_pipeline/store.py`: safe project creation, loading, updates, uploads, and invalidation.
- `scail_pipeline/media.py`: FFprobe parsing, frame extraction, mask encoding, and previews.
- `scail_pipeline/masks.py`: exact palette composition and role statistics.
- `scail_pipeline/validation.py`: blocking errors and quality warnings.
- `scail_pipeline/sam.py`: SAM request construction and worker-result handling.
- `scail_pipeline/scail.py`: SCAIL command construction and output probing.
- `scail_pipeline/jobs.py`: sequential subprocess queue, JSON progress, cancellation, and logs.
- `scail_pipeline/api.py`: FastAPI routes and artifact serving.
- `scail_pipeline/cli.py`: CLI commands using the same services.
- `scail_pipeline/workers/sam3_worker.py`: SAM3-only inference process.
- `scail_pipeline/workers/scail_worker.py`: SCAIL-only generation process.
- `scail_pipeline/static/index.html`: functional step-based UI.
- `scail_pipeline/static/app.js`: uploads, annotations, jobs, previews, and generation controls.
- `scail_pipeline/static/style.css`: readable local UI styling.
- `tests/`: unit and synthetic-media integration tests.
- `README.md`: setup and usage.

---

### Task 1: Package, configuration, and project state

**Files:**
- Create: `pyproject.toml`
- Create: `scail_pipeline/__init__.py`
- Create: `scail_pipeline/config.py`
- Create: `scail_pipeline/models.py`
- Create: `scail_pipeline/store.py`
- Create: `tests/test_store.py`

**Interfaces:**
- Produces: `Settings.from_env() -> Settings`
- Produces: `ProjectStore.create(name, mode) -> Project`
- Produces: `ProjectStore.get(project_id) -> Project`
- Produces: `ProjectStore.update(project_id, patch) -> Project`
- Produces: `ProjectStore.ingest_file(project_id, kind, source) -> Project`
- Produces: JSON-safe `Project`, `Annotation`, `JobRecord`, and `ValidationIssue` dataclasses.

- [ ] **Step 1: Write failing project-store tests**

```python
def test_replacing_video_invalidates_only_video_dependencies(self):
    project = self.store.create("BJJ", "two")
    project.artifacts = {"reference_mask": "keep.png", "video_mask": "old.mp4", "output": "old-out.mp4"}
    self.store.save(project)
    updated = self.store.ingest_file(project.id, "video", self.video_b)
    self.assertEqual(updated.artifacts["reference_mask"], "keep.png")
    self.assertNotIn("video_mask", updated.artifacts)
    self.assertNotIn("output", updated.artifacts)

def test_annotation_coordinates_must_be_normalized(self):
    with self.assertRaisesRegex(ValueError, "normalized"):
        Annotation(role="a", frame_index=0, points=[[1.2, 0.5]], labels=[1])
```

- [ ] **Step 2: Run tests and confirm missing-module failure**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_store -v`
Expected: FAIL because `scail_pipeline.store` does not exist.

- [ ] **Step 3: Implement dataclasses, atomic JSON storage, safe IDs, file copying, and dependency invalidation**

Use `dataclasses.asdict`, `json`, `tempfile.NamedTemporaryFile`, and `os.replace`. Accept modes only from `{"single", "two"}`. Resolve every project path beneath `Settings.data_root`; reject traversal and symlink escapes. Reference replacement clears `reference_mask`, `validation`, and `output`. Video replacement clears annotations with `frame_index`, role tracks, `video_mask`, previews, validation, and output.

- [ ] **Step 4: Run store tests**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_store -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml scail_pipeline/__init__.py scail_pipeline/config.py scail_pipeline/models.py scail_pipeline/store.py tests/test_store.py
git commit -m "feat: add pipeline project store"
```

### Task 2: Media probing and frame tools

**Files:**
- Create: `scail_pipeline/media.py`
- Create: `tests/test_media.py`

**Interfaces:**
- Consumes: `Settings.ffmpeg`, `Settings.ffprobe`.
- Produces: `probe_video(path) -> VideoInfo`.
- Produces: `extract_frame(video, frame_index, destination) -> Path`.
- Produces: `encode_mask_video(frames_dir, fps, destination) -> Path`.
- Produces: `create_preview(video, mask_video, destination) -> Path`.

- [ ] **Step 1: Write failing fraction and synthetic-video tests**

```python
def test_parse_rate_handles_fraction_and_zero(self):
    self.assertAlmostEqual(parse_rate("30000/1001"), 29.97002997)
    self.assertEqual(parse_rate("0/0"), 0.0)

def test_encode_mask_video_preserves_frame_geometry(self):
    make_three_palette_pngs(self.frames, width=64, height=32)
    encode_mask_video(self.frames, 12.0, self.output)
    info = probe_video(self.output)
    self.assertEqual((info.width, info.height, info.frame_count), (64, 32, 3))
```

- [ ] **Step 2: Run tests and confirm failure**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_media -v`
Expected: FAIL because media functions are absent.

- [ ] **Step 3: Implement subprocess-safe FFprobe, frame extraction, encoding, and preview commands**

FFprobe requests JSON stream and format data. Apply rotation metadata to display dimensions. Encode masks with `libx264 -crf 0 -preset veryfast -pix_fmt yuv444p`; name inputs `%06d.png`. Build browser previews with scaled original, palette mask, and overlay panels using `hstack`, H.264, and `yuv420p`.

- [ ] **Step 4: Run media tests**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_media -v`
Expected: PASS with local FFmpeg and FFprobe.

- [ ] **Step 5: Commit**

```bash
git add scail_pipeline/media.py tests/test_media.py
git commit -m "feat: add media inspection and encoding"
```

### Task 3: Palette composition and mask validation

**Files:**
- Create: `scail_pipeline/masks.py`
- Create: `scail_pipeline/validation.py`
- Create: `tests/test_masks.py`
- Create: `tests/test_validation.py`

**Interfaces:**
- Produces: `compose_roles(role_masks, role_scores, mode) -> np.ndarray`.
- Produces: `mask_statistics(mask_rgb, mode) -> dict`.
- Produces: `validate_project(project, settings) -> ValidationReport`.

- [ ] **Step 1: Write failing palette and overlap tests**

```python
def test_two_role_palette_and_score_wins_overlap(self):
    a = np.array([[1, 1], [0, 0]], dtype=bool)
    b = np.array([[0, 1], [0, 1]], dtype=bool)
    rgb = compose_roles({"a": a, "b": b}, {"a": 0.7, "b": 0.9}, "two")
    np.testing.assert_array_equal(rgb[0, 0], [255, 0, 0])
    np.testing.assert_array_equal(rgb[0, 1], [0, 255, 0])

def test_non_multiple_of_32_blocks_generation(self):
    report = validate_dimensions(833, 480)
    self.assertTrue(any(issue.code == "target_not_multiple_32" and issue.blocking for issue in report.issues))
```

- [ ] **Step 2: Run tests and confirm failure**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_masks tests.test_validation -v`
Expected: FAIL because composition and validation modules are absent.

- [ ] **Step 3: Implement exact RGB labels, deterministic overlap, statistics, and validation severities**

Use frame-level SAM object confidence for overlap; ties favor role A. Check decoded pixels using the same threshold as SCAIL: a channel is on when it is at least 225. Blocking checks cover missing files, unreadable media, dimensions, FPS tolerance of `0.001`, frame count, empty required roles, palette thresholds, and target multiples. Warning checks cover missing per-frame roles, area jumps over 60%, overlap over 15% of the smaller role, centroid jumps over 25% of the frame diagonal, boundary contact, and coverage below 0.5%.

- [ ] **Step 4: Run mask and validation tests**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_masks tests.test_validation -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scail_pipeline/masks.py scail_pipeline/validation.py tests/test_masks.py tests/test_validation.py
git commit -m "feat: compose and validate SCAIL masks"
```

### Task 4: SAM3 worker protocol and inference

**Files:**
- Create: `scail_pipeline/sam.py`
- Create: `scail_pipeline/workers/__init__.py`
- Create: `scail_pipeline/workers/sam3_worker.py`
- Create: `tests/test_sam.py`
- Create: `tests/fixtures/fake_sam_worker.py`

**Interfaces:**
- Produces: `build_sam_request(project, role, target) -> dict` where target is `reference` or `video`.
- Worker consumes one JSON request path through `--request` and emits JSON events with `type`, `progress`, and `message`.
- Worker writes `<role>/masks/%06d.png`, `<role>/scores.json`, and `result.json`.

- [ ] **Step 1: Write failing prompt-order and request tests**

```python
def test_annotations_replay_by_frame_then_creation_order(self):
    ordered = order_annotations([
        annotation(frame=20, order=2),
        annotation(frame=0, order=3),
        annotation(frame=0, order=1),
    ])
    self.assertEqual([(a.frame_index, a.order) for a in ordered], [(0, 1), (0, 3), (20, 2)])

def test_worker_result_requires_every_expected_frame(self):
    with self.assertRaisesRegex(ValueError, "missing mask frames"):
        verify_sam_result(result_with_frames([0, 2]), expected_frames=3)
```

- [ ] **Step 2: Run tests and confirm failure**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_sam -v`
Expected: FAIL because SAM request helpers are absent.

- [ ] **Step 3: Implement request building and fake-worker contract first**

Requests contain absolute resource path, role, ordered normalized prompts, frame count, output directory, and SAM repository path. Validate worker output before registering artifacts. The fake worker creates deterministic binary PNGs and frame scores without importing Torch.

- [ ] **Step 4: Implement real SAM3 worker using `build_sam3_video_predictor()`**

Start sessions directly on the reference image or MP4. Submit initial text or normalized XYWH box prompt, select the returned object whose mask has greatest box intersection or contains most positive clicks, retain its `out_obj_id`, and submit normalized point corrections with that object ID. Propagate video prompts in both directions. Extract the selected mask from `out_obj_ids` and `out_binary_masks`, write a black/white role PNG for every frame, forward-fill only when SAM omits a frame, and save `out_probs` as the frame-level role score. Always close the session in `finally` and emit an error event plus nonzero exit on failure.

- [ ] **Step 5: Run SAM protocol tests without model loading**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_sam -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add scail_pipeline/sam.py scail_pipeline/workers tests/test_sam.py tests/fixtures/fake_sam_worker.py
git commit -m "feat: add isolated SAM3 mask worker"
```

### Task 5: SCAIL command and isolated worker

**Files:**
- Create: `scail_pipeline/scail.py`
- Create: `scail_pipeline/workers/scail_worker.py`
- Create: `tests/test_scail.py`
- Create: `tests/fixtures/fake_scail_generate.py`

**Interfaces:**
- Produces: `build_scail_command(project, settings) -> list[str]`.
- Produces: `verify_generated_video(path) -> VideoInfo`.
- Worker consumes `--request <json>` and emits line-oriented JSON progress.

- [ ] **Step 1: Write failing exact-command tests**

```python
def test_build_command_contains_four_conditioning_inputs(self):
    command = build_scail_command(self.project, self.settings)
    self.assertEqual(command[0], self.settings.scail_python)
    self.assertEqual(value_after(command, "--image"), self.project.reference_path)
    self.assertEqual(value_after(command, "--mask-image"), self.project.artifacts["reference_mask"])
    self.assertEqual(value_after(command, "--pose"), self.project.video_path)
    self.assertEqual(value_after(command, "--mask-video"), self.project.artifacts["video_mask"])
```

- [ ] **Step 2: Run tests and confirm failure**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_scail -v`
Expected: FAIL because command construction is absent.

- [ ] **Step 3: Implement preflight, exact argument list, log parsing, and final probing**

Require a passing structural validation report. Include all selected sampling fields and paths. The worker launches `scripts/generate.py` with `cwd` set to the SCAIL repository, converts log lines containing sampling steps into progress events, passes all other lines as log events, and accepts success only when the process exits zero and FFprobe sees at least one video frame.

- [ ] **Step 4: Run SCAIL tests against fake generator**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_scail -v`
Expected: PASS without importing MLX.

- [ ] **Step 5: Commit**

```bash
git add scail_pipeline/scail.py scail_pipeline/workers/scail_worker.py tests/test_scail.py tests/fixtures/fake_scail_generate.py
git commit -m "feat: add isolated SCAIL generation worker"
```

### Task 6: Sequential job manager

**Files:**
- Create: `scail_pipeline/jobs.py`
- Create: `tests/test_jobs.py`

**Interfaces:**
- Produces: `JobManager.submit(project_id, kind, command, expected_artifact) -> JobRecord`.
- Produces: `JobManager.cancel(job_id) -> JobRecord`.
- Produces: `JobManager.events(job_id, after) -> list[dict]`.

- [ ] **Step 1: Write failing transition and cancellation tests**

```python
def test_jobs_run_one_at_a_time(self):
    first = self.manager.submit("p", "sam", slow_fake_command(), None)
    second = self.manager.submit("p", "scail", fast_fake_command(), None)
    wait_until(lambda: self.manager.get(first.id).status == "running")
    self.assertEqual(self.manager.get(second.id).status, "queued")

def test_cancel_running_job_records_cancelled(self):
    job = self.manager.submit("p", "sam", slow_fake_command(), None)
    wait_until(lambda: self.manager.get(job.id).status == "running")
    self.assertEqual(self.manager.cancel(job.id).status, "cancelled")
```

- [ ] **Step 2: Run tests and confirm failure**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_jobs -v`
Expected: FAIL because `JobManager` is absent.

- [ ] **Step 3: Implement one worker thread, process groups, NDJSON capture, logs, and atomic state**

Use `queue.Queue`, one daemon worker thread, `subprocess.Popen(start_new_session=True)`, and a per-job event log. Cancel queued jobs without starting them. Cancel running jobs with SIGTERM to the created process group, wait five seconds, then SIGKILL only that same process group. Verify the declared artifact before marking a job succeeded.

- [ ] **Step 4: Run job tests**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_jobs -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scail_pipeline/jobs.py tests/test_jobs.py
git commit -m "feat: add sequential pipeline job manager"
```

### Task 7: FastAPI routes

**Files:**
- Create: `scail_pipeline/api.py`
- Create: `tests/test_api.py`

**Interfaces:**
- Consumes: `ProjectStore`, `JobManager`, media, SAM, mask, validation, and SCAIL services.
- Produces: `create_app(settings=None) -> FastAPI`.

- [ ] **Step 1: Write failing route tests**

```python
def test_create_upload_annotate_and_dry_run(self):
    project = self.client.post("/api/projects", json={"name": "BJJ", "mode": "single"}).json()
    with open(self.reference, "rb") as image, open(self.video, "rb") as video:
        self.assertEqual(self.client.post(f"/api/projects/{project['id']}/reference", files={"file": image}).status_code, 200)
        self.assertEqual(self.client.post(f"/api/projects/{project['id']}/video", files={"file": video}).status_code, 200)
    response = self.client.post(f"/api/projects/{project['id']}/annotations", json=self.annotation)
    self.assertEqual(response.status_code, 200)
```

- [ ] **Step 2: Run tests and confirm failure**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_api -v`
Expected: FAIL because the application factory is absent.

- [ ] **Step 3: Implement project, upload, frame, annotation, tracking, compose, validate, preview, job, command, and generation routes**

Uploads stream to a temporary file under the project and are atomically renamed. Artifact routes resolve only registered project artifacts. Return HTTP 409 for invalid state transitions, 422 for malformed annotations/settings, and structured `{code, message, details}` errors. Polling route `/api/jobs/{id}/events?after=N` returns ordered events and next cursor.

- [ ] **Step 4: Run API tests with fake workers**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_api -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scail_pipeline/api.py tests/test_api.py
git commit -m "feat: expose pipeline API"
```

### Task 8: Functional browser UI

**Files:**
- Create: `scail_pipeline/static/index.html`
- Create: `scail_pipeline/static/app.js`
- Create: `scail_pipeline/static/style.css`
- Create: `tests/test_static.py`

**Interfaces:**
- Consumes: REST endpoints from Task 7.
- Produces: upload, annotation, tracking, validation, preview, and generation workflow in a browser.

- [ ] **Step 1: Write failing static contract test**

```python
def test_ui_has_required_workflow_controls(self):
    html = Path("scail_pipeline/static/index.html").read_text()
    for control in ["reference-upload", "video-upload", "role-select", "annotation-canvas", "track-button", "validate-button", "generate-button"]:
        self.assertIn(f'id="{control}"', html)
```

- [ ] **Step 2: Run test and confirm failure**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_static -v`
Expected: FAIL because static assets are absent.

- [ ] **Step 3: Implement compact step-based UI and canvas annotation**

Provide project mode, uploads, reference/video tabs, frame number, role, box/positive/negative tools, undo and clear, optional text prompt, track/retrack, job cancel, mask preview, validation issues, warning acknowledgement, prompt, resolution presets plus custom dimensions, solver, steps, frames, seed, exact-command view, and output link. Convert pointer positions from canvas pixels to normalized coordinates. Poll job events once per second and stop polling at a terminal state.

- [ ] **Step 4: Run static and API tests**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_static tests.test_api -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scail_pipeline/static tests/test_static.py
git commit -m "feat: add local mask and generation UI"
```

### Task 9: CLI and end-to-end synthetic pipeline

**Files:**
- Create: `scail_pipeline/cli.py`
- Create: `scail_pipeline/__main__.py`
- Create: `tests/test_cli.py`
- Create: `tests/test_pipeline_integration.py`

**Interfaces:**
- Produces: `python -m scail_pipeline serve|create|inspect|frame|annotate|track|compose|validate|preview|command|generate|run`.
- Produces: `--json` machine output and `--dry-run` command-only behavior.

- [ ] **Step 1: Write failing CLI and synthetic end-to-end tests**

```python
def test_command_dry_run_is_json_and_does_not_launch_model(self):
    completed = run_cli("command", self.project_id, "--dry-run", "--json")
    payload = json.loads(completed.stdout)
    self.assertEqual(payload["status"], "ready")
    self.assertIn("--mask-video", payload["command"])

def test_synthetic_masks_encode_validate_and_preview(self):
    result = run_fake_pipeline(self.project)
    self.assertFalse(result.validation.blocking)
    self.assertTrue(result.mask_video.exists())
    self.assertTrue(result.preview.exists())
```

- [ ] **Step 2: Run tests and confirm failure**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_cli tests.test_pipeline_integration -v`
Expected: FAIL because CLI entry points are absent.

- [ ] **Step 3: Implement CLI parsing and service calls**

Use `argparse` subcommands. `serve` starts Uvicorn. Annotation accepts explicit normalized JSON. `track` accepts `--role` and `--target`. `run` requires complete saved annotations, runs reference and video masks for required roles, composes, validates, previews, and generates unless `--dry-run` is present.

- [ ] **Step 4: Run full automated test suite**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest discover -s tests -v`
Expected: PASS without loading large model weights.

- [ ] **Step 5: Commit**

```bash
git add scail_pipeline/cli.py scail_pipeline/__main__.py tests/test_cli.py tests/test_pipeline_integration.py
git commit -m "feat: add pipeline CLI and integration flow"
```

### Task 10: Documentation and real-runtime verification

**Files:**
- Create: `README.md`
- Create: `.gitignore`
- Modify: `pyproject.toml`

**Interfaces:**
- Documents exact start, UI, CLI, mask correction, output resolution, and troubleshooting commands.

- [ ] **Step 1: Add packaging smoke test**

```python
def test_module_help(self):
    completed = subprocess.run([SCAIL_PYTHON, "-m", "scail_pipeline", "--help"], text=True, capture_output=True)
    self.assertEqual(completed.returncode, 0, completed.stderr)
    self.assertIn("serve", completed.stdout)
```

- [ ] **Step 2: Write README and ignore generated project data**

Document this start command:

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m scail_pipeline serve --host 127.0.0.1 --port 8000
```

Document both role modes, correction controls, validation meanings, SCAIL defaults, custom multiple-of-32 resolutions, dry run, project directory structure, and how to inspect SAM3 or SCAIL logs.

- [ ] **Step 3: Run all automated tests and compile checks**

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest discover -s tests -v`
Expected: PASS.

Run: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m compileall -q scail_pipeline tests`
Expected: exit 0.

- [ ] **Step 4: Run real-runtime preflight and a bounded SAM3 smoke test**

Run the CLI dry-run against the configured paths and confirm FFmpeg, FFprobe, SAM3 Python, SCAIL Python, weights, and tokenizer are present. With a user-provided short clip and reference, run one single-role reference segmentation plus a bounded video propagation and inspect the PNG count and preview. Do not claim real SCAIL generation passed unless a generated output was actually probed.

- [ ] **Step 5: Final review and commit**

```bash
git add README.md .gitignore pyproject.toml tests
git commit -m "docs: add pipeline usage and verification"
```

Run: `git status --short`
Expected: empty output.
