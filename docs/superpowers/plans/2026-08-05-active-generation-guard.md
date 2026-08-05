# Active Generation Guard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prevent duplicate SCAIL jobs, preserve immutable settings per job, and let the UI reconnect to or explicitly replace an active generation.

**Architecture:** Add filtered active-job lookup and caller-supplied IDs to `JobManager`. Serialize generation admission in the API, store each SCAIL request under its job ID, and return an `active_generation` conflict with the active job and settings. Handle that conflict in the existing browser UI with a settings summary and a native confirmation dialog.

**Tech Stack:** Python 3.12, FastAPI, dataclasses, `unittest`, vanilla JavaScript.

## Global Constraints

- The server is authoritative for duplicate prevention.
- Overwrite affects only non-terminal SCAIL jobs for the same project.
- SAM3 jobs and jobs belonging to other projects remain untouched.
- Every SCAIL job uses an immutable request JSON file containing its job ID.
- Choosing No reconnects to the active job; choosing Yes cancels it and submits exactly one replacement.
- Preserve the existing single-worker job queue and process-group cancellation behavior.

---

### Task 1: Active job lookup and reserved job IDs

**Files:**
- Modify: `scail_pipeline/jobs.py:34-74`
- Test: `tests/test_jobs.py`

**Interfaces:**
- Produces: `JobManager.active(project_id: str, kind: str) -> list[JobRecord]`, ordered with running jobs first and queued jobs by creation time.
- Produces: `JobManager.submit(..., job_id: str | None = None) -> JobRecord`; omitted IDs retain the existing generated-ID behavior.
- Consumes: existing `TERMINAL_STATES`, `JobRecord`, and manager lock.

- [ ] **Step 1: Write failing active-filter test**

Add a long-running first job so later jobs remain queued, then assert filtering and ordering:

```python
def test_active_filters_project_and_kind_with_running_first(self):
    running = self.manager.submit("p", "scail", self.command(delay=2.0))
    queued = self.manager.submit("p", "scail", self.command(delay=2.0))
    self.manager.submit("p", "sam:video:subject", self.command(delay=2.0))
    self.manager.submit("other", "scail", self.command(delay=2.0))
    self.wait_until(lambda: self.manager.get(running.id).status == "running")

    active = self.manager.active("p", "scail")

    self.assertEqual([job.id for job in active], [running.id, queued.id])
```

- [ ] **Step 2: Run the test and verify RED**

Run:

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_jobs.JobManagerTests.test_active_filters_project_and_kind_with_running_first
```

Expected: ERROR because `JobManager` has no `active` method.

- [ ] **Step 3: Implement filtered lookup**

Add under `get`:

```python
def active(self, project_id: str, kind: str) -> list[JobRecord]:
    with self._lock:
        matches = [
            copy.deepcopy(job)
            for job in self._jobs.values()
            if job.project_id == project_id
            and job.kind == kind
            and job.status not in TERMINAL_STATES
        ]
    return sorted(
        matches,
        key=lambda job: (0 if job.status == "running" else 1, job.created_at, job.id),
    )
```

- [ ] **Step 4: Run the targeted test and verify GREEN**

Run the command from Step 2. Expected: PASS.

- [ ] **Step 5: Write failing reserved-ID test**

```python
def test_submit_accepts_reserved_job_id(self):
    job = self.manager.submit("p", "scail", self.command(), job_id="reserved")
    self.assertEqual(job.id, "reserved")
    self.assertTrue((Path(self.tempdir.name) / "jobs" / "reserved" / "job.json").is_file())
```

- [ ] **Step 6: Run the reserved-ID test and verify RED**

Run:

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_jobs.JobManagerTests.test_submit_accepts_reserved_job_id
```

Expected: ERROR because `submit` does not accept `job_id`.

- [ ] **Step 7: Implement caller-supplied IDs**

Change the signature and construction:

```python
def submit(
    self,
    project_id: str,
    kind: str,
    command: list[str],
    expected_artifact: str | Path | None = None,
    *,
    job_id: str | None = None,
) -> JobRecord:
    # existing validation
    job = JobRecord(
        id=job_id or uuid.uuid4().hex,
        # existing fields
    )
```

Inside the lock, reject an existing ID with `ValueError(f"job already exists: {job.id}")` before inserting it.

- [ ] **Step 8: Run job-manager tests**

Run:

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_jobs -v
```

Expected: all job-manager tests PASS.

- [ ] **Step 9: Commit Task 1**

```bash
git add scail_pipeline/jobs.py tests/test_jobs.py
git commit -m "feat: expose active pipeline jobs"
```

---

### Task 2: Server-enforced generation conflict and overwrite

**Files:**
- Modify: `scail_pipeline/api.py:1-20,116-126,364-382`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `JobManager.active(project_id, "scail")` and `JobManager.submit(..., job_id=reserved_id)` from Task 1.
- Produces: `POST /api/projects/{project_id}/generate?overwrite=false` with HTTP 409 detail `{code: "active_generation", details: {active_job, settings}}` when a SCAIL job is active.
- Produces: `overwrite=true` cancellation followed by one replacement submission.
- Produces: immutable request paths at `artifacts/scail-requests/{job_id}.json`.

- [ ] **Step 1: Add an API test helper for a generation-ready project**

Import `sys`, `time`, `patch`, and `ValidationReport`. In `setUp`, set `self.job_worker = Path(__file__).parent / "fixtures" / "job_worker.py"`. Add this bounded polling helper:

```python
def wait_until(self, predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    self.fail("condition did not become true")
```

Define a stable fake command that includes every displayed setting:

```python
def generation_command(self, output: Path):
    return [
        "python", "generate.py", "--prompt", "anime person",
        "--sample-solver", "dpm++", "--sample-steps", "16",
        "--sample-shift", "5.0", "--sample-guide-scale", "5.0",
        "--target-w", "480", "--target-h", "832", "--max-frames", "61",
        "--segment-len", "81", "--segment-overlap", "5",
        "--base-seed", "42", "--save-file", str(output),
    ]
```

In each generation admission test, patch `scail_pipeline.api.validate_project` to return `ValidationReport()` and patch `scail_pipeline.api.build_scail_command` to return this command. Submit a long-running blocker directly to `self.app.state.jobs` before the API request so generated jobs remain queued and no real SCAIL process starts.

- [ ] **Step 2: Write failing duplicate-conflict test**

```python
def test_generate_rejects_duplicate_with_active_job_and_settings(self):
    project = self.create_project()
    jobs = self.app.state.jobs
    blocker = jobs.submit("blocker", "sam", [sys.executable, str(self.job_worker), "--delay", "10"])
    self.wait_until(lambda: jobs.get(blocker.id).status == "running")
    output = self.root / "output.mp4"
    command = self.generation_command(output)
    with patch("scail_pipeline.api.validate_project", return_value=ValidationReport()), patch(
        "scail_pipeline.api.build_scail_command", return_value=command
    ):
        first = self.client.post(f"/api/projects/{project['id']}/generate")
        second = self.client.post(f"/api/projects/{project['id']}/generate")

    self.assertEqual(first.status_code, 202)
    self.assertEqual(second.status_code, 409)
    detail = second.json()["detail"]
    self.assertEqual(detail["code"], "active_generation")
    self.assertEqual(detail["details"]["active_job"]["id"], first.json()["id"])
    self.assertEqual(detail["details"]["settings"]["target_w"], 480)
    self.assertEqual(len(jobs.active(project["id"], "scail")), 1)
```

- [ ] **Step 3: Run the duplicate test and verify RED**

Run:

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_api.ApiTests.test_generate_rejects_duplicate_with_active_job_and_settings
```

Expected: FAIL because the second request returns 202.

- [ ] **Step 4: Implement serialized admission and settings extraction**

Import `threading` and `uuid`. Create `generation_lock = threading.Lock()` beside the app-scoped store and jobs. Add a helper that reads the request path from the active job command and converts command flags into these keys:

```python
GENERATION_FLAGS = {
    "prompt": "--prompt", "solver": "--sample-solver", "steps": "--sample-steps",
    "shift": "--sample-shift", "guide_scale": "--sample-guide-scale",
    "target_w": "--target-w", "target_h": "--target-h", "max_frames": "--max-frames",
    "segment_len": "--segment-len", "segment_overlap": "--segment-overlap",
    "seed": "--base-seed",
}

def active_generation_payload(job):
    settings_payload = {}
    try:
        request_path = Path(job.command[job.command.index("--request") + 1])
        command = json.loads(request_path.read_text())["command"]
        for name, flag in GENERATION_FLAGS.items():
            raw = value_after(command, flag)
            settings_payload[name] = raw if name in {"prompt", "solver"} else float(raw) if name in {"shift", "guide_scale"} else int(raw)
    except (OSError, ValueError, KeyError, IndexError, json.JSONDecodeError):
        settings_payload = {}
    return {"active_job": asdict(job), "settings": settings_payload}
```

Wrap active lookup, overwrite cancellation, request creation, and submission in `with generation_lock:`. If an active job exists and overwrite is false, raise:

```python
raise HTTPException(
    409,
    detail=_detail(
        "active_generation",
        "a generation is already active",
        **active_generation_payload(active[0]),
    ),
)
```

Reserve `job_id = uuid.uuid4().hex`, write `artifacts/scail-requests/{job_id}.json`, and pass the same ID to `jobs.submit`.

- [ ] **Step 5: Run the duplicate test and verify GREEN**

Run the command from Step 3. Expected: PASS.

- [ ] **Step 6: Write failing overwrite-isolation test**

Behind the blocker, use the first normal API call to create the old target-project SCAIL job and its immutable request. Then submit one target-project SAM job and one other-project SCAIL job directly to the manager. Call `generate?overwrite=true` and assert the old target SCAIL job is cancelled, both unrelated jobs remain queued, one replacement is active, and old/new request paths differ.

```python
self.assertEqual(jobs.get(old_scail["id"]).status, "cancelled")
self.assertEqual(jobs.get(sam_job.id).status, "queued")
self.assertEqual(jobs.get(other_scail.id).status, "queued")
self.assertEqual(len(jobs.active(project["id"], "scail")), 1)
self.assertNotEqual(old_scail["command"][-1], replacement.json()["command"][-1])
```

- [ ] **Step 7: Run overwrite test and verify RED**

Run:

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_api.ApiTests.test_generate_overwrite_replaces_only_same_project_scail_jobs
```

Expected: FAIL because overwrite semantics and immutable request paths do not exist.

- [ ] **Step 8: Implement overwrite cancellation inside the admission lock**

Within `with generation_lock:`:

```python
active = jobs.active(project.id, "scail")
if active and not overwrite:
    # conflict above
if overwrite:
    for active_job in active:
        jobs.cancel(active_job.id)
# reserve ID, write unique request, submit one replacement
```

Keep validation and command construction before admission so an invalid replacement cannot cancel a valid running job.

- [ ] **Step 9: Run API and job tests**

Run:

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_api tests.test_jobs -v
```

Expected: all tests PASS.

- [ ] **Step 10: Commit Task 2**

```bash
git add scail_pipeline/api.py tests/test_api.py
git commit -m "feat: guard active SCAIL generation"
```

---

### Task 3: UI settings summary, reconnect, and overwrite confirmation

**Files:**
- Modify: `scail_pipeline/static/app.js:3-13,154-165,179`
- Test: `tests/test_static.py`

**Interfaces:**
- Consumes: HTTP 409 `active_generation` detail from Task 2.
- Produces: `formatGenerationSettings(settings)` text containing every generation field.
- Produces: No/reject path calls `pollJob(active_job.id)`; Yes/accept path calls `/generate?overwrite=true` once.

- [ ] **Step 1: Write failing static behavior test**

```python
def test_generate_handles_active_job_confirmation_and_overwrite(self):
    script = Path("scail_pipeline/static/app.js").read_text()
    for token in [
        "active_generation", "active_job", "formatGenerationSettings",
        "window.confirm", "overwrite=true", "pollJob",
        "target_w", "target_h", "max_frames", "solver", "steps", "seed",
        "guide_scale", "shift", "segment_len", "segment_overlap", "prompt",
    ]:
        self.assertIn(token, script)
```

- [ ] **Step 2: Run static test and verify RED**

Run:

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_static.StaticUiTests.test_generate_handles_active_job_confirmation_and_overwrite
```

Expected: FAIL because `active_generation` is absent.

- [ ] **Step 3: Preserve structured API errors**

Change the error branch in `api`:

```javascript
const error = new Error(detail.message || JSON.stringify(detail));
error.detail = detail;
throw error;
```

- [ ] **Step 4: Add the complete settings formatter**

```javascript
function formatGenerationSettings(settings = {}) {
  return [
    `Prompt: ${settings.prompt ?? ""}`,
    `Resolution: ${settings.target_w ?? "?"}×${settings.target_h ?? "?"}`,
    `Frames: ${settings.max_frames ?? "?"}`,
    `Solver: ${settings.solver ?? "?"}`,
    `Steps: ${settings.steps ?? "?"}`,
    `Seed: ${settings.seed ?? "?"}`,
    `Guide scale: ${settings.guide_scale ?? "?"}`,
    `Shift: ${settings.shift ?? "?"}`,
    `Segment: ${settings.segment_len ?? "?"}, overlap ${settings.segment_overlap ?? "?"}`,
  ].join("\n");
}
```

- [ ] **Step 5: Implement conflict handling with one overwrite request**

Use `generate-button.disabled` during admission. On `active_generation`, log the active status, progress, and formatted settings, then ask:

```javascript
const replace = window.confirm(
  `A generation is already ${active.status}.\n\n${summary}\n\nCancel it and start a new generation?`
);
if (!replace) return pollJob(active.id);
const replacement = await api(`/api/projects/${state.project.id}/generate?overwrite=true`, { method: "POST" });
return pollJob(replacement.id);
```

Do not route the conflict through the generic guard error log. Restore the button in `finally` after the admission decision/request; `pollJob` continues controlling the Cancel button.

- [ ] **Step 6: Run static tests and verify GREEN**

Run:

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_static -v
```

Expected: all static UI tests PASS.

- [ ] **Step 7: Run the complete automated suite**

Run:

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest discover -s tests -v
```

Expected: all tests PASS.

- [ ] **Step 8: Verify the live API without starting SCAIL**

With the local server restarted on the new code and a synthetic blocker job in a test app, confirm one normal request returns 202, the second returns 409 with all settings, and overwrite returns 202 with a different ID. Do not submit another real generation while the user's existing job is running.

- [ ] **Step 9: Commit Task 3**

```bash
git add scail_pipeline/static/app.js tests/test_static.py
git commit -m "feat: confirm active generation overwrite"
```

---

### Task 4: Final verification and documentation

**Files:**
- Modify: `README.md`
- Test: full suite plus repository checks.

**Interfaces:**
- Consumes: completed server and UI behavior from Tasks 1-3.
- Produces: operator documentation explaining active-job reconnect and explicit overwrite.

- [ ] **Step 1: Add concise README behavior documentation**

Under the web workflow section, document:

```markdown
If a SCAIL generation is already queued or running, Generate video shows that job's saved settings. Keep it to reconnect to its logs, or explicitly confirm replacement to cancel it and start one new job. Each job keeps an immutable request snapshot under the project's `artifacts/scail-requests/` directory.
```

- [ ] **Step 2: Run final verification**

Run:

```bash
git diff --check
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest discover -s tests -v
```

Expected: clean diff check and all tests PASS.

- [ ] **Step 3: Confirm the existing real generation was not replaced**

Read `data/jobs/e93f5312494f486887aedbeff0b5400f/job.json`. Confirm it is either still the same running job or has naturally reached a terminal state. Do not cancel or resubmit it during verification.

- [ ] **Step 4: Commit documentation**

```bash
git add README.md
git commit -m "docs: explain active generation handling"
```
