# Generation Timing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show final-video wall-clock generation duration as the primary timing value, with live elapsed time, secondary ETA, active time, and detected stalls.

**Architecture:** Put deterministic calculations in a pure timing module, restore persisted jobs/events in `JobManager`, enrich job APIs with timing and history estimates, then update the existing polling UI with primary and secondary timing lines.

**Tech Stack:** Python 3.12, FastAPI, dataclasses, `unittest`, vanilla JavaScript.

## Global Constraints

- Total time is wall time from `started_at` through `finished_at`, or current time while running.
- A full event gap longer than 600 seconds is stalled.
- Elapsed/final duration is primary; ETA and active/stalled time are secondary.
- Timing survives refresh and restart.
- Stale queued/running jobs loaded after restart become failed at their last event time.
- Missing or malformed history never blocks generation.
- Existing job `e93f5312494f486887aedbeff0b5400f` must calculate to approximately 10,341.6 elapsed, 2,721 active, and 7,620.6 stalled seconds.

---

### Task 1: Pure timing and history estimation

**Files:**
- Create: `scail_pipeline/timing.py`
- Create: `tests/test_timing.py`

**Interfaces:**
- Produces: `calculate_timing(job: JobRecord, events: list[dict[str, object]], now: float | None = None) -> dict[str, float | int | None]`.
- Produces: `generation_signature(command: list[str]) -> dict[str, str | int] | None`.
- Produces: `estimate_generation(command: list[str], samples: list[tuple[list[str], float]]) -> tuple[float | None, int]`.

- [ ] **Step 1: Write failing elapsed/stall tests**

Create `tests/test_timing.py`:

```python
import unittest
from scail_pipeline.models import JobRecord
from scail_pipeline.timing import calculate_timing

class TimingTests(unittest.TestCase):
    def test_completed_timing_separates_full_stalled_gap(self):
        job = JobRecord(id="job", project_id="p", kind="scail", status="succeeded",
                        started_at=100.0, finished_at=1300.0)
        events = [
            {"timestamp": 200.0, "progress": 0.1},
            {"timestamp": 1000.0, "progress": 0.2},
            {"timestamp": 1200.0, "progress": 0.9},
        ]
        timing = calculate_timing(job, events)
        self.assertEqual(timing["elapsed_seconds"], 1200.0)
        self.assertEqual(timing["stalled_seconds"], 800.0)
        self.assertEqual(timing["active_seconds"], 400.0)

    def test_running_elapsed_uses_supplied_now(self):
        job = JobRecord(id="job", project_id="p", kind="scail", status="running", started_at=100.0)
        self.assertEqual(calculate_timing(job, [], now=145.5)["elapsed_seconds"], 45.5)
```

- [ ] **Step 2: Run tests and verify RED**

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_timing -v
```

Expected: ERROR because `scail_pipeline.timing` does not exist.

- [ ] **Step 3: Implement elapsed, stall, and estimate calculation**

Create `timing.py` with `STALL_THRESHOLD_SECONDS = 600.0`. Build timestamps from start, in-range events, and endpoint. Sum complete gaps strictly above the threshold. Read an initial estimate from the `type == "timing"` event. At live progress `>= 0.1`, refine estimated active total as `active_seconds / progress`; otherwise retain history. Return:

```python
{
    "elapsed_seconds": elapsed,
    "active_seconds": active,
    "stalled_seconds": stalled,
    "estimated_total_seconds": estimate,
    "estimated_remaining_seconds": remaining,
    "estimated_finish_at": finish_at,
    "history_samples": history_samples,
}
```

Clamp durations at zero. Terminal jobs have zero remaining and no estimated finish timestamp.

- [ ] **Step 4: Run timing tests and verify GREEN**

Run Step 2 again. Expected: PASS.

- [ ] **Step 5: Write failing history tests**

```python
def command(width=480, height=832, frames=61, steps=16, solver="dpm++"):
    return ["python", "generate.py", "--sample-solver", solver,
            "--sample-steps", str(steps), "--target-w", str(width),
            "--target-h", str(height), "--max-frames", str(frames)]

def test_exact_history_uses_median_active_duration(self):
    estimate, count = estimate_generation(command(), [(command(), 2700.0), (command(), 3000.0)])
    self.assertEqual((estimate, count), (2850.0, 2))

def test_scaled_history_uses_complexity_ratio(self):
    estimate, count = estimate_generation(command(width=960), [(command(width=480), 2700.0)])
    self.assertEqual((estimate, count), (5400.0, 1))
```

Also assert malformed commands and different solvers return `(None, 0)` when nothing is comparable.

- [ ] **Step 6: Run history tests and verify RED**

Expected: ERROR because `estimate_generation` is missing.

- [ ] **Step 7: Implement signatures and estimation**

Parse solver, steps, target width/height, and frames. Exact matches use `statistics.median`. Otherwise retain same-solver samples and scale active duration by the ratio of `width * height * frames * steps`.

- [ ] **Step 8: Add the recorded-job regression fixture**

Use timestamps `1785940888.812063`, `1785951230.407831`, `1785941072.397185`, and `1785948693.068332`, plus the remaining sub-10-minute events, to assert elapsed within `0.1` of `10341.6`, stalled within `0.1` of `7620.7`, and active within `0.2` of `2720.9`.

- [ ] **Step 9: Verify and commit Task 1**

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_timing -v
git add scail_pipeline/timing.py tests/test_timing.py
git commit -m "feat: calculate generation timing"
```

---

### Task 2: Persisted jobs and restart recovery

**Files:**
- Modify: `scail_pipeline/jobs.py`
- Test: `tests/test_jobs.py`

**Interfaces:**
- Consumes: `calculate_timing`.
- Produces: `records(project_id: str | None = None, kind: str | None = None, statuses: set[str] | None = None) -> list[JobRecord]`.
- Produces: `timing(job_id: str, now: float | None = None) -> dict[str, object]`.
- Produces: `append_event(job_id: str, event: dict[str, object]) -> dict[str, object]`.
- Extends: `submit(..., initial_events: list[dict[str, object]] | None = None)`.

- [ ] **Step 1: Write failing restart-loading test**

Create a manager, submit and complete a quick job, close it, then construct a second manager on the same root:

```python
reloaded = JobManager(Path(self.tempdir.name) / "jobs")
self.addCleanup(reloaded.close)
self.assertEqual(reloaded.get(job.id).status, "succeeded")
self.assertTrue(reloaded.events(job.id))
```

- [ ] **Step 2: Run restart test and verify RED**

Expected: `KeyError: job not found`.

- [ ] **Step 3: Implement `_load_persisted` before worker-thread startup**

Decode each valid `*/job.json` into `JobRecord` and each valid object line in `events.ndjson`. Skip malformed directories. Convert stale queued/running records to failed with message `interrupted by server restart` and finish time equal to last event timestamp, then started time, then created time. Persist the correction and never enqueue loaded records.

- [ ] **Step 4: Run restart test and verify GREEN**

Expected: PASS.

- [ ] **Step 5: Write failing query/timing/initial-event tests**

```python
job = self.manager.submit(
    "p", "scail", self.command(delay=0.2),
    initial_events=[{"type": "timing", "estimated_total_seconds": 100.0, "history_samples": 2}],
)
self.assertEqual(self.manager.events(job.id)[0]["type"], "timing")
self.assertEqual(self.manager.records(project_id="p", kind="scail")[0].id, job.id)
self.assertEqual(self.manager.timing(job.id, now=job.created_at + 10)["history_samples"], 2)
```

Call `append_event` separately and assert its sequence/timestamp survives manager restart.

- [ ] **Step 6: Run tests and verify RED**

Expected: missing methods and `initial_events` argument errors.

- [ ] **Step 7: Implement public persistence interfaces**

Filter copied records under lock and order by `(created_at, id)`. `timing` copies job/events then calls `calculate_timing`. `append_event` wraps `_append_event` under lock and returns the copied payload. `submit` appends initial events under lock before `_queue.put`.

- [ ] **Step 8: Verify and commit Task 2**

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_jobs -v
git add scail_pipeline/jobs.py tests/test_jobs.py
git commit -m "feat: restore persisted job timing"
```

---

### Task 3: Timing-aware generation APIs

**Files:**
- Modify: `scail_pipeline/api.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: timing/history APIs from Tasks 1-2.
- Produces: `/api/jobs/{job_id}` responses with `timing`.
- Produces: `GET /api/projects/{project_id}/generations/latest`.
- Produces: persisted initial timing estimates on new SCAIL jobs.

- [ ] **Step 1: Write failing enriched job-detail test**

Submit a blocked SCAIL job with one initial timing event, call `/api/jobs/{id}`, and assert `payload["timing"]["history_samples"] == 1` and nonnegative elapsed time.

- [ ] **Step 2: Run test and verify RED**

Expected: FAIL because `timing` is absent.

- [ ] **Step 3: Implement `job_dict` and use it consistently**

```python
def job_dict(job):
    return {**asdict(job), "timing": jobs.timing(job.id)}
```

Use it for generation, active conflict, job detail, and cancellation responses.

- [ ] **Step 4: Run enriched-detail test and verify GREEN**

Expected: PASS.

- [ ] **Step 5: Write failing latest-generation tests**

Create two same-project SCAIL jobs and one SAM job. Assert `/generations/latest` returns the newer SCAIL ID plus timing. A project with no SCAIL jobs returns 404 code `generation_not_found`.

- [ ] **Step 6: Run endpoint tests and verify RED**

Expected: route behavior is absent.

- [ ] **Step 7: Implement latest-generation endpoint**

Validate the project, call `jobs.records(project_id=project_id, kind="scail")`, choose greatest `(created_at, id)`, and return `job_dict`.

- [ ] **Step 8: Write failing historical-estimate submission test**

Patch `scail_pipeline.api.estimate_generation` to return `(2700.0, 1)`, submit a generation behind the existing synthetic blocker, and assert its first event has `estimated_total_seconds == 2700.0` and `history_samples == 1`. In a second test, create a succeeded `JobRecord` whose worker command references a missing request JSON, patch `jobs.records` to return it, and assert generation still returns HTTP 202 without a timing event.

- [ ] **Step 9: Run estimate tests and verify RED**

Expected: submitted job lacks the timing event.

- [ ] **Step 10: Implement history collection and initial event**

Extract reusable `_job_generation_command(job) -> list[str] | None`. Collect succeeded SCAIL records, their commands, and `jobs.timing(...)["active_seconds"]`; call `estimate_generation`. Pass this when available:

```python
initial_events = [{
    "type": "timing", "message": "generation estimate ready",
    "estimated_total_seconds": estimate, "history_samples": sample_count,
}] if estimate is not None else []
```

- [ ] **Step 11: Verify and commit Task 3**

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_api -v
git add scail_pipeline/api.py tests/test_api.py
git commit -m "feat: expose generation timing API"
```

---

### Task 4: Primary duration display in the web UI

**Files:**
- Modify: `scail_pipeline/static/index.html`
- Modify: `scail_pipeline/static/style.css`
- Modify: `scail_pipeline/static/app.js`
- Test: `tests/test_static.py`

**Interfaces:**
- Consumes: job timing and `/generations/latest`.
- Produces: `formatDuration(seconds)`, `renderJobTiming(job)`, and `loadLatestGenerationTiming(projectId)`.

- [ ] **Step 1: Write failing structure/behavior tests**

Assert HTML contains `job-timing-primary` and `job-timing-secondary`. Assert JavaScript contains `formatDuration`, `renderJobTiming`, `generations/latest`, `Generation completed in`, `Generating for`, `Estimated remaining`, `Active processing`, and `Stall detected`.

- [ ] **Step 2: Run static tests and verify RED**

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_static -v
```

Expected: timing elements/functions are absent.

- [ ] **Step 3: Add timing elements and styling**

Place below the progress bar:

```html
<div id="job-timing-primary" class="timing-primary">No generation timing yet.</div>
<div id="job-timing-secondary" class="timing-secondary"></div>
```

Give the primary line greater size/weight. Do not add a panel or diagram.

- [ ] **Step 4: Implement formatter and renderer**

`formatDuration` rounds to seconds and returns `42s`, `12m 08s`, or `2h 52m 22s`. Primary states are:

```javascript
queued: "Waiting to start"
running: `Generating for ${formatDuration(elapsed)}`
succeeded: `Generation completed in ${formatDuration(elapsed)}`
failed/cancelled: `Generation stopped after ${formatDuration(elapsed)}`
```

Running secondary text is ETA or `Estimated remaining: calculating…`. Terminal secondary text shows active time and adds stalled time only when positive.

- [ ] **Step 5: Integrate polling and refresh restoration**

Call `renderJobTiming(job)` on each detail poll. Call `loadLatestGenerationTiming(project.id)` from `setProject` without blocking media updates. Ignore only structured `generation_not_found`; log other errors.

- [ ] **Step 6: Verify UI and full suite**

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest tests.test_static -v
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest discover -s tests -v
node --check scail_pipeline/static/app.js
```

- [ ] **Step 7: Commit Task 4**

```bash
git add scail_pipeline/static/index.html scail_pipeline/static/style.css scail_pipeline/static/app.js tests/test_static.py
git commit -m "feat: show generation duration in UI"
```

---

### Task 5: Documentation and final verification

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Document timing behavior**

Add:

```markdown
The job panel prioritizes total wall-clock generation time. While SCAIL runs it shows elapsed time and a secondary ETA; after completion it shows the final total, active processing time, and any detected progress gap over 10 minutes. Timing is restored from `data/jobs/` after refresh or restart.
```

- [ ] **Step 2: Run fresh verification**

```bash
git diff --check
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest discover -s tests -v
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m compileall -q scail_pipeline tests
node --check scail_pipeline/static/app.js
```

- [ ] **Step 3: Verify the real completed job through timing code**

Load its `job.json` and `events.ndjson`, call `calculate_timing`, and confirm approximately `2h 52m 22s` total, `45m 21s` active, and `2h 7m 01s` stalled.

- [ ] **Step 4: Commit documentation**

```bash
git add README.md
git commit -m "docs: explain generation timing"
```
