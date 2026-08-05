# Generation Timing Design

## Goal

Make the total time taken to generate the final SCAIL video immediately visible, while retaining a secondary live ETA and diagnostics for unusually long pauses.

## Display behavior

The job panel gives elapsed/final duration highest visual priority.

- Queued: `Waiting to start`
- Running: `Generating for 37m 14s`
- Succeeded: `Generation completed in 2h 52m 22s`
- Failed or cancelled: `Generation stopped after 12m 08s`

Secondary timing appears below the primary value:

- Running: `Estimated remaining: ~18m`
- Completed: `Active processing: 45m · Stall detected: 2h 7m`

The display updates during normal one-second job polling and survives browser refreshes and server restarts.

## Time definitions

- **Total generation time** is wall-clock time from `started_at` to `finished_at`. For a running job, the endpoint is the current time.
- **Active processing time** is total generation time minus detected stalls.
- **Stall time** is the full duration of any gap longer than 10 minutes between SCAIL progress events. Shorter progress intervals remain active time.
- **Estimated remaining time** is secondary and approximate. It must never replace or visually outrank elapsed time.

For the existing completed job `e93f5312494f486887aedbeff0b5400f`, the UI should report approximately 2h 52m 22s total wall time, 45m active processing, and 2h 7m stalled.

## Server timing data

`JobManager` loads persisted `job.json` and `events.ndjson` records at startup so completed jobs remain queryable after restart. A stale queued or running record from a previous server process is marked failed with `interrupted by server restart`; its finish time is the last persisted event timestamp. It is never treated as a live process or allowed to block a new generation.

The job-detail API adds a `timing` object without changing the persisted `JobRecord` schema:

```json
{
  "elapsed_seconds": 10341.6,
  "active_seconds": 2721.0,
  "stalled_seconds": 7620.6,
  "estimated_total_seconds": 3060.0,
  "estimated_remaining_seconds": 0.0,
  "estimated_finish_at": null,
  "history_samples": 1
}
```

This object is computed from persisted timestamps and events on each job-detail request, so elapsed time advances without requiring worker output.

## Estimation

Before live progress is sufficient, the estimate uses completed SCAIL jobs with matching solver, output resolution, frames, and steps. When no exact match exists, comparable active duration is scaled by:

`target pixels × frames × sampling steps`

During generation, live progress refines the estimate using non-stalled progress intervals. Historical data remains the fallback when live data is sparse. At submission, the initial estimate is appended as a timing event in the job's `events.ndjson`; this lets completed jobs compare estimated and actual duration without changing the `JobRecord` schema.

Malformed or missing historical request snapshots are skipped. If no reliable estimate exists, the UI displays `Estimated remaining: calculating…`.

## UI integration

Add dedicated timing elements beside the existing progress bar. `pollJob` updates them from the `timing` object returned by `/api/jobs/{job_id}`. Reconnecting to an existing generation immediately restores its elapsed time and ETA.

Duration formatting uses compact units with seconds for totals under one minute, minutes and seconds under one hour, and hours, minutes, and seconds at one hour or more.

## Testing

Tests cover:

- wall-clock elapsed and completed duration;
- 10-minute stall threshold and excess-gap calculation;
- the existing completed job's timing fixture;
- exact-match historical estimates and scaled fallback estimates;
- missing or malformed history;
- persisted jobs/events loading after manager restart;
- job-detail timing data advancing for running jobs;
- UI timing elements and polling integration;
- duration formatting boundaries;
- all existing pipeline behavior.
