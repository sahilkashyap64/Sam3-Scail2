# Active Generation Guard Design

## Goal

Prevent duplicate SCAIL generation jobs and make an existing generation visible after repeated clicks or a page refresh.

## User behavior

When **Generate video** is clicked and no generation is active, the job starts normally.

When a queued or running SCAIL job already exists for the project, the UI shows:

- current status and progress;
- prompt, output width and height, frame count, solver, steps, seed, guide scale, shift, segment length, and segment overlap;
- a confirmation asking whether to cancel the active job and start a new one using the current form settings.

Choosing **No** reconnects the log viewer to the existing job. Choosing **Yes** cancels the existing job and submits one replacement. The Generate button remains disabled while a submission decision or request is in progress.

## Server behavior

The server is authoritative. Before accepting a SCAIL generation, it checks the job manager for a non-terminal SCAIL job belonging to the same project.

- A normal request with an active job returns HTTP 409 with an `active_generation` error containing the job record and its immutable generation settings.
- An explicit overwrite request cancels every queued SCAIL generation for that project, cancels its running SCAIL generation, and submits exactly one replacement.
- Jobs for other projects and SAM3 jobs are not affected.

Each SCAIL job receives its own request JSON file. This prevents later submissions from overwriting the settings of a queued or running job. The request filename contains the job ID, and the job command points to that immutable file.

## Job-manager interface

The job manager exposes a read method that returns non-terminal jobs filtered by project and kind. Ordering is deterministic: running jobs first, followed by queued jobs in creation order. Existing locking protects the lookup and cancellation operations.

The API response derives display settings from the active job's immutable request file, not from the project's current editable generation form.

## Error handling

- If the active request snapshot cannot be read, the conflict still returns the active job and an empty settings object.
- If overwrite cancellation races with natural job completion, terminal jobs are left unchanged and one replacement is still submitted.
- Repeated overwrite requests are serialized so they cannot create multiple replacements.
- A cancelled running process is terminated through the existing process-group cancellation path.

## Tests

Automated tests cover:

- a second normal generation request returns 409 and does not enqueue another job;
- the conflict response contains the active job and its settings;
- overwrite cancels the existing same-project SCAIL job and creates exactly one replacement;
- unrelated project and SAM3 jobs are preserved;
- each submitted SCAIL job uses a unique immutable request file;
- the UI handles the conflict, displays settings, confirms overwrite, reconnects on No, and requests overwrite on Yes;
- existing job execution, cancellation, and pipeline tests remain green.
