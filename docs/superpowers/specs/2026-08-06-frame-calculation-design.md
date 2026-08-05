# Automatic SCAIL Frame Calculation

## Goal

Prevent invalid SCAIL generation requests by automatically constraining the editable output frame count to the driving video and SCAIL's required `4n+1` temporal layout.

## Current problem

`clamp_temporal_frames(requested, available)` already calculates the largest valid value, but it is only applied when a video is ingested. The web/API generation update path accepts a later value such as `65` even when the video has only `64` frames. Validation then blocks generation with `max_frames_exceeds_video`.

## User behavior

The Frames control remains editable. For a video with 64 frames:

- the maximum valid value is 61;
- the UI displays `Video: 64 frames · SCAIL maximum: 61`;
- an entered value of 65 is corrected to 61;
- an entered value of 50 is corrected to 49;
- an entered value of 1 remains 1.

When no video is loaded, the existing numeric field remains available and normal positive-value validation applies. When a new video is uploaded, the saved project setting is immediately clamped to the new video.

## Calculation

The canonical helper remains:

```python
def clamp_temporal_frames(requested: int, available: int) -> int:
    limit = min(requested, available)
    if limit < 1:
        raise ValueError("at least one video frame is required")
    return 1 + 4 * ((limit - 1) // 4)
```

The same helper must be used by video ingestion, API generation-setting updates, CLI configuration, and any UI-side display calculation. The server remains authoritative; the browser correction is immediate feedback, not a substitute for server validation.

## API and CLI behavior

`PUT /api/projects/{project_id}/generation` clamps `max_frames` when project video metadata is available, saves the corrected value, and returns the corrected project. It must not allow a value above the video frame count or a value that is not `4n+1`.

CLI `configure` applies the same clamp when a project has video metadata. Existing projects without a video continue to receive the existing positive and temporal-layout validation errors.

Validation remains in place as defense in depth. A manually edited or corrupt project file must still produce a structured blocking issue rather than an invalid SCAIL command.

## Web UI

When a project has video metadata, `setProject()` sets the input maximum to the available frame count, applies the canonical clamp to the displayed value, and updates a helper line with the available and maximum valid counts. Input changes and generation saves use the same calculation. The helper line is hidden or replaced with `Add a video to calculate the SCAIL maximum.` when no video is loaded.

The UI must not silently change unrelated generation settings. A correction should be visible before the user presses Generate.

## Testing

Add tests for:

- canonical clamp values: 64→61, 65→61, 50→49, and 1→1;
- video ingestion clamping;
- API generation updates clamping an over-limit and non-`4n+1` value;
- CLI configure clamping;
- UI controls and helper text presence;
- validation still blocking a manually invalid project.

Run the full unittest suite, Python compilation, JavaScript syntax checking, and `git diff --check` before completion.

## Out of scope

- Changing SCAIL's temporal model or accepting arbitrary frame counts.
- Automatically padding or interpolating video frames.
- Changing the driving video's FPS or dimensions.
- Removing validation errors for projects without a video.
