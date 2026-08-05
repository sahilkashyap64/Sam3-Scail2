# SAM3 to SCAIL-MLX Pipeline Design

## Goal

Build a local pipeline that accepts an anime reference image and an original
driving video, creates SCAIL-compatible correspondence masks with SAM3, and
runs the existing SCAIL-MLX generator to produce an animated video. The
pipeline supports one subject or two independently identified fighters and
allows mask correction on arbitrary video frames.

The first version does not integrate ComfyUI or Qwen Image Edit. The user
provides the finished anime reference image manually.

## Existing Runtime Boundaries

- SAM3 repository: `/Users/kashyap/AI/sam3`
- SAM3 Python: `/Users/kashyap/AI/sam3/.venv/bin/python`
- SCAIL-MLX repository: `/Users/kashyap/AI/scail-2-mlx`
- SCAIL Python: `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python`
- SCAIL weights: `/Users/kashyap/AI/scail-2-mlx/weights/mlx`
- tokenizer: `/Users/kashyap/AI/scail-2-mlx/weights/umt5-tokenizer`
- media tools: `ffmpeg` and `ffprobe` on `PATH`

These paths are defaults in configuration and may be overridden. The pipeline
does not modify either source repository.

## Architecture

The project is an orchestration application with four boundaries:

1. A FastAPI server owns project state, validates requests, serves artifacts,
   and starts or cancels long-running jobs.
2. A dependency-free browser UI provides the actual workflow, including image
   and video-frame annotation with boxes and positive or negative clicks.
3. A SAM3 worker runs under the SAM3 virtual environment. It segments the
   reference image, tracks a selected role through the driving video, and
   replays saved correction prompts when a role is retracked.
4. A SCAIL worker runs under the SCAIL virtual environment and invokes the
   existing MLX pipeline with validated artifacts.

Torch/SAM3 and MLX generation never share a Python process. GPU-heavy jobs run
sequentially through a single queue by default so they do not compete for
Apple unified memory. Workers report newline-delimited JSON events on stdout;
the server persists progress and streams it to the UI.

The same service layer is exposed through a CLI, allowing all non-annotation
steps to be scripted and allowing previously saved annotations to be replayed
without opening the browser.

## Project Data Model

Each project has its own directory under the configured data root and contains:

- copied reference image and driving video;
- `project.json` with paths, media metadata, roles, generation settings, and
  current artifact versions;
- normalized annotation coordinates and an ordered correction history;
- per-role reference masks, video mask PNG sequences, and confidence arrays;
- composite reference and video masks;
- validation report and preview videos;
- SAM3 and SCAIL logs;
- final generated videos.

Input or setting changes invalidate only dependent artifacts. Replacing the
reference image invalidates reference masks and generation. Replacing the
driving video invalidates video annotations, tracks, previews, validation, and
generation. Changing SCAIL sampling settings invalidates only generation.

## User Workflow

1. Create a project and provide an anime reference image plus driving video.
2. Choose single-subject or two-fighter mode.
3. Select the reference subject or fighters with boxes and positive or negative
   clicks. An optional text prompt can assist initial segmentation.
4. Choose a driving-video frame and select the corresponding role or roles.
5. Run SAM3 reference segmentation and video propagation.
6. Inspect an overlay or side-by-side preview. On any bad frame, add correction
   clicks for one role and retrack that role in both temporal directions.
7. Validate and export the SCAIL masks.
8. Choose output resolution and SCAIL settings, then generate the final video.

The UI is a functional local tool, not a visual-design deliverable. It uses a
small step-based layout with persistent job progress and logs.

## Annotation and Tracking

Coordinates are stored as floats normalized to the displayed media dimensions,
so browser scaling does not affect model input. Each annotation records the
role, frame index, prompt type, points or box, labels, and creation order.

Roles are tracked independently. In two-fighter mode, correcting fighter A
does not recompute fighter B. A tracking run replays that role's saved prompts,
then propagates forward and backward so corrections on later frames affect the
entire clip. Saved prompt history makes a run reproducible after a server or
worker restart.

The reference image is segmented independently because anime conversion can
change silhouettes even when it originates from a driving-video frame.

## SCAIL Mask Contract

Masks are hard RGB labels with no transparency, feathering, or grayscale
edges. The supported mappings are:

| Mode | Background | Role 1 | Role 2 |
| --- | --- | --- | --- |
| Single subject | black `(0,0,0)` | white `(255,255,255)` | absent |
| Two fighters | black `(0,0,0)` | red `(255,0,0)` | green `(0,255,0)` |

If role masks overlap, the pixel belongs to the role with the higher SAM3 mask
confidence. A deterministic role-order fallback resolves exact ties. Binary
role masks and confidence data remain available for inspection.

The reference mask is a PNG. Video masks are first written as PNG frames and
then encoded as lossless H.264 `yuv444p` with `-crf 0`. A separate H.264
`yuv420p` preview is generated for browser playback. The conditioning video is
decoded and palette-checked after encoding to ensure red, green, white, and
black still satisfy SCAIL's channel threshold.

## Media and Resolution Handling

`ffprobe` records display dimensions after rotation, frame rate, duration,
frame count, and codec information. Mask frames remain at the driving video's
display resolution and frame rate. The pipeline does not independently resize
the driving mask because SCAIL must apply an identical center-crop transform to
the driving video and its mask.

SCAIL target width and height are user-configurable positive multiples of 32.
Useful presets are offered, but custom values are allowed. Generation uses the
same target dimensions for the reference image, reference mask, driving video,
and video mask through the existing SCAIL preprocessing.

The maximum generated frame count defaults to 65 and cannot exceed the number
of available driving-mask frames. Audio is not passed through SCAIL because the
generator emits video frames only; the UI may copy source audio into a separate
final mux as an explicit post-generation option.

## SCAIL Invocation

The worker invokes `/Users/kashyap/AI/scail-2-mlx/scripts/generate.py` with:

- `--image` set to the supplied anime reference;
- `--mask-image` set to the composite reference PNG;
- `--pose` set to the original driving video;
- `--mask-video` set to the composite mask video;
- configured prompt, solver, steps, target dimensions, maximum frames, seed,
  weights, tokenizer, and output path.

Defaults are DPM++, 16 steps, seed 42, 832 by 480, and 65 frames. Advanced
fields expose guide scale, shift, segment length, and segment overlap. The UI
shows the exact command before execution.

## Validation and Failure Handling

Structural failures block SCAIL generation:

- missing inputs or artifacts;
- unreadable image or video;
- mask and driving-video dimension, frame-count, or frame-rate mismatch;
- empty required role on the reference or all video frames;
- invalid output dimensions;
- colors that no longer meet SCAIL's channel threshold after video encoding;
- missing SAM3 or SCAIL runtime paths.

Quality warnings do not block generation but require acknowledgement:

- a role missing on individual frames;
- sudden mask-area or centroid changes;
- substantial role overlap;
- likely identity swaps;
- masks touching frame boundaries;
- unusually small subject coverage.

Jobs have explicit queued, running, succeeded, failed, and cancelled states.
The application captures stderr, preserves partial artifacts for diagnosis,
uses atomic metadata writes, and never reports success unless the expected
artifact exists and passes its relevant probe.

## CLI Surface

The CLI provides commands to create or inspect projects, extract video frames,
run reference segmentation, track or retrack one role, compose masks, validate,
create previews, print the SCAIL command, and generate. A `run` command executes
all steps for a project that already has complete saved annotations.

Machine-readable JSON output is available for automation. A dry-run mode checks
configuration and prints commands without loading either model.

## Testing and Verification

Fast unit tests cover:

- annotation coordinate conversion and prompt replay order;
- exact palette composition and confidence-based overlap resolution;
- artifact invalidation rules;
- ffprobe parsing and validation severity;
- target-dimension constraints;
- SCAIL command construction and safe argument passing;
- job state transitions and cancellation;
- ComfyUI-free project serialization.

Integration tests use tiny synthetic images and videos to verify frame
extraction, mask encoding, decoded palette thresholds, preview construction,
and API/CLI behavior. Worker protocols are tested with fake workers so the
suite does not load SAM3 or the 14B SCAIL model.

Manual verification uses a short real clip to confirm SAM3 model loading,
single- and two-role tracking, correction replay, SCAIL preflight, and one
short low-step MLX generation when runtime cost permits. The final handoff
distinguishes automated verification from any heavyweight test not run.

## Acceptance Criteria

The implementation is complete when a user can:

1. supply an anime reference image and a driving video;
2. create and correct one- or two-role SAM3 correspondence masks;
3. inspect and validate the mask preview;
4. choose a valid SCAIL output resolution;
5. run the existing MLX SCAIL generator from the UI or CLI; and
6. retrieve a probed, playable output video with logs and reproducible project
   metadata.
