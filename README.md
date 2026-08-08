# SAM3 → SCAIL-MLX

Local Apple Silicon pipeline for preparing SAM3 masks and running SCAIL-MLX
video generation:

```text
anime reference image + original driving video
                    ↓
            SAM3 correspondence masks
                    ↓
              SCAIL-MLX animation
```

This repository is the orchestration app. It does not vendor SAM3, SCAIL-MLX,
model weights, generated videos, masks, or project data.

## Project status

- Built for local macOS / Apple Silicon workflows.
- Keeps SAM3/Torch and SCAIL/MLX in separate Python processes so their runtime
  dependencies do not need to share one environment.
- Provides both a local web UI and a CLI.
- Stores generated project data under `data/` by default. That directory should
  stay out of Git.

## Requirements

Install or prepare these before running real SAM3/SCAIL jobs:

- macOS on Apple Silicon is recommended.
- Python 3.12 or newer.
- `ffmpeg` and `ffprobe` available on `PATH`.
- A working SAM3 checkout with its own Python environment.
- A working SCAIL-MLX checkout with its own Python environment.
- SCAIL-MLX weights directory.
- SCAIL tokenizer directory.
- A browser for the web UI.

The app's Python package dependencies are:

- `fastapi`
- `uvicorn`
- `numpy`
- `Pillow`
- `python-multipart`

They are declared in [pyproject.toml](pyproject.toml).

## Repository setup

From a fresh clone:

```bash
git clone <this-repo-url>
cd Sam3-Scail2
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For development and unit tests, this repo's `.venv` is enough. For real model
runs, point the app at the SAM3 and SCAIL-MLX environments described below.

## Demo assets

The repository includes a small demo input set under [demo/](demo/):

- [demo/robot dancing.png](<demo/robot dancing.png>) — reference image.
- [demo/480p.mp4](demo/480p.mp4) — driving video.

Use these files for a first UI smoke test before trying larger custom inputs.

## Runtime configuration

The app has local defaults for the original development machine:

```text
SAM3 repo:        /Users/kashyap/AI/sam3
SAM3 Python:      /Users/kashyap/AI/sam3/.venv/bin/python
SCAIL-MLX repo:   /Users/kashyap/AI/scail-2-mlx
SCAIL Python:     /Users/kashyap/AI/scail-2-mlx/.venv/bin/python
SCAIL weights:    /Users/kashyap/AI/scail-2-mlx/weights/mlx
SCAIL tokenizer:  /Users/kashyap/AI/scail-2-mlx/weights/umt5-tokenizer
```

Override those paths with environment variables:

```bash
export SAM3_SCAIL_DATA_ROOT="$PWD/data/projects"
export SAM3_REPO="/absolute/path/to/sam3"
export SAM3_PYTHON="/absolute/path/to/sam3/.venv/bin/python"
export SCAIL_REPO="/absolute/path/to/scail-2-mlx"
export SCAIL_PYTHON="/absolute/path/to/scail-2-mlx/.venv/bin/python"
export SCAIL_WEIGHTS_DIR="/absolute/path/to/scail-2-mlx/weights/mlx"
export SCAIL_TOKENIZER_DIR="/absolute/path/to/scail-2-mlx/weights/umt5-tokenizer"
export FFMPEG="ffmpeg"
export FFPROBE="ffprobe"
```

Check the configured runtimes:

```bash
python -m scail_pipeline --json doctor
```

The same command can also be run with the SCAIL Python if that is the
environment you use to launch the app:

```bash
/absolute/path/to/scail-2-mlx/.venv/bin/python -m scail_pipeline --json doctor
```

## Start the web UI

```bash
python -m scail_pipeline serve --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>.

If the app package is installed into the SCAIL-MLX environment, this form also
works:

```bash
/absolute/path/to/scail-2-mlx/.venv/bin/python -m scail_pipeline serve --host 127.0.0.1 --port 8000
```

## Web workflow

1. Create a project.
   - Enter a project name.
   - Choose `One subject` or `Two fighters`.
   - Press **Create**.
2. Upload inputs.
   - Upload the reference image.
   - Upload the driving video.
   - For the included demo, use `demo/robot dancing.png` as the reference and
     `demo/480p.mp4` as the driving video.
3. Select and track the subject.
   - Keep the target set to **Reference image**.
   - Draw a box around the subject in the reference image.
   - Press **Run / retrack selected role**.
   - Switch the target to **Driving video**.
   - Draw a box around the subject in the video frame.
   - Press **Run / retrack selected role** again.
   - Watch the job log for `SAM3 masks ready`.
4. Build and validate masks.
   - Press **Compose masks**.
   - Press **Build preview**.
   - Press **Validate**.
   - Check the logs and validation panel before generation.
5. Generate a video.
   - For a first run, use the smallest preset resolution, `640 × 384`.
   - Set the prompt, solver, steps, frame count, and seed.
   - Press **Generate video**.
   - Estimated time, elapsed time, and completed timing appear near the job
     logs.

For two-fighter projects, repeat the reference and video box/tracking steps for
each role before composing masks.

Reference and video tracking are separate required steps. A successful
reference job creates `reference_role_<role>` artifacts only. Video composition
requires `video_role_<role>` artifacts.

If a SCAIL generation is already queued or running, **Generate video** shows
that job's saved settings. Keep it to reconnect to its logs, or explicitly
confirm replacement to cancel it and start one new job. Each job keeps an
immutable request snapshot under the project's `artifacts/scail-requests/`
directory.

The job panel keeps the final generation time visible:

- While running: elapsed wall time, estimated total time, and estimated time
  remaining.
- When finished: actual total wall time, active processing time, and stalled
  or waiting time.
- After a page refresh or server restart: the latest saved generation timing
  is restored from `data/jobs/`.

The estimate uses completed SCAIL jobs with the same solver, preferring exact
resolution/frame/step matches. A gap longer than 10 minutes between progress
events is reported as stalled or waiting time. The large **Generation completed
in** value is the end-to-end wall time for producing the final video.

The first prompt for a role may use a box, text, or clicks. Later corrections
must use clicks. Positive clicks mean “include this.” Negative clicks mean
“exclude this.”

Mask colors are fixed:

| Mode | Role | Color |
| --- | --- | --- |
| One subject | subject | white |
| Two fighters | fighter A | red |
| Two fighters | fighter B | green |
| Both | background | black |

The video mask is encoded with lossless H.264 settings and `yuv444p`. The
browser preview is a separate `yuv420p` file.

## Resolution and frame settings

Width and height must both be multiples of 32. Included presets:

- `832 × 480`
- `640 × 384`
- `480 × 832`

Custom multiples of 32 work too. SCAIL applies the same center-crop operation
to the reference, reference mask, driving video, and driving mask.

The maximum frame count must use SCAIL's `4n + 1` temporal layout, for example:

- `1`
- `33`
- `65`
- `81`

## CLI

Set a convenient Python variable first:

```bash
PY=python
```

Or, if you run this app from the SCAIL-MLX virtual environment:

```bash
PY=/absolute/path/to/scail-2-mlx/.venv/bin/python
```

Create a project with both inputs:

```bash
$PY -m scail_pipeline --json create "BJJ anime" \
  --mode two \
  --reference /absolute/path/anime-reference.png \
  --video /absolute/path/driving.mp4
```

The command returns a project ID. Coordinates below are normalized from 0 to
1. Add initial boxes:

```bash
$PY -m scail_pipeline annotate PROJECT_ID \
  --role a --target reference --box 0.05,0.08,0.42,0.84

$PY -m scail_pipeline annotate PROJECT_ID \
  --role b --target reference --box 0.52,0.08,0.42,0.84

$PY -m scail_pipeline annotate PROJECT_ID \
  --role a --target video --frame 0 --box 0.05,0.08,0.42,0.84

$PY -m scail_pipeline annotate PROJECT_ID \
  --role b --target video --frame 0 --box 0.52,0.08,0.42,0.84
```

Run SAM3 and compose:

```bash
for target in reference video; do
  for role in a b; do
    $PY -m scail_pipeline track PROJECT_ID --target "$target" --role "$role"
  done
done

$PY -m scail_pipeline compose PROJECT_ID
$PY -m scail_pipeline preview PROJECT_ID
$PY -m scail_pipeline --json validate PROJECT_ID
```

Print the exact SCAIL command without running the model:

```bash
$PY -m scail_pipeline --json command PROJECT_ID --dry-run
```

Generate:

```bash
$PY -m scail_pipeline configure PROJECT_ID \
  --prompt "Two anime fighters performing Brazilian jiu-jitsu" \
  --width 832 --height 480 --frames 65 --steps 16 --solver dpm++

$PY -m scail_pipeline generate PROJECT_ID
```

For a project with complete saved annotations, the combined command is:

```bash
$PY -m scail_pipeline run PROJECT_ID
```

## Correcting a bad frame from CLI

Add clicks to the selected role, then rerun only that role:

```bash
$PY -m scail_pipeline annotate PROJECT_ID \
  --role a --target video --frame 37 \
  --point 0.43,0.51,1 \
  --point 0.58,0.48,0

$PY -m scail_pipeline track PROJECT_ID --target video --role a
$PY -m scail_pipeline compose PROJECT_ID --target video
$PY -m scail_pipeline preview PROJECT_ID
```

## Project files

Projects live in `data/projects/<project-id>/` by default:

```text
inputs/          copied reference and video
artifacts/sam/   per-role SAM3 masks and scores
artifacts/       colored masks, previews, requests, validation, output
logs/            reserved project logs
project.json     settings, annotations, and artifact registry
```

Jobs live in `data/jobs/`. Generated data is ignored by Git.

Do not commit:

- `data/`
- model weights
- uploaded videos or reference images
- generated masks, previews, or output videos
- machine-specific virtual environments

## Testing

Fast local verification, no model weights required:

```bash
python -m unittest discover -s tests -v
python -m compileall -q scail_pipeline tests
```

Runtime smoke check:

```bash
python -m scail_pipeline --json doctor
```

Manual integration check with real SAM3 and SCAIL-MLX assets:

1. Start the web UI.
2. Create a small one-subject project.
3. Upload a reference image and short driving video.
4. Track the reference subject.
5. Switch to the driving video and track the video subject.
6. Compose masks.
7. Build preview.
8. Validate.
9. Generate a short clip, for example `33` or `65` frames.

Expected validation outcome:

- Blocking errors must be fixed before generation.
- Non-blocking warnings can be reviewed and acknowledged in the web UI.

## GitHub branch checklist

Before pushing or opening a PR:

```bash
git status --short
python -m unittest discover -s tests -v
python -m compileall -q scail_pipeline tests
python -m scail_pipeline --json doctor
```

Confirm the diff does not include generated assets:

```bash
git diff --stat
git status --ignored --short
```

Recommended commit style:

```bash
git add README.md
git commit -m "docs: prepare SAM3 SCAIL pipeline for GitHub"
git push origin feature/sam3-scail-pipeline
```

## Troubleshooting

- Runtime path missing in the web UI: run `python -m scail_pipeline --json doctor`
  and fix the missing path or executable.
- SAM3 checkpoint errors: confirm Hugging Face access and that SAM3 can build
  its video predictor in the configured SAM3 virtual environment.
- `SAM3 masks ready` followed by `video mask is missing`: confirm you tracked
  the driving video target, not only the reference image target.
- Empty mask: use a tighter box or a positive click inside the person.
- Wrong limbs or identity: move to the first bad frame, add positive/negative
  clicks, and retrack that role.
- Validation blocks generation: fix red issues. Yellow warnings can be reviewed
  and acknowledged in the web UI.
- Out of unified memory: stop ComfyUI and other model processes before SAM3 or
  SCAIL. This app already runs its own heavy jobs one at a time.
- SCAIL is slow: the existing MLX port reports about 51 minutes for a 65-frame
  832×480, 16-step clip on its documented M5 Max setup.
