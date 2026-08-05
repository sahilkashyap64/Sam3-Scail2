# SAM3 → SCAIL-MLX

Local Apple-silicon pipeline for:

```text
anime reference image + original driving video
                    ↓
            SAM3 correspondence masks
                    ↓
              SCAIL-MLX animation
```

It keeps SAM3/Torch and SCAIL/MLX in separate processes. The default paths
already point at:

- `/Users/kashyap/AI/sam3`
- `/Users/kashyap/AI/scail-2-mlx`
- `/Users/kashyap/AI/scail-2-mlx/weights/mlx`
- `/Users/kashyap/AI/scail-2-mlx/weights/umt5-tokenizer`

## Start the web UI

From this directory:

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m scail_pipeline doctor
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m scail_pipeline serve --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>.

## Web workflow

1. Create a one-subject or two-fighter project.
2. Upload the finished anime reference image.
3. Upload the original driving video.
4. Select the subject on the reference image with a box or positive click.
5. Run reference tracking for each role.
6. Switch to the driving video. Select each role on a clear frame.
7. Run video tracking for each role.
8. Inspect frames. On a bad frame, add positive or negative correction clicks
   and retrack only that role.
9. Compose masks, build the preview, and validate.
10. Choose output resolution, prompt, solver, steps, frames, and seed.
11. Generate the video.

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

## Resolution

Width and height must both be multiples of 32. Included presets:

- `832 × 480`
- `640 × 384`
- `480 × 832`

Custom multiples of 32 work too. SCAIL applies the same center-crop operation
to the reference, reference mask, driving video, and driving mask.

## CLI

Create a project with both inputs:

```bash
PY=/Users/kashyap/AI/scail-2-mlx/.venv/bin/python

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

## Configuration

Override defaults with environment variables:

```text
SAM3_SCAIL_DATA_ROOT
SAM3_REPO
SAM3_PYTHON
SCAIL_REPO
SCAIL_PYTHON
SCAIL_WEIGHTS_DIR
SCAIL_TOKENIZER_DIR
FFMPEG
FFPROBE
```

Run `python -m scail_pipeline --json doctor` after changing paths.

## Troubleshooting

- SAM3 checkpoint errors: confirm Hugging Face access and that SAM3 can build
  its video predictor in `/Users/kashyap/AI/sam3/.venv`.
- Empty mask: use a tighter box or a positive click inside the person.
- Wrong limbs or identity: move to the first bad frame, add positive/negative
  clicks, and retrack that role.
- Validation blocks generation: fix red issues. Yellow warnings can be reviewed
  and acknowledged in the web UI.
- Out of unified memory: stop ComfyUI and other model processes before SAM3 or
  SCAIL. This app already runs its own heavy jobs one at a time.
- SCAIL is slow: the existing MLX port reports about 51 minutes for a 65-frame
  832×480, 16-step clip on its documented M5 Max setup.

## Tests

```bash
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest discover -s tests -v
/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m compileall -q scail_pipeline tests
```
