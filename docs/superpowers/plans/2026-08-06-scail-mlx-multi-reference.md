# SCAIL-MLX Multi-Reference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port official SCAIL-2 experimental multi-reference inference to the MLX runtime, verify numerical parity, and then expose paired extra-reference image/mask inputs in the SAM3 web pipeline.

**Architecture:** First port the official PyTorch tensor path into `/Users/kashyap/AI/scail-2-mlx` without changing model weights or existing single-reference behavior. Extra images are VAE-encoded, extra semantic masks use the existing 28-channel compressor, and their tokens are prepended with the official additional-reference RoPE shifts. Only after CLI and model parity pass should the web pipeline store, validate, mask, and pass ordered reference pairs.

**Tech Stack:** Python 3.12, MLX, NumPy, Pillow, PyTorch oracle tests, FastAPI, SAM3, unittest/pytest

## Global Constraints

- Preserve bit-level behavior of generation when no additional references are supplied.
- Require equal-length ordered image and mask lists; neither list may appear alone.
- Reproduce the vendored official implementation under `/Users/kashyap/AI/scail-2-mlx/refs/SCAIL-2` rather than inventing new semantics.
- Keep the main reference as the only CLIP visual input, matching official SCAIL-2.
- Use the same target crop and resolution for every main and additional image/mask.
- Do not alter or reconvert model weights; existing patch embeddings are reused.
- Treat the feature as experimental and warn that extra references can increase runtime, memory use, and artifacts.

---

### Task 1: MLX CLI and paired-input validation

**Files:**
- Modify: `/Users/kashyap/AI/scail-2-mlx/scripts/generate.py`
- Create: `/Users/kashyap/AI/scail-2-mlx/tests/smoke/test_multi_reference_cli.py`

**Interfaces:**
- Consumes: existing `_load_image(path, target_h, target_w)`.
- Produces: `args.additional_ref_image: list[str] | None` and `args.additional_ref_mask_image: list[str] | None`, passed as equally sized MLX image lists to `SCAIL2Pipeline.generate()`.

- [ ] **Step 1: Write failing parser/validation tests** covering no extras, images without masks, masks without images, unequal lengths, and two valid pairs.
- [ ] **Step 2: Run the focused test** with `.venv/bin/python -m pytest tests/smoke/test_multi_reference_cli.py -q`; verify failure because the arguments do not exist.
- [ ] **Step 3: Add both `nargs="+"` arguments**, validate paired presence and equal lengths, load every pair with `_load_image`, and pass both lists to `pipeline.generate()`.
- [ ] **Step 4: Rerun the focused test** and verify every validation case passes.
- [ ] **Step 5: Commit** with `git commit -m "feat: accept paired multi-reference inputs"`.

### Task 2: Additional-reference RoPE and model token path

**Files:**
- Modify: `/Users/kashyap/AI/scail-2-mlx/scail2_mlx/modules/model_scail2.py`
- Modify: `/Users/kashyap/AI/scail-2-mlx/tests/parity/test_rope_parity.py`
- Modify: `/Users/kashyap/AI/scail-2-mlx/tests/parity/test_model_forward_parity.py`

**Interfaces:**
- Consumes: `additional_ref_latents: list[mx.array] | None` and `additional_ref_masks: list[mx.array] | None`.
- Produces: an embedded prefix of additional-reference tokens and official-compatible RoPE coordinates; generated-video output shape remains unchanged.

- [ ] **Step 1: Add failing RoPE parity cases** for one and three additional references in animation and replacement modes, using the vendored PyTorch functions as the oracle.
- [ ] **Step 2: Run `test_rope_parity.py`** and verify the additional-reference cases fail because MLX cannot split or position the prefix.
- [ ] **Step 3: Port `rope_apply_additional_ref()` and the four-part sequence split**: `[additional refs | main ref | video | pose]`, including `additional_ref_length` assertions.
- [ ] **Step 4: Add `additional_ref_count` to temporal offsets** and reproduce official `rope_T_shift`, `rope_H_shift`, and `rope_W_shift` dictionaries exactly.
- [ ] **Step 5: Rerun RoPE parity tests** and require the existing `1e-4` tolerance.
- [ ] **Step 6: Add failing tiny-model forward parity cases** with one and three extra latent/mask frames.
- [ ] **Step 7: Extend `SCAIL2Model.__call__()`** to validate paired tensors, apply I2V known-reference channels, embed image and mask prefixes, prepend them, pass their length to every block, and unpatchify with `additional_ref_length + ref_length`.
- [ ] **Step 8: Run full model-forward parity tests** and verify existing no-extra-reference cases remain unchanged.
- [ ] **Step 9: Commit** with `git commit -m "feat: port multi-reference model conditioning"`.

### Task 3: Pipeline VAE/mask encoding and segmented generation

**Files:**
- Modify: `/Users/kashyap/AI/scail-2-mlx/scail2_mlx/scail.py`
- Create: `/Users/kashyap/AI/scail-2-mlx/tests/parity/test_multi_reference_pipeline.py`
- Modify: `/Users/kashyap/AI/scail-2-mlx/tests/parity/test_batched_cfg_parity.py`

**Interfaces:**
- Consumes: `additional_ref_imgs: list[mx.array] | None` and `additional_ref_mask_imgs: list[mx.array] | None`, each image shaped `[3,H,W]` in `[-1,1]`.
- Produces: concatenated additional image latents and 28-channel mask latents supplied to conditional and unconditional calls for every video segment.

- [ ] **Step 1: Add failing input-contract tests** for missing masks, mask-only input, unequal list lengths, and correctly paired lists.
- [ ] **Step 2: Run the focused pipeline tests** and verify failure because `generate()` has no extra-reference parameters.
- [ ] **Step 3: Extend `SCAIL2Pipeline.generate()` validation and normalization** while leaving `None/None` as the unchanged legacy path.
- [ ] **Step 4: VAE-encode each extra image**, compress its paired RGB mask with `extract_and_compress_mask_to_latent()`, and concatenate both collections along latent time.
- [ ] **Step 5: Pass the optional tensors through conditional, unconditional, sequential-CFG, batched-CFG, and every segmented-generation call.**
- [ ] **Step 6: Add PyTorch-oracle parity tests** for encoded shapes, concatenation order, sequential CFG, and batched CFG.
- [ ] **Step 7: Run all MLX parity and smoke tests** with `.venv/bin/python -m pytest tests/parity tests/smoke -q`.
- [ ] **Step 8: Commit** with `git commit -m "feat: encode additional references in MLX pipeline"`.

### Task 4: Real MLX inference validation

**Files:**
- Modify: `/Users/kashyap/AI/scail-2-mlx/README.md`

**Interfaces:**
- Consumes: the official `examples/animation_003_multi_ref` input set and existing MLX weights.
- Produces: a probeable output video plus recorded peak memory, duration, and comparison notes.

- [ ] **Step 1: Run a short no-extra-reference regression generation** with a fixed seed and record output frame count and hash/reference statistics.
- [ ] **Step 2: Run the same short generation with one extra reference pair** and confirm the CLI reaches sampling and writes a probeable video.
- [ ] **Step 3: Run the official three-extra-reference example** at a reduced supported resolution and frame count before attempting a full-length render.
- [ ] **Step 4: Compare output validity, duration, and peak unified memory** against the no-extra-reference run; document that visual improvement is not guaranteed.
- [ ] **Step 5: Add CLI usage and mask-semantics documentation** to the MLX README.
- [ ] **Step 6: Commit** with `git commit -m "docs: document experimental multi-reference inference"`.

### Task 5: SAM3 web-pipeline integration

**Files:**
- Modify: `scail_pipeline/models.py`
- Modify: `scail_pipeline/store.py`
- Modify: `scail_pipeline/api.py`
- Modify: `scail_pipeline/scail.py`
- Modify: `scail_pipeline/static/index.html`
- Modify: `scail_pipeline/static/app.js`
- Modify: `scail_pipeline/static/style.css`
- Modify: `tests/test_store.py`
- Modify: `tests/test_api.py`
- Modify: `tests/test_scail.py`
- Modify: `tests/test_static.py`

**Interfaces:**
- Consumes: ordered additional-reference records containing an image path, composed semantic-mask path, name, and stable ID.
- Produces: ordered `--additional-ref-image` and `--additional-ref-mask-image` CLI lists in the immutable SCAIL request.

- [ ] **Step 1: Add failing project round-trip tests** for adding, removing, and reordering additional-reference records without invalidating unrelated driving-video tracks.
- [ ] **Step 2: Extend project persistence and upload endpoints** so every extra reference has its own input directory and artifact namespace.
- [ ] **Step 3: Add failing SAM3/compose tests** proving each extra reference receives a semantic mask using colors consistent with the main reference and driving video.
- [ ] **Step 4: Extend validation** to reject missing pair members, stale masks, inconsistent dimensions, and unpaired CLI lists.
- [ ] **Step 5: Add failing command tests**, then emit both additional-reference flags in matching saved order.
- [ ] **Step 6: Add UI controls** to upload, label, mask, preview, reorder, and remove extra references; display an experimental quality/memory warning.
- [ ] **Step 7: Run all pipeline tests**, Python compilation, JavaScript syntax checking, and a fake-worker end-to-end request test.
- [ ] **Step 8: Commit** with `git commit -m "feat: add multi-reference web workflow"`.

## Final Verification

- [ ] Run MLX parity and smoke suites with zero, one, and three extra references.
- [ ] Run `/Users/kashyap/AI/scail-2-mlx/.venv/bin/python -m unittest discover -s tests -v` in this pipeline repository.
- [ ] Confirm legacy single-reference command output is unchanged.
- [ ] Confirm every extra image is positionally paired with its mask in the immutable request JSON.
- [ ] Confirm generated output passes `ffprobe` and record total time plus peak memory.
