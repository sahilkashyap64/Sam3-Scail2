const state = { project: null, target: "reference", role: "subject", frame: 0, tool: "positive", image: new Image(), dragStart: null, activeJob: null };
const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const type = response.headers.get("content-type") || "";
  const payload = type.includes("json") ? await response.json() : await response.text();
  if (!response.ok) {
    const detail = payload.detail || payload;
    const error = new Error(detail.message || JSON.stringify(detail));
    error.detail = detail;
    throw error;
  }
  return payload;
}

function log(message, clear = false) {
  const output = $("job-log");
  if (clear) output.textContent = "";
  output.textContent += `${message}\n`;
  output.scrollTop = output.scrollHeight;
}

function formatDuration(seconds) {
  if (!Number.isFinite(seconds)) return "unknown";
  const total = Math.max(0, Math.round(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const remainder = total % 60;
  if (hours) return `${hours}h ${String(minutes).padStart(2, "0")}m ${String(remainder).padStart(2, "0")}s`;
  if (minutes) return `${minutes}m ${String(remainder).padStart(2, "0")}s`;
  return `${remainder}s`;
}

function renderJobTiming(job) {
  const primary = $("job-timing-primary");
  const secondary = $("job-timing-secondary");
  if (!job || job.kind !== "scail" || !job.timing) {
    primary.textContent = "";
    secondary.textContent = "";
    return;
  }
  const timing = job.timing;
  if (job.status === "queued") primary.textContent = "Generation queued";
  else if (job.status === "running") primary.textContent = `Generating for ${formatDuration(timing.elapsed_seconds)}`;
  else if (job.status === "succeeded") primary.textContent = `Generation completed in ${formatDuration(timing.elapsed_seconds)}`;
  else if (job.status === "failed") primary.textContent = `Generation failed after ${formatDuration(timing.elapsed_seconds)}`;
  else primary.textContent = `Generation cancelled after ${formatDuration(timing.elapsed_seconds)}`;

  const details = [];
  if (timing.estimated_total_seconds != null) details.push(`Estimated total: ${formatDuration(timing.estimated_total_seconds)}`);
  if (job.status === "running" && timing.estimated_remaining_seconds != null) {
    details.push(`Estimated remaining: ${formatDuration(timing.estimated_remaining_seconds)}`);
  }
  if (["succeeded", "failed", "cancelled"].includes(job.status)) {
    details.push(`Active processing: ${formatDuration(timing.active_seconds)}`);
    details.push(`Stalled / waiting: ${formatDuration(timing.stalled_seconds)}`);
  }
  secondary.textContent = details.join(" · ");
}

async function loadLatestGenerationTiming(projectId) {
  try {
    const job = await api(`/api/projects/${projectId}/generations/latest`);
    if (state.project?.id !== projectId || state.activeJob === job.id) return;
    renderJobTiming(job);
    if (["queued", "running"].includes(job.status)) {
      pollJob(job.id).catch((error) => log(`ERROR: ${error.message}`));
    }
  } catch (error) {
    if (error.detail?.code !== "generation_not_found") throw error;
  }
}

async function checkRuntimes() {
  const config = await api("/api/config");
  const ready = config.sam_ready && config.scail_ready && config.weights_ready && config.tokenizer_ready;
  const status = $("runtime-status");
  status.textContent = ready ? "SAM3 + SCAIL ready" : "Runtime path missing";
  status.className = `status ${ready ? "good" : "bad"}`;
}

async function loadProjects(selected = "") {
  const projects = await api("/api/projects");
  const select = $("project-select");
  select.innerHTML = '<option value="">New project…</option>';
  projects.forEach((project) => select.add(new Option(project.name, project.id)));
  if (selected) select.value = selected;
}

async function createProject() {
  const project = await api("/api/projects", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: $("project-name").value || "Untitled", mode: $("mode-select").value })
  });
  await loadProjects(project.id);
  setProject(project);
}

async function refreshProject() {
  if (!state.project) return;
  setProject(await api(`/api/projects/${state.project.id}`));
}

function setProject(project) {
  state.project = project;
  renderJobTiming(null);
  $("annotation-step").classList.toggle("disabled", !(project.reference_path && project.video_path));
  $("mask-step").classList.remove("disabled");
  $("generation-step").classList.remove("disabled");
  const roles = project.roles;
  $("role-select").innerHTML = roles.map((role) => `<option value="${role}">${role === "subject" ? "Subject (white)" : `Fighter ${role.toUpperCase()} (${role === "a" ? "red" : "green"})`}</option>`).join("");
  if (!roles.includes(state.role)) state.role = roles[0];
  $("role-select").value = state.role;
  const info = project.video_info;
  $("media-info").textContent = info ? `${info.width}×${info.height} · ${info.fps.toFixed(3)} fps · ${info.frame_count} frames` : "Add both files.";
  if (info) {
    $("frame-index").max = Math.max(0, info.frame_count - 1);
    $("max-frames").max = info.frame_count;
    $("max-frames").value = project.generation.max_frames;
  }
  if (project.artifacts.preview) $("mask-preview").src = `/api/artifacts/${project.id}/preview?t=${Date.now()}`;
  if (project.artifacts.output) $("output-video").src = `/api/artifacts/${project.id}/output?t=${Date.now()}`;
  loadLatestGenerationTiming(project.id).catch((error) => log(`ERROR: ${error.message}`));
  loadCanvasImage();
}

async function upload(kind) {
  if (!state.project) return log("Create project first.");
  const input = kind === "reference" ? $("reference-upload") : $("video-upload");
  if (!input.files.length) return;
  const form = new FormData();
  form.append("file", input.files[0]);
  log(`Uploading ${kind}…`, true);
  setProject(await api(`/api/projects/${state.project.id}/${kind}`, { method: "POST", body: form }));
  log(`${kind} ready.`);
}

function loadCanvasImage() {
  if (!state.project) return;
  const source = state.target === "reference"
    ? `/api/projects/${state.project.id}/reference-file?t=${Date.now()}`
    : `/api/projects/${state.project.id}/frames/${state.frame}?t=${Date.now()}`;
  state.image.onload = drawCanvas;
  state.image.onerror = () => { const ctx = $("annotation-canvas").getContext("2d"); ctx.clearRect(0, 0, 832, 480); };
  state.image.src = source;
}

function drawCanvas() {
  const canvas = $("annotation-canvas");
  canvas.width = state.image.naturalWidth;
  canvas.height = state.image.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(state.image, 0, 0);
  if (!state.project) return;
  state.project.annotations
    .filter((item) => item.target === state.target && item.frame_index === state.frame)
    .forEach((item) => {
      const color = item.role === "a" ? "#ff3c3c" : item.role === "b" ? "#42f56c" : "#ffffff";
      ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = Math.max(2, canvas.width / 400);
      if (item.box) ctx.strokeRect(item.box[0] * canvas.width, item.box[1] * canvas.height, item.box[2] * canvas.width, item.box[3] * canvas.height);
      (item.points || []).forEach((point, index) => {
        ctx.beginPath(); ctx.arc(point[0] * canvas.width, point[1] * canvas.height, 7, 0, Math.PI * 2);
        if (item.labels[index]) ctx.fill(); else { ctx.strokeStyle = "#ffcf4a"; ctx.stroke(); }
      });
    });
}

function normalizedPointer(event) {
  const canvas = $("annotation-canvas");
  const rect = canvas.getBoundingClientRect();
  return [Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)), Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height))];
}

async function saveAnnotation(extra) {
  const payload = { role: state.role, target: state.target, frame_index: state.frame, points: [], labels: [], text: "", ...extra };
  setProject(await api(`/api/projects/${state.project.id}/annotations`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload)
  }));
}

async function canvasDown(event) {
  if (!state.project) return;
  const point = normalizedPointer(event);
  if (state.tool === "box") state.dragStart = point;
  else await saveAnnotation({ points: [point], labels: [state.tool === "positive" ? 1 : 0] });
}

async function canvasUp(event) {
  if (state.tool !== "box" || !state.dragStart) return;
  const end = normalizedPointer(event), start = state.dragStart;
  state.dragStart = null;
  const box = [Math.min(start[0], end[0]), Math.min(start[1], end[1]), Math.abs(end[0] - start[0]), Math.abs(end[1] - start[1])];
  if (box[2] > .002 && box[3] > .002) await saveAnnotation({ box, text: $("sam-text").value });
}

async function undoAnnotation() {
  const matches = state.project.annotations.filter((item) => item.role === state.role && item.target === state.target && item.frame_index === state.frame);
  if (!matches.length) return;
  const last = matches[matches.length - 1];
  setProject(await api(`/api/projects/${state.project.id}/annotations/${last.id}`, { method: "DELETE" }));
}

async function runTrack() {
  const job = await api(`/api/projects/${state.project.id}/sam/${state.target}/${state.role}`, { method: "POST" });
  pollJob(job.id);
}

async function pollJob(jobId) {
  state.activeJob = jobId; $("cancel-job").disabled = false; $("progress-bar").style.width = "0"; log("Job started.", true);
  let cursor = 0;
  while (state.activeJob === jobId) {
    const batch = await api(`/api/jobs/${jobId}/events?after=${cursor}`);
    batch.events.forEach((event) => { cursor = event.sequence; if (event.message) log(event.message); if (event.progress != null) $("progress-bar").style.width = `${event.progress * 100}%`; });
    const job = await api(`/api/jobs/${jobId}`);
    renderJobTiming(job);
    if (["succeeded", "failed", "cancelled"].includes(job.status)) {
      log(`${job.status}: ${job.message}`); state.activeJob = null; $("cancel-job").disabled = true; await refreshProject(); break;
    }
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
}

async function composeMasks() { setProject(await api(`/api/projects/${state.project.id}/compose/all`, { method: "POST" })); log("Masks composed."); }
async function buildPreview() { setProject(await api(`/api/projects/${state.project.id}/preview`, { method: "POST" })); log("Preview ready."); }
async function validateMasks() {
  const report = await api(`/api/projects/${state.project.id}/validate`, { method: "POST" });
  $("validation-results").innerHTML = report.issues.length ? report.issues.map((issue) => `<div class="issue ${issue.blocking ? "blocking" : ""}">${issue.blocking ? "BLOCK" : "WARN"}: ${issue.message}</div>`).join("") : '<div class="issue">PASS: masks are ready.</div>';
  return report;
}

function generationPayload() { return { prompt: $("generation-prompt").value, target_w: Number($("target-width").value), target_h: Number($("target-height").value), max_frames: Number($("max-frames").value), solver: $("solver").value, steps: Number($("steps").value), seed: Number($("seed").value), guide_scale: 5, shift: 5, segment_len: 81, segment_overlap: 5 }; }
async function saveGeneration() { setProject(await api(`/api/projects/${state.project.id}/generation`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(generationPayload()) })); }
async function showCommand() { await saveGeneration(); const result = await api(`/api/projects/${state.project.id}/command`); $("command-view").textContent = result.command.map((part) => JSON.stringify(part)).join(" "); }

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

async function generate() {
  const button = $("generate-button");
  button.disabled = true;
  try {
    await saveGeneration();
    if ($("acknowledge-warnings").checked) {
      await api(`/api/projects/${state.project.id}/acknowledge-warnings`, { method: "POST" });
    }
    try {
      const job = await api(`/api/projects/${state.project.id}/generate`, { method: "POST" });
      pollJob(job.id);
    } catch (error) {
      if (error.detail?.code !== "active_generation") throw error;
      const active = error.detail.details.active_job;
      const summary = formatGenerationSettings(error.detail.details.settings);
      log(`Active generation: ${active.status} (${(active.progress * 100).toFixed(1)}%)\n${summary}`, true);
      const replace = window.confirm(
        `A generation is already ${active.status}.\n\n${summary}\n\nCancel it and start a new generation?`
      );
      if (!replace) {
        if (state.activeJob !== active.id) pollJob(active.id);
        return;
      }
      const replacement = await api(
        `/api/projects/${state.project.id}/generate?overwrite=true`,
        { method: "POST" }
      );
      pollJob(replacement.id);
    }
  } finally {
    button.disabled = false;
  }
}

function guard(action) { return async (...args) => { try { await action(...args); } catch (error) { log(`ERROR: ${error.message}`); } }; }

$("create-project").onclick = guard(createProject);
$("project-select").onchange = guard(async (event) => { if (event.target.value) setProject(await api(`/api/projects/${event.target.value}`)); });
$("reference-upload").onchange = guard(() => upload("reference"));
$("video-upload").onchange = guard(() => upload("video"));
$("target-select").onchange = (event) => { state.target = event.target.value; $("frame-index").disabled = state.target === "reference"; state.frame = state.target === "reference" ? 0 : Number($("frame-index").value); loadCanvasImage(); };
$("role-select").onchange = (event) => { state.role = event.target.value; drawCanvas(); };
$("frame-index").onchange = (event) => { state.frame = Number(event.target.value); loadCanvasImage(); };
document.querySelectorAll(".tool").forEach((button) => button.onclick = () => { document.querySelectorAll(".tool").forEach((item) => item.classList.remove("active")); button.classList.add("active"); state.tool = button.dataset.tool; });
$("annotation-canvas").onpointerdown = guard(canvasDown); $("annotation-canvas").onpointerup = guard(canvasUp);
$("text-prompt").onclick = guard(() => saveAnnotation({ text: $("sam-text").value }));
$("undo-annotation").onclick = guard(undoAnnotation); $("track-button").onclick = guard(runTrack);
$("compose-button").onclick = guard(composeMasks); $("preview-button").onclick = guard(buildPreview); $("validate-button").onclick = guard(validateMasks);
$("show-command").onclick = guard(showCommand); $("generate-button").onclick = guard(generate);
$("cancel-job").onclick = guard(async () => { if (state.activeJob) await api(`/api/jobs/${state.activeJob}/cancel`, { method: "POST" }); });
$("resolution-preset").onchange = (event) => { if (event.target.value !== "custom") { const [width, height] = event.target.value.split("x"); $("target-width").value = width; $("target-height").value = height; } };

Promise.all([checkRuntimes(), loadProjects()]).catch((error) => log(`ERROR: ${error.message}`));
