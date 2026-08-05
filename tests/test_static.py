import unittest
from pathlib import Path


class StaticUiTests(unittest.TestCase):
    def test_ui_has_required_workflow_controls(self):
        html = Path("scail_pipeline/static/index.html").read_text()
        for control in [
            "reference-upload",
            "video-upload",
            "role-select",
            "annotation-canvas",
            "track-button",
            "validate-button",
            "generate-button",
        ]:
            self.assertIn(f'id="{control}"', html)

    def test_javascript_uses_pipeline_endpoints(self):
        script = Path("scail_pipeline/static/app.js").read_text()
        for endpoint in ["/api/projects", "/annotations", "/sam/", "/compose/", "/validate", "/generate"]:
            self.assertIn(endpoint, script)

    def test_generate_handles_active_job_confirmation_and_overwrite(self):
        script = Path("scail_pipeline/static/app.js").read_text()
        for token in [
            "active_generation",
            "active_job",
            "formatGenerationSettings",
            "window.confirm",
            "overwrite=true",
            "pollJob",
            "target_w",
            "target_h",
            "max_frames",
            "solver",
            "steps",
            "seed",
            "guide_scale",
            "shift",
            "segment_len",
            "segment_overlap",
            "prompt",
        ]:
            self.assertIn(token, script)

    def test_ui_displays_live_and_completed_generation_timing(self):
        html = Path("scail_pipeline/static/index.html").read_text()
        script = Path("scail_pipeline/static/app.js").read_text()
        style = Path("scail_pipeline/static/style.css").read_text()
        for control in ["job-timing-primary", "job-timing-secondary"]:
            self.assertIn(f'id="{control}"', html)
        for token in [
            "formatDuration",
            "renderJobTiming",
            "Generating for",
            "Generation completed in",
            "Estimated total",
            "Active processing",
            "Stalled / waiting",
            "/generations/latest",
            "generation_not_found",
        ]:
            self.assertIn(token, script)
        self.assertIn(".job-timing-primary", style)


if __name__ == "__main__":
    unittest.main()
