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


if __name__ == "__main__":
    unittest.main()
