import sys
import tempfile
import unittest
from pathlib import Path

from scail_pipeline.config import Settings


class SettingsTests(unittest.TestCase):
    def test_virtualenv_python_symlink_is_not_resolved(self):
        with tempfile.TemporaryDirectory() as root:
            link = Path(root) / "venv" / "bin" / "python"
            link.parent.mkdir(parents=True)
            link.symlink_to(sys.executable)
            settings = Settings(data_root=Path(root) / "data", sam_python=link, scail_python=link)
            self.assertEqual(settings.sam_python, link.absolute())
            self.assertEqual(settings.scail_python, link.absolute())


if __name__ == "__main__":
    unittest.main()
