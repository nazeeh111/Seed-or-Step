"""Publication figures must work from a new checkout and survive interruptions."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class TestFigures(unittest.TestCase):
    def test_empty_cache_renders_with_bundled_font(self):
        # Font discovery only runs on first import. Neither reuse the interpreter
        # nor inherit the developer's font cache or opt-out.
        code = """
import sys
from pathlib import Path
from study.plots import frame, mpl, render
from matplotlib.font_manager import findfont

if not Path(findfont("DejaVu Sans")).is_relative_to(mpl.get_data_path()):
    raise RuntimeError("Figure depends on a host font")
fig, axes = frame()
axes[0].set_title("First run")
render(fig, Path(sys.argv[1]))
"""
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "chart.pdf"
            env = dict(os.environ, MPLCONFIGDIR=tmp)
            env.pop("MPL_IGNORE_SYSTEM_FONTS", None)
            subprocess.run(
                [sys.executable, "-B", "-c", code, str(target)],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                check=True,
            )
            self.assertTrue(target.read_bytes().rstrip().endswith(b"%%EOF"))

    def test_incomplete_render_preserves_existing_figure(self):
        from study.plots import render

        class Interrupted:
            def savefig(self, fh, **options):
                fh.write(b"%PDF-")
                raise InterruptedError()

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "figure.pdf"
            path.write_bytes(b"already published")
            with self.assertRaises(InterruptedError):
                render(Interrupted(), path)
            self.assertEqual(path.read_bytes(), b"already published")
