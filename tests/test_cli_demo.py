import os
import subprocess
import sys

from conftest import ROOT
from originskit import plotting


def test_threshold_and_gs_cli():
    r = subprocess.run([sys.executable, "-m", "originskit", "threshold"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "0.022763" in r.stdout
    r = subprocess.run([sys.executable, "-m", "originskit", "gs-sweep", "--nF", "3", "--nk", "2", "--steps", "1500"],
                       cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "F \\ k" in r.stdout


def test_error_catastrophe_plot(tmp_path):
    p = plotting.plot_error_catastrophe(str(tmp_path))
    assert os.path.getsize(p) > 20_000
