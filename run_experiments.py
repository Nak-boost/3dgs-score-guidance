"""Independent run directories for the staged study and Gaussian budget comparisons."""

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "experiments"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["complex", "bike", "stages"])
    parser.add_argument(
        "--workers",
        type=int,
        choices=(1, 2, 3),
        default=3,
        help="Concurrent category jobs for the complex comparison",
    )
    args = parser.parse_args()
    out = (
        ROOT
        / "outputs"
        / (args.study + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    )
    out.mkdir(parents=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUTF8="1")
    print("Run directory:", out, flush=True)

    def invoke(*cmd):
        subprocess.run([sys.executable, "-u", *cmd], cwd=out, env=env, check=True)

    if args.study == "complex":
        invoke(SCRIPTS / "complex_run.py", "--workers", str(args.workers))
        invoke(SCRIPTS / "complex_report.py")
    elif args.study == "bike":
        shutil.copy2(SCRIPTS / "viewer.html", out)
        for name in ["bike.py", "show.py"]:
            invoke(SCRIPTS / name)
    else:
        shutil.copy2(SCRIPTS / "README.md", out)
        invoke("-m", "score_guidance")
        (out / "outputs").rename(out / "00_baseline")
        for name, *argv in [
            ("screen.py",),
            ("evaluate.py", "01_solver"),
            ("training.py",),
            ("evaluate.py", "02_training"),
            ("resolution.py",),
            ("check_highres.py",),
            ("audit.py",),
            ("present.py",),
            ("verify_files.py",),
        ]:
            invoke(SCRIPTS / name, *argv)
    print("Report:", out / "index.html")


if __name__ == "__main__":
    main()
