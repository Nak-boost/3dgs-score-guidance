import hashlib
import math
from html.parser import HTMLParser
from pathlib import Path

from audit import rows, stages
from PIL import Image
from screen import base, one, read, table, two


class Check(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for key, val in attrs:
            if key in ["href", "src"] and not val.startswith("#"):
                assert Path(val).is_file() and Path(val).stat().st_size > 0, val


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


if __name__ == "__main__":
    Check().feed(Path("index.html").read_text(encoding="utf-8"))
    for n in [1, 2]:
        with Image.open(f"comparison_{n}v.png") as im:
            im.verify()
    for i, p in enumerate(stages):
        assert len(rows(p / "summary.csv")) == 48
        assert len(rows(p / "eval32/summary.csv")) == 48
        assert read(p / "checks.json")["rescored_rows"] == 3024
        for fn in ["model_0.pt", "model_1.pt", "train.pt"]:
            assert digest(p / fn) == digest((two if i >= 2 else base) / fn)
    for p in [one, two]:
        for r in rows(p / "validation.csv"):
            assert len(rows(p / "validation" / (r["run"] + ".csv"))) == 48
    for p in (two / "trials").iterdir():
        for seed in [0, 1]:
            assert (
                len(rows(p / f"loss_{seed}.csv"))
                == read(p / "config.json")["train_steps"]
            )
            assert all(
                math.isfinite(float(r["loss"])) for r in rows(p / f"loss_{seed}.csv")
            )
    assert len(rows(Path("comparison.csv"))) == 80
    assert len(rows(Path("all_methods_eval32.csv"))) == 240
    allfiles = [
        f
        for f in Path(".").rglob("*")
        if f.is_file()
        and "__pycache__" not in f.parts
        and not f.name == "manifest.csv"
        and not f.parts[0].startswith("rerun_")
    ]
    table(
        Path("manifest.csv"),
        [
            dict(file=f.as_posix(), bytes=f.stat().st_size, sha256=digest(f))
            for f in sorted(allfiles)
        ],
    )
    print(
        "OK",
        len(allfiles),
        "files;",
        round(sum(f.stat().st_size for f in allfiles) / 2**20, 2),
        "MiB",
    )
