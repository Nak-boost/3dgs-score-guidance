"""Resolution study. Reuse the selected training run and freeze the solver."""

import compact
from evaluate import run
from screen import copy_train, put, read, table, three, two

if __name__ == "__main__":
    assert (two / "timing.json").exists()
    three.mkdir(exist_ok=True)
    table(three / "numerical_check.csv", compact.verify())
    cfg = read(two / "config.json")
    for size in [64, 128]:
        p = three / f"r{size}"
        copy_train(two, p)
        put(p / "config.json", dict(cfg, size=size, pixel_weight=(32 / size) ** 2))
        put(
            p / "selection.json",
            dict(
                run=read(two / "selection.json")["run"],
                weights_from=str(two),
                resolution=size,
            ),
        )
        print("Starting", p, flush=True)
        run(p, 7)
