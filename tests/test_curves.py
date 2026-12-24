"""Learning curves: metrics.jsonl read into columns, smoothed, and drawn."""

import json

from cambio.cli import main
from cambio.eval.curves import load_curves, smooth


def _run(tmp_path, name="r", iters=30, eval_every=10, opp="heuristic"):
    d = tmp_path / name
    d.mkdir()
    with open(d / "metrics.jsonl", "w") as f:
        for i in range(1, iters + 1):
            rec = {"iter": i, "decisions_per_game": 20.0 + i, "entropy": 1.0 / i, "v_loss": 1.4}
            if i % eval_every == 0:
                rec.update({f"vs_{opp}_rel_n{n}": i / 10 + n / 100 for n in range(2, 7)})
                rec[f"vs_{opp}_rel_mean"] = i / 10 + 0.04
            f.write(json.dumps(rec) + "\n")
    return d


def test_smooth_is_a_trailing_mean():
    assert smooth([1, 2, 3, 4, 5], 2) == [1, 1.5, 2.5, 3.5, 4.5]
    assert smooth([4.0], 10) == [4.0]


def test_load_curves_keeps_eval_points_apart(tmp_path):
    c = load_curves(_run(tmp_path))
    assert c.name == "r" and c.iters == list(range(1, 31)) and c.opponent == "heuristic"
    assert c.eval_iter == [10, 20, 30]
    assert c.rel[6] == [1.06, 2.06, 3.06]
    assert c.best() == (30, 3.04)


def test_plot_writes_a_png_for_one_run_and_several(tmp_path, capsys):
    a, b = _run(tmp_path, "a"), _run(tmp_path, "b", iters=20, opp="careful")
    main(["plot", str(a)])
    assert (a / "curves.png").stat().st_size > 10_000
    out = tmp_path / "cmp.png"
    main(["plot", str(a), str(b), "--out", str(out)])
    assert out.read_bytes()[:4] == b"\x89PNG"
    assert "b: 20 iterations, vs careful last 2.040, best 2.040 (iteration 20)" in (
        capsys.readouterr().out)
