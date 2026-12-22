import csv
import json
from pathlib import Path

import numpy as np
import pytest

import ppsdesign as pps
from ppsdesign.cli import main


ROOT = Path(__file__).resolve().parents[1]


def report(args, capsys):
    main([*args, "--json"])
    return json.loads(capsys.readouterr().out, parse_constant=lambda v: pytest.fail(f"Non-JSON value: {v}"))


def test_alias_between_grid_points_has_no_finite_budget(capsys):
    result = report(["check", "--times", "0,3,6", "--anisotropy", "0.6", "--cells", "100",
                     "--domain=-90,90", "--band", "30,130", "--deg"], capsys)
    assert result["exact_aliases"] == pytest.approx([60, 120, 180])
    assert result["at_rate_difference"] == pytest.approx(60)
    assert result["smallest_kl_in_band"] == 0
    assert result["cells_to_exclude_worst_rival"]["most_powerful_test"] is None
    assert list(pps.exact_aliases([0, 3+1e-10, 6], [1]*3, np.pi)) == []


def test_budget_units_in_quickstart(capsys):
    result = report(["cells", "--times", "0,2.5833333333333335,6", "--anisotropy", "0.6",
                     "--rival", "60", "--deg"], capsys)
    assert result["most_powerful_test"] == {"total": 69, "per_visit": [23]*3}
    assert result["lower_bound_any_valid_set"] == {"total": 36, "per_visit": [12]*3}
    assert result["lower_bound_reflection"] == {"total": 54, "per_visit": [18]*3}


def test_check_requires_one_count_and_anisotropy_per_time(capsys):
    with pytest.raises(SystemExit) as error:
        main(["check", "--times", "0,1,2", "--anisotropy", "0.2,0.2", "--cells", "1,1",
              "--domain=-90,90", "--deg"])
    assert error.value.code == 2
    assert "per visit" in capsys.readouterr().err


def test_robust_design_labels_the_model_used_for_diagnostics(capsys):
    args = ["design", "--start", "0", "--stop", "1", "--step", "0.25", "--visits", "3",
            "--total-cells", "300", "--epsilon", "0.18", "--domain=-90,90", "--deg", "--top", "1"]
    for damping in ("0.35,0.9,1.6", "1.6,0.9,0.35"):
        result = report([*args, "--damping", damping], capsys)
        assert result["summary_damping"] == float(damping.split(",")[0])


def test_personal_pilot_to_targeted_design(tmp_path, capsys):
    dest = tmp_path / "pilot.csv"
    main(["pilot", "--input", str(ROOT / "examples/pilot-cells.csv"), "--output", str(dest)])
    capsys.readouterr()
    with dest.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["n_pilot"]) for r in rows] == [8, 8, 8]
    assert float(rows[0]["anisotropy"]) == pytest.approx(0.6)
    result = report(["design", "--start", "0", "--stop", "6", "--step", "1", "--visits", "3",
                     "--total-cells", "19", "--domain=-90,90", "--deg", "--band", "60,60",
                     "--anisotropy-table", str(dest), "--objective", "maximin", "--top", "1"], capsys)
    assert result["candidates"] == 5
    best, = result["best"]
    assert sum(best["counts"]) == 19 and best["smallest_kl_in_band"] > 0


def test_pilot_diagnostics_and_translation():
    x = np.array([2, -2, 0, 0])
    y = np.array([0, 0, 1, -1])
    assert pps.pilot_profile([1]*4, x+4, y-5) == [(1.0, 0.6, 4)]
    for bad in (x, [1]*4, [np.nan]*4):
        with pytest.raises(ValueError):
            pps.pilot_profile([1]*4, x, bad)


def test_certificate_cli(capsys):
    result = report(["certify", "--times", "0.5,1.3333333333333333,1.5", "--rival", "60",
                     "--deg", "--weights", "32.26046489047341,24.86782364763247,27.60606113635546",
                     "--counts", "34,0,38"], capsys)
    assert result["score"] == pytest.approx(7.4454440654, abs=1e-8)
    assert result["outside_support_upper_bound"] < result["score"] <= result["upper_bound"]
