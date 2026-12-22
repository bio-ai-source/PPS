"""Unit tests for directed (360-degree) readout support across API and CLI."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import ppsdesign as pps
from ppsdesign.cli import main

ROOT = Path(__file__).resolve().parents[1]


def _load_mean_theory():
    path = ROOT / "reproduction/model-extensions/mean_theory.py"
    spec = importlib.util.spec_from_file_location("mean_theory", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cli_json(args, capsys):
    main([*args, "--json"])
    return json.loads(capsys.readouterr().out)


def test_directed_formulas_match_mean_theory():
    mt = _load_mean_theory()
    times = np.array([0.0, 4.0, 14.0, 22.0])
    counts = np.array([100.0, 150.0, 80.0, 120.0])
    snr = np.array([0.4, 0.6, 0.25, 0.5])
    w = pps.directed_information(counts, snr)
    np.testing.assert_allclose(w, mt.mean_weights(counts, np.ones_like(counts), snr))

    gaps = np.linspace(0.0, 2.0, 25)
    np.testing.assert_allclose(
        pps.separation(gaps, times, w, readout="directed"),
        mt.psi_mean(gaps, times, w),
        rtol=1e-12, atol=1e-12,
    )
    assert pps.effective_information(times, w, readout="directed") == pytest.approx(
        mt.local_information(times, w, 1), rel=1e-12
    )

    # Pair certificate lower-bounds Psi(h)/h^2 across the entire domain width
    width = np.deg2rad(45.0)
    cert = pps.pair_certificate(times, w, width, readout="directed")
    h_grid = np.linspace(1e-4, width, 4096)
    ratios = pps.separation(h_grid, times, w, readout="directed") / h_grid**2
    assert 0 < cert <= ratios.min() + 1e-12 <= pps.effective_information(times, w, readout="directed") + 1e-12


def test_directed_aliases_and_cells_needed():
    # Every 24 h aliases 15, 30, 45 deg/h in directed (360-deg) mode
    w = pps.directed_information([100, 100, 100], [0.5, 0.5, 0.5])
    aliases = np.rad2deg(pps.exact_aliases([0, 24, 48], w, np.deg2rad(45.0), readout="directed"))
    np.testing.assert_allclose(aliases, [15.0, 30.0, 45.0], atol=1e-9)
    total, counts = pps.cells_needed(
        [0, 24, 48], None, np.deg2rad(15.0), per_cell_weights=[1.0, 1.0, 1.0], readout="directed"
    )
    assert total == np.inf and np.all(np.isinf(counts))

    # Every 8 h has first directed alias at 45 deg/h (NOT 15 or 30 deg/h)
    aliases_8h = np.rad2deg(pps.exact_aliases([0, 8, 16], w, np.deg2rad(50.0), readout="directed"))
    np.testing.assert_allclose(aliases_8h, [45.0], atol=1e-9)
    total_8h, counts_8h = pps.cells_needed(
        [0, 8, 16], None, np.deg2rad(15.0), per_cell_weights=[1.0, 1.0, 1.0], readout="directed"
    )
    assert np.isfinite(total_8h) and total_8h == int(counts_8h.sum())


def test_directed_pilot_profile_and_cli_roundtrip(tmp_path, capsys):
    # Construct synthetic circadian pilot cells rotating at 15 deg/h around (2, -1)
    rng = np.random.default_rng(42)
    origin = np.array([2.0, -1.0])
    times_list, xs, ys = [], [], []
    for t, rad in [(0.0, 1.5), (4.0, 1.2), (10.0, 1.8), (18.0, 1.4)]:
        ang = np.deg2rad(15.0 * t)
        mean = origin + rad * np.array([np.cos(ang), np.sin(ang)])
        pts = mean + rng.normal(0.0, 0.4, size=(40, 2))
        times_list.extend([t] * len(pts))
        xs.extend(pts[:, 0])
        ys.extend(pts[:, 1])
    in_csv = tmp_path / "circadian-cells.csv"
    out_csv = tmp_path / "circadian-weights.csv"
    with in_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "x", "y"])
        for t, x, y in zip(times_list, xs, ys):
            writer.writerow([t, x, y])

    meta = _cli_json(["pilot", "--readout", "directed", "--input", str(in_csv), "--output", str(out_csv)], capsys)
    assert meta["readout"] == "directed" and meta["visits"] == 4 and meta["pilot_cells"] == 160
    with out_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == ["time", "weight", "n_pilot"]
    assert all(float(r["weight"]) > 0 for r in rows)

    # Check and cells CLI with --readout directed --weights
    chk = _cli_json([
        "check", "--readout", "directed", "--times", "0,24,48", "--weights", "1.0",
        "--cells", "100", "--domain=-7.5,37.5", "--band", "10,45", "--deg",
    ], capsys)
    assert chk["readout"] == "directed"
    assert chk["exact_aliases"] == pytest.approx([15.0, 30.0, 45.0])
    assert chk["smallest_kl_in_band"] == 0.0

    # Certify CLI with --readout directed
    cert = _cli_json([
        "certify", "--readout", "directed", "--times", "14,42,54",
        "--weights", "0.573,0.326,0.717", "--counts", "200,200,200", "--rival", "15", "--deg",
    ], capsys)
    assert 0 < cert["score"] <= cert["upper_bound"] + 1e-12


def test_scn_band_design_cli_recovers_manuscript_optimum(capsys):
    res = _cli_json([
        "design", "--readout", "directed",
        "--start", "14", "--stop", "58", "--step", "4", "--visits", "3", "--fixed", "none",
        "--total-cells", "600", "--weights-table", str(ROOT / "examples/scn-pilot-weights.csv"),
        "--domain=-7.5,37.5", "--band", "2,22.6", "--deg", "--objective", "maximin", "--top", "1",
    ], capsys)
    assert res["readout"] == "directed"
    assert res["candidates"] == 220
    best, = res["best"]
    assert best["times"] == pytest.approx([14.0, 42.0, 54.0])
    assert best["counts"] == [200, 200, 200]
    # Matches Supplementary Note 10 certified minimum directional PPS (> 0.15093 per neuron -> > 30.186 at 200/visit -> KL > 15.093)
    assert best["smallest_kl_in_band"] == pytest.approx(200 * 0.15093 / 2, rel=1e-3)


def test_directed_pilot_conversion_to_the_twelve_scn_weights():
    import gzip

    cells = ROOT / "reproduction/seq-circadian/derived/scn-plane-neuron.csv.gz"
    with gzip.open(cells, "rt", encoding="utf-8", newline="") as stream:
        pilot = [(float(r["time"]), float(r["dyn_re"]), float(r["dyn_im"]))
                 for r in csv.DictReader(stream) if r["part"] == "pilot"]
    with (ROOT / "examples/scn-pilot-weights.csv").open(encoding="utf-8", newline="") as stream:
        archived = [(float(r["time"]), float(r["weight"])) for r in csv.DictReader(stream)]
    profile = pps.directed_pilot_profile(*zip(*pilot))
    assert len(pilot) == 3038 and len(profile) == 12
    # The SCN pilot uses the empirical variance (n), the API the unbiased variance (n - 1).
    converted = [(t, w * n / (n - 1)) for t, w, n in profile]
    np.testing.assert_allclose(converted, archived, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(("period", "readout"), [(180., "axial"), (360., "directed")])
def test_geometry_scores_agree_with_analytic_pps(period, readout):
    t = np.array([14., 42., 54.])
    n = np.array([[200, 180, 220]])
    signal = np.array([.2, .4, .6])
    if readout == "axial":
        # Independent coordinates with variances 1 + rho and 1 - rho.
        moment = 2 * signal
        variance = 4 * (1 - signal**2)
        expected = pps.angular_information(np.ones(3), signal)
    else:
        moment, variance = signal, np.ones(3)
        expected = pps.directed_information(np.ones(3), signal)
    cov = np.array([np.diag([1., v]) for v in variance])
    arcs = pps.pilot_arc_draws(moment, cov, n, 8, 42)
    w = 4 * arcs.information
    np.testing.assert_allclose(w, expected)
    gaps = np.array([3., 5., 15.])
    q = n[0] * w
    for factor in (1., np.pi / 180):
        score, _, local = pps.geometry_scores(t, np.array([[0, 1, 2]]), n, w, gaps*factor, period*factor)
        assert score[0] == pytest.approx(pps.separation(np.deg2rad(gaps), t, q, readout=readout).min())
        assert local[0] == pytest.approx(pps.effective_information(t, q, readout=readout))
