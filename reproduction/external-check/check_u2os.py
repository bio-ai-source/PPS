"""Reproduce the U2OS covariance-axis slopes and phase decomposition from public FUCCI tracks."""

import argparse
import csv
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


URL = "https://cellcycle.renci.org/download/"
MEMBER = "u2os_cdt1_gemenin.csv"
SHA256 = "8f8ec4b6a9232b147f1fd5abfd7c591a0a96af100ffa3b7d2bccb616020dda6d"
ROOT = Path(__file__).resolve().parent


def read_data(source):
    if source is None:
        with urlopen(URL, timeout=90) as response, ZipFile(io.BytesIO(response.read())) as outer:
            with ZipFile(io.BytesIO(outer.read("datasets.zip"))) as inner:
                raw = inner.read(MEMBER)
    else:
        raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Input table differs from the archived version used in this analysis.")
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
    if ["Time interval", "10 minutes"] != rows[15][:2]:
        raise ValueError("Unexpected acquisition interval.")
    cells = rows[29][1::4]
    species = ["mCherry-Cdt1(30/120)", "Geminin(1/110)-Citrine",
               "PCNA-mTurquoise2", "PCNA-mTurquoise2"]
    assert len(cells) == len(set(cells)) == 25 and rows[30][1:] == 25 * species
    data = np.array([r[1:] for r in rows[32:]], float).reshape(-1, 25, 4)
    times = np.array([int(r[0]) for r in rows[32:]])
    assert np.array_equal(times, 10 * np.arange(len(data)))
    assert np.isfinite(data[:40]).all()
    # Channel positions define handedness. Keep the native reporter scaling.
    return cells, data[:, :, [1, 0]], data[:, :, 3]


def moments(points):
    centered = points - points.mean(axis=-2, keepdims=True)
    z = centered[..., 0] + 1j * centered[..., 1]
    moment = np.mean(z ** 2, axis=-1)
    trace = np.mean(abs(z) ** 2, axis=-1)
    return moment, abs(moment) / trace


def dense_axis(points):
    moment, gap = moments(points)
    theta = np.rad2deg(np.unwrap(np.angle(moment))) / 2
    times = np.arange(len(theta)) / 6
    rate, origin = np.polyfit(times, theta, 1)
    fit = origin + rate * times
    return theta, gap, fit, rate


def phase_decomposition(points, phases, start):
    # Use denominator n for all terms in the empirical law of total covariance.
    residual = points.copy()
    for i, frame_phases in enumerate(phases):
        for label in np.unique(frame_phases):
            group = frame_phases == label
            residual[i, group] -= points[i, group].mean(axis=0)
    centered = points - points.mean(axis=1, keepdims=True)
    between = centered - residual
    def covariance(values):
        return np.einsum("tni,tnj->tij", values, values) / values.shape[1]
    total_cov, within_cov, between_cov = [covariance(v) for v in (centered, residual, between)]
    if not np.allclose(total_cov, within_cov + between_cov):
        raise ArithmeticError("Phase covariance decomposition failed.")
    total_angle, _, _, total_rate = dense_axis(points)
    within_angle, _, _, within_rate = dense_axis(residual)
    delta = (within_angle - total_angle + 90) % 180 - 90
    fraction = np.trace(between_cov, axis1=1, axis2=2) / np.trace(total_cov, axis1=1, axis2=2)
    return [dict(start_min=start * 10, minutes_from_telophase=(start + j) * 10,
                 phase1_cells=int(sum(phases[j] == 1)), phase2_cells=int(sum(phases[j] == 2)),
                 phase3_cells=int(sum(phases[j] == 3)), total_axis_deg=total_angle[j],
                 within_phase_axis_deg=within_angle[j], axial_difference_deg=delta[j],
                 between_phase_trace_fraction=fraction[j], total_rate_deg_h=total_rate,
                 within_phase_rate_deg_h=within_rate) for j in range(len(points))]


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(source, out):
    names, points, phases = read_data(source)
    order = np.array(sorted(range(len(names)), key=lambda i: hashlib.sha256(
        ("pps-u2os:" + names[i]).encode()).digest()))
    halves = {"A": order[:12], "B": order[12:]}
    dense, summaries, decompositions = [], [], []
    for start in (0, 3):
        window = points[start:start + 37]
        decompositions.extend(phase_decomposition(window, phases[start:start + 37], start))
        for cohort, indices in {"all": order, **halves}.items():
            series = window[:, indices]
            theta, gap, fit, rate = dense_axis(series)
            residual = theta - fit
            loo = [dense_axis(np.delete(series, i, axis=1))[3] for i in range(len(indices))]
            summaries.append(dict(start_min=start * 10, cohort=cohort, tracks=len(indices),
                                  rate_deg_h=rate, min_gap=gap.min(),
                                  rms_residual_deg=np.sqrt(np.mean(residual ** 2)),
                                  max_absolute_residual_deg=max(abs(residual)),
                                  leave_one_out_rate_min_deg_h=min(loo),
                                  leave_one_out_rate_max_deg_h=max(loo),
                                  s_phase_at_start=int(sum(phases[start, indices] == 2)),
                                  s_phase_at_end=int(sum(phases[start + 36, indices] == 2))))
            for j in range(37):
                dense.append(dict(start_min=start * 10, cohort=cohort,
                                  minutes_from_telophase=(start + j) * 10,
                                  unwrapped_axis_deg=theta[j], fitted_axis_deg=fit[j],
                                  relative_eigengap=gap[j],
                                  s_phase_cells=int(sum(phases[start + j, indices] == 2))))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("dense.csv", dense), ("summary.csv", summaries),
                       ("phase-decomposition.csv", decompositions)):
        write_table(out / name, rows)
    write_table(out / "split.csv", [dict(cell=names[i], fold=fold)
                                    for fold, indices in halves.items() for i in indices])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Local copy of the unmodified source table. Default downloads it.")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(args.csv, args.output)
