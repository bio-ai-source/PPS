"""Command-line planning tool for cyclic single-cell time courses.

    ppsdesign check  --times 0,2.5833,6 --anisotropy 0.6 --cells 100 --domain=-90,90 --deg
    ppsdesign cells  --times 0,2.5833,6 --anisotropy 0.6 --rival 60 --deg
    ppsdesign design --start 0 --stop 6 --step 0.25 --visits 3 --total-cells 300 \
                     --anisotropy-table pilot.csv --domain=-90,90 --deg --objective large-error
    ppsdesign check  --readout directed --times 14,18,54 --weights 0.6,0.8,0.8 \
                     --cells 200 --domain=-7.5,37.5 --deg

Times are in any unit; rates are per that unit, in radians unless --deg is given.
Use --readout axial (default, 180-degree covariance axes) or --readout directed
(360-degree rotating population means).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__, core, design
from .allocation import allocation_certificate
from .pilot import directed_pilot_profile, pilot_profile


def _floats(text):
    values = [float(x) for x in text.split(",")]
    if not np.isfinite(values).all():
        raise ValueError("Supply finite numeric values.")
    return values


def _width(args):
    lo, hi = _rate(np.array(_floats(args.domain)), args.deg)
    if hi <= lo:
        raise ValueError("The upper rate must exceed the lower rate in --domain.")
    return hi - lo


def _band(args, width, lower):
    band = _rate(np.array(_floats(args.band)), args.deg) if args.band else (lower, width)
    lo, hi = band
    if not 0 <= lo <= hi <= np.nextafter(width, np.inf):
        raise ValueError("Use a rival band within [0, domain width].")
    return lo, min(hi, width)


def _csv_rows(path, fields):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError(f"{path} needs columns {', '.join(fields)}.")
        rows = [tuple(float(row[key]) for key in fields) for row in reader]
    if not rows:
        raise ValueError(f"{path} has no observations.")
    return zip(*rows)


def pilot(args):
    if args.output.resolve() == args.input.resolve():
        raise ValueError("Choose an output path different from the input CSV.")
    if args.readout == "directed":
        origin = _floats(args.origin) if args.origin else None
        rows = directed_pilot_profile(*_csv_rows(args.input, ("time", "x", "y")), origin=origin)
        header = ("time", "weight", "n_pilot")
    else:
        if args.origin:
            raise ValueError("--origin applies only with --readout directed.")
        rows = pilot_profile(*_csv_rows(args.input, ("time", "x", "y")))
        header = ("time", "anisotropy", "n_pilot")
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return dict(file=str(args.output), readout=args.readout, visits=len(rows),
                pilot_cells=sum(r[2] for r in rows))


def certify(args):
    result = allocation_certificate(
        _floats(args.times), _floats(args.weights), _rate(args.rival, args.deg), _floats(args.counts),
        upper_weights=_floats(args.upper_weights) if args.upper_weights else None,
        readout=args.readout,
    )
    return dict(score=result.score, upper_bound=result.upper_bound,
                outside_support_upper_bound=result.outside_support_upper_bound, dual=result.dual.tolist())


def _rate(value, deg):
    return np.deg2rad(value) if deg else value


def _shown(value, deg):
    return float(np.rad2deg(value)) if deg else float(value)


def _models(args):
    if args.weights_table:
        if args.anisotropy_table or args.epsilon is not None or args.damping:
            raise ValueError("Use --weights-table alone, without --anisotropy-table or OU parameters.")
        return [design.table_weights(*_csv_rows(args.weights_table, ("time", "weight")))], True
    if args.anisotropy_table:
        return [design.table_anisotropy(*_csv_rows(args.anisotropy_table, ("time", "anisotropy")))], False
    if args.epsilon is None or not args.damping:
        raise SystemExit("Give --anisotropy-table, --weights-table, or --epsilon with --damping.")
    return [design.ou_anisotropy(args.epsilon, d, args.noise) for d in _floats(args.damping)], False


def _broadcast_visit_values(text, n_visits, label):
    arr = np.array(_floats(text))
    if len(arr) == 1:
        arr = np.full(n_visits, arr[0])
    if arr.shape != (n_visits,):
        raise ValueError(f"Supply one {label} per visit, or a single value.")
    return arr


def check(args):
    times = np.array(_floats(args.times))
    if bool(args.anisotropy) == bool(args.weights):
        raise ValueError("Supply exactly one of --anisotropy or --weights.")
    counts = np.array(_floats(args.cells))
    if len(counts) == 1:
        counts = np.full(len(times), counts[0])
    use_weights = bool(args.weights)
    if use_weights:
        unit_w = _broadcast_visit_values(args.weights, len(times), "weight")
        if counts.shape != times.shape:
            raise ValueError("Supply one cell count and one weight per visit, or a single value for each.")
        if np.any(unit_w < 0):
            raise ValueError("Per-cell weights must be nonnegative.")
    else:
        rho = np.array(_floats(args.anisotropy))
        if len(rho) == 1:
            rho = np.full(len(times), rho[0])
        if counts.shape != times.shape or rho.shape != times.shape:
            raise ValueError("Supply one cell count and one anisotropy per visit, or a single value for each.")
    if np.any(counts != np.floor(counts)) or counts.sum() <= 0:
        raise ValueError("Use integer cell counts with a positive total.")
    width = _width(args)
    band = _band(args, width, width / 8)
    weights = counts * unit_w if use_weights else core.angular_information(counts, rho)
    worst, psi = design._band_minimum(times, weights, band, grid_size=8193, readout=args.readout)
    aliases = core.exact_aliases(times, weights, width, readout=args.readout)
    cell_kwargs = dict(power=args.power, alpha=args.alpha, fractions=counts / counts.sum(),
                       readout=args.readout)
    if use_weights:
        total, _ = core.cells_needed(times, None, worst, per_cell_weights=unit_w, **cell_kwargs)
        cap_total, _ = core.cells_needed(times, None, worst, method="cap", per_cell_weights=unit_w,
                                         **cell_kwargs)
        refl_total, _ = core.cells_needed(times, None, worst, method="reflection",
                                          per_cell_weights=unit_w, **cell_kwargs)
    else:
        total, _ = core.cells_needed(times, rho, worst, **cell_kwargs)
        cap_total, _ = core.cells_needed(times, rho, worst, method="cap", **cell_kwargs)
        refl_total, _ = core.cells_needed(times, rho, worst, method="reflection", **cell_kwargs)
    threshold = band[0]
    union = core.risk_proxy(times, weights, width, large_error=threshold, readout=args.readout)
    risk = core.ziv_zakai(times, weights, width, large_error=threshold, readout=args.readout)
    bound = core.ziv_zakai(times, weights, width, large_error=threshold, rigorous=True,
                           readout=args.readout)
    info = core.effective_information(times, weights, readout=args.readout)
    unit = (180 / np.pi)**2 if args.deg else 1.0          # squared rate units for MSE
    report = dict(
        times=times.tolist(), cells=[int(n) for n in counts],
        **({"weights": unit_w.tolist()} if use_weights else {"anisotropy": rho.tolist()}),
        local_rate_sd=_shown(1 / np.sqrt(info), args.deg) if info > 0 else float("inf"),
        unambiguous_pairs=[(int(a), int(b), float(g)) for a, b, g in
                           core.unambiguous_pairs(times, weights, width, readout=args.readout)],
        exact_aliases=[_shown(h, args.deg) for h in aliases],
        all_rate_gaps_aliased=len(np.unique(times[weights > 0])) < 2,
        smallest_kl_in_band=psi / 2, at_rate_difference=_shown(worst, args.deg),
        cells_to_exclude_worst_rival=dict(most_powerful_test=total, any_valid_set_at_least=cap_total,
                                          matched_spectrum_reflection_at_least=refl_total,
                                          power=args.power, alpha=args.alpha),
        large_error_threshold=_shown(threshold, args.deg),
        predicted_large_error=risk.large_error, bayes_lower_bound_large_error=bound.large_error,
        predicted_mse=union.mse * unit, zz_mse=risk.mse * unit, bayes_lower_bound_mse=bound.mse * unit,
    )
    if args.readout != "axial":
        report["readout"] = args.readout
    return report


def cells(args):
    times = np.array(_floats(args.times))
    if bool(args.anisotropy) == bool(args.weights):
        raise ValueError("Supply exactly one of --anisotropy or --weights.")
    use_weights = bool(args.weights)
    if use_weights:
        unit_w = _broadcast_visit_values(args.weights, len(times), "weight")
        rho = None
    else:
        rho = _broadcast_visit_values(args.anisotropy, len(times), "anisotropy")
        unit_w = None
    fractions = np.array(_floats(args.fractions)) if args.fractions else None
    gap = _rate(args.rival, args.deg)
    out = {}
    for method in ("np", "cap", "reflection"):
        total, per_visit = core.cells_needed(
            times, rho, gap, power=args.power, alpha=args.alpha, method=method,
            fractions=fractions, inflation=args.inflation if method == "np" else 1.0,
            per_cell_weights=unit_w, readout=args.readout,
        )
        out[method] = dict(total=total if total != np.inf else "infinite (exact alias)",
                           per_visit=[int(x) if x != np.inf else "inf" for x in per_visit])
    report = dict(rival_difference=args.rival, power=args.power, alpha=args.alpha,
                  most_powerful_test=out["np"], lower_bound_any_valid_set=out["cap"],
                  lower_bound_reflection=out["reflection"])
    if args.readout != "axial":
        report["readout"] = args.readout
    return report


def plan(args):
    width = _width(args)
    if args.fixed is None:
        fixed = None
    elif args.fixed.strip().lower() in ("", "none"):
        fixed = ()
    else:
        fixed = _floats(args.fixed)
    candidates = design.lattice_schedules(args.start, args.stop, args.step, args.visits,
                                          min_gap=args.min_gap, fixed=fixed)
    threshold = _rate(args.large_error, args.deg) if args.large_error is not None else width / 8
    if not 0 <= threshold <= width or args.top < 1:
        raise ValueError("Use a large-error threshold inside the domain width and a positive --top.")
    band = _band(args, width, threshold)
    models, per_cell_weights = _models(args)
    found = design.search(candidates, args.total_cells, models, width, objective=args.objective,
                          band=band, large_error=threshold, allocation=args.allocation, top=args.top,
                          readout=args.readout, per_cell_weights=per_cell_weights)
    rows = []
    unit = (180 / np.pi)**2 if args.deg else 1.0
    for d in found:
        summary = design.evaluate(d.times, d.counts, models[0], width, band=band, large_error=threshold,
                                  alpha=args.alpha, power=args.power, readout=args.readout,
                                  per_cell_weights=per_cell_weights)
        rows.append(dict(times=d.times.tolist(), counts=d.counts.tolist(),
                         worst_regret_ratio=d.regret,
                         predicted_large_error=summary["predicted_large_error"],
                         predicted_mse=summary["predicted_mse"] * unit,
                         zz_mse=summary["zz_mse"] * unit,
                         cells_for_worst_rival=summary["cells_for_worst_rival"],
                         smallest_kl_in_band=summary["min_band_kl"]))
    result = dict(objective=args.objective, allocation=args.allocation, candidates=len(candidates))
    if args.readout != "axial":
        result["readout"] = args.readout
    if len(models) > 1:
        result["summary_damping"] = _floats(args.damping)[0]
    result["best"] = rows
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ppsdesign", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)

    p = sub.add_parser("pilot", help="estimate anisotropy or directed weights from a time,x,y cell CSV")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--readout", choices=("axial", "directed"), default="axial",
                   help="axial (180-deg covariance axis, default) or directed (360-deg mean)")
    p.add_argument("--origin", help="x,y rotation centre for --readout directed (default: mean of visit centroids)")
    p.add_argument("--json", action="store_true")

    cert = sub.add_parser("certify", help="bound the best allocation at one specified rival")
    cert.add_argument("--times", required=True)
    cert.add_argument("--weights", required=True, help="per-cell angular or directional information at each visit")
    cert.add_argument("--counts", required=True, help="proposed integer allocation in visit order")
    cert.add_argument("--rival", required=True, type=float)
    cert.add_argument("--upper-weights", help="upper endpoints of a per-visit weight uncertainty box")
    cert.add_argument("--readout", choices=("axial", "directed"), default="axial")
    cert.add_argument("--deg", action="store_true")
    cert.add_argument("--json", action="store_true")

    def common(p):
        p.add_argument("--readout", choices=("axial", "directed"), default="axial",
                       help="axial (180-deg covariance axis, default) or directed (360-deg mean)")
        p.add_argument("--deg", action="store_true", help="rates in degrees per time unit")
        p.add_argument("--alpha", type=float, default=0.05)
        p.add_argument("--power", type=float, default=0.8)
        p.add_argument("--json", action="store_true")

    a = sub.add_parser("check", help="aliases, separation and cell budget of one schedule")
    a.add_argument("--times", required=True)
    a.add_argument("--anisotropy", help="r/a per visit (or one value) for axial readouts")
    a.add_argument("--weights", help="per-cell angular or directional information per visit (or one value)")
    a.add_argument("--cells", required=True, help="cells per visit (or one value)")
    a.add_argument("--domain", required=True, help="lowest,highest admissible rate")
    a.add_argument("--band", help="rival differences to guard against, low,high")
    common(a)

    c = sub.add_parser("cells", help="cells needed to exclude one rival")
    c.add_argument("--times", required=True)
    c.add_argument("--anisotropy", help="r/a per visit (or one value) for axial readouts")
    c.add_argument("--weights", help="per-cell angular or directional information per visit (or one value)")
    c.add_argument("--rival", type=float, required=True, help="rival minus true rate")
    c.add_argument("--fractions", help="allocation across visits (default equal)")
    c.add_argument("--inflation", type=float, default=1.0,
                   help="factor for a specific procedure relative to the most powerful test")
    common(c)

    d = sub.add_parser("design", help="recommend a schedule and allocation")
    d.add_argument("--start", type=float, required=True)
    d.add_argument("--stop", type=float, required=True)
    d.add_argument("--step", type=float, required=True)
    d.add_argument("--visits", type=int, required=True)
    d.add_argument("--fixed", help="times that must be visited (default: first and last; use 'none' for free endpoints)")
    d.add_argument("--min-gap", type=float)
    d.add_argument("--total-cells", type=float, required=True)
    d.add_argument("--domain", required=True)
    d.add_argument("--anisotropy-table", help="CSV with columns time, anisotropy (pilot profile)")
    d.add_argument("--weights-table", help="CSV with columns time, weight (per-cell precision profile)")
    d.add_argument("--epsilon", type=float)
    d.add_argument("--damping", help="one value, or several for robust planning")
    d.add_argument("--noise", type=float, default=0.0)
    d.add_argument("--objective", choices=("mse", "large-error", "maximin"), default="mse")
    d.add_argument("--large-error", type=float, help="error counted as large (default domain/8)")
    d.add_argument("--band", help="rival differences for maximin, low,high (one target: h,h)")
    d.add_argument("--allocation", choices=("equal", "optimize"), default="equal")
    d.add_argument("--top", type=int, default=5)
    common(d)

    args = parser.parse_args(argv)
    try:
        result = {"pilot": pilot, "check": check, "cells": cells, "design": plan, "certify": certify}[args.command](args)
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    if args.json:
        json.dump(_json_safe(result), sys.stdout, indent=2, allow_nan=False)
        sys.stdout.write("\n")
    else:
        for key, value in result.items():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                print(f"{key}:")
                for row in value:
                    print("  " + ", ".join(f"{k}={_fmt(v)}" for k, v in row.items()))
            else:
                print(f"{key}: {_fmt(value)}")


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def _fmt(value):
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, list):
        return "[" + ", ".join(_fmt(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {_fmt(v)}" for k, v in value.items()) + "}"
    return str(value)


if __name__ == "__main__":
    main()
