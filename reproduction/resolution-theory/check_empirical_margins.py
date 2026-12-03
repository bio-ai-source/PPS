"""Recover the three-rate identification intervals from archived RPE1 tracks."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FRAMES = np.array([0, 31, 72])
TIMES = FRAMES / 12
OFFSETS = np.array([0, 60, -60])
BOOTSTRAP_SEED = 20261127
TIE_TOLERANCE_DEG = 1e-9


def candidate_radii(angles, slopes, times=TIMES):
    """Minimum maximum axial discrepancy after fitting one common phase, in degrees."""
    candidate_slopes = np.asarray(slopes)[..., None] + OFFSETS
    relative = angles[..., None, :] - candidate_slopes[..., :, None] * times
    offsets = np.sort(relative % 180, axis=-1)
    gaps = np.diff(offsets, append=offsets[..., :1] + 180, axis=-1)
    return (180 - gaps.max(axis=-1)) / 2


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def dense_axes(z):
    centered = z - z.mean(axis=0)
    moment = (centered**2).mean(axis=0)
    if np.any(abs(moment) == 0):
        raise ValueError("A covariance axis is undefined")
    return np.rad2deg(np.unwrap(np.angle(moment))) / 2


def add_result(rows, cohort, group, origin, z, slope):
    visited = z[:, origin + FRAMES]
    r0, rplus, rminus = candidate_radii(dense_axes(visited), slope)
    upper = min(rplus, rminus)
    width = upper - r0
    if abs(width) <= TIE_TOLERANCE_DEG:
        width = 0.0
    equal_frames = np.array([0, 36, 72])
    equal_radii = candidate_radii(dense_axes(z[:, origin + equal_frames]), slope, equal_frames / 12)
    np.testing.assert_allclose(equal_radii, equal_radii[0], rtol=0, atol=TIE_TOLERANCE_DEG)
    rows.append(dict(cohort=cohort, group=group, origin_frame=origin, tracks=len(z),
                     reference_deg_h=slope, radius_reference_deg=r0, radius_upper_rival_deg=rplus,
                     radius_lower_rival_deg=rminus, min_rival_radius_deg=upper,
                     signed_margin_deg=width, interval_nonempty=int(width > 0)))


def bootstrap_axes(z, weights):
    weights = weights / len(z)
    moment = weights @ (z*z) - (weights @ z)**2
    if np.any(abs(moment) == 0):
        raise ValueError("An axis was undefined in a bootstrap resample")
    return np.rad2deg(np.unwrap(np.angle(moment), axis=-1)) / 2


def split_bootstrap(a, b):
    """Shared whole-track draws across origins; reference and held-out halves resampled independently."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    times = np.arange(73) / 12
    weights = (times - times.mean()) / ((times-times.mean())**2).sum()
    values = {0: [], 6: []}
    for _ in range(100):
        mult_a = rng.multinomial(len(a), np.full(len(a), 1/len(a)), size=100)
        mult_b = rng.multinomial(len(b), np.full(len(b), 1/len(b)), size=100)
        for origin, draws in values.items():
            ref_angles = bootstrap_axes(a[:, origin:origin + 73], mult_a)
            slope = ref_angles @ weights
            test_angles = bootstrap_axes(b[:, origin + FRAMES], mult_b)
            radii = candidate_radii(test_angles, slope)
            draws.extend(radii[:, 1:].min(axis=1) - radii[:, 0])
    summary = []
    for origin, sample in values.items():
        sample = np.asarray(sample)
        sample[np.abs(sample) <= TIE_TOLERANCE_DEG] = 0.
        q025, q500, q975 = np.quantile(sample, [.025, .5, .975])
        summary.append(dict(origin_frame=origin, reference_half="A", repetitions=len(sample),
                            seed=BOOTSTRAP_SEED, negative=int((sample < 0).sum()),
                            zero=int((sample == 0).sum()), positive=int((sample > 0).sum()),
                            margin_q025_deg=q025, margin_q500_deg=q500, margin_q975_deg=q975))
    return summary


def run(paper, output):
    import sys
    sys.path.insert(0, str(paper / 'rpe1-reproduction'))
    from replay import load_labels, complex_tracks

    inputs = paper / 'source-data' / 'rpe1'
    protocol = json.loads((inputs / 'protocol.json').read_text())
    test, _ = load_labels(paper / 'rpe1-reproduction/labels/test-fucci-labels.zip', 'test')
    a, b = (complex_tracks(test, protocol[f'{s}_track_ids'], 85) for s in ('reference', 'held_out'))
    times = np.arange(73) / 12
    rows = []
    frozen = {}
    for name, ref, held in [('A', a, b), ('B', b, a)]:
        for origin in range(13):
            slope, _ = np.polyfit(times, dense_axes(ref[:, origin:origin+73]), 1)
            add_result(rows, 'test_split', name, origin, held, slope)
            if name == 'A' and origin in (0, 6):
                frozen[origin] = slope
    with (inputs / 'reference-summary.csv').open() as stream:
        for r in csv.DictReader(stream):
            np.testing.assert_allclose(frozen[int(r['start_frame'])], float(r['reference_rate_deg_h']), atol=1e-9)
    train, _ = load_labels(paper / 'rpe1-reproduction/labels/train-fucci-labels.zip', 'train')
    groups = defaultdict(list)
    for key in sorted(train):
        groups[key.split('.')[0]].append(key)
    for prefix, ids in sorted(groups.items()):
        z = complex_tracks(train, ids, 79)
        for origin, slope in frozen.items():
            add_result(rows, 'training_transfer', prefix, origin, z, slope)
    output.mkdir(exist_ok=True, parents=True)
    write_rows(output / 'rpe1-candidate-margins.csv', rows)
    write_rows(output / 'rpe1-margin-bootstrap.csv', split_bootstrap(a, b))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run(args.paper_root, args.output or args.paper_root / 'source-data')
