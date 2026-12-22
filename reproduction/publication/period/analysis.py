"""Reproduce the SCN endpoint decomposition, Monte Carlo bounds and liver transfer analysis."""
import csv
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
INPUT = HERE / "input"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
PERIODS = ("constant", "24h", "12h", "8h", "6h")
STUDIES = ("GSE288579", "GSE292219")
GROUPS = ("4-8-12", "4-4-16", "8-8-8")
TOL = 1e-10


def read(name):
    with (INPUT / name).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scn():
    rows = []
    for r in read("scn_counts.csv"):
        n, loc, both = [int(r[k]) for k in ("replays", "localized", "both")]
        assert 0 <= both <= loc <= n
        rows.append(dict(rule=r["rule"], ct=r["ct"], replays=n,
                         localized_excluding_30h=both, localized_compatible_30h=loc-both,
                         not_localized=n-loc, compatible_given_localized=(loc-both)/loc))
    write("scn_decomposition.csv", rows)
    bounds = []
    strata = read("scn_ranks.csv")
    family = sum(int(r["total_count"]) for r in strata)
    tail = 0.05 / (2 * family)
    for r in strata:
        n, f, best = (int(r[k]) for k in ("replays", "forecast", "best_regular"))
        assert 0 <= best <= f <= n
        # The binomial upper limit increases with the count, so only the maximum is needed.
        lower = float(beta.ppf(tail, f, n-f+1)) if f else 0.
        upper = float(beta.isf(tail, best+1, n-best)) if best < n else 1.
        bounds.append(dict(**r, family_size=family, forecast_lower=lower,
                           regular_upper=upper, gain_lower_pp=100*(lower-upper)))
    write("scn_simultaneous_limits.csv", bounds)
    return rows, bounds


def wave_fit(times, z, index, harmonic):
    # The constant has a single intercept. A wave constant on the training grid
    # is assigned the same intercept-only prediction, with zero rotating term.
    w = np.exp(2j*np.pi*times*harmonic/24)
    u = w - w[index].mean()
    b = 0j
    if np.vdot(u[index], u[index]).real > 1e-12:
        b = np.vdot(u[index], z[index]-z[index].mean()) / np.vdot(u[index], u[index])
    return z[index].mean() + b*u


def design(times):
    ordered = np.sort(times)
    gaps = np.sort(np.diff(np.r_[ordered, ordered[0]+24]))
    gap_class = "-".join(str(int(x)) for x in gaps)
    # Distinct absolute frequency differences from the 24-hour model are 1, 2, 3 cycles/day.
    phasors = np.exp((2j*np.pi/24)*np.outer([1, 2, 3], ordered))
    score = (len(times)-np.max(np.abs(phasors.sum(axis=1))))/2
    return gap_class, float(max(0., score))


def liver():
    data = read("liver_centroids.csv")
    detail, predictions, summary = [], [], []
    for study in STUDIES:
        records = sorted([r for r in data if r["study"] == study], key=lambda r:int(r["zt"]))
        t = np.array([int(r["zt"]) for r in records])
        z = np.array([complex(float(r["pc1_frozen"]), float(r["pc2_frozen"])) for r in records])
        assert len(z) == 6 and np.all(np.diff(t) == 4)
        for triplet in combinations(range(len(t)), 3):
            train = np.array(triplet)
            test = np.setdiff1d(np.arange(len(t)), train)
            pattern, score = design(t[train])
            ident = dict(study=study, gaps_h=pattern, train_zt="-".join(map(str, t[train])),
                         test_zt="-".join(map(str, t[test])))
            fits = np.array([wave_fit(t, z, train, k) for k in range(len(PERIODS))])
            squared = np.abs(fits - z[None, :])**2
            fit_mse = squared[:, train].mean(axis=1)
            test_mse = squared[:, test].mean(axis=1)
            unique = int(np.all(fit_mse[1]+TOL < np.delete(fit_mse, 1)))
            predicts = int(np.all(test_mse[1]+TOL < np.delete(test_mse, 1)))
            detail.append(dict(**ident, pps=round(score, 12), unique_24h=unique,
                               lowest_test_mse_24h=predicts, both=unique*predicts,
                               **{"train_"+p:fit_mse[j] for j,p in enumerate(PERIODS)},
                               **{"test_"+p:test_mse[j] for j,p in enumerate(PERIODS)}))
            for j, p in enumerate(PERIODS):
                for k in test:
                    predictions.append(dict(**ident, model=p, zt=t[k], pc1=z[k].real, pc2=z[k].imag,
                                            predicted_pc1=fits[j,k].real, predicted_pc2=fits[j,k].imag,
                                            squared_error=squared[j,k]))
        for pattern in GROUPS:
            group = [r for r in detail if r["study"] == study and r["gaps_h"] == pattern]
            assert len({r["pps"] for r in group}) == 1
            summary.append(dict(study=study, gaps_h=pattern, pps=group[0]["pps"],
                                triples=len(group), **{k:sum(r[k] for r in group)
                                for k in ("unique_24h","lowest_test_mse_24h","both")}))
    assert len(detail)==40 and len(predictions)==600
    write("liver_triples.csv",detail)
    write("liver_predictions.csv",predictions)
    write("liver_summary.csv",summary)
    return summary


def align_harvests():
    """Compare identical *positions* on the two six-harvest calendars."""
    with (OUT/'liver_triples.csv').open(newline='') as f:
        raw = list(csv.DictReader(f))
    pairs = {}
    for r in raw:
        offset = min(int(s['zt']) for s in read('liver_centroids.csv') if s['study']==r['study'])
        times = [int(t) for t in r['train_zt'].split('-')]
        pos = tuple((t-offset)//4+1 for t in times)
        assert all(t==offset+4*(p-1) for p,t in zip(pos,times))
        pairs.setdefault((r['gaps_h'],pos),{})[r['study']]=r
    out = []
    for (group,pos),rr in sorted(pairs.items(), key=lambda p: (GROUPS.index(p[0][0]),p[0][1])):
        row = dict(gaps_h=group, positions='-'.join(map(str,pos)))
        ok = 1
        for study in STUDIES:
            r = rr[study]
            row[study+'_zt'] = r['train_zt']
            for stage in ('train','test'):
                best = min(float(r[stage+'_'+m]) for m in PERIODS if m!='24h')
                daily = float(r[stage+'_24h'])
                row[study+'_'+stage+'_log2_ratio'] = 0. if abs(best-daily)<=TOL else float(np.log2(best/daily))
                assert (best-daily>TOL)==bool(int(r['unique_24h' if stage=='train' else 'lowest_test_mse_24h']))
            row[study+'_joint'] = int(r['both'])
            ok *= int(r['both'])
        row['joint_in_both_studies'] = ok
        out.append(row)
    assert len(out)==20
    write('liver_matched.csv',out)
    return out


if __name__ == '__main__':
    for table in (*scn(),liver()):
        for record in table:
            print(record)
    paired=align_harvests()
    print("Joint in both cohorts:",sum(r['joint_in_both_studies'] for r in paired))
