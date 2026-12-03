"""Compact view of the metadata relevant to collection times, used for manual verification."""
import csv
import re
import sys
from collections import Counter, defaultdict

import survey as s


def main(accessions):
    parsed = {r["accession"]: r for r in csv.DictReader((s.RESULTS / "series.csv").open(encoding="utf-8"))}
    excluded = {r["accession"]: r for r in csv.DictReader((s.RESULTS / "excluded.csv").open(encoding="utf-8"))}
    for acc in accessions:
        series = s.parse_soft(s.series_text(acc), "Series_")
        samples = [x for x in s.parse_soft(s.sample_text(acc), "Sample_") if x["_id"][0].startswith("GSM")]
        title = series[0].get("Series_title", [""])[0] if series else ""
        design = " ".join(series[0].get("Series_overall_design", [])) if series else ""
        print(f"## {acc} ({len(samples)} GSM) {title[:110]}")
        hits = [m.group(0) for m in re.finditer(r"[^.;]*\b(\d+\s*(?:h|hr|hrs|hours?|days?|d|weeks?|wk|min|hpf|dpf|hpi|dpi)\b|day\s*\d+|E\d+\.5)[^.;]*",
                                                 design, re.I)][:3]
        for h in hits:
            print("   design:", h.strip()[:200])
        keys = defaultdict(Counter)
        for x in samples:
            for k, v in s.characteristic_pairs(x):
                if s.TIME_KEY.search(k) or re.search(r"\d\s*(h|hr|d|day|wk|week|min)\b", v, re.I):
                    keys[k][v] += 1
        for k, c in keys.items():
            print(f"   [{k}] " + "; ".join(v for v, _ in c.most_common(16))[:260])
        titles = sorted({x.get("Sample_title", [""])[0] for x in samples})
        timed = [t for t in titles if re.search(r"\d", t)]
        print("   titles:", " | ".join(timed[:14])[:330])
        if acc in parsed:
            p = parsed[acc]
            print(f"   >> {p['source']}: {p['times_h']} h | {p['schedule_class']} g={p['lattice_gap_h']} "
                  f"sc={p['single_cell_named']} bulk={p['bulk_mentioned']}")
        else:
            e = excluded[acc]
            print(f"   >> EXCLUDED {e['reason']} {e['detail'][:150]}")


if __name__ == "__main__":
    main(sys.argv[1:])
