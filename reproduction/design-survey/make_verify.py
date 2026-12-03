"""Write verify.csv: manual judgments of the final pipeline output for every series read by hand.

Judgments were made by reading the cached GEO series and sample records (survey.py dump /
compact_dump.py). 'development' series were examined while the parser was being built (errors
found there were fixed, see issue_found); 'validation' series were drawn afterwards with seed
20261201 from series not examined during development and judged on the frozen parser.
"""
import csv
import json
from collections import Counter

from survey import RESULTS, HERE, wilson

OK, MINOR = "correct", "minor"
SC, BULK, UNSURE = "single-cell time course", "time course in bulk or other non-single-cell assay", "assay unclear"

# accession: (times_judgment, class_judgment, assay, issue found during review / note)
INCLUDED = {
    # ---- validation (seed 20261201)
    "GSE110037": (OK, OK, SC, ""), "GSE114446": (OK, OK, SC, "single-cell and bulk arms share days 0-5"),
    "GSE125536": (OK, OK, SC, "multiplexed 0-72 h listed in one field"), "GSE128553": (OK, OK, SC, ""),
    "GSE128985": (OK, OK, BULK, "mouse E16.5-P28 on one axis"), "GSE148090": (OK, OK, SC, ""),
    "GSE148391": (OK, OK, BULK, ""), "GSE149178": (OK, OK, BULK, ""), "GSE152851": (OK, OK, UNSURE, ""),
    "GSE162632": (OK, OK, SC, "time course in 74 of 292 samples"), "GSE179835": (OK, OK, BULK,
                  "single-cell arm has only days 1 and 5"),
    "GSE180697": (OK, OK, SC, ""), "GSE188936": (OK, OK, SC, ""), "GSE197458": (OK, OK, BULK, ""),
    "GSE200324": (MINOR, OK, SC, "basal (0 h) sample not parsed; 0,2,4,6 h is also equally spaced"),
    "GSE201698": (OK, OK, SC, ""), "GSE206056": (OK, OK, SC, ""),
    "GSE207412": (MINOR, OK, SC, "pooled label '2w4w' read as 2 weeks"), "GSE207985": (OK, OK, SC, "from design text"),
    "GSE211140": (OK, OK, SC, "union of mouse and human arms"), "GSE212224": (OK, OK, SC, ""),
    "GSE240056": (OK, OK, SC, ""), "GSE247600": (OK, OK, SC, ""), "GSE249630": (OK, OK, SC, ""),
    "GSE255108": (OK, OK, UNSURE, ""), "GSE294534": (OK, OK, SC, ""), "GSE302686": (OK, OK, SC, ""),
    "GSE302850": (OK, OK, SC, ""), "GSE68770": (MINOR, OK, BULK, "baseline day 0 not parsed; class unchanged"),
    "GSE90053": (OK, OK, BULK, ""),
    "GSE175634": (OK, OK, SC, "validation draw (excluded at review); recovered by the final rule for "
                  "unit-bearing field names with multiplexed number lists"),
    # ---- development
    "GSE103221": (OK, OK, SC, "union of two reprogramming systems; times annotated in 2% of samples"),
    "GSE104156": (OK, OK, SC, "E13.5, E18.5, P10 on the mouse embryonic-day axis"), "GSE106340": (OK, OK, SC, ""),
    "GSE111717": (OK, OK, BULK, ""), "GSE118773": (OK, OK, SC, ""), "GSE120386": (OK, OK, BULK,
                  "time course in bulk RNA-seq and ChIP arms"),
    "GSE130019": (OK, OK, SC, ""), "GSE132143": (OK, OK, SC, "union of experiments"), "GSE132144": (OK, OK, SC, ""),
    "GSE137398": (OK, OK, SC, ""), "GSE138002": (MINOR, OK, SC, "organoid days parsed; fetal gestational weeks not"),
    "GSE145497": (OK, OK, SC, "embryo age 3-5 dpf = 0, 24, 48 h after amputation"),
    "GSE145727": (OK, "debatable", SC, "two daily arms plus one 35-h sample make the union irregular"),
    "GSE149583": (OK, OK, SC, ""), "GSE157068": (OK, OK, SC, "fixed: a mouse-age covariate was chosen first"),
    "GSE162931": (OK, OK, SC, ""), "GSE185136": (OK, OK, SC, ""), "GSE196652": (OK, OK, SC, ""),
    "GSE205783": (OK, OK, BULK, "Capture-HiC and ChIP time course"), "GSE213069": (OK, OK, SC, ""),
    "GSE213365": (OK, OK, SC, ""), "GSE220277": (OK, OK, SC, ""), "GSE229202": (OK, OK, SC, ""),
    "GSE241543": (OK, OK, SC, "from design text"), "GSE242033": (OK, OK, BULK, ""), "GSE243254": (OK, OK, BULK, ""),
    "GSE251652": (OK, OK, SC, ""), "GSE277518": (OK, OK, SC, ""), "GSE280883": (OK, OK, SC, ""),
    "GSE287852": (OK, OK, SC, "from design text"), "GSE81585": (OK, OK, BULK, "time course in bulk arm"),
    "GSE100120": (OK, OK, SC, ""), "GSE115943": (OK, OK, SC, "half and quarter days"), "GSE120269": (OK, OK, SC, ""),
    "GSE121600": (OK, OK, SC, ""), "GSE146685": (OK, OK, SC, ""), "GSE167011": (OK, OK, SC, ""),
    "GSE174309": (OK, OK, BULK, ""), "GSE182331": (OK, OK, SC, ""), "GSE184854": (OK, OK, SC, "from design text"),
    "GSE185710": (OK, OK, BULK, ""), "GSE193277": (OK, OK, SC, ""),
    "GSE220554": (OK, OK, BULK, "fixed: replicate suffixes 'D2.1' had been read as decimal days"),
    "GSE241287": (OK, OK, SC, ""), "GSE242423": (OK, OK, SC, ""), "GSE254121": (OK, OK, SC, "from design text"),
    "GSE255880": (OK, OK, SC, ""), "GSE267256": (OK, OK, BULK, ""), "GSE270807": (OK, OK, SC, ""),
    "GSE273089": (OK, OK, SC, "from design text"), "GSE274766": (OK, OK, SC, "fixed: had been called geometric"),
    "GSE277829": (OK, OK, BULK, ""), "GSE296547": (OK, OK, SC, "hypoxia arm; normoxia return arm not added"),
    "GSE305370": (OK, OK, SC, ""), "GSE68769": (MINOR, OK, BULK, "baseline day 0 not parsed; class unchanged"),
    "GSE191188": (OK, OK, SC, "fixed: list '0, 3, 6, 10 days' in one field had been missed"),
    "GSE165063": (OK, OK, SC, "fixed: 'post natal day' had been read as clock days"),
    "GSE178686": (OK, OK, SC, "fixed: in vivo stages and in vitro hours are now separate axes"),
    "GSE296691": (OK, OK, SC, "fixed: 'div' (days in vitro) unit added"),
    "GSE81275": (OK, OK, SC, "fixed: '+6hrDox' camel-case units"),
    "GSE200198": (OK, OK, SC, "fixed: had been called a lattice"), "GSE212230": (OK, OK, SC, ""),
    "GSE218628": (OK, OK, SC, "single-cell arm days 1, 3, 5"),
    "GSE268494": (OK, OK, SC, "manual correction: title P-codes P66, P100, P130"),
}

# accession: (exclusion judgment, note); 'missed' = a true time course with >= 3 collection
# times whose schedule the protocol cannot recover.
EXCLUDED = {
    # ---- validation
    "GSE101076": ("correct", "no time course"), "GSE102066": ("missed", "no sample records available"),
    "GSE113074": ("missed", "Nieuwkoop-Faber stages, not clock times"), "GSE141714": ("correct", "one time"),
    "GSE145845": ("correct", "SuperSeries"), "GSE149180": ("correct", "SuperSeries"),
    "GSE163856": ("missed", "'T15', 'T120' labels without units"), "GSE183277": ("correct", "atlas"),
    "GSE185137": ("correct", "SuperSeries"), "GSE196657": ("correct", "one time"), "GSE199711": ("correct", "atlas"),
    "GSE204769": ("correct", "fewer than three times"), "GSE213296": ("missed", "only day 0 annotated"),
    "GSE223128": ("missed", "time course without stated times"),
    "GSE230085": ("missed", "compound treatment-plus-recovery times"),
    "GSE248549": ("missed", "pooled reverse time course"), "GSE267785": ("correct", "two postnatal days"),
    "GSE306714": ("correct", "no time course"), "GSE69926": ("correct", "two times"),
    # ---- development
    "GSE129122": ("correct", "two times"), "GSE142168": ("correct", "two times after treatment"),
    "GSE145137": ("correct", "no time course"), "GSE150311": ("correct", "pooled D0-D7"),
    "GSE156755": ("correct", "no times in metadata"), "GSE183274": ("correct", "atlas"),
    "GSE213810": ("correct", "two times"), "GSE220242": ("correct", "no time course"),
    "GSE226076": ("correct", "bulk"), "GSE236801": ("correct", "one time"),
    "GSE247930": ("correct", "embryo-stage wording, bulk"), "GSE247934": ("correct", "embryo-stage wording, bulk"),
    "GSE253173": ("correct", "clinical cycles, no clock times"), "GSE261428": ("correct", "two times"),
    "GSE263761": ("correct", "two times after treatment"), "GSE274608": ("correct", "no times in metadata"),
    "GSE288624": ("correct", "two times"), "GSE289042": ("correct", "bulk"),
    "GSE122332": ("correct", "SuperSeries"), "GSE124308": ("correct", "ambiguous numeric suffixes; bulk"),
    "GSE145638": ("correct", "no times"), "GSE147405": ("correct", "pooled time courses"),
    "GSE149175": ("correct", "no time course"), "GSE161421": ("missed", "stages 6-23 weeks not annotated per sample"),
    "GSE168412": ("correct", "two times"), "GSE183276": ("correct", "atlas"), "GSE198714": ("correct", "no time course"),
    "GSE247933": ("correct", "embryo-stage wording, bulk"), "GSE295942": ("correct", "no time course"),
    "GSE297097": ("correct", "SuperSeries"), "GSE298892": ("correct", "one time"), "GSE301271": ("correct", "one time"),
    "GSE205738": ("correct", "SuperSeries (fixed: title union had mixed injury days with animal age)"),
    "GSE276176": ("correct", "bulk"), "GSE255865": ("correct", "fixed: ranges '63-66 hours' are no longer times"),
    "GSE148093": ("correct", "SuperSeries"), "GSE222762": ("correct", "manual correction: secretion-onset labels"),
}


def main():
    selection = json.loads((HERE / "verify-selection.json").read_text())
    validation = set(selection["included"]) | set(selection["excluded"])
    included = {r["accession"]: r for r in csv.DictReader((RESULTS / "series.csv").open(encoding="utf-8"))}
    excluded = {r["accession"]: r for r in csv.DictReader((RESULTS / "excluded.csv").open(encoding="utf-8"))}
    rows = []
    for accession, (times, klass, assay, note) in INCLUDED.items():
        r = included[accession]
        rows.append(dict(phase="validation" if accession in validation else "development", accession=accession,
                         final_status="included", final_source=r["source"], final_times_h=r["times_h"],
                         final_class=r["schedule_class"], times_judgment=times, class_judgment=klass,
                         assay=assay, exclusion_judgment="", note=note))
    for accession, (verdict, note) in EXCLUDED.items():
        r = excluded[accession]
        rows.append(dict(phase="validation" if accession in validation else "development", accession=accession,
                         final_status="excluded", final_source="", final_times_h="", final_class="",
                         times_judgment="", class_judgment="", assay="", exclusion_judgment=verdict,
                         note=f"{r['reason']}: {note}"))
    with (HERE / "verify.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    val_inc = [r for r in rows if r["phase"] == "validation" and r["final_status"] == "included"
               and r["accession"] in selection["included"]]
    val_exc = [r for r in rows if r["phase"] == "validation" and r["accession"] in selection["excluded"]]
    summary = {}
    for label, k, n in [("validation included: class correct", sum(r["class_judgment"] == OK for r in val_inc), len(val_inc)),
                        ("validation included: times exactly correct", sum(r["times_judgment"] == OK for r in val_inc), len(val_inc)),
                        ("validation included: single-cell time course", sum(r["assay"] == SC for r in val_inc), len(val_inc)),
                        # GSE175634 was excluded by the frozen parser although its schedule is
                        # recoverable from the metadata: a parser error (fixed afterwards).
                        ("validation excluded: exclusion correct under protocol",
                         sum(r["final_status"] == "excluded" for r in val_exc), len(val_exc)),
                        ("validation excluded: true time course, not recoverable by protocol",
                         sum(r["exclusion_judgment"] == "missed" for r in val_exc), len(val_exc))]:
        lo, hi = wilson(k, n)
        summary[label] = dict(count=k, of=n, fraction=k / n, wilson_low=lo, wilson_high=hi)
        print(f"{label:55s} {k}/{n}  ({100 * k / n:.0f}%, 95% CI {100 * lo:.0f}-{100 * hi:.0f}%)")
    (RESULTS / "verification-summary.json").write_text(json.dumps(summary, indent=2))
    print(Counter(r["phase"] for r in rows), len(rows), "series judged")


if __name__ == "__main__":
    main()
