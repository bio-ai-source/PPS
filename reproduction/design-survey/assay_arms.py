"""Reconstruct time courses directly from single-cell RNA library metadata.
Runs offline from the original 311-record GEO query. One arm per eligible GSE.
"""
import csv
import gzip
import re
from collections import defaultdict, Counter
from pathlib import Path
import survey as s

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"
TECH = re.compile(r"single[- ]?(?:cell|nucle(?:us|i))|s[cn][ -]?rna[ -]?seq|10[xX]\s*genomics|chromium|drop[- ]?seq|in[- ]?drops?|seq[- ]?well|sci[- ]?rna[- ]?seq|split[- ]?seq|smart[- ]?seq[ -]?[23]\b", re.I)
NUC = re.compile(r"sn[- ]?rna|single[- ]?nucle|nuclei|nucleus",re.I)
BULK = re.compile(r"\bbulk\b|bulk[-_ ]?rna",re.I)
ARM = re.compile(r"^(?:condition|treatment(?: group)?|stimulus|genotype|strain|cell line|cell type|tissue|organ|infection|disease state|drug|perturbation|sex|group|experimental group|treatment condition|age|age group|injury|experiment id|clone|donor group|library|library type|infection state|virus strain|status|fshd status|sample type|muscle source|cell types|cellline|culture condition|differentiation condition|differentiation protocol)$",re.I)
SPATIAL = re.compile(r"spatial[-_ ]?(?:rna|transcript|gene expression)|\bvisium\b|space[-_ ]?ranger",re.I)
CAPTURE = re.compile(r"(?:^|[_ -])(?:reovirus[_ -])?xgen(?:$|[_ -])|xgen hybridization capture",re.I)
MEDIUM = re.compile(r"(?:^|[_ (])(BEGM|PneumaCult|serum|2i)(?=[_ )]|$)",re.I)
NO_CHIR = re.compile(r"\bno[-_ ]+chir\b",re.I)
TIME = re.compile(r"time|day|hpi|dpi|dpf|hpf|hps|dpa|hours?|week|harvest|duration|stage|after|post|collection",re.I)


def records(a, tag):
    with gzip.open(ROOT/"cache"/"series"/f"{a}-{tag}.txt.gz","rt",encoding="utf-8",errors="replace") as inp:
        return s.parse_soft(inp.read(),"Sample_" if tag=="gsm" else "Series_")


def feature(sample, mixed=False):
    if "rna-seq" not in " ".join(sample["Sample_library_strategy"]).lower():
        return
    title = " ".join(sample["Sample_title"])
    desc = " ".join(sample["Sample_extract_protocol_ch1"])
    labels = " ".join([title]+sample["Sample_characteristics_ch1"]+sample["Sample_source_name_ch1"])
    # Platform names can occur in spatial protocols and targeted recapture libraries.
    if SPATIAL.search(labels) or SPATIAL.search(desc) or CAPTURE.search(title + " " + desc):
        return
    if re.search(r"library type: (?:B cell receptor|HTO|TCR|ADT)|\b(?:ADT|ATAC) library", labels, re.I):
        return
    if BULK.search(labels) or re.search(r"(?:atac|chip)[-_ ]?seq",title,re.I):
        return
    # Mixed-modality series need an explicit sample label. Bulk-input library
    # protocols and kit names alone do not identify single-cell RNA libraries.
    if mixed and not TECH.search(labels):
        return
    if re.search(r"\b\d+\s*(?:ng|ug|µg)\s+(?:of )?(?:total |purified )?rna\b|single.cell rna.isolation kit",desc,re.I):
        return
    hit = TECH.search(labels) or TECH.search(desc)
    if not hit or (BULK.search(desc) and not TECH.search(title)):
        return
    if "CITE-seq GEX" in title: return "CITE-seq RNA", "CITE-seq GEX"
    if "Multiome GEX" in title: return "Multiome RNA", "Multiome GEX"
    if "DroNc" in title: return "nuclear RNA", "DroNc"
    nuclear=NUC.search(labels) or re.search(r"single[- ]?nucle(?:i|us)|sn[- ]?rna",desc,re.I)
    if "scRNA-seq" in labels or "sample type: Cells" in labels: nuclear=False
    return ("nuclear RNA" if nuclear else "single-cell RNA",hit.group())


def candidates(gsms,mixed):
    groups=defaultdict(list)
    totals=Counter()
    has_chir_control=any(NO_CHIR.search(g["Sample_title"][0]) for g in gsms)
    for sample in gsms:
        feat=feature(sample,mixed)
        if not feat: continue
        assay,evidence=feat
        pairs=s.characteristic_pairs(sample)
        cond=" | ".join(sorted(f"{k.lower()}={v}" for k,v in pairs if ARM.fullmatch(k)))
        # Retain series-specific experimental arms even when the labels are in titles.
        title=sample["Sample_title"][0]
        if re.match(r"10x_(cip|osk)_",title):
            cond+=" | reprogramming="+title.split("_")[1]
        media=MEDIUM.search(title)
        if media:
            cond+=" | medium="+media.group(1).lower()
        if has_chir_control:
            cond+=" | protocol="+("no CHIR" if NO_CHIR.search(title) else "standard")
        for label,value in pairs:
            if label.lower()=="batch.set.id":
                cond+=" | batch.set.id="+value
        for k,v in pairs:
            if not TIME.search(k) or s.NOT_TIME_KEY.search(k): continue
            totals[(" ".join(sample["Sample_organism_ch1"]),assay,cond,k.lower())]+=1
            parsed=s.parse_value(v,s.key_unit(k),stage="loose")
            if not parsed or parsed[1] in ("mo","y") or re.search(r"[,;/&+]|\d\s*[-–]\s*\d|\bon\b.*\boff\b|\band\b",v): continue
            hours, axis=s.to_hours(parsed)
            if hours<0: continue
            key=(" ".join(sample["Sample_organism_ch1"]),assay,cond,k.lower(),axis,parsed[1])
            groups[key].append((sample["_id"][0],v,round(hours,6),evidence,sample["Sample_title"][0]))
    return {k:g for k,g in groups.items() if len(g)==totals[k[:4]]}


def save(name,rows):
    with (OUT/(name+".csv")).open("w",encoding="utf8",newline="") as fh:
        writer=csv.DictWriter(fh,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    with (OUT/"population.csv").open(encoding="utf8") as fp:
        pop=list(csv.DictReader(fp))
    included=[]; ledger=[]; sample_rows=[]; used=set()
    for row in pop:
        a=row["accession"]
        se=records(a,"self")
        gsm=[r for r in records(a,"gsm") if r["_id"][0].startswith("GSM")]
        children=s.subseries_of(se)
        context=" ".join(se[0]["Series_title"]+se[0]["Series_overall_design"]) if se else ""
        mixed=bool(BULK.search(context))
        groups=candidates(gsm,mixed)
        qualified=[(k,g) for k,g in groups.items() if len(set(t[2] for t in g))>=3 and
                   len({t[0] for t in g})==len(g) and not used.intersection(x[0] for x in g)]
        n=len([x for x in gsm if feature(x,mixed)])
        if children: reason="SuperSeries"
        elif a=="GSE268256": reason="12, 24 and 36 h belong to bulk arm"
        elif BULK.search(row["title"]): reason="Bulk named in series title"
        elif not TECH.search(context): reason="No assay evidence in series title or design"
        elif not n: reason="No sample-level single-cell RNA library evidence"
        elif not qualified: reason="No complete arm with three distinct times"
        else: reason="Included"
        ledger.append(dict(accession=a,decision=reason,total_GSM=len(gsm),assay_GSM=n,mixed_series=int(mixed),
                           candidate_arms=len(qualified),children=" ".join(children),title=row["title"]))
        if reason!="Included": continue
        key,group=sorted(qualified,key=lambda p:(-len({r[2] for r in p[1]}),-len(p[1]),s.source_priority("char:"+p[0][3]),p[0]))[0]
        taxon,assay,arm,field,axis,unit=key
        times=sorted({x[2] for x in group})
        _,bulk=s.assay_flags(se)
        data=s.series_row(a,row["title"],taxon,len(group),True,bulk,"char:"+field,unit,axis,times,1.)
        data.update(assay=assay,arm=arm or "No stratifying field",n_series_GSM=len(gsm),
                    unit_of_analysis="One schedule per GSE")
        included.append(data)
        for sid,raw,h,tech,title in sorted(group,key=lambda x:(x[2],x[0])):
            assert sid not in used
            used.add(sid)
            sample_rows.append(dict(accession=a,sample=sid,assay=assay,library_evidence=tech,
                                    time_field=field,raw_time=raw,unit=unit,time_h=h,axis=axis,
                                    stratum=arm or "No stratifying field",sample_title=title))
    assert len(ledger)==len(pop)==311
    assert not {r["accession"] for r in included}.intersection(
        "GSE267256 GSE240057 GSE207705 GSE197458 GSE149178 GSE107874 GSE268256 GSE288914".split())
    save("arms",included);save("arm-samples",sample_rows);save("arm-screen",ledger)
    counts=Counter(r["schedule_class"] for r in included)
    measures=[("equally spaced",counts["equal"]),("repeated step",counts["lattice"]),
              ("geometric",counts["geometric"]),("irregular",counts["irregular"]),
              ("equal or repeated step",counts["equal"]+counts["lattice"])]
    summary=[dict(subset="all included",measure=measure,count=c,of=len(included),
                  fraction=c/len(included)) for measure,c in measures]
    save("arm-summary",summary)
    print(len(included),len(sample_rows),Counter(r["schedule_class"] for r in included))
    print(Counter(r["decision"] for r in ledger))


if __name__=="__main__":
    main()
