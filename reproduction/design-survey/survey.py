"""Survey of collection schedules in single-cell time-course series deposited in GEO.

Stages (run in order; every network response is cached under cache/, so all stages
after `fetch` run offline and reproduce the tables exactly):

    python survey.py fetch       # E-utilities search + summaries, GEO series and sample metadata
    python survey.py parse       # collection times per series -> results/series.csv, results/excluded.csv
    python survey.py summarize   # class shares, Wilson intervals, lattice gaps -> results/summary.*
    python survey.py dump GSE... # compact metadata of chosen series for manual verification

Requests carry tool=pps-design-survey and no personal information; at most ~2.5 requests
per second are sent.
"""
import argparse
import csv
import gzip
import json
import math
import re
import sys
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
RESULTS = HERE / "results"
TOOL = "pps-design-survey"
QUERY = ('("single cell"[All Fields] OR "single-cell"[All Fields] OR "scRNA-seq"[All Fields] '
         'OR "single nucleus"[All Fields] OR "single-nucleus"[All Fields] OR "snRNA-seq"[All Fields]) '
         'AND ("time course"[All Fields] OR "time-course"[All Fields] OR "time series"[All Fields]) '
         'AND "gse"[Filter] AND "expression profiling by high throughput sequencing"[DataSet Type] '
         'AND ("2016/01/01"[PDAT] : "2025/12/31"[PDAT])')
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
PAUSE = 0.4


# ----------------------------------------------------------------------------- fetching
_LOCK = threading.Lock()
_LAST = [0.0]


def _throttle():
    """Space request starts by at least PAUSE seconds across all threads (< 3 per second)."""
    with _LOCK:
        wait = _LAST[0] + PAUSE - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _LAST[0] = time.monotonic()


def fetch(url, target, *, binary=False):
    """Return the cached response for url, downloading it once with retries.

    Cache files are written to a temporary name and renamed, so an interrupted run
    never leaves a truncated file behind.
    """
    target = CACHE / target
    if target.exists():
        with gzip.open(target, "rb") as stream:
            data = stream.read()
        return data if binary else data.decode("utf-8", "replace")
    delay = 2.0
    for attempt in range(8):
        try:
            _throttle()
            request = urllib.request.Request(url, headers={"User-Agent": TOOL})
            with urllib.request.urlopen(request, timeout=180) as response:
                data = response.read()
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            if attempt == 7:
                raise
            print(f"  retry {attempt + 1} after {type(error).__name__}: {error}", file=sys.stderr)
            time.sleep(delay)
            delay = min(delay * 2, 60)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + f".{threading.get_ident()}.part")
    with gzip.open(temporary, "wb") as stream:
        stream.write(data)
    temporary.replace(target)
    return data if binary else data.decode("utf-8", "replace")


def eutils(endpoint, **params):
    params.update(tool=TOOL, retmode="json")
    return EUTILS + endpoint + "?" + urllib.parse.urlencode(params)


def search_ids():
    first = json.loads(fetch(eutils("esearch.fcgi", db="gds", term=QUERY, retmax=0), "esearch-count.json.gz"))
    count = int(first["esearchresult"]["count"])
    result = json.loads(fetch(eutils("esearch.fcgi", db="gds", term=QUERY, retmax=count),
                              "esearch-ids.json.gz"))
    ids = result["esearchresult"]["idlist"]
    if len(ids) != count:
        raise RuntimeError(f"esearch returned {len(ids)} of {count} ids")
    return count, ids


def summaries(ids):
    records = {}
    for start in range(0, len(ids), 100):
        chunk = ids[start:start + 100]
        result = json.loads(fetch(eutils("esummary.fcgi", db="gds", id=",".join(chunk)),
                                  f"esummary-{start:05d}.json.gz"))["result"]
        for uid in result["uids"]:
            records[uid] = result[uid]
    return records


def series_text(accession):
    return fetch(f"{GEO}?acc={accession}&targ=self&form=text&view=brief", f"series/{accession}-self.txt.gz")


def sample_text(accession):
    return fetch(f"{GEO}?acc={accession}&targ=gsm&form=text&view=brief", f"series/{accession}-gsm.txt.gz")


def run_fetch():
    count, ids = search_ids()
    records = summaries(ids)
    rows = []
    for uid in ids:
        r = records[uid]
        rows.append(dict(uid=uid, accession=r["accession"], title=r["title"], n_samples=r["n_samples"],
                         pdat=r["pdat"], gdstype=r["gdstype"], taxon=r["taxon"]))
    with (RESULTS / "population.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    def one(accession):
        try:
            series_text(accession)
            sample_text(accession)
            return None
        except Exception as error:     # record and continue; parse marks it as a fetch failure
            return f"{accession}: fetch failed ({error})"

    # Three workers: GEO responses take seconds each, and the shared throttle keeps
    # request starts below three per second.
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, message in enumerate(pool.map(one, [row["accession"] for row in rows]), start=1):
            if message:
                print(message, file=sys.stderr, flush=True)
            if i % 25 == 0:
                print(f"fetched {i}/{len(rows)}", flush=True)
    protocol = json.loads((HERE / "protocol.json").read_text())
    protocol["hit_count"] = count
    protocol["fetched_on"] = time.strftime("%Y-%m-%d")
    (HERE / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(f"{count} series in the defined population; metadata cached.")


# ----------------------------------------------------------------------------- SOFT parsing
def parse_soft(text, prefix):
    """Records of a SOFT text block: list of dicts mapping field -> list of values."""
    records, current = [], None
    for line in text.splitlines():
        if line.startswith("^"):
            current = defaultdict(list)
            current["_id"] = [line.split("=", 1)[1].strip()] if "=" in line else [line]
            records.append(current)
        elif line.startswith("!" + prefix) and current is not None and "=" in line:
            key, value = line[1:].split("=", 1)
            current[key.strip()].append(value.strip())
    return records


# ----------------------------------------------------------------------------- time parsing
HOURS = {"min": 1 / 60, "h": 1.0, "d": 24.0, "w": 168.0, "mo": 730.5, "y": 8766.0}
UNIT_WORDS = [
    (r"min(?:ute)?s?|mins?", "min"),
    (r"h(?:ou)?rs?|hours?|h|hpf|hpi|hpa|hps|hpt|hpc|hph|hpe|hpr", "h"),
    (r"days?|d|dpf|dpi|dpa|dps|dpt|dpc|dph|div", "d"),
    (r"weeks?|wks?|wk|w", "w"),
    (r"months?|mos?|mo", "mo"),
    (r"years?|yrs?|y", "y"),
]
NUM = r"(-?\d+(?:\.\d+)?)"
# Suffix units after a number: '6h', '24 hours', '12 hpf', '3 days', '3d' (lower-case d only,
# so that '3D culture' is not read as three days), '2 weeks', '30 min'.
SUFFIX = (r"min(?:ute)?s?|mins?|h(?:ou)?rs?|hours?|h|hpf|hpi|hpa|hps|hpt|hpc|hph|hpe|hpr|days?|d|dpf|dpi|dpa|"
          r"dps|dpt|dpc|dph|div|weeks?|wks?|wk|w|months?|mos?|years?|yrs?|y")
VALUE_UNIT = re.compile(rf"(?<![A-Za-z0-9])(?<!\d\.){NUM}\s*-?\s*({SUFFIX})(?![A-Za-z])", re.I)
# Lower-case unit run into a capitalized word: '+6hrDox', '24hLPS' (case sensitive).
VALUE_UNIT_CAMEL = re.compile(rf"(?<![A-Za-z0-9])(?<!\d\.){NUM}\s*(hrs?|hours?|h|min|days?|d|wks?|weeks?)(?=[A-Z])")
# Prefix units before a number: only spelled-out words, and the delimited day form 'D3'/'d3'
# ('H1', 'hESC H9', 'MIN6' or 'W1' are cell lines or labels, not times).
UNIT_VALUE = re.compile(rf"(?<![A-Za-z])(day|days|hour|hours|hr|hrs|week|weeks|wk|month|months)"
                        rf"\s*[-_ ]?{NUM}(?![\d.])", re.I)
DAY_CODE = re.compile(rf"(?:^|[\s_\-./(])[Dd]{NUM}(?=$|[\s_\-./),])")
CAMEL_DAY = re.compile(rf"(?<=[a-z])Day[_\- ]?{NUM}(?![\d.])")          # 'SampleDay3'
STAGE = re.compile(rf"(?<![A-Za-z0-9])([EP]){NUM}(?![\d.])")          # E12.5, P7 (case sensitive)
STAGE_STRICT = re.compile(r"(?<![A-Za-z0-9])E(\d{1,2}\.(?:5|25|75))(?![\d.])")   # titles: E12.5 / E8.25 forms only
STAGE_WORDS = re.compile(rf"\b(embryonic|post[- ]?natal)\s+day\s*{NUM}|\bPND\s*{NUM}", re.I)
RANGE = re.compile(rf"{NUM}\s*(?:-|–|to)\s*{NUM}\s*-?\s*({SUFFIX})(?![A-Za-z])", re.I)


def _fraction_ok(value):
    """Decimal days such as 0.5 or 8.25 are times; '.1', '.2' after a day code are replicate labels."""
    return round(value * 4) == value * 4
TIME_KEY = re.compile(r"time|timepoint|time point|day|hour|hr\b|stage|age|hpf|dpf|hpi|dpi|week|"
                      r"collection|harvest|duration|post|developmental|differentiation", re.I)
NOT_TIME_KEY = re.compile(r"zone|cell line|cell type|strain|passage|batch|lane|run|replicate|sex|gender|"
                          r"number|count|genotype|tissue|organism|antibody|barcode|chemistry|platform|"
                          r"donor|patient|individual|subject|sample id|library", re.I)
DONOR_AGE = re.compile(r"\bage\b", re.I)
KEY_PRIORITY = [re.compile(p, re.I) for p in (r"time", r"hour|hr\b|hpf|hpi|dpf|dpi", r"day", r"week",
                                               r"stage|developmental", r"age", r".")]


def unit_of(word):
    word = word.lower()
    for pattern, unit in UNIT_WORDS:
        if re.fullmatch(pattern, word, re.I):
            return unit
    return None


def key_unit(key):
    """Unit implied by a characteristic name such as 'time (h)' or 'day'."""
    k = key.lower()
    for pattern, unit in ((r"\bmin", "min"), (r"\(h\)|\bhours?\b|\bhrs?\b|hpf|hpi|hpa|\bh\b", "h"),
                          (r"\bdays?\b|dpf|dpi|\(d\)", "d"), (r"\bweeks?\b|\(w\)", "w")):
        if re.search(pattern, k):
            return unit
    return None


def parse_value(text, default_unit=None, stage="loose"):
    """One collection time from a string: (value, unit, axis) or None.

    axis is 'clock' for ordinary times, 'E' or 'P' for embryonic or postnatal day.
    stage='loose' accepts E12/P7 forms (field names about stage, age or time),
    'strict' only E12.5-style embryonic days (titles), 'none' neither.
    A bare number is accepted only when the field name implies a unit.
    """
    text = text.strip()
    if not text:
        return None
    if RANGE.search(text):
        return None                                   # '63-66 hours' is a range, not a collection time
    result = _parse_value(text, default_unit, stage)
    if result is not None and abs(result[0]) >= 10000:
        return None                                   # dates and identifiers such as 20200212
    return result


def _parse_value(text, default_unit, stage):
    m = STAGE_WORDS.search(text)
    if m:
        if m.group(1):
            return float(m.group(2)), "d", "E" if m.group(1).lower() == "embryonic" else "P"
        return float(m.group(3)), "d", "P"
    suffixed = [m for m in VALUE_UNIT.finditer(text) if m.group(2) != "D"]   # '3D culture' is not 3 days
    suffixed += list(VALUE_UNIT_CAMEL.finditer(text))
    if stage == "loose":
        m = STAGE.search(text)
        if m and not suffixed:
            return float(m.group(2)), "d", m.group(1)
    elif stage == "strict":
        m = STAGE_STRICT.search(text)
        if m:
            return float(m.group(1)), "d", "E"
    for m in suffixed:
        unit = unit_of(m.group(2))
        if unit:
            return float(m.group(1)), unit, "clock"
    m = UNIT_VALUE.search(text)
    if m:
        unit = unit_of(m.group(1))
        if unit:
            return float(m.group(2)), unit, "clock"
    for pattern in (DAY_CODE, CAMEL_DAY):
        m = pattern.search(text)
        if m:
            value = float(m.group(1))
            if not _fraction_ok(value):
                value = float(int(value))             # 'D2.1' = day 2, replicate 1
            return value, "d", "clock"
    if default_unit and re.fullmatch(rf"\s*{NUM}\s*", text):
        return float(text), default_unit, "clock"
    return None


def characteristic_pairs(sample):
    pairs = []
    for entry in sample.get("Sample_characteristics_ch1", []):
        if ":" in entry:
            key, value = entry.split(":", 1)
            pairs.append((key.strip(), value.strip()))
    return pairs


def candidate_axes(samples):
    """Per-sample times from each candidate source; returns {source: [time or None per sample]}."""
    sources = defaultdict(lambda: [None] * len(samples))
    for i, sample in enumerate(samples):
        for key, value in characteristic_pairs(sample):
            if NOT_TIME_KEY.search(key):
                continue
            timed = bool(TIME_KEY.search(key))
            parsed = parse_value(value, key_unit(key) if timed else None,
                                 stage="loose" if timed else "strict")
            if parsed is None:
                continue
            if parsed[1] in ("y", "mo") and parsed[2] == "clock" and (DONOR_AGE.search(key) or not timed):
                continue          # ages in months or years are donor covariates, not collection times
            sources[f"char:{key.lower()}"][i] = parsed
        for field in ("Sample_title", "Sample_source_name_ch1"):
            for value in sample.get(field, []):
                parsed = parse_value(value, None, stage="strict")
                if parsed is not None and parsed[1] not in ("mo", "y"):
                    sources[f"field:{field}"][i] = parsed
    return sources


MOUSE_BIRTH_E = 19.5      # postnatal day 0 = embryonic day 19.5 (laboratory mouse)
# Priority of candidate sources (lower is preferred): characteristic names about time come
# first, then sample titles, then ages (often donor or animal covariates), other fields last.
SOURCE_PRIORITY = [(re.compile(r"time", re.I), 0), (re.compile(r"hour|hr\b|hpf|hpi|dpf|dpi", re.I), 1),
                   (re.compile(r"day", re.I), 2), (re.compile(r"week", re.I), 3),
                   (re.compile(r"stage|developmental", re.I), 4)]


def to_hours(parsed):
    value, unit, axis = parsed
    return value * HOURS[unit], axis


def source_priority(name):
    if name.startswith("char:"):
        key = name[5:]
        for pattern, rank in SOURCE_PRIORITY:
            if pattern.search(key):
                return rank
        return 6 if DONOR_AGE.search(key) else 7
    if name == "field:Sample_title":
        return 5
    if name == "field:Sample_source_name_ch1":
        return 8
    return 9                                       # design text


def evaluate_source(name, found, n_samples, taxon):
    """Distinct times (hours) of one candidate source, or a reason why it cannot be used."""
    axes = {v[2] for v in found}
    if axes == {"E", "P"} and "Mus musculus" in taxon:
        found = [(v + MOUSE_BIRTH_E, u, "E") if a == "P" else (v, u, a) for v, u, a in found]
        axes = {"E"}
    hours = sorted({round(to_hours(v)[0], 6) for v in found})
    candidate = dict(source=name, axes=axes, times=hours, n_times=len(hours),
                     coverage=len(found) / max(n_samples, 1), priority=source_priority(name),
                     units=sorted({v[1] for v in found}))
    if len(axes) > 1:
        candidate["problem"] = "multiple incompatible time axes"
    elif len(hours) < 3:
        candidate["problem"] = "fewer than 3 distinct times"
    return candidate


LIST_SEP = r"\s*(?:,|;|/|&|\band\b|\bor\b)\s*(?:and\s+|or\s+)?"
NUMBERS_THEN_UNIT = re.compile(rf"(?<![\w.])((?:\d+(?:\.\d+)?{LIST_SEP}){{2,}}\d+(?:\.\d+)?)\s*-?\s*({SUFFIX})\b", re.I)
UNIT_THEN_NUMBERS = re.compile(rf"\b(days?|hours?|hrs?|weeks?|day|d)\s*((?:\d+(?:\.\d+)?{LIST_SEP}){{2,}}\d+(?:\.\d+)?)", re.I)
STAGE_LIST = re.compile(r"(E\d{1,2}(?:\.5)?(?:\s*(?:,|and|&|or)\s*(?:and\s+)?E\d{1,2}(?:\.5)?){2,})")


def design_text_times(series, text=None):
    """The longest explicit list of >= 3 collection times in the series summary or design text
    (or in ``text``, e.g. a characteristic value such as 'injury time points: 0, 3, 6, 10 days')."""
    if text is None:
        if not series:
            return []
        text = " ".join(series[0].get("Series_overall_design", []) + series[0].get("Series_summary", []))
    lists = []
    for m in NUMBERS_THEN_UNIT.finditer(text):
        unit = unit_of(m.group(2)) if m.group(2) != "D" else None
        if unit and unit not in ("mo", "y"):
            lists.append([(float(x), unit, "clock") for x in re.findall(r"\d+(?:\.\d+)?", m.group(1))])
    for m in UNIT_THEN_NUMBERS.finditer(text):
        unit = unit_of(m.group(1))
        if unit:
            lists.append([(float(x), unit, "clock") for x in re.findall(r"\d+(?:\.\d+)?", m.group(2))])
    for m in STAGE_LIST.finditer(text):
        lists.append([(float(x), "d", "E") for x in re.findall(r"E(\d+(?:\.\d+)?)", m.group(1))])
    # Runs of individually unit-bearing tokens: 'Day0, Day3, day6, day9' or '24h, 48h and 72h'.
    tokens = [(m.start(), m.end(), parse_value(m.group(0), None, stage="none"))
              for m in re.finditer(rf"(?<![\w.])(?:\d+(?:\.\d+)?\s*-?\s*(?:{SUFFIX})|(?:day|d)\s*\d+(?:\.\d+)?)(?![A-Za-z])",
                                   text, re.I)]
    run = []
    for start, end, parsed in tokens:
        if parsed is None:
            continue
        if run and re.fullmatch(rf"{LIST_SEP}|\s*", text[run[-1][1]:start], re.I):
            run.append((start, end, parsed))
        else:
            if len(run) >= 3:
                lists.append([p for _, _, p in run])
            run = [(start, end, parsed)]
    if len(run) >= 3:
        lists.append([p for _, _, p in run])
    lists = [l for l in lists if len({round(to_hours(v)[0], 6) for v in l}) >= 3]
    return max(lists, key=lambda l: len({round(to_hours(v)[0], 6) for v in l}), default=[])


def choose_axis(samples, series=None, taxon=""):
    """Pick the preferred valid time source with >= 3 distinct times on one axis.

    Returns (chosen, None) or (None, best invalid candidate)."""
    sources = candidate_axes(samples)
    candidates = []
    for name, values in sources.items():
        found = [v for v in values if v is not None]
        if not found:
            continue
        candidate = evaluate_source(name, found, len(samples), taxon)
        candidates.append(candidate)
        if candidate.get("problem") == "multiple incompatible time axes":
            # Separate experiments on different axes (e.g. embryos by stage and gastruloids by
            # hours in culture): each axis can still be a time course of its own.
            for axis in sorted({v[2] for v in found}):
                part = [v for v in found if v[2] == axis]
                candidates.append(evaluate_source(f"{name}[{axis}]", part, len(samples), taxon))
    valid = [c for c in candidates if "problem" not in c]
    if not valid:
        # Lists written into one field: a characteristic value (multiplexed samples) or the design text.
        values = sorted({f"{k}: {v}" for s in samples for k, v in characteristic_pairs(s)
                         if TIME_KEY.search(k) and not NOT_TIME_KEY.search(k)})
        listed = design_text_times(None, " ; ".join(values))
        if not listed:
            # A unit stated in the field name, numbers listed in multiplexed values:
            # 'differentiation day: multiplexed sample (pool of 7, 3, 1 respectively)'.
            for s in samples:
                for k, v in characteristic_pairs(s):
                    unit = key_unit(k) if TIME_KEY.search(k) and not NOT_TIME_KEY.search(k) else None
                    numbers = re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", v) if unit else []
                    if len(numbers) >= 2:
                        listed.extend((float(x), unit, "clock") for x in numbers)
        for name, listed in (("characteristic-list", listed),
                             ("design-text", design_text_times(series))):
            if not listed:
                continue
            c = evaluate_source(name, listed, len(samples), taxon)
            c["coverage"] = float("nan")
            if "problem" not in c:
                valid = [c]
                break
            candidates.append(c)
    if not valid:
        ranked = sorted(candidates, key=lambda c: (c.get("problem") != "multiple incompatible time axes"
                                                   if c["n_times"] >= 3 else True, -c["n_times"]))
        return None, (ranked[0] if ranked else None)
    valid.sort(key=lambda c: (c["priority"], -c["coverage"], -c["n_times"]))
    return valid[0], None


SC_TERMS = re.compile(r"single[- ]?cell|single[- ]?nucle|scrna|snrna|sc-rna|10x", re.I)
SC_ASSAY = re.compile(r"single[- ]?cell(?![- ](?:stage|embryo|zygote|suspension))|single[- ]?nucle|scrna|snrna|"
                      r"sc-rna|10x|chromium|drop-seq|indrop|smart-seq|fluidigm c1|split-seq|sci-rna|cite-seq|"
                      r"evercode|rhapsody", re.I)


def assay_flags(series):
    """(single-cell assay named in the series text, bulk RNA-seq mentioned in the series text)."""
    if not series:
        return False, False
    text = " ".join(series[0].get("Series_title", []) + series[0].get("Series_summary", [])
                    + series[0].get("Series_overall_design", []))
    return bool(SC_ASSAY.search(text)), bool(re.search(r"\bbulk\b", text, re.I))
EMBRYO_STAGE = re.compile(r"(?:single|one)[- ]?cell[- ](?:stage|embryo|zygote)", re.I)


def series_exclusion(series, samples):
    """Series-level reasons to leave a hit out of the single-cell population."""
    if series:
        text = " ".join(series[0].get("Series_title", []) + series[0].get("Series_summary", [])
                        + series[0].get("Series_overall_design", []))
        mentions = list(SC_TERMS.finditer(text))
        if mentions and all(EMBRYO_STAGE.match(text, m.start()) for m in mentions):
            return "single-cell term refers to an embryo stage"
    bulk = sum(bool(re.search(r"\bbulk\b", " ".join(s.get("Sample_title", []) + s.get("Sample_characteristics_ch1", [])),
                              re.I)) for s in samples)
    if samples and bulk >= 0.8 * len(samples):
        return "samples labelled bulk RNA-seq"
    return None


# ----------------------------------------------------------------------------- classification
def lattice_gap(times, resolution=1 / 60):
    """Largest g such that every difference is an integer multiple of g (times in hours, 1-min grid)."""
    ticks = [round((t - times[0]) / resolution) for t in times]
    # Times are stored in hours with six decimals, so allow a hundredth of a tick.
    if any(abs((t - times[0]) / resolution - k) > 1e-2 for t, k in zip(times, ticks)):
        return None
    g = 0
    for k in ticks[1:]:
        g = math.gcd(g, k)
    return g * resolution


def classify(times):
    gaps = [b - a for a, b in zip(times, times[1:])]
    small, large = min(gaps), max(gaps)
    g = lattice_gap(times)
    if large <= 1.05 * small:
        return "equal", sum(gaps) / len(gaps), g
    # Common lattice: an equal grid with missing visits -- every difference is an integer
    # multiple of the smallest gap, and that smallest gap occurs at least twice.
    smallest_repeats = sum(abs(x - small) <= 1e-6 * max(1, small) for x in gaps) >= 2
    if g is not None and g > 0 and abs(g - small) <= 1e-6 * max(1, small) and smallest_repeats:
        return "lattice", g, g
    # Geometric (log-like) spacing: gaps grow, either by at least 1.5-fold at every step, or
    # positive times grow by roughly constant ratios >= 1.5 while the gaps never shrink.
    positive = [t for t in times if t > 0]
    if len(gaps) >= 2 and all(b >= 1.5 * a for a, b in zip(gaps, gaps[1:])):
        return "geometric", None, g
    if len(positive) >= 3 and all(b >= a for a, b in zip(gaps, gaps[1:])):
        ratios = [b / a for a, b in zip(positive, positive[1:])]
        if min(ratios) >= 1.5 and max(ratios) <= 1.5 * min(ratios):
            return "geometric", None, g
    return "irregular", None, g


def subseries_of(series):
    """Accessions listed as 'SuperSeries of:' in the series relations."""
    if not series:
        return []
    return [r.split(":", 1)[1].strip() for r in series[0].get("Series_relation", [])
            if r.lower().startswith("superseries of")]


def series_row(accession, title, taxon, n_samples, single_cell, mentions_bulk, source, units, axis, times,
               coverage, corrected=""):
    kind, step, g = classify(times)
    alias = None if (g in (None, 0)) else 180 / g
    return dict(accession=accession, title=title, taxon=taxon, n_samples=n_samples,
                single_cell_named=int(single_cell), bulk_mentioned=int(mentions_bulk),
                source=source, units=units, axis=axis, n_times=len(times),
                times_h=";".join(f"{t:g}" for t in times), coverage=coverage,
                schedule_class=kind, step_h="" if step is None else f"{step:g}",
                lattice_gap_h="" if g is None else f"{g:g}",
                first_alias_deg_per_h="" if alias is None else f"{alias:g}", manual_correction=corrected)


def apply_corrections(included, excluded, population):
    """Manual corrections of clear-cut errors found during verification (corrections.json)."""
    path = HERE / "corrections.json"
    if not path.exists():
        return
    corrections = {k: v for k, v in json.loads(path.read_text()).items() if k.startswith("GSE")}
    titles = {r["accession"]: r for r in population}
    for accession, fix in corrections.items():
        included[:] = [r for r in included if r["accession"] != accession]
        excluded[:] = [r for r in excluded if r["accession"] != accession]
        if fix["action"] == "exclude":
            excluded.append(dict(accession=accession, reason="manual correction", detail=fix["reason"]))
            continue
        series = parse_soft(series_text(accession), "Series_")
        samples = [s for s in parse_soft(sample_text(accession), "Sample_") if s["_id"][0].startswith("GSM")]
        single_cell, mentions_bulk = assay_flags(series)
        days = [float(t) + (MOUSE_BIRTH_E if fix["axis"] == "P" else 0.0) for t in fix["times"]]
        hours = sorted(round(d * HOURS[fix["unit"]], 6) for d in days)
        included.append(series_row(accession, titles[accession]["title"], titles[accession]["taxon"], len(samples),
                                   single_cell, mentions_bulk, "manual correction", fix["unit"],
                                   "E" if fix["axis"] == "P" else fix["axis"], hours, float("nan"), fix["reason"]))
    included.sort(key=lambda r: [r["accession"] for r in population].index(r["accession"]))


def run_parse():
    population = list(csv.DictReader((RESULTS / "population.csv").open(encoding="utf-8")))
    members = {row["accession"] for row in population}
    included, excluded = [], []
    for row in population:
        accession = row["accession"]
        try:
            samples = parse_soft(sample_text(accession), "Sample_")
            series = parse_soft(series_text(accession), "Series_")
        except Exception as error:
            excluded.append(dict(accession=accession, reason="fetch failed", detail=str(error)[:200]))
            continue
        children = [c for c in subseries_of(series) if c in members]
        if children:
            # The sub-series are analysed themselves; the SuperSeries would count them twice
            # and merges unrelated experiments into one schedule.
            excluded.append(dict(accession=accession, reason="SuperSeries of included sub-series",
                                 detail=";".join(children)))
            continue
        samples = [s for s in samples if s["_id"][0].startswith("GSM")]
        if not samples:
            excluded.append(dict(accession=accession, reason="no sample metadata", detail=""))
            continue
        reason = series_exclusion(series, samples)
        if reason:
            excluded.append(dict(accession=accession, reason=reason, detail=""))
            continue
        chosen, best = choose_axis(samples, series, row["taxon"])
        if chosen is None:
            if best is None:
                excluded.append(dict(accession=accession, reason="no parseable times", detail=""))
            else:
                excluded.append(dict(accession=accession, reason=best.get("problem", "fewer than 3 distinct times"),
                                     detail=f"{best['source']}: {sorted(best['axes'])} {best['times'][:12]}"))
            continue
        title = series[0].get("Series_title", [row["title"]])[0] if series else row["title"]
        single_cell, mentions_bulk = assay_flags(series)
        included.append(series_row(accession, title, row["taxon"], len(samples), single_cell, mentions_bulk,
                                   chosen["source"], "/".join(chosen["units"]), next(iter(chosen["axes"])),
                                   chosen["times"], round(chosen["coverage"], 3)))
    apply_corrections(included, excluded, population)
    for name, rows in (("series", included), ("excluded", excluded)):
        with (RESULTS / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(included)} included, {len(excluded)} excluded of {len(population)}")
    print(Counter(r["reason"] for r in excluded))
    print(Counter(r["schedule_class"] for r in included))


# ----------------------------------------------------------------------------- summaries
def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, centre + half


def run_summarize():
    all_rows = list(csv.DictReader((RESULTS / "series.csv").open(encoding="utf-8")))
    excluded = list(csv.DictReader((RESULTS / "excluded.csv").open(encoding="utf-8")))
    out = []
    for subset, rows in (("all included", all_rows),
                         ("single-cell assay named, no bulk mention",
                          [r for r in all_rows if r["single_cell_named"] == "1" and r["bulk_mentioned"] == "0"]),
                         ("clock-time axis in hours", [r for r in all_rows if r["axis"] == "clock"])):
        out.extend(summarize_subset(subset, rows))
    with (RESULTS / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    for r in out:
        print(f"{r['subset'][:28]:28s} {r['measure']:45s} {r['count']:4d}/{r['of']:<4d} {100 * r['fraction']:5.1f}% "
              f"[{100 * r['wilson_low']:.1f}, {100 * r['wilson_high']:.1f}]")
    rows = all_rows
    n = len(rows)
    n_times = sorted(int(r["n_times"]) for r in rows)
    counts = Counter(r["schedule_class"] for r in rows)

    def quantile(values, q):
        position = (len(values) - 1) * q
        lo, hi = math.floor(position), math.ceil(position)
        return values[lo] + (values[hi] - values[lo]) * (position - lo)

    lattice_like = [r for r in rows if r["schedule_class"] in ("equal", "lattice")]
    summary = dict(population=n + len(excluded), included=n, excluded=len(excluded),
                   excluded_reasons=Counter(r["reason"] for r in excluded),
                   sources=Counter(r["source"] if not r["source"].startswith("char:") else "characteristic"
                                   for r in rows),
                   axes=Counter(r["axis"] for r in rows),
                   n_times_median=quantile(n_times, .5), n_times_q1=quantile(n_times, .25),
                   n_times_q3=quantile(n_times, .75), n_times_min=n_times[0], n_times_max=n_times[-1],
                   classes=counts, single_cell_named_no_bulk=sum(r["single_cell_named"] == "1" and
                                                                 r["bulk_mentioned"] == "0" for r in rows),
                   lattice_steps_h=sorted(float(r["step_h"]) for r in lattice_like))
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "lattice_steps_h"}, indent=1))


def summarize_subset(subset, rows):
    n = len(rows)
    counts = Counter(r["schedule_class"] for r in rows)
    lattice_like = [r for r in rows if r["schedule_class"] in ("equal", "lattice")]
    out = []
    for label, k in [("equally spaced", counts["equal"]), ("common lattice (not equal)", counts["lattice"]),
                     ("equal or common lattice", len(lattice_like)), ("geometric", counts["geometric"]),
                     ("irregular", counts["irregular"])]:
        lo, hi = wilson(k, n)
        out.append(dict(subset=subset, measure=label, count=k, of=n, fraction=k / n, wilson_low=lo, wilson_high=hi))
    for threshold in (6, 24):
        k = sum(float(r["step_h"]) >= threshold - 1e-9 for r in lattice_like)
        lo, hi = wilson(k, n)
        out.append(dict(subset=subset, measure=f"equal or lattice with gap >= {threshold} h", count=k, of=n,
                        fraction=k / n, wilson_low=lo, wilson_high=hi))
        lo2, hi2 = wilson(k, len(lattice_like))
        out.append(dict(subset=subset, measure=f"gap >= {threshold} h among equal or lattice", count=k,
                        of=len(lattice_like), fraction=k / max(1, len(lattice_like)), wilson_low=lo2,
                        wilson_high=hi2))
    # Any schedule (whatever its class) whose differences share a common gap of >= 6 h has an
    # exact half-turn alias at 180/g degrees per hour or slower.
    for threshold in (6, 24):
        k = sum(r["lattice_gap_h"] != "" and float(r["lattice_gap_h"]) >= threshold - 1e-9 for r in rows)
        lo, hi = wilson(k, n)
        out.append(dict(subset=subset, measure=f"any class, common gap of all differences >= {threshold} h",
                        count=k, of=n, fraction=k / n, wilson_low=lo, wilson_high=hi))
    return out



def run_dump(accessions):
    population = {r["accession"]: r for r in csv.DictReader((RESULTS / "population.csv").open(encoding="utf-8"))}
    parsed = {r["accession"]: r for r in csv.DictReader((RESULTS / "series.csv").open(encoding="utf-8"))}
    excluded = {r["accession"]: r for r in csv.DictReader((RESULTS / "excluded.csv").open(encoding="utf-8"))}
    for accession in accessions:
        print("=" * 100)
        print(accession, "|", population[accession]["title"][:150])
        series = parse_soft(series_text(accession), "Series_")
        design = " ".join(series[0].get("Series_overall_design", []))[:600] if series else ""
        print("DESIGN:", design)
        samples = [s for s in parse_soft(sample_text(accession), "Sample_") if s["_id"][0].startswith("GSM")]
        keys = defaultdict(Counter)
        for s in samples:
            for k, v in characteristic_pairs(s):
                keys[k][v] += 1
        for k, values in keys.items():
            shown = "; ".join(f"{v}" for v, _ in values.most_common(14))
            print(f"  [{k}] ({len(values)} values) {shown[:300]}")
        print("  TITLES:", " | ".join(s.get("Sample_title", [""])[0] for s in samples[:12])[:500])
        if accession in parsed:
            p = parsed[accession]
            print(f"  PARSED: {p['source']} -> {p['times_h']} h ({p['schedule_class']}, gap {p['lattice_gap_h']})")
        else:
            e = excluded.get(accession, {})
            print(f"  EXCLUDED: {e.get('reason')} {e.get('detail', '')[:200]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("fetch", "parse", "summarize", "dump"))
    parser.add_argument("accessions", nargs="*")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    {"fetch": run_fetch, "parse": run_parse, "summarize": run_summarize}.get(
        args.stage, lambda: run_dump(args.accessions))()


if __name__ == "__main__":
    main()
