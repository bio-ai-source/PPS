"""Certify a fixed-time allocation for every axial rate gap from 30 to 180 deg/h.
Usage: python verify_rival_band.py Source-Data.xlsx
Dependencies: Python >=3.9 and mpmath. Read the precision written in the XLSX XML.
"""
import argparse
import posixpath
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET
from fractions import Fraction
from mpmath import iv

iv.dps = 45
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def source_weights(filename):
    with zipfile.ZipFile(filename) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        sheet = next(e for e in workbook.findall(".//s:sheet", NS)
                     if e.attrib["name"] == "Fig2f information")
        relid = sheet.attrib["{" + NS["r"] + "}id"]
        relations = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        target = next(e.attrib["Target"] for e in relations if e.attrib["Id"] == relid)
        path = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/" + target)
        rows = ET.fromstring(archive.read(path))
        def value(col, row):
            return rows.find(f".//s:c[@r='{col}{row}']/s:v", NS).text
        source_rows = (4, 14, 16)
        if [value("B", r) for r in source_rows] != ["6", "16", "18"]:
            raise ValueError("The input rows do not match FUCCI frames 6, 16 and 18.")
        return [iv.mpf(value("E", row)) for row in source_rows]


def interval_number(fraction):
    return iv.mpf(fraction.numerator) / fraction.denominator


def per_cell_score(q, angle_degrees):
    # Relative ages in hours are 0, 5/6, 1. The phase in the phasor is 2*h*t.
    h = interval_number(angle_degrees) * iv.pi / 180
    phases = (iv.mpf(0), 5*h/3, 2*h)
    real = sum(a*iv.cos(theta) for a, theta in zip(q, phases))
    imag = sum(a*iv.sin(theta) for a, theta in zip(q, phases))
    return (sum(q)-iv.sqrt(real**2 + imag**2))/144


def certify_floor(q, lower):
    # A common phase shift leaves the modulus invariant. Centre the three
    # ages at 5/6 h to tighten the analytic Lipschitz constant per degree/h.
    lipschitz = (q[0]*5/6 + q[2]/6)*iv.pi/(72*180)
    stack = [(Fraction(30), Fraction(180))]
    leaves = 0
    while stack:
        lo, hi = stack.pop()
        mid = (lo+hi)/2
        local_floor = per_cell_score(q, mid) - lipschitz*interval_number((hi-lo)/2)
        if local_floor > lower:
            leaves += 1
        else:
            if hi-lo < Fraction(1,10**12):
                raise RuntimeError("Chosen lower bound could not be certified.")
            stack.extend([(lo,mid),(mid,hi)])
    return leaves


def verify(filename):
    weights = source_weights(filename)
    counts = [(n0, n1, 72-n0-n1) for n0 in range(16,41) for n1 in range(16,57-n0)]
    assert len(counts) == 325
    winner = (30,25,17)
    nearest = (31,25,16)
    weighted = lambda n: [x*y for x,y in zip(n,weights)]
    for n in counts:
        if n == winner:
            continue
        q = weighted(n)
        # Every competing minimum is no greater than either endpoint value.
        cap = iv.mpf("1.59337164") if n == nearest else iv.mpf("1.59301504")
        assert any(per_cell_score(q, Fraction(h)) < cap for h in (30,180)), n
    comparisons = [(winner,"1.59488424","1.59488425"),
                   ((24,24,24),"1.54449976","1.54449977"),
                   ((32,16,24),"1.16562500","1.16562502")]
    for n,lo,hi in comparisons:
        q = weighted(n)
        leaves = certify_floor(q, iv.mpf(lo))
        assert any(per_cell_score(q,Fraction(h)) < iv.mpf(hi) for h in (30,180))
        print(f"{n}  worst band score in ({lo}, {hi}); "
              f"targeted score {float(per_cell_score(q,Fraction(60)).mid):.8f}; "
              f"{leaves} certified subintervals")
    print("324 competing allocations bounded above by 1.59337164.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    verify(parser.parse_args().workbook)
