"""Verify archived evidence, redraw all manuscript figures, or rebuild Source Data offline."""

import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "reproduction"

CHECKS = (
    "verify_empirical.py",
    "publication/check_views.py",
    "verify_reflection_bound.py",
    "extended-analyses/cross-study/check_prediction_exact.py",
    "schedule-audit/check_audit.py",
    "verify_pps.py",
    "verify_band_designs.py",
    "check_endpoints.py",
    "achievability/check_achievability.py",
    "angular-directions/check_angular.py",
    "design-benchmark/check_design.py",
    "design-sensitivity/check_designs.py",
    "model-extensions/check_extensions.py",
    "resolution-theory/check_alias_displacement.py",
    "resolution-theory/check_empirical_margins.py",
    "resolution-theory/check_exponent.py",
    "resolution-theory/check_margin_outcomes.py",
    "resolution-theory/check_tolerance_separation.py",
    "rival-power/check_tolerance_geometry.py",
    "rpe1-destructive/check_destructive.py",
    "rpe1-biology/check_biology.py",
    "seq-circadian/check_circadian.py",
    "seq-rpe1/check_seq_rpe1.py",
    "pilot-light/check_pilot_light.py",
    "pilot-light/tolerance_theory_summary.py --check",
    "drug-robustness/check_allocation_replays.py",
    "extended-analyses/reproduce.py check",
    "allocation-certificates/verify_allocation.py Source-Data.xlsx",
    "allocation-certificates/verify_rival_band.py Source-Data.xlsx",
)


def run(args, cwd):
    print("+", *args, flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT / "src"), env.get("PYTHONPATH")) if p)
    subprocess.run([sys.executable, "-X", "utf8", *args], cwd=cwd, env=env, check=True)


def check_survey(paper):
    """Regenerate the GEO census in the disposable copy and compare all fields."""
    names = ("arm-screen.csv", "arms.csv", "arm-samples.csv", "arm-summary.csv")
    folder = Path("design-survey") / "results"
    for name in names:
        (paper / folder / name).unlink()
    run(["design-survey/assay_arms.py"], paper)
    for name in names:
        def rows(root):
            with (root / folder / name).open(encoding="utf-8", newline="") as stream:
                return list(csv.reader(stream))
        expected, observed = rows(PAPER), rows(paper)
        if expected != observed:
            raise ValueError(f"GEO census differs from the archived {name}")
    print("Verified all GEO screening, schedule, sample and summary records.", flush=True)


def publish(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as f:
        stage = Path(f.name)
    try:
        shutil.copyfile(source, stage)
        stage.replace(destination)
    finally:
        stage.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("verify", help="check Source Data, reconstruct the GEO survey and run the archived statistical checks")
    fig = sub.add_parser("figures", help="redraw all 11 main figures and 3 supplementary figures from bundled inputs")
    fig.add_argument("--svg",action="store_true",help="also export editable SVG for the main and supplementary figures")
    for cmd in (fig, sub.add_parser("workbook", help="regenerate and verify Source-Data.xlsx")):
        cmd.add_argument("--out", type=Path, default=Path("reproduced"))
    args = parser.parse_args()
    if hasattr(args, "out") and args.out.resolve().is_relative_to(PAPER):
        parser.error("Choose an output directory outside the reference reproduction tree.")
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="pps-") as folder:
        temp = Path(folder)
        paper = temp / "reproduction"
        ignore = ["__pycache__", ".pytest_cache", "*.nbc", "*.nbi"]
        if args.action == "figures":
            ignore.extend(["*.png", "*.pdf"])
        def ignored(path, names):
            skip=shutil.ignore_patterns(*ignore)(path,names)
            if Path(path).name!='publication' and 'data' in names:
                skip.add('data')
            return skip
        shutil.copytree(PAPER, paper, ignore=ignored)
        shutil.copytree(ROOT / "examples", temp / "examples")
        shutil.copytree(ROOT / "src", temp / "src")
        if args.action == "verify":
            run(["-c", "import source_data; source_data.check()"], paper)
            run([str(ROOT / "tools/fucci_labels.py"), "verify"], paper)
            check_survey(paper)
            for command in CHECKS:
                run(command.split(), paper)
        elif args.action == "workbook":
            rebuilt = temp / "Source-Data.xlsx"
            run(["-c", "import sys, source_data; from pathlib import Path; source_data.main(Path(sys.argv[1]))",
                 str(rebuilt)], paper)
            publish(rebuilt, args.out / rebuilt.name)
        else:
            out_dir = temp / "figures-out"
            run(["figures-main/build_main_figures.py", str(out_dir)] + (["--svg"] if args.svg else []), paper)
            pdfs = sorted(out_dir.glob("*.pdf"))
            if len(pdfs) != 14:
                raise RuntimeError(f"Expected 14 figure PDFs, found {len(pdfs)}")
            if args.svg:
                svg_list=sorted(out_dir.glob('*.svg'))
                if len(svg_list)!=14:
                    raise RuntimeError(f"Expected 14 editable files, found {len(svg_list)}")
                for svg in svg_list:
                    publish(svg, args.out / svg.name)
            for pdf in pdfs:
                publish(pdf, args.out / pdf.name)
            print(f"{len(pdfs)} figures written to {args.out.resolve()}")
    print(f"{args.action} completed in {time.monotonic() - start:.1f} s")


if __name__ == "__main__":
    main()
