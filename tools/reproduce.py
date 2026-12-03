"""Verify archived evidence, redraw paper figures, or rebuild Source Data offline."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "reproduction"
# Each key is a command relative to the analysis directory. The targets are the
# filenames produced by that command, in the order used in the polished manuscript.
MAIN = {
    "concept-figure/plot_concept.py": [("Fig1", "concept-figure/fig1-concept")],
    "figures-main/plot_fig2.py": [("Fig2", "figures-main/fig2-axis-biology")],
    "achievability/plot_achievability.py": [("Fig3", "achievability/fig-achievability")],
    "figures-main/plot_fig4_design.py": [("Fig4", "figures-main/fig4-design")],
    "rpe1-destructive/make_figures.py": [("Fig5", "rpe1-destructive/figures/fig-rpe1-destructive")],
    "figures-main/plot_fig_pilot_light.py": [("Fig6", "figures-main/fig6-pilot-light")],
    "figures-main/plot_fig_drug.py": [("Fig7", "figures-main/fig7-drug-design")],
    "figures-main/plot_fig8_sequencing.py": [("Fig8", "figures-main/fig8-sequencing")],
    "figures-main/plot_fig9_guide.py": [("Fig9", "figures-main/fig9-guide")],
}
SUPPLEMENT = {
    "reproduce_figure2.py": [("FigS1", "figures/main-02-separation")],
    "validate_pps.py --plot-only": [("FigS2", "figures/main-03-validation")],
    "plot_figure4.py": [("FigS3", "figures/main-04-timing")],
    "design-benchmark-v2/plot_figures.py": [
        ("FigS4", "design-benchmark-v2/results/fig-benchmark-v2"),
        ("FigS5", "design-benchmark-v2/results/fig-allocation"),
        ("FigS6", "design-benchmark-v2/results/fig-config-b"),
        ("FigS7", "design-benchmark-v2/results/fig-proxy-calibration"),
    ],
    "model-extensions/plot_extensions.py": [
        ("FigS8", "model-extensions/fig-rotating-mean"), ("FigS9", "model-extensions/fig-highdim"),
    ],
    "rpe1-destructive/make_figures.py": [
        ("FigS10", "rpe1-destructive/figures/supp-rpe1-planning"),
        ("FigS11", "rpe1-destructive/figures/supp-rpe1-tolerance"),
        ("FigS12", "rpe1-destructive/figures/supp-rpe1-sync"),
    ],
    "pilot-light/plot_tolerance_theory.py": [
        ("FigS13", "pilot-light/figures/supp-resolution-condition"),
        ("FigS25", "pilot-light/figures/supp-pivot-tolerance"),
    ],
    "model-tolerance/plot_figure5.py": [("FigS14", "figures/main-05-rpe1")],
    "plot_supplementary.py": [("FigS15", "figures/supp-01-rpe1-axes"),
                              ("FigS16", "figures/supp-02-rpe1-transfer")],
    "rpe1-biology/figures.py": [(f"FigS{16+i}", f"rpe1-biology/supp-biology-{i}") for i in range(1, 5)],
    "external-check/plot_u2os.py": [("FigS21", "external-check/u2os-check")],
    "seq-circadian/figures.py": [("FigS22", "seq-circadian/figures/fig-seq-circadian")],
    "seq-rpe1/figures.py": [("FigS23", "seq-rpe1/figures/seq-rpe1")],
    "design-survey/plot_survey.py": [("FigS24", "design-survey/fig-survey")],
}
CHECKS = (
    "verify_headlines.py", "verify_pps.py", "achievability/check_achievability.py", "design-benchmark-v2/check_v2.py",
    "model-extensions/check_extensions.py", "rpe1-destructive/check_rpe1_v2.py",
    "rpe1-biology/check_biology.py", "seq-circadian/check_circadian.py", "seq-rpe1/check_seq_rpe1.py",
    "pilot-light/check_pilot_light.py", "pilot-light/tolerance_theory_summary.py --check",
    "drug-robustness/check_allocation_replays.py",
    "allocation-certificates/verify_allocation.py Source-Data.xlsx",
    "allocation-certificates/verify_rival_band.py Source-Data.xlsx",
)


def run(args, cwd):
    print("+", *args, flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-X", "utf8", *args], cwd=cwd, env=env, check=True)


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
    sub.add_parser("verify", help="check the submitted workbook, analytical and empirical results")
    fig = sub.add_parser("figures", help="redraw the nine main figures from bundled inputs")
    fig.add_argument("--supplement", action="store_true", help="also draw all 25 supplementary figures")
    for cmd in (fig, sub.add_parser("workbook", help="regenerate the indexed Source Data workbook")):
        cmd.add_argument("--out", type=Path, default=Path("reproduced"))
    args = parser.parse_args()
    if hasattr(args, "out") and args.out.resolve().is_relative_to(PAPER):
        parser.error("Choose an output directory outside the reference reproduction tree.")
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="pps-") as folder:
        temp = Path(folder)
        paper = temp / "reproduction"
        ignore = ["__pycache__", ".pytest_cache", "data", "*.nbc", "*.nbi"]
        if args.action == "figures":
            ignore.extend(["*.png", "*.pdf"])
        shutil.copytree(PAPER, paper, ignore=shutil.ignore_patterns(*ignore))
        shutil.copytree(ROOT / "examples", temp / "examples")
        if args.action == "verify":
            run(["-c", "import source_data; source_data.check()"], paper)
            run([str(ROOT / "tools/fucci_labels.py"), "verify"], paper)
            for command in CHECKS:
                run(command.split(), paper)
        elif args.action == "workbook":
            rebuilt = temp / "Source-Data.xlsx"
            run(["-c", "import sys, source_data; from pathlib import Path; source_data.main(Path(sys.argv[1]))",
                 str(rebuilt)], paper)
            publish(rebuilt, args.out / rebuilt.name)
        else:
            groups = {k: list(v) for k, v in MAIN.items()}
            if args.supplement:
                for command, outputs in SUPPLEMENT.items():
                    groups.setdefault(command, []).extend(outputs)
            for command in groups:
                run(command.split(), paper)
            for targets in groups.values():
                for label, stem in targets:
                    rendered = paper / (stem + ".pdf")
                    if not rendered.is_file() or rendered.stat().st_size == 0:
                        raise RuntimeError(f"{label} was not generated at {rendered}")
                    publish(rendered, args.out / f"{label}.pdf")
            print(f"{sum(map(len, groups.values()))} figures in {args.out.resolve()}")
    print(f"{args.action} completed in {time.monotonic()-start:.1f} s")


if __name__ == "__main__":
    main()
