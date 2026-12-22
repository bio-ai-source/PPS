"""Draw the article figures (1–11) and Supplementary Figs. 1–3 offline.

Run python figures-main/build_main_figures.py OUTPUT_DIRECTORY [--svg]
from reproduction/. Figure 11 also has a self-contained driver in Additional
file 2. Legacy plotting utilities are retained for workbook reconstruction.
"""
import os
import shutil
import subprocess
import tempfile
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else PAPER / "figures-main" / "manuscript-figures"
    out.mkdir(parents=True, exist_ok=True)
    out=out.resolve()
    jobs=[f'fig{n:02d}' for n in range(1,11)] + [f'supp{n:02d}' for n in range(1,4)]
    for name in jobs:
        path=PAPER / 'publication' / (name+'.py')
        env=dict(os.environ)
        env['PYTHONPATH']=os.pathsep.join(filter(None,[str(path.parent),str(PAPER.parent/'src'),env.get('PYTHONPATH')]))
        cmd=[sys.executable,str(path),str(out)]
        if '--svg' in sys.argv[2:]:
            cmd.append('--svg')
        subprocess.run(cmd,cwd=path.parent,env=env,check=True)
        print(f"Rendered publication/{path.name}",flush=True)


    with tempfile.TemporaryDirectory() as tmp:
        sub=Path(tmp)/'period'
        shutil.copytree(PAPER/'publication'/'period',sub,ignore=shutil.ignore_patterns('results','__pycache__'))
        cmd=[sys.executable,str(sub/'plot_figure.py')]
        formats=['pdf']
        if '--svg' in sys.argv[2:]:
            formats.append('svg')
            cmd.append('--svg')
        subprocess.run(cmd,cwd=sub,env=env,check=True)
        for ext in formats:
            name=f'Figure-11.{ext}'
            shutil.copyfile(sub/'results'/name,out/name)
        print('Rendered publication/period/plot_figure.py',flush=True)


if __name__ == "__main__":
    main()
