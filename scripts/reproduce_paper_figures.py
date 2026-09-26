"""Render Figures 3–7 from existing result CSV cells; never load a model."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('build/figures'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PDPL_FIGURE_OUT=str(args.output.resolve()), MPLBACKEND='Agg')
    for number in range(3, 8):
        subprocess.run([sys.executable, str(root / f'scripts/figures/plot_figure{number}.py')],
                       check=True, env=env)
    print('PASS: five figures rendered from existing cells; no metric computation')
if __name__ == '__main__':
    main()
