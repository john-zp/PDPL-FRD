"""Portable public reproduction command; never invoked by release smoke tests."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdpl_frd.canonical.train import main
if __name__ == "__main__":
    main("B")
