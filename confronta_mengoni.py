"""confronto diretto: encoding di Mengoni vs encoding centrato"""
import sys

from Code.main import main

DEFAULTS = [
    "--experiment", "mengoni-like",
    "--class-mode", "happy-sad-only",
    "--topology", "all",
    "--preprocess", "none,center",
    "--encoders", "qram-ideal",
    "--output-dir", "confronto_mengoni",
]

if __name__ == "__main__":
    raise SystemExit(main(DEFAULTS + sys.argv[1:]))
