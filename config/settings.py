from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "RideSense_Results"
ASSETS = ROOT / "assets"
DATA = ROOT / "Divvy_1500000.csv"
RF, NN = "Random Forest", "Deep Neural Network"
VERSION = "1.0.0"


def schema():
    return json.loads((ART / "schema.json").read_text(encoding="utf-8"))


def stamp(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns
