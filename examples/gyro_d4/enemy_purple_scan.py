"""Measure purple-enemy material with frozen v25 proposals and v31 corroboration."""
import argparse
from pathlib import Path

from enemy_mine import scan
from enemy_pseudo import digest
from enemy_purple_sources import inventory
from enemy_validation import require


WEIGHTS = {"640": "d56ef7d2eeb2264ec80fb2dbb7ce04bc478c3bd3c56ee62c5a42d86a7ad5a2ef",
           "320": "b8362cbf0575d5ef501adbcdde2051060f30be3165087da8b4a070d42380b156"}


def scan_sources(manifest, roots, names, weights, crop_weights, work):
    found, _ = inventory(manifest, roots)
    require(len(names) == len(set(names)) and all(name in found for name in names), "Ineligible source")
    require(digest(weights) == WEIGHTS["640"] and digest(crop_weights) == WEIGHTS["320"],
            "Different v25 model")
    for name in names:
        path, role, size = found[name]
        require(not path.is_symlink() and path.stat().st_size == size, "Source changed")
        scan(path, work / name, weights, crop_weights, 24)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", dest="roots", type=Path, action="append", required=True)
    parser.add_argument("--names", nargs="+", required=True)
    for field in ("weights", "crop-weights", "work"):
        parser.add_argument("--" + field, type=Path, required=True)
    scan_sources(**vars(parser.parse_args()))
