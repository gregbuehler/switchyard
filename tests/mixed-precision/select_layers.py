"""Create a new, portable expert map from CPU sweep measurements."""
import argparse
import json
import os
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--keep", type=int, required=True, help="number of layers to retain from the donor")
    parser.add_argument("--seed", type=int, help="sample a random control instead of ranking by KL per byte")
    args = parser.parse_args()
    profile = json.loads(args.reference.read_text(encoding="utf-8"))
    results = json.loads(args.scores.read_text(encoding="utf-8"))
    layers = sorted(profile["donorLayers"])
    rows = results["scores"]
    if (profile["version"] != 1 or results["version"] != 1
            or any(profile[key].lower() != results[key].lower() for key in ("baseSha256", "donorSha256"))
            or results["donorLayers"] != layers or sorted(row["layer"] for row in rows) != layers):
        parser.error("sweep and reference map disagree")
    if not 0 <= args.keep <= len(rows) or any(row["bytesSaved"] <= 0 for row in rows):
        parser.error("check the layer count and ensure that each downgrade saves space")
    if args.seed is None:
        ranked = sorted(rows, key=lambda r: (-r["meanKl"] / r["bytesSaved"], r["layer"]))
        selected = [r["layer"] for r in ranked[:args.keep]]
    else:
        selected = random.Random(args.seed).sample(layers, args.keep)
    profile["donorLayers"] = sorted(selected)
    donor = (args.reference.parent / profile["donor"]).resolve()
    try:
        profile["donor"] = Path(os.path.relpath(donor, args.output.parent.resolve())).as_posix()
    except ValueError:  # Windows drives can differ.
        profile["donor"] = donor.as_posix()
    with args.output.open("x", encoding="utf-8") as dest:
        json.dump(profile, dest, indent=2)
        dest.write("\n")


if __name__ == "__main__":
    main()
