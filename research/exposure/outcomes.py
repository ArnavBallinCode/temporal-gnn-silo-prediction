"""Score person-linked versus random loss on email-Eu with the unchanged pilot model."""
import argparse
import csv
from pathlib import Path

from research.exposure.exposure import read_eu
from research.group_coverage import pilot

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    # The pilot treats a partial final bin as Enron does; reuse it with Eu bins.
    pilot.read_bins = lambda directory, domain: read_eu(directory)
    rows = [dict(r, domain="eu") for r in pilot.run(args.directory, "enron")]
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
