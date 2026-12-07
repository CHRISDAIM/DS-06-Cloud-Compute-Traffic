"""Verify the committed report contract without fetching any external data."""
import csv
import json
import math
from pathlib import Path

def main():
    site=Path("site")
    m=json.loads((site/"metrics.json").read_text())
    assert m["train_last"]<m["test_first"]<=m["test_last"]
    assert m["train_rows"]>0 and m["test_rows"]>0
    assert m["source_sha256"] and all(len(x)==64 for x in m["source_sha256"].values())
    assert set(m["scores"])=={"baseline","model"}
    assert all(math.isfinite(x) for score in m["scores"].values() for x in score.values())
    for f in ("segments.csv","holdout-replay.csv"):
        with (site/f).open() as stream:
            assert next(csv.DictReader(stream)), f
    assert (site/"index.html").read_text().startswith("<!doctype html>")
    print("PASS: chronological split, metric and report contracts")
if __name__=="__main__":
    main()
