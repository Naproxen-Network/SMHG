"""Check layer-pair simulations against the 99 reference archives or their numeric scores."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def check(row, root, strict):
    path = root / row["archive"]
    if digest(path) == row["sha256"]:
        return True
    if strict:
        raise ValueError(f"Different archive contents or compression for {path}")
    with np.load(path, allow_pickle=False) as data:
        shape = (int(row["draws"]), int(row["active_nodes"]))
        for key in ("d_a", "d_b", "s_a", "s_b", "ov", "cl"):
            assert data[key].shape == shape and np.isfinite(data[key]).all(), path
        for pair, field in [(("d_a","d_b"),"hyperdegree"), (("s_a","s_b"),"strength")]:
            x, y = (data[k].ravel().astype(float) for k in pair)
            np.testing.assert_allclose(np.corrcoef(x,y)[0,1], float(row[field]), atol=2e-6, err_msg=str(path))
    return False

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets", nargs="*")
    p.add_argument("--data", type=Path, default=HERE / "results/samples")
    p.add_argument("--strict", action="store_true", help="Require byte-identical NPZ files")
    args = p.parse_args()
    with (HERE / "reference.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 99 and len({r["archive"] for r in rows}) == 99
    if not set(args.datasets) <= {r["network"] for r in rows}:
        p.error("Unknown dataset. Use the network column of reference.csv.")
    selected = [r for r in rows if not args.datasets or r["network"] in args.datasets]
    exact = sum(check(r, args.data, args.strict) for r in selected)
    print(f"Verified {len(selected)} pairs. {exact} archives matched byte for byte.")
