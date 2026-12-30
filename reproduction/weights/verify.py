"""Compare recalculated numerical summaries with the reference tables."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def compare_json(reference, result, label):
    if isinstance(reference, dict):
        for key, val in reference.items():
            if key not in ("numpy", "scipy"):
                compare_json(val, result[key], label + "/" + key)
    elif isinstance(reference, list):
        if len(reference) != len(result):
            raise ValueError(label)
        for i, entry in enumerate(reference):
            compare_json(entry, result[i], f"{label}/{i}")
    elif isinstance(reference, (int, float)):
        np.testing.assert_allclose(reference, result, rtol=1e-7, atol=2e-10, err_msg=label)
    elif reference != result:
        raise ValueError(f"Mismatch in {label}")


def main(reference):
    files = 0
    for source in sorted(reference.rglob("*")):
        if source.suffix not in (".json", ".csv"):
            continue
        name = source.relative_to(reference)
        # The nominal two-dimensional sweep and alignment experiment keep
        # aggregate outputs only. They require fresh simulations to compare.
        if name.as_posix() in ("si_distribution_data.json", "matched_mean_dynamics.json"):
            continue
        result = HERE / name
        if source.suffix == ".json":
            compare_json(json.loads(source.read_text()), json.loads(result.read_text()), str(name))
        else:
            pd.testing.assert_frame_equal(
                pd.read_csv(source), pd.read_csv(result), check_exact=False,
                rtol=1e-7, atol=2e-10, obj=str(name))
        files += 1
    print(f"Verified {files} reanalyzed CSV and JSON summaries.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
