"""Compare aggregate tables from a contact run against the published-configuration run."""
import argparse
import json
from pathlib import Path

import pandas as pd


def summaries(out):
    def read(name):
        return pd.read_csv(out / (name + ".csv"))

    school = json.loads((out / "school/empirical_results.json").read_text())
    yield "school_strata", pd.DataFrame(school["strata"])
    yield "school_points", read("school/point_days")
    yield "school_codes", read("school/conditional_codes")
    scores = read("matched/scores")
    yield "duration_scores", scores[scores.condition.isin(["all", "prev_pos"])]
    pairs = read("matched/paired")
    yield "paired_scores", pairs[pairs.model_a == "occ"]
    yield "continued_contact", read("matched/continued_contact")
    codes = read("matched/description_lengths")
    yield "matched_codes", codes[codes["view"] == "seen"]
    yield "role_matching", read("ward/role_matching")
    yield "ward_variance", read("ward/mechanism_mc_check")
    yield "ward_blocks", read("ward/block_coverage")
    yield "ward_routing", read("ward/endpoint_routing_scores")
    ward = read("ward/forecast_scores")
    yield "ward_forecasts", ward[ward.split == "test"]
    if school["protocol"]["runs"] == 512:
        yield "peak_replay", read("school/budget_replay")
    else:
        print("Peak replay reference applies only to --runs 512. Skipping it.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    for name, frame in summaries(out):
        reference = pd.read_csv(Path(__file__).parent / "reference" / (name + ".csv"))
        pd.testing.assert_frame_equal(frame.reset_index(drop=True), reference,
                                      rtol=1e-8, atol=1e-8, check_dtype=False, check_exact=False)
        print(f"{name} passed ({len(frame)} rows)")


if __name__ == "__main__":
    main()
