"""Repeat paired simulations on six fingerprint-checked substrates using new seeds."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import subprocess
import tempfile
import gzip
import csv
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=HERE
sys.path.insert(0,str(SOURCE))
import r12b_six_networks as legacy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-budget", action="store_true", help="Confirm finite and frozen arms with the realized layer means fixed")
    fixed=parser.parse_args().fixed_budget
    ref_file="r12b_six_network_fixed_budget.json" if fixed else "r12b_six_network_cloud.json"
    prefix="new_fixed" if fixed else "new_iid"
    ref=json.loads((SOURCE/ref_file).read_text())
    sets=ref["settings"].copy()
    sets.update(runs=768 if fixed else 384, purpose="Independent replication of six-substrate 2% crossing", seed_offset=881337 if fixed else 761299)
    grid=np.array(sets["relative_grid"])
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        exe=tmp/"paired"
        subprocess.run(["c++","-O3","-std=c++17",str(SOURCE/"r12b_six_network_kernel.cpp"),"-o",str(exe)],check=True)
        jobs=[(idx,g,ref["networks"][n]["original_thresholds"],exe,tmp,sets["runs"],grid,sets["seed_offset"],fixed,not fixed)
              for idx,(n,g) in enumerate(zip(legacy.NETWORKS,legacy.original_graphs()))]
        with ThreadPoolExecutor(max_workers=3) as pool:
            results=list(pool.map(legacy.simulate,jobs))
    for n,_,desc in results:
        assert desc["incidence_sha256"]==ref["networks"][n]["incidence_sha256"]
        assert np.array_equal(ref["networks"][n]["grid"],desc["grid"])
    with gzip.open(HERE/f"{prefix}_runs.csv.gz","wt") as f:
        writer=csv.writer(f);writer.writerow(["network","run","mode","grid_index","last_50_active_node_steps"])
        for n,rows,_ in results:
            writer.writerows((n,r,legacy.MODES[m],k,ct) for r,m,k,ct in rows)
    (HERE/f"{prefix}.json").write_text(json.dumps({"settings":sets,"networks":{n:desc for n,_,desc in results}},indent=2)+"\n")


if __name__=="__main__":
    main()
