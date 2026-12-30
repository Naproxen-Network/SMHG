"""Stream-filter IMDb title.principals.tsv.gz to extract cast hyperedges.

Reads movie->genre mapping from movie_genre_map.json, scans every line of
title.principals.tsv.gz (large file), and keeps rows whose tconst is in the
mapping and whose category is one of {actor, actress, self}.

Output: movie_casts.json mapping tconst -> [nconst, ...]
"""

import csv
import gzip
import json
from collections import defaultdict

PRINCIPALS = "title.principals.tsv.gz"
MOVIE_MAP = "movie_genre_map.json"
OUT = "movie_casts.json"
TARGET_CAT = {"actor", "actress", "self"}


def main():
    movie_genre = json.load(open(MOVIE_MAP))
    print(f"loaded {len(movie_genre):,} target movies")

    casts = defaultdict(list)
    n = 0
    with gzip.open(PRINCIPALS, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            n += 1
            tc = row["tconst"]
            if tc not in movie_genre:
                continue
            if row["category"] not in TARGET_CAT:
                continue
            casts[tc].append(row["nconst"])
            if n % 10_000_000 == 0:
                kept = sum(len(v) for v in casts.values())
                print(
                    f"  scanned {n:>11,}, movies with cast: {len(casts):>7,}, "
                    f"total cast entries: {kept:>9,}"
                )

    print(f"total scanned rows: {n:,}")
    print(f"movies with at least one cast member: {len(casts):,}")
    if casts:
        avg = sum(len(v) for v in casts.values()) / len(casts)
        print(f"avg cast size: {avg:.2f}")

    with open(OUT, "w") as fout:
        json.dump(casts, fout)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
