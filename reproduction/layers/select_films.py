"""Construct the primary-genre map from the IMDb title.basics table."""
import csv, gzip, json, sys
from pathlib import Path
targets = {"Animation", "Comedy", "Documentary", "Drama", "Family", "Fantasy", "Horror", "Thriller"}
mapping = {}
with gzip.open("title.basics.tsv.gz","rt",encoding="utf8") as stream:
    for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["isAdult"]!="0" or row["titleType"]!="movie" or not row["startYear"].isdigit() or int(row["startYear"])<2000:
            continue
        tag=next((g for g in row["genres"].split(",") if g in targets), None)
        if tag:
            mapping[row["tconst"]]=tag
print(len(mapping), "selected films")
if "--check" in sys.argv:
    original=json.loads(Path("movie_genre_map.json").read_text())
    print(len(original),len(set(original)-set(mapping)), len(set(mapping)-set(original)),sum(original[k]!=v for k,v in mapping.items() if k in original))
    assert original == mapping
else:
    Path("movie_genre_map.json").write_text(json.dumps(mapping))
