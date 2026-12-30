"""Convert (movie -> genre) and (movie -> cast) into per-genre hyperedge files.

Output structure (one folder per genre):
    multiplex_hgx/imdb/layers/
        anim/hyperedges.txt
        comedy/hyperedges.txt
        ...
    multiplex_hgx/imdb/actor_id_map.json   (nconst -> int)
    multiplex_hgx/imdb/meta.json           (per-layer counts, total nodes, etc.)
"""

import json
import os
from collections import defaultdict

GENRE_TO_TAG = {
    "Animation":   "anim",
    "Comedy":      "comedy",
    "Documentary": "doc",
    "Drama":       "drama",
    "Family":      "family",
    "Fantasy":     "fantasy",
    "Horror":      "horror",
    "Thriller":    "thriller",
}


def main():
    movie_genre = json.load(open("movie_genre_map.json"))
    movie_casts = json.load(open("movie_casts.json"))

    actor_id = {}
    layers = defaultdict(list)
    skipped_solo = 0

    for tc, members in movie_casts.items():
        if len(members) < 2:
            skipped_solo += 1
            continue
        gid = movie_genre.get(tc)
        if gid not in GENRE_TO_TAG:
            continue
        ids = []
        for nm in members:
            if nm not in actor_id:
                actor_id[nm] = len(actor_id)
            ids.append(actor_id[nm])
        ids = sorted(set(ids))
        if len(ids) >= 2:
            layers[GENRE_TO_TAG[gid]].append(ids)

    base = "layers"
    os.makedirs(base, exist_ok=True)
    meta = {
        "n_actors_total": len(actor_id),
        "skipped_solo_cast_movies": skipped_solo,
        "layers": {},
    }
    for tag, edges in layers.items():
        d = os.path.join(base, tag)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "hyperedges.txt"), "w") as f:
            for e in edges:
                f.write(" ".join(str(x) for x in e) + "\n")
        n_active = len({v for e in edges for v in e})
        avg_size = sum(len(e) for e in edges) / max(1, len(edges))
        meta["layers"][tag] = {
            "n_edges": len(edges),
            "n_active_nodes": n_active,
            "avg_size": round(avg_size, 2),
        }

    with open("actor_id_map.json", "w") as f:
        json.dump(actor_id, f)
    with open("meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
