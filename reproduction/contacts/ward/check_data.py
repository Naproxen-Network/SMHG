"""Validate the exported tables and model inputs directly against the source bytes."""
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from itertools import combinations
import os
from pathlib import Path

import numpy as np

from prepare import DIGEST

HERE = Path(os.environ["CONTACT_RUN"]) / "ward"


def rows(name):
    with (HERE / 'tables' / name).open(newline='') as stream:
        yield from csv.DictReader(stream)


def main():
    source = (Path(os.environ["CONTACT_DATA"]) / "hospital_lyon_contacts.dat.gz").read_bytes()
    assert hashlib.sha256(source).hexdigest() == DIGEST
    with np.load(HERE / 'arrays.npz') as data:
        ids, roles = data['ids'], data['roles']
        n, g = data['member'].T.shape
        index = {int(uid): i for i, uid in enumerate(ids)}
        assignments = list(rows('groups.csv'))
        group_nodes = [tuple(int(uid) for uid in row['member_ids'].split()) for row in assignments]
        for k, members in enumerate(group_nodes):
            assert int(assignments[k]['group_id']) == k
            assert tuple(ids[data['member'][k]]) == members
        original = defaultdict(set)
        for line in gzip.decompress(source).decode('ascii').splitlines():
            t, u, v, su, sv = line.split()
            u, v = int(u), int(v)
            assert roles[index[u]] == su and roles[index[v]] == sv
            original[int(t)].add(tuple(sorted((u, v))))
        rebuilt = defaultdict(set)
        memberships = defaultdict(list)
        for row in rows('group_frame_members.csv'):
            memberships[int(row['frame_end']), int(row['group_id'])].append(int(row['anonymous_id']))
        origin, train_end = int(data['origin']), int(data['train_end'])
        x = data['seconds']
        seconds = np.zeros_like(x)
        for (t, k), members in memberships.items():
            assert tuple(sorted(members)) == group_nodes[k]
            rebuilt[t].update(combinations(sorted(members), 2))
            w = (t - 20 - origin) // 300
            if w < len(x):
                seconds[w, k] += 20
        for row in rows('cross_frame_contacts.csv'):
            u, v = int(row['anonymous_id_a']), int(row['anonymous_id_b'])
            assert roles[index[u]] != roles[index[v]]
            rebuilt[int(row['frame_end'])].add(tuple(sorted((u, v))))
        assert dict(original) == dict(rebuilt)
        assert np.array_equal(x, seconds)

        full = np.zeros((n, n), dtype=int)
        train = np.zeros_like(full)
        pair_seconds = defaultdict(lambda: np.zeros(len(x), dtype=np.int16))
        active_count = np.zeros((len(x), n), dtype=np.int16)
        known_dyads = set()
        active_known = np.zeros_like(active_count)
        for t, edges in original.items():
            w = (t - 20 - origin) // 300
            active = set()
            for u, v in edges:
                i, j = index[u], index[v]
                if roles[i] != roles[j]:
                    full[i, j] += 20
                    if w < train_end:
                        train[i, j] += 20
                elif w < len(x):
                    pair_seconds[u, v][w] += 20
                    active.update((i, j))
                    if w < train_end:
                        known_dyads.add((u, v))
            if w < len(x):
                active_count[w, list(active)] += 1
        assert np.array_equal(full + full.T, data['C_full'])
        assert np.array_equal(train + train.T, data['C_train'])
        assert np.array_equal(active_count / 15, data['node_activity'])
        for t, edges in original.items():
            w = (t - 20 - origin) // 300
            if w < len(x):
                participants = {index[u] for edge in edges.intersection(known_dyads) for u in edge}
                active_known[w, list(participants)] += 1
        assert np.array_equal(active_known / 15, data['node_activity_train_dyads'])
        assert np.array_equal(active_known[:train_end], active_count[:train_end])
        pair_min = data['pair_min']
        for k, members in enumerate(group_nodes):
            ref = np.minimum.reduce([pair_seconds[edge] for edge in combinations(members, 2)])
            assert np.array_equal(ref, pair_min[:, k])

    report = dict(sha256=DIGEST, exported_node_count=n, exported_group_count=g,
                  exact_frame_round_trip=True, nonempty_frames=len(rebuilt),
                  reconstructed_pair_frames=sum(map(len, rebuilt.values())),
                  five_minute_group_seconds_exact=True, train_and_full_connectors_exact=True,
                  within_role_node_activity_exact=True, train_dyad_node_activity_exact=True,
                  train_dyad_activity_identical_in_training=True, pair_min_history_exact=True)
    (HERE / 'data_checks.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
