"""Rebuild the four-role Lyon contact graph and complete five-minute windows."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
import os
from pathlib import Path

import networkx as nx
import numpy as np

HERE = Path(os.environ["CONTACT_RUN"]) / "ward"
TABLES = HERE / 'tables'
RAW = Path(os.environ["CONTACT_DATA"]) / "hospital_lyon_contacts.dat.gz"
DIGEST = '12124ddc438300bcaea0022d4937e0e566679e1fd8f11f16a62214fbebc2b012'
STEP, WIDTH = 20, 300
TRAIN_END, VAL_END = 48 * 12, 72 * 12
ROLE_NAMES = {'NUR': 'Nurses and nursing assistants', 'MED': 'Physicians',
              'PAT': 'Patients', 'ADM': 'Administrative staff'}


def write_csv(name, fields, rows):
    with (TABLES / name).open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(fields)
        writer.writerows(rows)


def archive_bytes():
    payload = RAW.read_bytes()
    if hashlib.sha256(payload).hexdigest() != DIGEST:
        raise ValueError('The gzip bytes do not match the published analysis checksum')
    return payload


def parse_records(payload):
    roles, frames = {}, defaultdict(set)
    for line in gzip.decompress(payload).decode('ascii').splitlines():
        t, a, b, sa, sb = line.split()
        t, a, b = int(t), int(a), int(b)
        assert a != b
        for i, role in ((a, sa), (b, sb)):
            if role not in ROLE_NAMES or roles.setdefault(i, role) != role:
                raise ValueError("Unknown or inconsistent role in ward data")
        pair = tuple(sorted((a, b)))
        assert pair not in frames[t], 'Duplicate unordered pair in a raw frame'
        frames[t].add(pair)
    return roles, frames


def coverage(seconds, train_groups, sizes, start, end):
    results = {}
    for name, mask in [('all', sizes >= 2), ('size3plus', sizes >= 3)]:
        values = seconds[start:end, mask]
        kept = values[:, train_groups[mask]]
        results[name] = dict(total_distinct_groups=int(np.any(values > 0, axis=0).sum()),
                             seen_distinct_groups=int(np.any(kept > 0, axis=0).sum()),
                             target_cells=int(kept.size), nonzero_targets=int((kept > 0).sum()),
                             all_nonzero_targets=int((values > 0).sum()), seen_seconds=int(kept.sum()),
                             total_seconds=int(values.sum()))
    return results


def main():
    TABLES.mkdir(exist_ok=True)
    role, frames = parse_records(archive_bytes())
    ids = np.array(sorted(role))
    index = {i: k for k, i in enumerate(ids)}
    roles = np.array([role[i] for i in ids])
    n = len(ids)
    origin, stop = min(frames) - STEP, max(frames)
    windows, remainder = divmod(stop - origin, WIDTH)
    assert (stop - origin) % STEP == 0 and windows > VAL_END
    train_stop = origin + WIDTH * TRAIN_END
    complete_stop = origin + WIDTH * windows
    node_full_seconds = np.zeros(n, dtype=np.int64)
    node_train_seconds = np.zeros_like(node_full_seconds)
    C_full = np.zeros((n, n), dtype=np.int64)
    C_train = np.zeros_like(C_full)
    same_role_pair_seconds = {}
    active = np.zeros((windows, n), dtype=np.int16)
    train_dyads = {edge for t, edges in frames.items() if t <= train_stop
                   for edge in edges if role[edge[0]] == role[edge[1]]}
    active_train_dyads = np.zeros_like(active)
    group_events, cross_events = [], []
    num_raw = sum(map(len, frames.values()))
    num_pair_check = overlap_frames = last_group_frames = 0
    for t in range(origin + STEP, stop + STEP, STEP):
        pairset = frames.get(t, set())
        intra = defaultdict(nx.Graph)
        cross, expanded, active_nodes = set(), set(), set()
        active_known = set()
        window = (t - STEP - origin) // WIDTH
        for a, b in sorted(pairset):
            i, j = index[a], index[b]
            node_full_seconds[[i, j]] += STEP
            if t <= train_stop:
                node_train_seconds[[i, j]] += STEP
            if role[a] == role[b]:
                intra[role[a]].add_edge(a, b)
                active_nodes.update((i, j))
                if (a, b) in train_dyads:
                    active_known.update((i, j))
                if window < windows:
                    if (a, b) not in same_role_pair_seconds:
                        same_role_pair_seconds[a, b] = np.zeros(windows, dtype=np.int16)
                    same_role_pair_seconds[a, b][window] += STEP
            else:
                cross.add((a, b))
                cross_events.append((t, a, b, role[a], role[b]))
                C_full[i, j] += STEP
                C_full[j, i] += STEP
                if t <= train_stop:
                    C_train[i, j] += STEP
                    C_train[j, i] += STEP
        if window < windows:
            active[window, list(active_nodes)] += 1
            active_train_dyads[window, list(active_known)] += 1
        membership_counts = Counter()
        for status, graph in intra.items():
            for clique in nx.find_cliques(graph):
                members = tuple(sorted(clique))
                assert len(members) >= 2
                group_events.append((t, (status, members)))
                expanded.update(combinations(members, 2))
                membership_counts.update(members)
                last_group_frames += int(window == windows)
        overlap_frames += int(any(count > 1 for count in membership_counts.values()))
        assert not expanded.intersection(cross)
        reconstructed = expanded.union(cross)
        assert reconstructed == pairset, f'Frame {t} did not round-trip'
        num_pair_check += len(reconstructed)
    assert num_pair_check == num_raw
    group_keys = sorted({key for _, key in group_events})
    group_id = {key: k for k, key in enumerate(group_keys)}
    seconds = np.zeros((windows, len(group_keys)), dtype=np.int16)
    member = np.zeros((len(group_keys), n), dtype=bool)
    pair_min = np.zeros_like(seconds)
    pair_zero = np.zeros(windows, dtype=np.int16)
    for k, (_, members) in enumerate(group_keys):
        member[k, [index[i] for i in members]] = True
        histories = [same_role_pair_seconds.get(pair, pair_zero) for pair in combinations(members, 2)]
        pair_min[:, k] = np.minimum.reduce(histories)
    for t, key in group_events:
        w = (t - STEP - origin) // WIDTH
        if w < windows:
            seconds[w, group_id[key]] += STEP
    assert np.all(seconds <= pair_min) and seconds.max() <= WIDTH
    sizes = member.sum(axis=1)
    counts = Counter(map(int, sizes))
    train_groups = seconds[:TRAIN_END].any(axis=0)
    train_seen = node_train_seconds > 0
    assert not member[train_groups][:, ~train_seen].any()
    assert not C_train[~train_seen].any()
    degrees = np.count_nonzero(C_full, axis=1)
    pair_counts = {}
    pair_rows = []
    for a, b in combinations(ROLE_NAMES, 2):
        for name, matrix in [('full', C_full), ('train', C_train)]:
            block = matrix[np.ix_(roles == a, roles == b)]
            n_edges = np.count_nonzero(block)
            if name == 'full':
                pair_counts[a + '-' + b] = int(n_edges)
            pair_rows.append((name, a, b, n_edges, int(block.sum()), int((block > 0).any(1).sum()),
                              int((block > 0).any(0).sum()), int(((block > 0).sum(1) > 1).sum()),
                              int(((block > 0).sum(0) > 1).sum())))
    summary = dict(origin=origin, stop=stop, frame_seconds=STEP, raw_pair_frames=num_raw,
                   nonempty_frames=len(frames), all_frames=(stop-origin)//STEP,
                   reconstructed_pair_frames=num_pair_check, frames_with_overlapping_groups=overlap_frames,
                   within_role_group_frames=len(group_events), across_role_pair_frames=len(cross_events),
                   roles=dict(Counter(roles.tolist())), full_cross_pairs=pair_counts,
                   full_cross_degree_distribution=dict(sorted(Counter(map(int, degrees)).items())),
                   group_size_distribution=dict(sorted(counts.items())),
                   group_frames_by_size=dict(sorted(Counter(len(key[1]) for _,key in group_events).items())),
                   nodes=n, groups=len(group_keys), cross_edges=int(np.count_nonzero(C_full)//2),
                   train_nodes=int(train_seen.sum()), train_groups=int(train_groups.sum()),
                   train_within_role_dyads=len(train_dyads),
                   train_size3plus=int(np.sum(train_groups & (sizes >= 3))),
                   train_cross_edges=int(np.count_nonzero(C_train)//2),
                   complete_windows=windows, zero_pair_complete_windows=int(windows-len({(t-STEP-origin)//WIDTH for t in frames if t<=complete_stop})),
                   partial_seconds=remainder, partial_frames=remainder//STEP,
                   partial_pair_events=sum(len(ps) for t,ps in frames.items() if t>complete_stop),
                   partial_group_events=last_group_frames, training_windows=TRAIN_END,
                   validation_windows=VAL_END-TRAIN_END, test_windows=windows-VAL_END,
                   coverage={'train':coverage(seconds, train_groups, sizes, 0, TRAIN_END),
                             'validation':coverage(seconds, train_groups, sizes, TRAIN_END, VAL_END),
                             'test':coverage(seconds, train_groups, sizes, VAL_END, windows)})
    assert n == 75 and len(group_keys) == 516 and summary['cross_edges'] == 864
    assert np.array_equal(C_full, C_full.T) and np.array_equal(C_train, C_train.T)
    assert np.all(active <= WIDTH // STEP)
    assert np.array_equal(active[:TRAIN_END], active_train_dyads[:TRAIN_END])
    assert np.all(active_train_dyads <= active) and not active_train_dyads[:, ~train_seen].any()
    np.savez_compressed(HERE / 'arrays.npz', seconds=seconds, pair_min=pair_min, node_activity=active/(WIDTH//STEP),
                        node_activity_train_dyads=active_train_dyads/(WIDTH//STEP),
                        member=member, ids=ids, roles=roles, C_full=C_full, C_train=C_train,
                        train_seen=train_seen, node_train_seconds=node_train_seconds, node_full_seconds=node_full_seconds,
                        train_end=TRAIN_END,val_end=VAL_END,origin=origin,group_id=np.arange(len(group_keys)))
    (HERE / 'structure.json').write_text(json.dumps(summary, indent=2) + '\n')
    write_csv('nodes.csv',['node_index','anonymous_id','role','train_seen','cross_degree','train_pair_seconds','full_pair_seconds'],
              ((i,int(uid),roles[i],int(train_seen[i]),degrees[i],node_train_seconds[i],node_full_seconds[i]) for i,uid in enumerate(ids)))
    write_csv('groups.csv',['group_id','role','size','member_ids','train_observed'],
              ((k,s,len(nodes),' '.join(map(str,nodes)),int(train_groups[k])) for k,(s,nodes) in enumerate(group_keys)))
    write_csv('group_frame_members.csv',['frame_end','group_id','role','anonymous_id'],
              ((t,group_id[key],key[0],i) for t,key in group_events for i in key[1]))
    write_csv('cross_frame_contacts.csv',['frame_end','anonymous_id_a','anonymous_id_b','role_a','role_b'], cross_events)
    write_csv('cross_links.csv',['anonymous_id_a','anonymous_id_b','role_a','role_b','full_seconds','train_seconds'],
              ((ids[i],ids[j],roles[i],roles[j],C_full[i,j],C_train[i,j]) for i,j in zip(*np.nonzero(np.triu(C_full, 1)))))
    write_csv('role_pairs.csv',['sample','role_a','role_b','edges','contact_seconds','active_a','active_b','many_partners_a','many_partners_b'], pair_rows)
    write_csv('group_sizes.csv',['role','size','unique_groups','group_frames'],
              ((s,k,sum(int(role_g==s and len(nodes)==k) for role_g,nodes in group_keys),
                sum(int(key[0]==s and len(key[1])==k) for _,key in group_events)) for s in ROLE_NAMES for k in sorted(counts)))
    write_csv('windows.csv',['window_index','left_seconds','right_seconds','duration_seconds','split'],
              ((w,origin+w*WIDTH,min(origin+(w+1)*WIDTH,stop),min(WIDTH,stop-origin-w*WIDTH),
                'train' if w<TRAIN_END else 'validation' if w<VAL_END else 'test' if w<windows else 'partial')
               for w in range(windows + bool(remainder))))
    print(f'{len(ids)} people, {len(group_keys)} groups, {summary["cross_edges"]} cross-role links; '
          f'{num_pair_check} pair-frames reconstructed exactly.')


if __name__ == '__main__':
    main()
