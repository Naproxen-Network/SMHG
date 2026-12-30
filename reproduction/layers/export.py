"""
Export all thirteen multilayer hypergraphs used in the paper as plain text.
Each line in a layer file lists the node IDs of one hyperedge,
separated by single spaces, e.g.

    3 8 12
    1 4 7 9 14
    ...

For each network we write (under ``saved_networks/<NetworkName>/``):

  * ``layer<k>.txt`` -- hyperedges of layer k, one per line.
  * ``meta.txt``     -- a small metadata file (|V|, |L|, |E_k|, domain).

We export the eight synthetic / prior-informed cross-domain networks,
the two real Congressional networks (Senate, House), and the three
additional thematic categories from the Lotito et al. protocol (HS full,
MAG-10 full, IMDb core subset matching the dynamics experiments---
full IMDb is not written here due to size).
"""
from __future__ import annotations

import os
import sys
import json

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

from core.cross_domain_loaders import build_all_cross_domain
from core.senate_loader import build_senate_smhg, build_house_smhg
from core.multiplex_hgx_loader import build_hs_smhg, build_mag10_smhg, build_imdb_smhg

OUT_ROOT = os.path.join(SCRIPT_DIR, 'results', 'saved_networks')
os.makedirs(OUT_ROOT, exist_ok=True)


# --------------------------------------------------------------------
# Metadata used in the SI: domain & "Source" tag (Raw vs. Prior).
# --------------------------------------------------------------------
DOMAIN_TAG = {
    'Senate':               ('Politics',        'Raw'),
    'House':                ('Politics',        'Raw'),
    'SocioPatterns School': ('Epidemiology',    'Prior'),
    'BBC Pandemic':         ('Epidemiology',    'Prior'),
    'Web of Life':          ('Ecology',         'Prior'),
    'IWDB Food Web':        ('Ecology',         'Prior'),
    'HCP Brain':            ('Neuroscience',    'Prior'),
    'NeuroData Connectome': ('Neuroscience',    'Prior'),
    'London Transport':     ('Transportation',  'Prior'),
    'European Air':         ('Transportation',  'Prior'),
    'HS':                   ('Face-to-face',   'Raw'),
    'MAG-10':               ('Scholarly',      'Raw'),
    'IMDB':                 ('Cinema',         'Raw'),
}


def slugify(name: str) -> str:
    """Folder-safe network name."""
    return ('Multi-HG-' + name.replace(' ', '-')).strip()


def write_network(name: str, smhg, info: dict | None = None) -> None:
    folder = os.path.join(OUT_ROOT, slugify(name))
    os.makedirs(folder, exist_ok=True)

    domain, source = DOMAIN_TAG.get(name, ('Unknown', 'Unknown'))
    counts = {}
    for layer_idx in sorted(smhg.hyperedges):
        edges = smhg.hyperedges[layer_idx]
        path = os.path.join(folder, f'layer{layer_idx}.txt')
        with open(path, 'w', encoding='utf-8') as f:
            for e in edges:
                f.write(' '.join(str(int(v)) for v in sorted(e)) + '\n')
        counts[int(layer_idx)] = len(edges)

    meta_path = os.path.join(folder, 'meta.txt')
    with open(meta_path, 'w', encoding='utf-8') as f:
        f.write(f'name      : {name}\n')
        f.write(f'domain    : {domain}\n')
        f.write(f'source    : {source}\n')
        f.write(f'n_nodes   : {smhg.n}\n')
        f.write(f'n_layers  : {smhg.L}\n')
        for k in sorted(counts):
            f.write(f'layer{k}_edges: {counts[k]}\n')
        if info is not None:
            try:
                json_path = os.path.join(folder, 'info.json')
                clean = {k: v for k, v in info.items()
                         if isinstance(v, (int, float, str, list, dict, bool))}
                with open(json_path, 'w', encoding='utf-8') as g:
                    json.dump(clean, g, indent=2, default=str)
            except Exception:
                pass

    total_edges = sum(counts.values())
    print(f'  [{name:25s}]  N={smhg.n:5d}  L={smhg.L}  '
          f'edges={total_edges:5d}  ->  {folder}')


def main() -> None:
    print('=' * 72)
    print(' Exporting multilayer hypergraphs ')
    print('=' * 72)

    print('\n[Politics] Senate, House')
    smhg, info = build_senate_smhg(seed=42, max_edges_per_layer=650)
    write_network('Senate', smhg, info)
    smhg, info = build_house_smhg(seed=42, max_edges_per_layer=650)
    write_network('House', smhg, info)

    print('\n[Cross-domain] eight prior-informed multilayer hypergraphs')
    for name, smhg, info in build_all_cross_domain(seed=42):
        write_network(name, smhg, info)

    if '--external' not in sys.argv:
        return
    print('\n[Multiplex] HS (full), MAG-10 (full), IMDb (core subset)')
    smhg, info = build_hs_smhg(subset=None, seed=42)
    write_network('HS', smhg, info)
    smhg, info = build_mag10_smhg(subset=None, seed=42)
    write_network('MAG-10', smhg, info)
    smhg, info = build_imdb_smhg(subset='dyn', seed=42)
    write_network('IMDB', smhg, info)

    print('\nDone.')


if __name__ == '__main__':
    main()
