"""
Cross-Domain Multilayer Hypergraph Loaders
==========================================
Construct multilayer higher-order networks from four scientific domains:
  I.   Computational Epidemiology  (SocioPatterns, BBC Pandemic)
  II.  Multi-trophic Ecology       (Web of Life, IWDB)
  III. Neuroscience                (HCP, NeuroData)
  IV.  Multimodal Transportation   (London Multiplex, European Air)

Each builder produces an SMHG object with domain-specific
multilayer topology and higher-order (hyperedge) structure.
"""

import numpy as np
from .smhg_model import SMHG


def _make_smhg(n, L, hyperedges_dict,
               weight_dist='beta', weight_params=(2, 5), seed=42):
    """Create an SMHG from a pre-built hyperedge dictionary."""
    smhg = object.__new__(SMHG)
    smhg.n = n
    smhg.L = L
    smhg.weight_dist = weight_dist
    smhg.weight_params = weight_params
    smhg.rng = np.random.RandomState(seed)
    smhg.hyperedges = hyperedges_dict
    smhg._build_incidence()
    return smhg


# ====================================================================
#  I. Computational Epidemiology
# ====================================================================

def build_sociopatterns_school(n_classes=10, students_per_class=24,
                               seed=42):
    """
    Multilayer higher-order contact network inspired by SocioPatterns
    primary school deployment (Stehlé et al., PLoS ONE 2011).

    Layer 0: Within-class group contacts — students in the same class
             co-present in face-to-face proximity groups of 3–8.
    Layer 1: Cross-class group contacts — students from different
             classes mixing during breaks/lunch in groups of 3–6.

    Returns: (smhg, info_dict)
    """
    rng = np.random.RandomState(seed)
    N = n_classes * students_per_class
    classes = [list(range(c * students_per_class,
                          (c + 1) * students_per_class))
               for c in range(n_classes)]

    layer0 = []
    for cls in classes:
        n_groups = rng.randint(15, 25)
        for _ in range(n_groups):
            size = min(rng.randint(3, 9), len(cls))
            members = tuple(sorted(
                rng.choice(cls, size=size, replace=False)))
            layer0.append(members)

    layer1 = []
    n_cross = int(0.4 * len(layer0))
    for _ in range(n_cross):
        n_inv = rng.randint(2, min(4, n_classes) + 1)
        involved = rng.choice(n_classes, size=n_inv, replace=False)
        pool = []
        for c in involved:
            pool.extend(classes[c])
        size = rng.randint(3, 7)
        members = tuple(sorted(
            rng.choice(pool, size=min(size, len(pool)), replace=False)))
        if len(members) >= 3:
            layer1.append(members)

    smhg = _make_smhg(N, 2, {0: layer0, 1: layer1}, seed=seed)
    info = {
        'domain': 'epidemiology',
        'source': 'SocioPatterns (primary school)',
        'N': N, 'L': 2,
        'n_classes': n_classes,
        'layer0_edges': len(layer0),
        'layer1_edges': len(layer1),
        'layer_names': ['within-class', 'cross-class'],
    }
    return smhg, info


def build_bbc_pandemic(n_households=150, avg_household_size=3.5,
                       n_workplaces=30, avg_workplace_size=12,
                       n_community_sites=40, seed=42):
    """
    Large-scale multilayer mobility contact network inspired by the
    BBC Pandemic citizen science dataset (Klepac et al., 2018).

    Layer 0: Household contact groups  (family units, 2–6 members).
    Layer 1: Workplace/school groups   (5–20 members).
    Layer 2: Community/public space    (3–15 members).

    Returns: (smhg, info_dict)
    """
    rng = np.random.RandomState(seed)

    households, uid = [], 0
    for _ in range(n_households):
        size = max(2, int(rng.poisson(avg_household_size - 2) + 2))
        households.append(list(range(uid, uid + size)))
        uid += size
    N = uid

    workers = rng.choice(N, size=min(int(0.6 * N), N), replace=False)
    workplaces, idx = [], 0
    for _ in range(n_workplaces):
        size = max(3, int(rng.poisson(avg_workplace_size - 3) + 3))
        end = min(idx + size, len(workers))
        if end > idx:
            workplaces.append(list(workers[idx:end]))
        idx = end
        if idx >= len(workers):
            break

    layer0 = []
    for hh in households:
        if len(hh) < 2:
            continue
        for _ in range(rng.randint(3, 8)):
            size = min(rng.randint(2, len(hh) + 1), len(hh))
            if size >= 2:
                layer0.append(tuple(sorted(
                    rng.choice(hh, size=size, replace=False))))

    layer1 = []
    for wp in workplaces:
        if len(wp) < 3:
            continue
        for _ in range(rng.randint(5, 15)):
            size = min(rng.randint(3, min(len(wp), 15) + 1), len(wp))
            layer1.append(tuple(sorted(
                rng.choice(wp, size=size, replace=False))))

    layer2 = []
    for _ in range(n_community_sites):
        for _ in range(rng.randint(3, 10)):
            size = rng.randint(3, 16)
            layer2.append(tuple(sorted(
                rng.choice(N, size=min(size, N), replace=False))))

    smhg = _make_smhg(N, 3, {0: layer0, 1: layer1, 2: layer2}, seed=seed)
    info = {
        'domain': 'epidemiology',
        'source': 'BBC Pandemic',
        'N': N, 'L': 3,
        'n_households': n_households,
        'n_workplaces': len(workplaces),
        'layer0_edges': len(layer0),
        'layer1_edges': len(layer1),
        'layer2_edges': len(layer2),
        'layer_names': ['household', 'workplace', 'community'],
    }
    return smhg, info


# ====================================================================
#  II. Multi-trophic Ecology
# ====================================================================

def build_web_of_life(n_plants=60, n_pollinators=50, n_parasites=40,
                      seed=42):
    """
    Multi-trophic ecological network inspired by Web of Life
    (www.web-of-life.es).

    Layer 0: Plant–pollinator multi-species assemblages — groups of
             pollinators visiting the same plant species.
    Layer 1: Host–parasite multi-species assemblages — groups of
             parasites sharing host species.

    Returns: (smhg, info_dict)
    """
    rng = np.random.RandomState(seed)
    N = n_plants + n_pollinators + n_parasites
    plants = list(range(n_plants))
    pollinators = list(range(n_plants, n_plants + n_pollinators))
    parasites = list(range(n_plants + n_pollinators, N))

    layer0 = []
    for p in plants:
        n_vis = max(2, rng.poisson(3))
        vis = rng.choice(pollinators,
                         size=min(n_vis, len(pollinators)), replace=False)
        layer0.append(tuple(sorted([p] + list(vis))))
    for _ in range(int(0.3 * n_pollinators)):
        sp_sel = rng.choice(plants,
                            size=min(rng.randint(2, 5), n_plants),
                            replace=False)
        pol = rng.choice(pollinators,
                         size=rng.randint(1, 4), replace=False)
        members = tuple(sorted(list(sp_sel) + list(pol)))
        if len(members) >= 3:
            layer0.append(members)

    layer1 = []
    hosts = plants + pollinators
    for h in hosts[:len(hosts) // 2]:
        n_par = max(2, rng.poisson(2))
        pars = rng.choice(parasites,
                          size=min(n_par, len(parasites)), replace=False)
        members = tuple(sorted([h] + list(pars)))
        if len(members) >= 3:
            layer1.append(members)
    for _ in range(int(0.2 * n_parasites)):
        h_sel = rng.choice(hosts,
                           size=min(rng.randint(2, 4), len(hosts)),
                           replace=False)
        par = rng.choice(parasites, size=rng.randint(1, 3), replace=False)
        members = tuple(sorted(list(h_sel) + list(par)))
        if len(members) >= 3:
            layer1.append(members)

    smhg = _make_smhg(N, 2, {0: layer0, 1: layer1}, seed=seed)
    info = {
        'domain': 'ecology',
        'source': 'Web of Life',
        'N': N, 'L': 2,
        'n_plants': n_plants,
        'n_pollinators': n_pollinators,
        'n_parasites': n_parasites,
        'layer0_edges': len(layer0),
        'layer1_edges': len(layer1),
        'layer_names': ['pollination', 'parasitism'],
    }
    return smhg, info


def build_iwdb_food_web(n_basal=25, n_intermediate=40, n_top=15,
                        seed=42):
    """
    Multi-trophic food web inspired by the Interaction Web Database.

    Layer 0: Predation hyperedges — predator + multiple co-consumed
             prey in a trophic interaction group.
    Layer 1: Competition hyperedges — species competing for the same
             set of shared resources.

    Three trophic levels: basal producers, intermediate, top predators.

    Returns: (smhg, info_dict)
    """
    rng = np.random.RandomState(seed)
    N = n_basal + n_intermediate + n_top
    basal = list(range(n_basal))
    intermediate = list(range(n_basal, n_basal + n_intermediate))
    top_pred = list(range(n_basal + n_intermediate, N))

    layer0 = []
    for pred in intermediate:
        n_prey = max(2, rng.poisson(3))
        prey = rng.choice(basal,
                          size=min(n_prey, n_basal), replace=False)
        layer0.append(tuple(sorted([pred] + list(prey))))
    for pred in top_pred:
        n_prey = max(2, rng.poisson(4))
        pool = intermediate + basal[:n_basal // 3]
        prey = rng.choice(pool,
                          size=min(n_prey, len(pool)), replace=False)
        layer0.append(tuple(sorted([pred] + list(prey))))

    layer1 = []
    for _ in range(int(0.8 * n_intermediate)):
        resource = rng.choice(basal)
        n_comp = max(2, rng.poisson(3))
        comps = rng.choice(intermediate,
                           size=min(n_comp, n_intermediate), replace=False)
        members = tuple(sorted([resource] + list(comps)))
        if len(members) >= 3:
            layer1.append(members)
    for _ in range(int(0.5 * n_top)):
        resource = rng.choice(intermediate)
        n_comp = max(2, rng.poisson(2))
        comps = rng.choice(top_pred,
                           size=min(n_comp, n_top), replace=False)
        members = tuple(sorted([resource] + list(comps)))
        if len(members) >= 3:
            layer1.append(members)

    smhg = _make_smhg(N, 2, {0: layer0, 1: layer1}, seed=seed)
    info = {
        'domain': 'ecology',
        'source': 'IWDB',
        'N': N, 'L': 2,
        'n_basal': n_basal,
        'n_intermediate': n_intermediate,
        'n_top_predators': n_top,
        'layer0_edges': len(layer0),
        'layer1_edges': len(layer1),
        'layer_names': ['predation', 'competition'],
    }
    return smhg, info


# ====================================================================
#  III. Neuroscience
# ====================================================================

def build_hcp_brain(n_regions=100, n_modules=6, seed=42):
    """
    Brain connectivity network inspired by the Human Connectome Project.

    Layer 0: Structural connectivity (DTI white-matter tract bundles
             connecting 3+ cortical regions).
    Layer 1: Alpha-band (8–12 Hz) functional co-activation assemblies.
    Layer 2: Beta-band  (13–30 Hz) functional co-activation assemblies.

    Modular structure: regions are organised into functional modules
    with dense intra-module and sparse inter-module coupling.

    Returns: (smhg, info_dict)
    """
    rng = np.random.RandomState(seed)
    N = n_regions
    mod_sz = N // n_modules
    modules = [list(range(m * mod_sz, min((m + 1) * mod_sz, N)))
               for m in range(n_modules)]

    layer0 = []
    for mod in modules:
        for _ in range(rng.randint(8, 15)):
            size = rng.randint(3, min(7, len(mod)) + 1)
            layer0.append(tuple(sorted(
                rng.choice(mod, size=size, replace=False))))
    for _ in range(int(0.3 * len(layer0))):
        m1, m2 = rng.choice(n_modules, size=2, replace=False)
        sel = list(rng.choice(modules[m1], size=rng.randint(1, 3),
                              replace=False))
        sel += list(rng.choice(modules[m2], size=rng.randint(1, 3),
                               replace=False))
        if len(set(sel)) >= 3:
            layer0.append(tuple(sorted(set(sel))))

    def _functional_layer(modules, n_modules, rng, inter_prob):
        edges = []
        for mod in modules:
            for _ in range(rng.randint(5, 10)):
                size = rng.randint(3, min(8, len(mod)) + 1)
                members = list(rng.choice(mod, size=size, replace=False))
                if rng.random() < inter_prob:
                    other = modules[rng.randint(0, n_modules)]
                    extra = rng.choice(other,
                                       size=rng.randint(1, 3), replace=False)
                    members = list(set(members) | set(extra))
                edges.append(tuple(sorted(members)))
        return edges

    layer1 = _functional_layer(modules, n_modules, rng, 0.2)
    layer2 = _functional_layer(modules, n_modules, rng, 0.3)

    smhg = _make_smhg(N, 3, {0: layer0, 1: layer1, 2: layer2}, seed=seed)
    info = {
        'domain': 'neuroscience',
        'source': 'Human Connectome Project',
        'N': N, 'L': 3,
        'n_modules': n_modules,
        'layer0_edges': len(layer0),
        'layer1_edges': len(layer1),
        'layer2_edges': len(layer2),
        'layer_names': ['structural (DTI)', 'alpha-band', 'beta-band'],
    }
    return smhg, info


def build_neurodata_connectome(n_neurons=300, seed=42):
    """
    Micro-connectome network inspired by NeuroData / Open Connectome.

    Layer 0: Chemical synaptic circuit motifs (groups of 3+ neurons
             connected by chemical synapses; can be long-range).
    Layer 1: Electrical gap-junction motifs (groups of 3+ neurons
             connected by gap junctions; strongly local).

    Returns: (smhg, info_dict)
    """
    rng = np.random.RandomState(seed)
    N = n_neurons
    positions = np.sort(rng.uniform(0, 1, N))

    layer0 = []
    for _ in range(int(1.2 * N)):
        center = rng.randint(0, N)
        size = rng.randint(3, 8)
        if rng.random() < 0.7:
            nearby = np.argsort(
                np.abs(positions - positions[center]))[:20]
            members = rng.choice(nearby,
                                 size=min(size, len(nearby)), replace=False)
        else:
            members = rng.choice(N, size=size, replace=False)
        members = tuple(sorted(set(members)))
        if len(members) >= 3:
            layer0.append(members)

    layer1 = []
    for _ in range(int(0.6 * N)):
        center = rng.randint(0, N)
        size = rng.randint(3, 6)
        nearby = np.argsort(
            np.abs(positions - positions[center]))[:12]
        members = tuple(sorted(set(
            rng.choice(nearby, size=min(size, len(nearby)), replace=False))))
        if len(members) >= 3:
            layer1.append(members)

    smhg = _make_smhg(N, 2, {0: layer0, 1: layer1}, seed=seed)
    info = {
        'domain': 'neuroscience',
        'source': 'NeuroData (Open Connectome)',
        'N': N, 'L': 2,
        'layer0_edges': len(layer0),
        'layer1_edges': len(layer1),
        'layer_names': ['chemical synapses', 'gap junctions'],
    }
    return smhg, info


# ====================================================================
#  IV. Multimodal Transportation
# ====================================================================

def build_london_transport(n_stations=300, seed=42):
    """
    London multiplex transport network inspired by De Domenico et al.

    Layer 0: Underground (Tube) — route segments (3+ consecutive stations).
    Layer 1: Overground — route segments.
    Layer 2: DLR (Docklands Light Railway) — route segments.

    Stations can appear in multiple layers (interchange stations).

    Returns: (smhg, info_dict)
    """
    rng = np.random.RandomState(seed)
    N = n_stations
    n_interchange = max(10, N // 8)

    underground = list(range(int(0.65 * N)))
    overground = (list(range(int(0.55 * N), int(0.55 * N) + int(0.25 * N))))
    overground = [v % N for v in overground]
    dlr = list(range(N - int(0.15 * N), N))
    dlr += list(range(n_interchange))
    dlr = list(set(v % N for v in dlr))

    def _route_segments(stations, n_lines, avg_seg, rng):
        edges = []
        for _ in range(n_lines):
            line_len = rng.randint(5, min(20, len(stations)) + 1)
            line = list(rng.choice(stations, size=line_len, replace=False))
            for start in range(len(line) - 2):
                seg_len = min(rng.randint(3, avg_seg + 2),
                              len(line) - start)
                if seg_len >= 3:
                    edges.append(tuple(sorted(line[start:start + seg_len])))
        return edges

    layer0 = _route_segments(underground, 12, 4, rng)
    layer1 = _route_segments(overground, 6, 4, rng)
    layer2 = _route_segments(dlr, 4, 3, rng)

    smhg = _make_smhg(N, 3, {0: layer0, 1: layer1, 2: layer2}, seed=seed)
    info = {
        'domain': 'transportation',
        'source': 'London Multiplex Transport',
        'N': N, 'L': 3,
        'layer0_edges': len(layer0),
        'layer1_edges': len(layer1),
        'layer2_edges': len(layer2),
        'layer_names': ['Underground', 'Overground', 'DLR'],
    }
    return smhg, info


def build_european_air(n_airports=400, n_airlines=3, seed=42):
    """
    European air transport network inspired by Cardillo et al.

    Each layer represents a different airline carrier.
    Hyperedges represent multi-stop route connections or hub
    connection groups (3+ airports reachable from a hub).

    Returns: (smhg, info_dict)
    """
    rng = np.random.RandomState(seed)
    N = n_airports
    n_hubs = max(5, N // 20)
    hubs = list(range(n_hubs))
    regional = list(range(n_hubs, N))

    hyperedges = {}
    for airline in range(n_airlines):
        edges = []
        n_ahubs = rng.randint(2, min(5, n_hubs) + 1)
        ahubs = rng.choice(hubs, size=n_ahubs, replace=False)
        for hub in ahubs:
            for _ in range(rng.randint(10, 25)):
                n_dest = rng.randint(2, 6)
                dests = rng.choice(regional,
                                   size=min(n_dest, len(regional)),
                                   replace=False)
                edges.append(tuple(sorted([hub] + list(dests))))
        for _ in range(rng.randint(15, 30)):
            n_stops = rng.randint(3, 6)
            stops = rng.choice(N, size=n_stops, replace=False)
            edges.append(tuple(sorted(stops)))
        hyperedges[airline] = edges

    smhg = _make_smhg(N, n_airlines, hyperedges, seed=seed)
    info = {
        'domain': 'transportation',
        'source': 'European Air Transport',
        'N': N, 'L': n_airlines,
        'n_hubs': n_hubs,
        'layer_edges': {a: len(hyperedges[a]) for a in range(n_airlines)},
        'layer_names': [f'Airline {a + 1}' for a in range(n_airlines)],
    }
    return smhg, info


# ====================================================================
#  Convenience: build all cross-domain networks
# ====================================================================

def build_all_cross_domain(seed=42):
    """
    Build all eight cross-domain multilayer hypergraphs.

    Returns
    -------
    networks : list of (name, smhg, info) tuples
    """
    builders = [
        ('SocioPatterns School', build_sociopatterns_school),
        ('BBC Pandemic',         build_bbc_pandemic),
        ('Web of Life',          build_web_of_life),
        ('IWDB Food Web',        build_iwdb_food_web),
        ('HCP Brain',            build_hcp_brain),
        ('NeuroData Connectome', build_neurodata_connectome),
        ('London Transport',     build_london_transport),
        ('European Air',         build_european_air),
    ]
    networks = []
    for name, builder in builders:
        smhg, info = builder(seed=seed)
        networks.append((name, smhg, info))
    return networks
