// C++17 trajectory kernel. Graphs and beta grids are supplied by the Python driver.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <random>
#include <string>
#include <vector>

struct Group {
    int layer, quorum;
    std::vector<int> nodes;
};

struct Trajectory {
    std::vector<unsigned char> active;
    int count, final_sum = 0;
};

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) return 2;
    const std::string protocol = argc == 6 ? argv[5] : "";
    const bool fixed_budget = protocol == "exact-budget";
    const bool two_mode = protocol == "two-mode";
    if (!protocol.empty() && !fixed_budget && !two_mode) return 2;
    std::ifstream input(argv[1]);
    std::ofstream output(argv[2]);
    int n, m, layers, grid_size;
    if (!(input >> n >> m >> layers >> grid_size) ||
        n < 10 || m < 1 || layers < 1 || grid_size < 1 || !output) return 3;
    std::vector<double> hazard_scale(grid_size);
    for (auto& scale : hazard_scale) {
        double beta;
        if (!(input >> beta) || !(beta > 0 && beta < 1)) return 3;
        scale = -std::log1p(-beta);
    }
    std::vector<Group> groups(m);
    std::vector<bool> participating(n);
    std::vector<int> layer_sizes(layers);
    for (Group& e : groups) {
        int size;
        if (!(input >> e.layer >> size) || e.layer < 0 || e.layer >= layers ||
            size < 2 || size > n) return 3;
        layer_sizes[e.layer]++;
        e.quorum = (size + 3) / 4; // ceil(0.25 * size)
        e.nodes.resize(size);
        for (int& node : e.nodes) {
            if (!(input >> node) || node < 0 || node >= n) return 3;
            participating[node] = true;
        }
    }
    std::vector<std::vector<double>> decks(layers);
    std::vector<std::vector<int>> layer_members(layers);
    if (fixed_budget) {
        for (int g = 0; g < m; g++) layer_members[groups[g].layer].push_back(g);
        for (int layer = 0; layer < layers; layer++) {
            decks[layer].resize(layer_sizes[layer]);
            for (double& value : decks[layer]) {
                if (!(input >> value) || !(value > 0 && value < 1)) return 3;
            }
        }
    }
    std::vector<int> possible;
    for (int node = 0; node < n; node++) if (participating[node]) possible.push_back(node);
    const int runs = std::stoi(argv[3]);
    const int seed = std::stoi(argv[4]);
    if (runs < 1 || possible.size() < 10) return 3;
    const int steps = 200, window = 50;
    const int modes = two_mode ? 2 : (fixed_budget ? 4 : 5);
    constexpr double mu = 2.0 / 7.0;
    output << "run,mode,grid,late_count\n";
    for (int run = 0; run < runs; run++) {
        // Isolate the streams for initialization, transitions, weights and refresh decisions.
        const auto engine = [seed,run](int stream) {
            std::seed_seq s{seed, run, stream};
            return std::mt19937_64(s);
        };
        auto seeds = engine(0), dynamics = engine(1), weights = engine(2), refresh = engine(3);
        auto members = possible;
        std::shuffle(members.begin(), members.end(), seeds);
        Trajectory initial{std::vector<unsigned char>(n), 10};
        for (int i = 0; i < 10; i++) initial.active[members[i]] = 1;
        std::vector<Trajectory> paths(modes * grid_size, initial);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        std::gamma_distribution<double> alpha(2.0), omega(5.0);
        auto shuffled = decks;
        std::vector<double> frozen(m), fresh(m), retained(m), layer_mean(layers);
        std::vector<unsigned char> survived(n);
        std::vector<double> activation(n), pressure(n);
        for (int t = 0; t < steps; t++) {
            for (int v = 0; v < n; v++) {
                survived[v] = uniform(dynamics) >= 0.3;
                activation[v] = -std::log1p(-uniform(dynamics));
            }
            if (fixed_budget) {
                for (int layer = 0; layer < layers; layer++) {
                    std::shuffle(shuffled[layer].begin(), shuffled[layer].end(), weights);
                    bool renew = t == 0 || uniform(refresh) >= 0.9;
                    for (int j = 0; j < layer_sizes[layer]; j++) {
                        int g = layer_members[layer][j];
                        fresh[g] = shuffled[layer][j];
                        if (t == 0) frozen[g] = fresh[g];
                        if (renew) retained[g] = fresh[g];
                    }
                }
            } else {
                for (int e = 0; e < m; e++) {
                    double a = alpha(weights);
                    fresh[e] = a / (a + omega(weights));
                    if (two_mode) continue;
                    if (t == 0) {
                        frozen[e] = fresh[e];
                        layer_mean[groups[e].layer] += frozen[e] / layer_sizes[groups[e].layer];
                        retained[e] = fresh[e];
                    } else if (uniform(refresh) >= 0.9) {
                        retained[e] = fresh[e];
                    }
                }
            }
            for (int mode = 0; mode < modes; mode++) {
                for (int k = 0; k < grid_size; k++) {
                    auto& path = paths[mode * grid_size + k];
                    if (path.count == 0) continue; // absorbing state
                    std::fill(pressure.begin(), pressure.end(), 0.0);
                    for (int e = 0; e < m; e++) {
                        const Group& group = groups[e];
                        int infected = 0;
                        for (int v : group.nodes) infected += path.active[v];
                        if (infected < group.quorum) continue;
                        double w;
                        switch (mode) {
                            case 0: w = mu; break;
                            case 1: w = fresh[e]; break;
                            case 2: w = retained[e]; break;
                            case 3: w = frozen[e]; break;
                            default: w = layer_mean[group.layer]; break;
                        }
                        for (int v : group.nodes) pressure[v] += w;
                    }
                    path.count = 0;
                    for (int v = 0; v < n; v++) {
                        path.active[v] = (path.active[v] && survived[v]) ||
                            activation[v] < hazard_scale[k] * pressure[v];
                        path.count += path.active[v];
                    }
                    if (t >= steps - window) path.final_sum += path.count;
                }
            }
        }
        for (int mode = 0; mode < modes; mode++)
            for (int k = 0; k < grid_size; k++)
                output << run << ',' << mode << ',' << k << ',' << paths[mode * grid_size + k].final_sum << '\n';
    }
    return output.flush() ? 0 : 4;
}
