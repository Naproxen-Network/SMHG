// Reservoir quasi-stationary sampling for the manuscript's discrete update.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using State = std::vector<unsigned char>;
struct Edge { std::vector<int> members; int quorum; };
struct Snapshot { State nodes; std::array<int,2> environment; std::vector<int> edge_env; };
int main(int argc, char** argv) {
    if (argc != 9 && argc != 10) return 2;
    const bool fig7=argc==10 && std::string(argv[9])=="fig7";
    if (argc==10 && !fig7) return 2;
    std::ifstream input(argv[1]); std::ofstream output(argv[2]);
    const int runseed=std::stoi(argv[3]), burn=std::stoi(argv[4]), sample=std::stoi(argv[5]);
    const int steps=burn+sample, gridn=std::stoi(argv[6]);
    const double low=std::stod(argv[7]), step=std::stod(argv[8]);
    int n, per; input >> n >> per;
    std::vector<Edge> group(2*per);
    for (auto& e: group) {
        int len; input >> len; e.members.resize(len); e.quorum=(len+3)/4;
        for (auto& v:e.members) input >> v;
    }
    std::vector<double> deck(per);
    for (auto& w:deck) input >> w;
    if(!input||!output) return 3;

    // One random tape per replicate, shared by every grid point and protocol.
    std::mt19937_64 rng(runseed);
    std::uniform_real_distribution<double> uniform(0,1);
    std::vector<State> survives(steps, State(n));
    std::vector<std::vector<double>> attempts(steps,std::vector<double>(n));
    std::vector<std::vector<double>> shuffled(steps,std::vector<double>(2*per));
    std::vector<std::array<bool,2>> renew(steps);
    std::vector<double> replace(steps),choice(steps),erase(steps);
    std::vector<State> refresh_edge(fig7?steps:0,State(2*per));
    for (int t=0;t<steps;t++) {
        for(int v=0;v<n;v++) {
            survives[t][v]=uniform(rng)>=.3;
            attempts[t][v]=-std::log1p(-uniform(rng));
        }
        if (fig7) {
            for (int e=0;e<2*per;e++) {
                double u=uniform(rng);
                shuffled[t][e]=u*u*std::sqrt(u); // Exact Beta(0.4,1) inverse CDF.
                refresh_edge[t][e]=uniform(rng)>=std::exp(-.1);
            }
        } else for(int l=0;l<2;l++) {
            std::shuffle(deck.begin(),deck.end(),rng);
            std::copy(deck.begin(),deck.end(),shuffled[t].begin()+l*per);
            renew[t][l]=uniform(rng)>=.9;
        }
        choice[t]=uniform(rng); erase[t]=uniform(rng); replace[t]=uniform(rng);
    }
    std::vector<int> order(n); std::iota(order.begin(),order.end(),0);
    if (fig7) {
        State participating(n);
        for (const auto& edge:group) for (int v:edge.members) participating[v]=1;
        order.erase(std::remove_if(order.begin(), order.end(), [&](int v){return !participating[v];}), order.end());
    }
    std::shuffle(order.begin(),order.end(),rng);
    State initial(n);
    for(int i=0;i<(fig7?n/25:n/20);i++) initial[order[i]]=1;
    output<<"mode,beta,half,mean_count,mean_squared_count,rescues\n";
    output.precision(12);
    for(int mode=0;mode<4;mode++) for(int k=0;k<gridn;k++) {
        double beta=low+step*k, h=-std::log1p(-beta);
        Snapshot live{initial,{0,0},std::vector<int>(fig7 && mode==2 ? 2*per : 0)};
        std::vector<Snapshot> bank; bank.push_back(live);
        std::vector<double> pressure(n);
        std::array<double,2> sum{},sq{}; std::array<int,2> rescues{};
        for(int t=0;t<steps;t++) {
            if (fig7 && mode==2) {
                for (int e=0;e<2*per;e++) if(refresh_edge[t][e]) live.edge_env[e]=t;
            } else if (!fig7) for(int l=0;l<2;l++) if(mode==1||(mode==2 && renew[t][l])) live.environment[l]=t;
            std::fill(pressure.begin(),pressure.end(),0);
            for(int e=0;e<2*per;e++) {
                auto& edge=group[e]; int hits=0;
                for(int v:edge.members) hits+=live.nodes[v];
                if(hits<edge.quorum) continue;
                int draw=live.environment[e/per];
                if (fig7) draw=mode==1 ? t : (mode==2 ? live.edge_env[e] : 0);
                double w=mode==0 ? 2./7. : shuffled[draw][e];
                for(int v:edge.members) pressure[v]+=w;
            }
            int count=0;
            for(int v=0;v<n;v++) {
                live.nodes[v]=(live.nodes[v] && survives[t][v]) || attempts[t][v]<h*pressure[v];
                count+=live.nodes[v];
            }
            int half=t<burn+sample/2?0:1;
            if(count==0) {
                live=bank[int(choice[t]*bank.size())];
                count=std::accumulate(live.nodes.begin(),live.nodes.end(),0);
                if(t>=burn) rescues[half]++;
            } else if(bank.size()<48) {
                if(t%4==0) bank.push_back(live);
            } else if(replace[t]<.15) {
                bank[int(erase[t]*bank.size())]=live;
            }
            if(t>=burn) {sum[half]+=count; sq[half]+=count*count;}
        }
        for(int j=0;j<2;j++) output<<mode<<','<<beta<<','<<j<<','<<sum[j]/(sample/2)<<','<<sq[j]/(sample/2)<<','<<rescues[j]<<'\n';
    }
}
