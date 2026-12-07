/*
 * ============================================================================
 * 1. Program Title:
 *    Water Distribution Pipeline Network (Minimum Spanning Tree) using ACO
 *
 * 2. Problem Statement:
 *    A municipal authority must connect a central water reservoir (node 0) to
 *    5 residential areas (nodes 1..5) using underground pipelines with given
 *    installation costs (`installCost[u][v]`). Find a connected spanning tree
 *    of 5 pipelines minimizing total installation cost using Ant Colony
 *    Optimization (ACO).
 *
 * 3. Objective:
 *    To apply tree-growing Ant Colony Optimization (inspired by Prim's
 *    frontier expansion) to find a Minimum Spanning Tree (MST) for water
 *    pipeline layout.
 *
 * 4. Algorithm Explanation:
 *    Unlike path-finding ACOs, this program constructs a spanning tree of
 *    `N - 1 = 5` edges rooted at `0`. Each ant initializes `inTree[0] = true`
 *    and repeatedly scans all frontier edges `(u, v)` connecting a tree node
 *    `u` (`inTree[u]`) to an outside node `v` (`!inTree[v]`), choosing one
 *    probabilistically with weight `pher[u][v] / installCost[u][v]`. Complete
 *    trees deposit `50.0 / total` onto their edges before 40% evaporation.
 *
 * 5. AI Concepts:
 *    - Minimum Spanning Tree (MST) Optimization: Connecting all N nodes with
 *      N - 1 acyclic edges at minimum cost.
 *    - Swarm Intelligence (ACO): Stochastic cut-edge selection guided by
 *      pheromone + inverse edge cost.
 *    - Randomized Prim-Style Frontier: Growing connected subtrees safely.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Tree-Constructing ACO). While
 *    deterministic Prim's/Kruskal's algorithms solve unconstrained MST in
 *    polynomial time, ACO demonstrates a metaheuristic spanning-tree builder
 *    that generalizes to degree- or reliability-constrained network design.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize `pher[6][6] = 1.0`.
 *    2. For `it = 1` to `30`:
 *       a. Each of 15 ants starts with `inTree[0] = true` and `edges = 0`.
 *       b. While `edges < 5`:
 *          - Collect all cut edges `(u, v)` where `inTree[u] == true`,
 *            `inTree[v] == false`, and `installCost[u][v] > 0`.
 *          - Weight each cut edge by `pher[u][v] / installCost[u][v]`.
 *          - Sample one edge via roulette wheel, add `v` to `inTree`, record
 *            `(u, v)`, and add its cost.
 *       c. If `edges == 5`, update `bestCost`/`bestU`/`bestV` and deposit
 *          `50.0 / total` on tree edges.
 *       d. Evaporate all `pher[i][j] *= 0.6`.
 *    3. Print the 5 selected pipelines and `Total Installation Cost` (or report
 *       if the network is disconnected).
 *
 * 8. Mathematical Formulas:
 *    - Cut-Edge Desirability: w(u, v) = pher[u][v] / installCost[u][v]
 *    - Spanning Tree Cost   : TotalCost = sum_{e in Tree} installCost[u_e][v_e]
 *    - Pheromone Deposit    : dep = 50.0 / TotalCost
 *
 * 9. Input Format:
 *    None (6-node pipeline cost matrix is predefined).
 *
 * 10. Output Format:
 *     Prints the 5 `Pipeline u - v (Cost: c)` edges and `Total Installation Cost`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Water Distribution Pipeline Network (ACO) ===
 *       Pipeline 0 - 1 (Cost: 12)
 *       Pipeline 1 - 2 (Cost: 10)
 *       Pipeline 2 - 3 (Cost: 8)
 *       Pipeline 3 - 4 (Cost: 9)
 *       Pipeline 4 - 5 (Cost: 7)
 *     Total Installation Cost: 46
 *
 * 13. Sample Execution Explanation:
 *     The exact MST of this 6-node graph picks edges `0-1 (12)`, `1-2 (10)`,
 *     `2-3 (8)`, `4-5 (7)`, and `3-4 (9)` totaling `12 + 10 + 8 + 9 + 7 = 46`.
 *     Through 30 iterations of 15 ants, ACO converges to this exact MST cost 46.
 *
 * 14. Important Variables:
 *     - N (6), ANTS (15), ITERS (30).
 *     - installCost[6][6]: Symmetric matrix of pipeline installation costs.
 *     - pher[6][6]       : Directed pheromone trails on pipeline edges.
 *     - bestU[], bestV[] : Endpoints of the `N - 1` pipelines in best tree.
 *     - bestCost         : Minimum spanning tree cost discovered.
 *
 * 15. Functions:
 *     - main(): Executes 30 ACO iterations growing spanning trees and prints MST.
 *
 * 16. Code Working:
 *     Maintaining `inTree[]` guarantees every added edge connects a tree node
 *     to a non-tree node, automatically preventing cycles. Added `srand()` and
 *     a guard checking `bestCost >= 999999` before printing `bestU`/`bestV`.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * K * N^3), where T = 30 iterations,
 *       K = 15 ants, and each of `N - 1` steps scans up to `N^2` pairs.
 *
 * 18. Space Complexity:
 *     - O(N^2) for `installCost`, `pher`, and candidate edge arrays (`N * N`).
 *
 * 19. Applications:
 *     - Municipal water, gas, and fiber-optic distribution network design.
 *     - Electrical microgrid cabling layout.
 *     - Minimum-cost telecom backbone provisioning.
 *
 * 20. Limitations:
 *     - Unconstrained MST is solved faster and deterministically in O(N^2) or
 *       O(E log V) by Prim's or Kruskal's algorithm.
 *     - Does not model hydraulic pipe diameter sizing or pump pressures.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: How does this ACO differ from P47-P50?
 *     A1: P47-P50 find a single linear path or TSP loop, whereas P54 grows a
 *         Minimum Spanning Tree (MST) connecting ALL 6 nodes using 5 edges.
 *     Q2: Which classical algorithm does this ant construction resemble?
 *     A2: Prim's MST algorithm—starting at node 0 and adding cut edges from
 *         `inTree` to `!inTree`, but chosen probabilistically instead of greedily.
 *     Q3: Why can't cycles ever form in the ant's pipeline network?
 *     A3: Because every chosen edge requires `inTree[u] == true` and
 *         `inTree[v] == false`, so it never connects two nodes already in tree.
 *     Q4: What is the exact Minimum Spanning Tree cost of this network?
 *     A4: `46` (`0-1:12`, `1-2:10`, `2-3:8`, `3-4:9`, `4-5:7`).
 *     Q5: Why does a spanning tree of 6 nodes always have 5 edges?
 *     A5: Any tree on `N` vertices has exactly `N - 1` edges.
 *     Q6: What happens if node 5 is disconnected from all other nodes?
 *     A6: `cnt` drops to 0 before `edges == 5`, `bestCost` stays `999999`, and
 *         the guard reports no spanning tree exists.
 *     Q7: Compare P05 (Water Supply BFS/DFS) and P54 (Water Pipeline ACO).
 *     A7: P05 checks reachability on an existing pipe network, while P54
 *         designs which pipes to build at minimum installation cost.
 *     Q8: Why is `dep = 50.0 / total` used?
 *     A8: Lower-cost spanning trees deposit more pheromone onto their edges.
 *
 * 22. Key Takeaway:
 *     By expanding frontier cut edges probabilistically, ACO constructs valid
 *     acyclic spanning trees and converges onto minimum-cost utility networks.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>

using namespace std;

const int N = 6, ANTS = 15, ITERS = 30;

vector<vector<int>> installCost = {
    { 0, 12, 18, 0,  0,  0 },
    { 12, 0, 10, 15, 0,  0 },
    { 18, 10, 0, 8,  14, 0 },
    { 0, 15, 8,  0,  9, 11 },
    { 0,  0, 14, 9,  0,  7 },
    { 0,  0,  0, 11, 7,  0 }
};
vector<vector<double>> pher(N, vector<double>(N));

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            pher[i][j] = 1.0;
        }
    }

    vector<int> bestU(N - 1), bestV(N - 1);
    int bestCost = 999999;

    for (int it = 1; it <= ITERS; it++) {
        for (int k = 0; k < ANTS; k++) {
            vector<bool> inTree(N, false);
            inTree[0] = true;
            vector<int> eU(N - 1), eV(N - 1);
            int total = 0, edges = 0;

            while (edges < N - 1) {
                vector<int> candU(N * N), candV(N * N);
                vector<double> w(N * N);
                int cnt = 0;
                double sum = 0.0;
                for (int u = 0; u < N; u++) {
                    if (!inTree[u]) continue;
                    for (int v = 0; v < N; v++) {
                        if (!inTree[v] && installCost[u][v] > 0) {
                            candU[cnt] = u;
                            candV[cnt] = v;
                            w[cnt] = pher[u][v] / installCost[u][v];
                            sum += w[cnt];
                            cnt++;
                        }
                    }
                }
                if (cnt == 0) break;

                double r = (static_cast<double>(rand()) / RAND_MAX) * sum;
                double acc = 0.0;
                int pick = cnt - 1;
                for (int c = 0; c < cnt; c++) {
                    acc += w[c];
                    if (acc >= r) {
                        pick = c;
                        break;
                    }
                }
                eU[edges] = candU[pick];
                eV[edges] = candV[pick];
                total += installCost[candU[pick]][candV[pick]];
                inTree[candV[pick]] = true;
                edges++;
            }

            if (edges == N - 1) {
                if (total < bestCost) {
                    bestCost = total;
                    bestU = eU;
                    bestV = eV;
                }
                double dep = 50.0 / total;
                for (int i = 0; i < N - 1; i++) {
                    pher[eU[i]][eV[i]] += dep;
                }
            }
        }
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                pher[i][j] *= 0.6;
            }
        }
    }

    cout << "=== Water Distribution Pipeline Network (ACO) ===" << endl;
    if (bestCost >= 999999) {
        cout << "No spanning pipeline network connects all areas." << endl;
    } else {
        for (int i = 0; i < N - 1; i++) {
            cout << "  Pipeline " << bestU[i] << " - " << bestV[i]
                 << " (Cost: " << installCost[bestU[i]][bestV[i]] << ")" << endl;
        }
        cout << "Total Installation Cost: " << bestCost << endl;
    }

    return 0;
}
