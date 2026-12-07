/*
 * ============================================================================
 * 1. Program Title:
 *    Electric Vehicle Route Planning with Charging Stations using ACO
 *
 * 2. Problem Statement:
 *    An Electric Vehicle (EV) starts at node `0` with battery capacity
 *    `MAX_BAT = 60` distance units and must reach destination node `5` across
 *    a 6-node road network (`dist[6][6]`). Some intermediate nodes (nodes 1
 *    and 3) host fast-charging stations that replenish battery back to `60`.
 *    Find an energy-feasible minimum-distance route using Ant Colony
 *    Optimization (ACO).
 *
 * 3. Objective:
 *    To implement battery-constrained Ant Colony Optimization where ant
 *    transitions filter out edges exceeding remaining EV charge and recharge
 *    at station nodes.
 *
 * 4. Algorithm Explanation:
 *    Each of 15 ants walks from `SRC (0)` to `DEST (5)` tracking remaining
 *    `bat` (initially 60). At node `curr`, only unvisited neighbors `v` with
 *    `0 < dist[curr][v] <= bat` are feasible. Transition probability is
 *    proportional to `pher[curr][v] / dist[curr][v]`. Whenever an ant arrives
 *    at a node where `hasCharger[curr]` is true, `bat` resets to `MAX_BAT`.
 *    Ants reaching `DEST` deposit `100.0 / totalD` pheromone on path edges.
 *
 * 5. AI Concepts:
 *    - Constrained Pathfinding (EV Routing Problem): Enforcing state-dependent
 *      battery feasibility (`dist[curr][v] <= bat`).
 *    - Swarm Intelligence (ACO): Reinforcing energy-feasible shortest routes.
 *    - State Transition with Resource Replenishment: Recharging `bat = MAX_BAT`
 *      at charging nodes.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Battery-Constrained ACO). It is
 *    appropriate because EV routing combines graph shortest-path search with
 *    battery-state constraints (`dist <= bat`) and charging stops.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize `pher[6][6] = 1.0`.
 *    2. For `it = 1` to `35`:
 *       a. Each of 15 ants starts at `0` with `bat = 60`, `totalD = 0`.
 *       b. While `curr != DEST` and `len < 6`:
 *          - Filter neighbors `v` with `dist[curr][v] > 0 && !vis[v] &&
 *            dist[curr][v] <= bat`.
 *          - If no feasible neighbor exists (`sum == 0`), abort ant.
 *          - Sample `nxt` proportionally to `pher[curr][v] / dist[curr][v]`.
 *          - Subtract `dist[curr][nxt]` from `bat`, add to `totalD`.
 *          - If `hasCharger[nxt]`, recharge `bat = MAX_BAT (60)`.
 *       c. If `curr == DEST`, update `bestDist`/`bestPath` and deposit
 *          `100.0 / totalD` onto traversed edges.
 *       d. Evaporate all pheromones by `* 0.6`.
 *    3. Print the optimal route (marking charging stops with `(Charge)`) and
 *       minimum distance, or report if no feasible route exists.
 *
 * 8. Mathematical Formulas:
 *    - Feasibility Filter : dist[curr][v] <= bat
 *    - Desirability       : p[v] = pher[curr][v] / dist[curr][v]
 *    - Battery Update     : bat <- MAX_BAT if hasCharger[v] else (bat - dist[curr][v])
 *    - Pheromone Deposit  : dep = 100.0 / totalD
 *
 * 9. Input Format:
 *    None (6-node road distances, battery cap 60, and charger locations are
 *    predefined).
 *
 * 10. Output Format:
 *     Prints `Optimized EV Route` (annotating charging stations) and
 *     `Minimum Travelling Distance`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === EV Route Planning with Charging Stations (ACO) ===
 *     Optimized EV Route: 0 -> 1(Charge) -> 3(Charge) -> 5
 *     Minimum Travelling Distance: 120
 *
 * 13. Sample Execution Explanation:
 *     - Taking `0 -> 2 (50)` leaves only `bat = 10`, stranding the EV because
 *       no edge from node 2 has distance `<= 10` and node 2 has no charger.
 *     - Taking `0 -> 1(Charge, 35) -> 3(Charge, 40) -> 5(45)` satisfies
 *       `dist <= bat` at every hop (`35 <= 60`, `40 <= 60`, `45 <= 60`) and
 *       achieves the global minimum distance of `120`.
 *
 * 14. Important Variables:
 *     - N (6), SRC (0), DEST (5), MAX_BAT (60), ANTS (15), ITERS (35).
 *     - hasCharger[6]: Boolean flags indicating charging stations at nodes 1, 3.
 *     - dist[6][6], pher[6][6]: Edge distances and pheromone matrix.
 *     - bestPath[], bestDist  : Shortest feasible EV route found.
 *
 * 15. Functions:
 *     - main(): Simulates battery-constrained ants over 35 iterations and
 *       prints the optimal charging-aware EV route.
 *
 * 16. Code Working:
 *     Enforcing `dist[curr][v] <= bat` inside neighbor selection guarantees
 *     no ant ever traverses an edge that would leave it stranded with negative
 *     battery. Added `srand()` and an empty-`bestPath` guard before printing.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * K * N^2), where T = 35 iterations,
 *       K = 15 ants, and N = 6 locations.
 *
 * 18. Space Complexity:
 *     - O(N^2) for `dist` and `pher` matrices.
 *
 * 19. Applications:
 *     - Electric vehicle trip planners (e.g., Tesla/EV route charging planners).
 *     - Drone delivery routing with battery-swap stations.
 *     - Autonomous robot patrol with docking/recharging stations.
 *
 * 20. Limitations:
 *     - Assumes instantaneous full recharge to `MAX_BAT` with zero charging time.
 *     - Revisiting a charging node is disallowed by `vis[]`, which is fine
 *       here but could restrict detours in general topologies.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why can't the EV take edge `0 -> 2` (distance 50) directly?
 *     A1: After `0 -> 2`, only `60 - 50 = 10` battery remains, and node 2 has
 *         no charger while all outgoing edges from 2 cost `>= 20`, stranding it!
 *     Q2: What is the global optimal energy-feasible route and distance?
 *     A2: `0 -> 1(Charge) -> 3(Charge) -> 5` with total distance `35 + 40 + 45 = 120`.
 *     Q3: How does the algorithm prevent the EV from running out of battery?
 *     A3: Neighbor filtering explicitly checks `dist[curr][v] <= bat` before
 *         allowing any transition.
 *     Q4: What happens when an ant reaches node 1 or node 3?
 *     A4: `hasCharger[curr]` is true, so `bat` resets to `MAX_BAT = 60`.
 *     Q5: Why does `sum == 0` occur if an ant goes `0 -> 2`?
 *     A5: No outgoing edge satisfies `dist <= 10`, so `sum == 0`, the ant aborts,
 *         and zero pheromone is deposited on that dead-end edge.
 *     Q6: Why is `100.0 / totalD` deposited?
 *     A6: Shorter feasible routes (`120` vs `130`) deposit higher pheromone,
 *         biasing future ants toward the optimal 120-unit route.
 *     Q7: How does this differ from P48 (Ambulance ACO)?
 *     A7: P53 tracks dynamic battery state `bat` and recharges at `hasCharger[]`
 *         nodes, filtering infeasible hops.
 *     Q8: What if `MAX_BAT` were reduced to `30`?
 *     A8: Starting edge `0->1 (35)` and `0->2 (50)` would both be unreachable,
 *         so no feasible route would exist.
 *
 * 22. Key Takeaway:
 *     State-aware ACO integrates resource feasibility (`dist <= bat`) and
 *     charging replenishment directly into ant transitions to solve EV routing.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>

using namespace std;

const int N = 6, SRC = 0, DEST = 5, MAX_BAT = 60, ANTS = 15, ITERS = 35;

vector<bool> hasCharger = { false, true, false, true, false, false };
vector<vector<int>> dist = {
    { 0, 35, 50, 0,  0,  0 },
    { 35, 0, 20, 40, 0,  0 },
    { 50, 20, 0, 30, 45, 0 },
    { 0, 40, 30, 0,  25, 45 },
    { 0,  0, 45, 25, 0,  20 },
    { 0,  0,  0, 45, 20, 0 }
};
vector<vector<double>> pher(N, vector<double>(N));

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            pher[i][j] = 1.0;
        }
    }

    vector<int> bestPath;
    int bestDist = 999999;

    for (int it = 1; it <= ITERS; it++) {
        for (int k = 0; k < ANTS; k++) {
            vector<bool> vis(N, false);
            vector<int> path(N);
            int len = 0, curr = SRC, bat = MAX_BAT, totalD = 0;
            path[len++] = curr;
            vis[curr] = true;

            while (curr != DEST && len < N) {
                vector<double> p(N, 0.0);
                double sum = 0.0;
                for (int v = 0; v < N; v++) {
                    if (dist[curr][v] > 0 && !vis[v] && dist[curr][v] <= bat) {
                        p[v] = pher[curr][v] / dist[curr][v];
                        sum += p[v];
                    }
                }
                if (sum == 0.0) break;

                double r = (static_cast<double>(rand()) / RAND_MAX) * sum;
                double acc = 0.0;
                int nxt = -1;
                for (int v = 0; v < N; v++) {
                    if (p[v] > 0.0) {
                        acc += p[v];
                        if (acc >= r) {
                            nxt = v;
                            break;
                        }
                    }
                }
                if (nxt == -1) break;
                bat -= dist[curr][nxt];
                totalD += dist[curr][nxt];
                curr = nxt;
                if (hasCharger[curr]) bat = MAX_BAT;
                path[len++] = curr;
                vis[curr] = true;
            }

            if (curr == DEST) {
                if (totalD < bestDist) {
                    bestDist = totalD;
                    bestPath.assign(path.begin(), path.begin() + len);
                }
                double dep = 100.0 / totalD;
                for (int i = 0; i < len - 1; i++) {
                    pher[path[i]][path[i + 1]] += dep;
                }
            }
        }
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                pher[i][j] *= 0.6;
            }
        }
    }

    cout << "=== EV Route Planning with Charging Stations (ACO) ===" << endl;
    if (bestPath.empty()) {
        cout << "No energy-feasible route found from " << SRC << " to " << DEST << "." << endl;
    } else {
        cout << "Optimized EV Route: ";
        for (int i = 0; i < static_cast<int>(bestPath.size()); i++) {
            cout << bestPath[i] << (hasCharger[bestPath[i]] ? "(Charge)" : "");
            if (i < static_cast<int>(bestPath.size()) - 1) cout << " -> ";
        }
        cout << "\nMinimum Travelling Distance: " << bestDist << endl;
    }

    return 0;
}
