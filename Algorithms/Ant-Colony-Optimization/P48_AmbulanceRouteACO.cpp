/*
 * ============================================================================
 * 1. Program Title:
 *    Emergency Ambulance Route Optimization using Ant Colony Optimization (ACO)
 *
 * 2. Problem Statement:
 *    A city road network has 6 intersections (`0..5`) connected by weighted
 *    undirected roads representing travel times in minutes (`travelTime[u][v]`).
 *    An ambulance at the Hospital (`SRC = 0`) must reach an Emergency Site
 *    (`DEST = 5`) in minimum travel time using Ant Colony Optimization (ACO).
 *
 * 3. Objective:
 *    To apply Ant Colony Optimization to point-to-point shortest-path routing
 *    on a sparse weighted road graph.
 *
 * 4. Algorithm Explanation:
 *    In each of 30 iterations, 12 ants walk from `SRC (0)` toward `DEST (5)`
 *    without revisiting nodes (`vis[]`). At intersection `curr`, an ant picks
 *    an unvisited connected road `v` with probability proportional to
 *    `pher[curr][v] / travelTime[curr][v]`. Ants that successfully reach `DEST`
 *    update `bestPath`/`bestTime` and deposit `Q / totalT` pheromone along
 *    their path edges; then all pheromones evaporate by `(1 - EVAP) = 0.6`.
 *
 * 5. AI Concepts:
 *    - Swarm Intelligence (ACO): Emergent shortest-path discovery via shared
 *      edge pheromone trails.
 *    - Cycle-Free Path Construction: Using a tabu/visited list `vis[]`.
 *    - Positive Feedback + Evaporation: Reinforcing fast routes while fading
 *      slower detours.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Ant Colony Optimization). It is
 *    appropriate for graph routing where edge desirability adapts over
 *    iterations (useful in dynamic traffic networks where weights shift).
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize `pher[6][6] = 1.0`.
 *    2. For `it = 1` to `30`:
 *       a. For each of 12 ants:
 *          - Start at `0`, mark `vis[0] = true`.
 *          - While `curr != DEST` and path length < 6, compute transition
 *            weights `pher[curr][v] / travelTime[curr][v]` for unvisited neighbors.
 *          - If trapped at a dead end (`sum == 0`), abort ant.
 *          - Sample next node `nxt` via roulette wheel and advance.
 *          - If `curr == DEST`, update `bestTime`/`bestPath` and deposit
 *            `Q / totalT` on traversed edges.
 *       b. Evaporate all pheromone entries by `0.6` (`1 - EVAP`).
 *    3. Print the optimized route (`0 -> ... -> 5`) and estimated travel time
 *       (or a no-route message if `bestPath` is empty).
 *
 * 8. Mathematical Formulas:
 *    - Desirability         : w(curr, v) = pher[curr][v] * (1.0 / travelTime[curr][v])
 *    - Pheromone Deposition : dep = Q / totalT   (Q = 50.0)
 *    - Pheromone Evaporation: pher[i][j] *= (1.0 - EVAP)   (EVAP = 0.4)
 *
 * 9. Input Format:
 *    None (6-intersection travel time matrix is predefined).
 *
 * 10. Output Format:
 *     Prints `Optimized Ambulance Route: 0 -> ... -> 5` and
 *     `Estimated Travel Time: <t> minutes`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Ambulance Emergency Route (ACO) ===
 *     Optimized Ambulance Route: 0 -> 1 -> 2 -> 3 -> 4 -> 5
 *     Estimated Travel Time: 14.00 minutes
 *
 * 13. Sample Execution Explanation:
 *     Road travel times along `0 -> 1 (4) -> 2 (2) -> 3 (3) -> 4 (2) -> 5 (3)`
 *     sum to `14.00` minutes, tying with `0 -> 2 (6) -> 3 (3) -> 4 (2) -> 5 (3)`
 *     and `0 -> 2 (6) -> 3 (3) -> 5 (5)` at the global minimum of `14.00` minutes.
 *
 * 14. Important Variables:
 *     - N (6), SRC (0), DEST (5), ANTS (12), ITERS (30), EVAP (0.4), Q (50.0).
 *     - travelTime[6][6]: Renamed from `time` to avoid `<ctime>` `std::time` clash.
 *     - pher[6][6]      : Pheromone matrix across road segments.
 *     - bestPath[], bestTime: Fastest ambulance route and travel time found.
 *
 * 15. Functions:
 *     - main(): Initializes pheromones, runs 30 ACO iterations, prints result.
 *
 * 16. Code Working:
 *     Renamed the global matrix `time` to `travelTime` so including `<ctime>`
 *     for `srand(time(nullptr))` compiles cleanly without symbol collision,
 *     and added an empty-`bestPath` guard before printing.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * K * N^2), where T = 30 iterations,
 *       K = 12 ants, and N = 6 intersections.
 *
 * 18. Space Complexity:
 *     - O(N^2) for `travelTime` and `pher` matrices.
 *
 * 19. Applications:
 *     - Emergency medical dispatch and fire-truck routing.
 *     - Dynamic traffic-aware navigation systems.
 *
 * 20. Limitations:
 *     - Only ants that reach `DEST` deposit pheromone; on very sparse graphs
 *       with many dead ends, early ants could fail without reaching `DEST`.
 *     - For static known weights, Dijkstra/A* (P01) finds the exact shortest
 *       path deterministically in one pass.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why is `sum == 0` checked inside the ant's `while` loop?
 *     A1: If an ant enters a dead end where all neighbors are already visited,
 *         `sum` is 0; breaking prevents division/sampling errors.
 *     Q2: What happens to ants that hit a dead end before reaching `DEST`?
 *     A2: Since `curr != DEST`, they do not deposit any pheromone and do not
 *         update `bestPath`.
 *     Q3: Why is `travelTime` used instead of `time` as the variable name?
 *     A3: With `using namespace std;` and `#include <ctime>`, `time` collides
 *         with the standard C library `time()` function.
 *     Q4: Why does `pher[curr][v] * (1.0 / travelTime[curr][v])` guide ants?
 *     A4: It prefers roads with shorter travel time (`1 / travelTime`) and
 *         stronger accumulated pheromone from successful earlier ants.
 *     Q5: What is the global minimum travel time from node 0 to node 5?
 *     A5: `14.00` minutes (achieved by `0->1->2->3->4->5`, `0->2->3->4->5`,
 *         and `0->2->3->5`).
 *     Q6: Why is pheromone deposited ONLY on forward edge `pher[path[i]][path[i+1]]`?
 *     A6: Because all ants travel in one direction from Hospital (0) to
 *         Emergency Site (5).
 *     Q7: How does this differ from P01 (Ambulance A*)?
 *     A7: P01 uses deterministic A* with GPS Euclidean heuristics, while P48
 *         uses stochastic swarm intelligence (ACO) without coordinates.
 *     Q8: What does `EVAP = 0.4` do each iteration?
 *     A8: Reduces every pheromone value to `60%` (`1 - 0.4`) of its previous
 *         level so suboptimal paths decay over time.
 *
 * 22. Key Takeaway:
 *     ACO discovers minimum-time emergency routes through sparse road networks
 *     by reinforcing successful `Hospital -> Emergency` paths with pheromones.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <ctime>

using namespace std;

const int N = 6, SRC = 0, DEST = 5, ANTS = 12, ITERS = 30;
const double EVAP = 0.4, Q = 50.0;

// Travel times in minutes (0 means no direct road).
vector<vector<double>> travelTime = {
    { 0, 4, 6, 0, 0, 0 },
    { 4, 0, 2, 7, 0, 0 },
    { 6, 2, 0, 3, 8, 0 },
    { 0, 7, 3, 0, 2, 5 },
    { 0, 0, 8, 2, 0, 3 },
    { 0, 0, 0, 5, 3, 0 }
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
    double bestTime = 1e9;

    for (int it = 1; it <= ITERS; it++) {
        for (int k = 0; k < ANTS; k++) {
            vector<bool> vis(N, false);
            vector<int> path(N);
            int len = 0, curr = SRC;
            path[len++] = curr;
            vis[curr] = true;
            double totalT = 0.0;

            while (curr != DEST && len < N) {
                vector<double> probs(N, 0.0);
                double sum = 0.0;
                for (int v = 0; v < N; v++) {
                    if (travelTime[curr][v] > 0.0 && !vis[v]) {
                        probs[v] = pher[curr][v] * (1.0 / travelTime[curr][v]);
                        sum += probs[v];
                    }
                }
                if (sum == 0.0) break;

                double r = (static_cast<double>(rand()) / RAND_MAX) * sum;
                double acc = 0.0;
                int nxt = -1;
                for (int v = 0; v < N; v++) {
                    if (probs[v] > 0.0) {
                        acc += probs[v];
                        if (acc >= r) {
                            nxt = v;
                            break;
                        }
                    }
                }
                if (nxt == -1) break;
                totalT += travelTime[curr][nxt];
                curr = nxt;
                path[len++] = curr;
                vis[curr] = true;
            }

            if (curr == DEST) {
                if (totalT < bestTime) {
                    bestTime = totalT;
                    bestPath.assign(path.begin(), path.begin() + len);
                }
                double dep = Q / totalT;
                for (int i = 0; i < len - 1; i++) {
                    pher[path[i]][path[i + 1]] += dep;
                }
            }
        }
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                pher[i][j] *= (1.0 - EVAP);
            }
        }
    }

    cout << "=== Ambulance Emergency Route (ACO) ===" << endl;
    if (bestPath.empty()) {
        cout << "No route found from intersection " << SRC << " to " << DEST << "." << endl;
    } else {
        cout << "Optimized Ambulance Route: ";
        for (int i = 0; i < static_cast<int>(bestPath.size()); i++) {
            cout << bestPath[i] << (i < static_cast<int>(bestPath.size()) - 1 ? " -> " : "");
        }
        printf("\nEstimated Travel Time: %.2f minutes\n", bestTime);
    }

    return 0;
}
