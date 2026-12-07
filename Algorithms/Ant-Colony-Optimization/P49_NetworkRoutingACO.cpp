/*
 * ============================================================================
 * 1. Program Title:
 *    Communication Network Routing using Ant Colony Optimization (ACO)
 *
 * 2. Problem Statement:
 *    A communication network has 10 routers (`R0..R9`) connected by links with
 *    known transmission costs (`cost[u][v]`). Find a cycle-free, minimum-cost
 *    path from source router `R0` to destination router `R9` using Ant Colony
 *    Optimization (ACO).
 *
 * 3. Objective:
 *    To implement AntNet-style Ant Colony Optimization for packet routing on a
 *    10-router topology and compare it conceptually with GA (P31) and PSO (P45).
 *
 * 4. Algorithm Explanation:
 *    In each of 35 iterations, 15 ants depart from `SRC (0)` toward `DEST (9)`,
 *    maintaining a `vis[]` array to avoid loops. At router `curr`, an ant
 *    selects an unvisited connected neighbor `v` with probability proportional
 *    to `pher[curr][v] / cost[curr][v]`. Ants reaching `DEST` deposit `50.0 /
 *    total` pheromone along their path links, and all link pheromones decay by
 *    `0.6` (`40%` evaporation) at the end of each iteration.
 *
 * 5. AI Concepts:
 *    - AntNet / ACO Routing: Distributed adaptive path discovery via link
 *      pheromone reinforcement.
 *    - Loop-Free Tabu Tracking: Preventing packet cycles using `vis[]`.
 *    - Heuristic + Pheromone Balance: Favoring cheap links (`1 / cost`) and
 *      historically successful paths (`pher`).
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Ant Colony Optimization). It is
 *    especially well-suited for network routing because real-world protocols
 *    like AntNet build routing tables incrementally using hop-by-hop link
 *    desirability.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize `pher[10][10] = 1.0`.
 *    2. For `it = 1` to `35`:
 *       a. Each of 15 ants walks from `SRC (0)` until `DEST (9)` or dead end.
 *       b. At each router, compute `probs[v] = pher[curr][v] / cost[curr][v]`
 *          for unvisited neighbors and sample `nxt` via roulette wheel.
 *       c. If `curr == DEST`, update `bestCost`/`bestPath` and deposit
 *          `50.0 / total` onto the traversed edges.
 *       d. Evaporate all pheromone values by multiplying by `0.6`.
 *    3. Print the optimized path (`R0 -> ... -> R9`) and minimum routing cost
 *       (or a no-route message if `bestPath` is empty).
 *
 * 8. Mathematical Formulas:
 *    - Desirability         : w(curr, v) = pher[curr][v] / cost[curr][v]
 *    - Pheromone Deposition : dep = 50.0 / total
 *    - Evaporation          : pher[i][j] <- 0.6 * pher[i][j]
 *
 * 9. Input Format:
 *    None (10-router cost matrix is predefined).
 *
 * 10. Output Format:
 *     Prints `Optimized Path: R0 -> ... -> R9` and `Minimum Routing Cost: <N>`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Communication Network Routing (ACO) ===
 *     Optimized Path: R0 -> R2 -> R3 -> R5 -> R6 -> R7 -> R9
 *     Minimum Routing Cost: 19
 *
 * 13. Sample Execution Explanation:
 *     Over 35 iterations of 15 ants (525 ant trips), low-cost links such as
 *     `R0-R2 (3)`, `R2-R3 (3)`, `R3-R5 (4)`, `R5-R6 (2)`, `R6-R7 (3)`, and
 *     `R7-R9 (4)` accumulate strong pheromone and yield the global minimum
 *     routing cost of `19`.
 *
 * 14. Important Variables:
 *     - N (10), SRC (0), DEST (9), ANTS (15), ITERS (35).
 *     - cost[10][10], pher[10][10]: Link costs and pheromone matrix.
 *     - bestPath[], bestCost      : Cheapest path from R0 to R9 found.
 *
 * 15. Functions:
 *     - main(): Initializes pheromones, runs 35 ACO iterations, prints result.
 *
 * 16. Code Working:
 *     Added `srand(time(nullptr))` and a guard for `bestPath.empty()` before
 *     printing. Dead ends (`sum == 0`) break cleanly without depositing
 *     pheromone.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * K * N^2), where T = 35 iterations,
 *       K = 15 ants, and N = 10 routers.
 *
 * 18. Space Complexity:
 *     - O(N^2) for the `cost` and `pher` matrices.
 *
 * 19. Applications:
 *     - AntNet adaptive routing in packet-switched and MANET networks.
 *     - SDN multipath load balancing and optical network routing.
 *
 * 20. Limitations:
 *     - Doesn't model link bandwidth congestion or dynamic packet queuing delay.
 *     - Only ants reaching `DEST` reinforce edges.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why is `pher[curr][v] / cost[curr][v]` used as the transition weight?
 *     A1: Dividing by `cost[curr][v]` gives higher probability to cheaper links
 *         while multiplying by `pher[curr][v]` reinforces proven good routes.
 *     Q2: How does this differ from P45 (Network Routing PSO)?
 *     A2: P45 uses continuous priority vectors decoded greedily, whereas P49
 *         builds paths probabilistically link-by-link using pheromones.
 *     Q3: Why is `vis[]` needed in ACO routing?
 *     A3: To guarantee simple cycle-free paths from R0 to R9.
 *     Q4: What is the global minimum routing cost in this 10-router graph?
 *     A4: 19 (e.g., `R0 -> R2 -> R3 -> R5 -> R6 -> R7 -> R9` or via `R8`).
 *     Q5: What happens when `pher[i][j] *= 0.6` executes every iteration?
 *     A5: 40% of old pheromone evaporates, preventing early suboptimal trails
 *         from dominating permanently.
 *     Q6: Why is `dep = 50.0 / total` inversely proportional to `total`?
 *     A6: Lower-cost routes deposit more pheromone per edge, steering future
 *         ants toward cheaper paths.
 *     Q7: What happens if a graph has no path from SRC to DEST?
 *     A7: No ant reaches `DEST`, `bestPath` stays empty, and the guard prints
 *         a "No valid route found" message.
 *     Q8: Name a famous real-world ACO routing algorithm for IP networks.
 *     A8: AntNet (by Di Caro and Dorigo), which inspired adaptive ant-based
 *         routing tables.
 *
 * 22. Key Takeaway:
 *     ACO finds low-cost communication routes naturally by combining per-link
 *     cost visibility with pheromone reinforcement along successful paths.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>

using namespace std;

const int N = 10, SRC = 0, DEST = 9, ANTS = 15, ITERS = 35;

vector<vector<int>> cost = {
    { 0, 4, 3, 0, 0, 0, 0, 0, 0, 0 },
    { 4, 0, 2, 5, 0, 0, 0, 0, 0, 0 },
    { 3, 2, 0, 3, 6, 0, 0, 0, 0, 0 },
    { 0, 5, 3, 0, 2, 4, 0, 0, 0, 0 },
    { 0, 0, 6, 2, 0, 3, 5, 0, 0, 0 },
    { 0, 0, 0, 4, 3, 0, 2, 6, 0, 0 },
    { 0, 0, 0, 0, 5, 2, 0, 3, 4, 0 },
    { 0, 0, 0, 0, 0, 6, 3, 0, 2, 4 },
    { 0, 0, 0, 0, 0, 0, 4, 2, 0, 3 },
    { 0, 0, 0, 0, 0, 0, 0, 4, 3, 0 }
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
    int bestCost = 999999;

    for (int it = 1; it <= ITERS; it++) {
        for (int k = 0; k < ANTS; k++) {
            vector<bool> vis(N, false);
            vector<int> path(N);
            int len = 0, curr = SRC, total = 0;
            path[len++] = curr;
            vis[curr] = true;

            while (curr != DEST && len < N) {
                vector<double> probs(N, 0.0);
                double sum = 0.0;
                for (int v = 0; v < N; v++) {
                    if (cost[curr][v] > 0 && !vis[v]) {
                        probs[v] = pher[curr][v] / cost[curr][v];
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
                total += cost[curr][nxt];
                curr = nxt;
                path[len++] = curr;
                vis[curr] = true;
            }

            if (curr == DEST) {
                if (total < bestCost) {
                    bestCost = total;
                    bestPath.assign(path.begin(), path.begin() + len);
                }
                double dep = 50.0 / total;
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

    cout << "=== Communication Network Routing (ACO) ===" << endl;
    if (bestPath.empty()) {
        cout << "No valid route found from R" << SRC << " to R" << DEST << "." << endl;
    } else {
        cout << "Optimized Path: ";
        for (int i = 0; i < static_cast<int>(bestPath.size()); i++) {
            cout << "R" << bestPath[i] << (i < static_cast<int>(bestPath.size()) - 1 ? " -> " : "");
        }
        cout << "\nMinimum Routing Cost: " << bestCost << endl;
    }

    return 0;
}
