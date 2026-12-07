/*
 * ============================================================================
 * 1. Program Title:
 *    Computer Network Routing Optimization using PSO (Priority-Based Decoding)
 *
 * 2. Problem Statement:
 *    A computer network has 10 routers (`R0..R9`) connected by weighted links
 *    (`cost[u][v]`). Find a cycle-free, minimum-cost route from source router
 *    `R0` to destination router `R9` using Particle Swarm Optimization (PSO).
 *
 * 3. Objective:
 *    To apply Priority-Based Indirect Encoding in PSO so continuous particle
 *    vectors decode safely into valid, cycle-free graph routing paths.
 *
 * 4. Algorithm Explanation:
 *    Graph paths have variable lengths and must follow existing links, so
 *    each particle stores a 10D continuous priority vector `priority[0..9]`
 *    (one priority score per router). `decodePath()` walks greedily from
 *    `SRC (0)` toward `DEST (9)`, always picking the unvisited neighbor with
 *    highest `priority[v]` (`cost[curr][v] > 0 && !vis[v]`), returning cost
 *    `999999` if a dead end occurs before `DEST`. Over 50 iterations of 25
 *    particles, PSO evolves router priorities toward the minimum-cost path.
 *
 * 5. AI Concepts:
 *    - Priority-Based Indirect Representation: Encoding a graph path as a
 *      fixed-length real vector of node priorities.
 *    - Swarm Intelligence (PSO): Searching continuous priority space instead
 *      of discrete variable-length paths.
 *    - Penalty for Infeasible Dead Ends: Assigning `999999` when greedy
 *      priority decoding fails to reach `DEST`.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Priority-Decoded Continuous PSO).
 *    It is appropriate because indirect priority encoding lets continuous PSO
 *    explore valid variable-length paths cleanly without broken links.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and define the 10 x 10 router link-cost matrix `cost[][]`.
 *    2. Initialize 25 particles with random priorities in `[0.0, 10.0]` and
 *       velocities in `[-0.5, +0.5]`.
 *    3. Decode each particle via `decodePath()` to set `pBest` and `gBest`.
 *    4. For `it = 1` to `50`:
 *       a. Update velocity and priority position (`pos += vel`) per router.
 *       b. Decode `pos[i]` via `decodePath()`, obtaining path and `tmpCost`.
 *       c. Update `pBest[i]` and `gBest` if `tmpCost < best`.
 *    5. Decode `gBest` and print the optimal path (`R0 -> ... -> R9`) and cost
 *       (or a no-route message if `gBestVal >= 999999`).
 *
 * 8. Mathematical Formulas:
 *    - Greedy Next-Hop Selection at router `curr`:
 *        next = argmax_{v : cost[curr][v] > 0, !vis[v]} priority[v]
 *    - Path Cost:
 *        Cost(P) = sum_{i=0}^{|P|-2} cost[P[i]][P[i+1]]   (or 999999 if incomplete)
 *    - PSO Velocity Update:
 *        v = 0.7*v + 1.5*r1*(pBest - pos) + 1.5*r2*(gBest - pos)
 *
 * 9. Input Format:
 *    None (10-router topology and link costs are predefined).
 *
 * 10. Output Format:
 *     Prints `Optimal Path: R0 -> ... -> R9` and `Minimum Routing Cost: <N>`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Network Routing Optimization (PSO) ===
 *     Optimal Path: R0 -> R2 -> R3 -> R5 -> R6 -> R7 -> R9
 *     Minimum Routing Cost: 19
 *
 * 13. Sample Execution Explanation:
 *     As particles raise priorities on routers along low-cost corridors
 *     (such as `R2 -> R3 -> R5 -> R6 -> R7 -> R9` or `R6 -> R8 -> R9`),
 *     `decodePath()` consistently selects the shortest path of cost `19`.
 *
 * 14. Important Variables:
 *     - ROUTERS (10), SRC (0), DEST (9), SWARM (25), ITERS (50).
 *     - cost[10][10]      : Adjacency matrix of router link costs.
 *     - pos[][], vel[][]  : Continuous router priority vectors & velocities.
 *     - pBest[][], gBest[]: Best individual and global priority vectors.
 *     - gBestVal          : Minimum path cost discovered.
 *
 * 15. Functions:
 *     - decodePath(priority, outCost): Walks from `SRC` choosing highest-
 *       priority unvisited neighbor; sets `outCost` and returns path vector.
 *     - main(): Runs 50 PSO iterations and prints the decoded optimal route.
 *
 * 16. Code Working:
 *     Fixed an earlier bug where a dead-end in `decodePath()` returned an
 *     unresized 10-element `path` full of trailing `0`s (`R0`); now `path`
 *     pushes nodes dynamically so it always has exact length `len`, and `main()`
 *     guards against `gBestVal >= 999999`.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * S * V^2), where T = 50 iterations,
 *       S = 25 particles, and V = 10 routers (since `decodePath` scans up to
 *       V neighbors across up to V hops).
 *
 * 18. Space Complexity:
 *     - O(S * V + V^2) for swarm priority matrices and the V x V cost matrix.
 *
 * 19. Applications:
 *     - Priority-based packet routing and SDN traffic engineering.
 *     - Solving variable-length shortest-path / TSP problems with continuous
 *       metaheuristics (PSO, Differential Evolution).
 *
 * 20. Limitations:
 *     - Greedy priority decoding can hit dead ends in graphs with narrow traps
 *       (receiving penalty `999999`).
 *     - Multiple priority vectors decode to the exact same path (redundancy).
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is Priority-Based Encoding in PSO routing?
 *     A1: Instead of storing a discrete list of router IDs, a particle stores
 *         a continuous priority weight for each router, and a decoder builds a
 *         valid path by always moving to the highest-priority neighbor.
 *     Q2: Why can't standard PSO directly operate on router sequences?
 *     A2: Velocity addition `pos + vel` on router IDs is meaningless and breaks
 *         link connectivity (`cost[u][v] == 0`) or creates cycles.
 *     Q3: How does `decodePath()` prevent infinite loops?
 *     A3: Using `vis[ROUTERS]` so no router is visited more than once.
 *     Q4: What happens when `decodePath()` hits a dead end before `DEST`?
 *     A4: `bestNext == -1`, so `outCost` is set to `999999` (heavy penalty).
 *     Q5: What is the minimum routing cost in this 10-router network?
 *     A5: 19 (e.g., `R0 -> R2 -> R3 -> R5 -> R6 -> R7 -> R9`).
 *     Q6: Why didn't we clamp `pos[i][r]` here?
 *     A6: Only relative order (`priority[v] > bestPrio`) matters, so unbounded
 *         priorities still decode cleanly; however, clamping or normalization
 *         can prevent unbounded drift for very long runs.
 *     Q7: Compare P31 (GA), P45 (PSO), and P49 (ACO) for Network Routing.
 *     A7: P31 samples valid walks + tournament, P45 decodes continuous PSO
 *         priorities, and P49 builds paths edge-by-edge using pheromones.
 *     Q8: What was fixed in `decodePath()` during our audit?
 *     A8: Using dynamic `path.push_back()` so partial dead-end paths don't
 *         contain trailing uninitialized `0` entries.
 *
 * 22. Key Takeaway:
 *     Priority-based indirect encoding bridges continuous PSO velocity updates
 *     and discrete graph routing while preserving link connectivity.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>

using namespace std;

const int ROUTERS = 10, SRC = 0, DEST = 9, SWARM = 25, ITERS = 50;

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

vector<int> decodePath(const vector<double>& priority, int& outCost) {
    vector<bool> vis(ROUTERS, false);
    vector<int> path;
    int curr = SRC, total = 0;
    path.push_back(curr);
    vis[curr] = true;

    while (curr != DEST && static_cast<int>(path.size()) < ROUTERS) {
        int bestNext = -1;
        double bestPrio = -1e18;
        for (int v = 0; v < ROUTERS; v++) {
            if (cost[curr][v] > 0 && !vis[v] && priority[v] > bestPrio) {
                bestPrio = priority[v];
                bestNext = v;
            }
        }
        if (bestNext == -1) {
            outCost = 999999;
            return path;
        }
        total += cost[curr][bestNext];
        curr = bestNext;
        path.push_back(curr);
        vis[curr] = true;
    }
    outCost = (curr == DEST) ? total : 999999;
    return path;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<double>> pos(SWARM, vector<double>(ROUTERS));
    vector<vector<double>> vel(SWARM, vector<double>(ROUTERS));
    vector<vector<double>> pBest(SWARM, vector<double>(ROUTERS));
    vector<int> pBestVal(SWARM);
    vector<double> gBest(ROUTERS);
    int gBestVal = 999999;
    int tmpCost = 0;

    for (int i = 0; i < SWARM; i++) {
        for (int r = 0; r < ROUTERS; r++) {
            pos[i][r] = (static_cast<double>(rand()) / RAND_MAX) * 10.0;
            vel[i][r] = ((static_cast<double>(rand()) / RAND_MAX) - 0.5);
            pBest[i][r] = pos[i][r];
        }
        decodePath(pos[i], tmpCost);
        pBestVal[i] = tmpCost;
        if (pBestVal[i] < gBestVal) {
            gBestVal = pBestVal[i];
            gBest = pBest[i];
        }
    }

    for (int it = 1; it <= ITERS; it++) {
        for (int i = 0; i < SWARM; i++) {
            for (int r = 0; r < ROUTERS; r++) {
                double r1 = static_cast<double>(rand()) / RAND_MAX;
                double r2 = static_cast<double>(rand()) / RAND_MAX;
                vel[i][r] = 0.7 * vel[i][r]
                          + 1.5 * r1 * (pBest[i][r] - pos[i][r])
                          + 1.5 * r2 * (gBest[r] - pos[i][r]);
                pos[i][r] += vel[i][r];
            }
            decodePath(pos[i], tmpCost);
            if (tmpCost < pBestVal[i]) {
                pBestVal[i] = tmpCost;
                pBest[i] = pos[i];
            }
            if (tmpCost < gBestVal) {
                gBestVal = tmpCost;
                gBest = pos[i];
            }
        }
    }

    cout << "=== Network Routing Optimization (PSO) ===" << endl;
    if (gBestVal >= 999999) {
        cout << "No valid route found from R" << SRC << " to R" << DEST << "." << endl;
    } else {
        vector<int> bestPath = decodePath(gBest, tmpCost);
        cout << "Optimal Path: ";
        for (int i = 0; i < static_cast<int>(bestPath.size()); i++) {
            cout << "R" << bestPath[i] << (i < static_cast<int>(bestPath.size()) - 1 ? " -> " : "");
        }
        cout << "\nMinimum Routing Cost: " << gBestVal << endl;
    }

    return 0;
}
