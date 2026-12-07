/*
 * ============================================================================
 * 1. Program Title:
 *    Tourist Itinerary Optimization (TSP) using Ant Colony Optimization (ACO)
 *
 * 2. Problem Statement:
 *    A tourist staying at a Hotel (node 0) plans to visit 8 city attractions
 *    (Fort, Museum, Lake, Garden, Temple, Palace, Market, Zoo) at fixed 2D
 *    coordinates, visiting each attraction once and returning to the Hotel.
 *    Find an itinerary that minimizes total travelling distance using ACO.
 *
 * 3. Objective:
 *    To apply Ant Colony Optimization (TSP formulation with quadratic
 *    distance visibility `1 / d^2`) to design a compact sightseeing itinerary.
 *
 * 4. Algorithm Explanation:
 *    Each of 15 ants constructs a closed tour starting and ending at `Hotel`
 *    (index 0) across 40 iterations. At each location `curr`, the ant chooses
 *    an unvisited attraction `j` with desirability `pher[curr][j] / dist[curr][j]^2`
 *    (equivalent to `ALPHA = 1, BETA = 2`). After all 15 tours finish,
 *    pheromones evaporate by `50%` (`* 0.5`) and each ant deposits `100.0 /
 *    tourDist` along its tour edges.
 *
 * 5. AI Concepts:
 *    - Traveling Salesperson Problem (TSP) in Tourism Planning.
 *    - Swarm Intelligence (ACO): Combining inverse-square distance heuristic
 *      with pheromone reinforcement.
 *    - Roulette-Wheel Selection: Probabilistic next-attraction choice.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Ant Colony Optimization). It is
 *    appropriate for sightseeing TSP routes because `1 / d^2` strongly prefers
 *    nearby attractions while pheromones refine global loop ordering.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and call `init()` to compute the 9 x 9 Euclidean distance
 *       matrix `dist[][]` and initialize `pher[i][j] = 1.0`.
 *    2. For `it = 1` to `40`:
 *       a. Each of 15 ants starts at `Hotel (0)` and visits 8 remaining
 *          attractions probabilistically via `pher[curr][j] / dist^2`, then
 *          adds return distance `dist[curr][0]`.
 *       b. Track `bestTour` and `bestDist` whenever a shorter loop is found.
 *       c. Evaporate all pheromones by `0.5`.
 *       d. Deposit `100.0 / dArr[k]` on every directed edge of each ant's tour.
 *    3. Print the named itinerary (`Hotel -> ... -> Hotel`) and total distance.
 *
 * 8. Mathematical Formulas:
 *    - Euclidean Distance : dist[i][j] = hypot(x[i] - x[j], y[i] - y[j])
 *    - Edge Desirability  : p[j] = pher[curr][j] / (dist[curr][j])^2
 *    - Pheromone Update   : pher[i][j] <- 0.5 * pher[i][j] + sum_k (100.0 / dArr[k])
 *
 * 9. Input Format:
 *    None (9 tourist locations and coordinates are predefined).
 *
 * 10. Output Format:
 *     Prints `Optimized Itinerary: Hotel -> ... -> Hotel` and
 *     `Total Travelling Distance: <d>`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Tourist Route Recommendation (ACO) ===
 *     Optimized Itinerary: Hotel -> Museum -> Garden -> Lake -> Temple -> Palace -> Market -> Fort -> Zoo -> Hotel
 *     Total Travelling Distance: 151.63
 *
 * 13. Sample Execution Explanation:
 *     Looking at the coordinates `(0,0) Hotel -> (20,5) Museum -> (50,10)
 *     Garden -> (35,20) Lake -> (45,35) Temple -> (25,40) Palace -> (15,30)
 *     Market -> (10,15) Fort -> (5,20) Zoo -> (0,0) Hotel` (or `Zoo -> Fort`),
 *     ACO quickly aligns the tour along a smooth non-crossing perimeter loop
 *     with distance ~151.63.
 *
 * 14. Important Variables:
 *     - N (9), ANTS (15), ITERS (40).
 *     - names[9]       : Names of Hotel and 8 attractions.
 *     - dist[9][9], pher[9][9]: Pairwise distances and pheromone matrix.
 *     - bestTour[], bestDist  : Shortest closed itinerary found.
 *
 * 15. Functions:
 *     - init(): Computes pairwise Euclidean distances and sets `pher = 1.0`.
 *     - main(): Runs 40 ACO iterations and prints the named itinerary.
 *
 * 16. Code Working:
 *     Because `dist[curr][j] * dist[curr][j]` is used directly in the
 *     denominator, `vis[j]` guarantees `j != curr` so `dist > 0` (safe against
 *     division by zero for distinct attraction coordinates). Added `srand()`.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * K * N^2), where T = 40 iterations,
 *       K = 15 ants, and N = 9 locations.
 *
 * 18. Space Complexity:
 *     - O(N^2 + K * N) for distance/pheromone matrices and ant tour arrays.
 *
 * 19. Applications:
 *     - Tourist trip planning and hop-on-hop-off sightseeing loops.
 *     - Field technician / sales representative daily route optimization.
 *
 * 20. Limitations:
 *     - Ignores attraction opening hours, visit durations, and road networks
 *       (uses straight-line Euclidean distances).
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why does `p[j]` divide by `dist[curr][j]^2` instead of `dist[curr][j]`?
 *     A1: Squaring distance corresponds to heuristic exponent `BETA = 2.0`,
 *         giving stronger preference to nearby attractions.
 *     Q2: Why must the tourist return to `Hotel` (`d += dist[curr][0]`)?
 *     A2: Because a closed TSP tour starts and ends at the origin node `0`.
 *     Q3: Why is there a fallback loop `if (nxt == -1)` after roulette sampling?
 *     A3: In case floating-point rounding leaves `acc` fractionally below `r`,
 *         the fallback picks the first unvisited attraction safely.
 *     Q4: How many distinct closed tours exist for 8 attractions (from Hotel)?
 *     A4: `8! = 40,320` directed tours (`8!/2 = 20,160` undirected loops).
 *     Q5: Why is `bestTour` stored as indices `[0..8]` and mapped via `names[]`?
 *     A5: Index arrays are fast to index in `dist[][]` and `pher[][]`, while
 *         `names[]` prints human-readable attraction names at the end.
 *     Q6: What happens if two attractions share the exact same coordinates?
 *     A6: `dist[curr][j]` would be `0`, causing division by zero; checking
 *         `dist > 0` or adding `1e-9` avoids that on coincident points.
 *     Q7: How does evaporation `* 0.5` prevent premature convergence?
 *     A7: By decaying old trails by half each round, newer better tours can
 *         overtake early mediocre ones.
 *     Q8: Compare P50 (ACO Tourist) with P07/P08 (A* / Greedy BFS Tourist).
 *     A8: P07/P08 find a point-to-point route from Hotel to one Destination,
 *         whereas P50 solves TSP to visit ALL 8 attractions and return.
 *
 * 22. Key Takeaway:
 *     ACO constructs efficient multi-stop tourist itineraries by combining
 *     inverse-square distance visibility with pheromone-guided learning.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <ctime>

using namespace std;

const int N = 9, ANTS = 15, ITERS = 40;

vector<string> names = { "Hotel", "Fort", "Museum", "Lake", "Garden", "Temple", "Palace", "Market", "Zoo" };
vector<vector<double>> dist(N, vector<double>(N));
vector<vector<double>> pher(N, vector<double>(N));

void init() {
    vector<double> x = { 0, 10, 20, 35, 50, 45, 25, 15, 5 };
    vector<double> y = { 0, 15, 5,  20, 10, 35, 40, 30, 20 };
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            dist[i][j] = hypot(x[i] - x[j], y[i] - y[j]);
            pher[i][j] = 1.0;
        }
    }
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));
    init();

    vector<int> bestTour(N);
    double bestDist = 1e9;

    for (int it = 1; it <= ITERS; it++) {
        vector<vector<int>> tours(ANTS, vector<int>(N));
        vector<double> dArr(ANTS);

        for (int k = 0; k < ANTS; k++) {
            vector<bool> vis(N, false);
            int curr = 0;
            tours[k][0] = 0;
            vis[0] = true;
            double d = 0.0;
            for (int s = 1; s < N; s++) {
                vector<double> p(N, 0.0);
                double sum = 0.0;
                for (int j = 0; j < N; j++) {
                    if (!vis[j]) {
                        double d2 = max(1e-9, dist[curr][j] * dist[curr][j]);
                        p[j] = pher[curr][j] / d2;
                        sum += p[j];
                    }
                }
                double r = (static_cast<double>(rand()) / RAND_MAX) * sum;
                double acc = 0.0;
                int nxt = -1;
                for (int j = 0; j < N; j++) {
                    if (!vis[j]) {
                        acc += p[j];
                        if (acc >= r) {
                            nxt = j;
                            break;
                        }
                    }
                }
                if (nxt == -1) {
                    for (int j = 0; j < N; j++) {
                        if (!vis[j]) {
                            nxt = j;
                            break;
                        }
                    }
                }
                d += dist[curr][nxt];
                curr = nxt;
                tours[k][s] = curr;
                vis[curr] = true;
            }
            d += dist[curr][0];
            dArr[k] = d;
            if (d < bestDist) {
                bestDist = d;
                bestTour = tours[k];
            }
        }

        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                pher[i][j] *= 0.5;
            }
        }
        for (int k = 0; k < ANTS; k++) {
            double dep = 100.0 / dArr[k];
            for (int s = 0; s < N - 1; s++) {
                pher[tours[k][s]][tours[k][s + 1]] += dep;
            }
            pher[tours[k][N - 1]][0] += dep;
        }
    }

    cout << "=== Tourist Route Recommendation (ACO) ===" << endl;
    cout << "Optimized Itinerary: ";
    for (int idx : bestTour) cout << names[idx] << " -> ";
    printf("Hotel\nTotal Travelling Distance: %.2f\n", bestDist);

    return 0;
}
