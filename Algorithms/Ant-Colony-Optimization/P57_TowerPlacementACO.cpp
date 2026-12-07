/*
 * ============================================================================
 * 1. Program Title:
 *    Telecom Tower Placement Optimization using Ant Colony Optimization (ACO)
 *
 * 2. Problem Statement:
 *    A city is divided into 8 coverage zones (`0..7`), and there are 6
 *    candidate telecom tower sites (`T1..T6`) with installation costs
 *    `{30, 40, 25, 35, 20, 45}` and known zone-coverage footprints (`covers[][]`).
 *    Select a subset of candidate towers to maximize city coverage percentage
 *    at minimum installation cost using Ant Colony Optimization (ACO).
 *
 * 3. Objective:
 *    To formulate the Set Cover / Maximum Coverage with Cost trade-off as a
 *    binary ACO optimization problem and find a high-coverage, low-cost tower
 *    configuration.
 *
 * 4. Algorithm Explanation:
 *    Each candidate tower `t` (`0..5`) holds a pheromone value `pher[t]`
 *    (initialized to `1.0`). Across 35 iterations, 15 ants build binary
 *    selection masks `sols[k][0..5]` by selecting each tower with probability
 *    `pher[t] / (pher[t] + 1.0)`. `fitness()` computes `coverage% * 2.0 -
 *    cost * 0.5`. After 30% evaporation (`* 0.7`), ants with positive fitness
 *    deposit `fits[k] / 50.0` onto their chosen towers.
 *
 * 5. AI Concepts:
 *    - Swarm Intelligence (ACO): Binary facility-selection via pheromone
 *      probabilities.
 *    - Set Cover / Weighted Coverage Optimization: Balancing 100% spatial
 *      coverage (`outCov * 2.0`) against capital expenditure (`cost * 0.5`).
 *    - Multi-Objective Scalarization: Combining coverage and cost into one score.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Subset ACO). It is appropriate
 *    for combinatorial facility-location / set-cover problems (`2^N` subsets)
 *    balancing coverage rewards against installation costs.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize `pher[0..5] = 1.0`.
 *    2. For `it = 1` to `35`:
 *       a. Each of 15 ants selects each tower `t` with probability `pher[t] /
 *          (pher[t] + 1.0)`.
 *       b. Evaluate `fitness()` returning `coverage% * 2.0 - cost * 0.5`, and
 *          update `best`, `bestFit`, `bestCov`, `bestCost`.
 *       c. Evaporate all `pher[t] *= 0.7`.
 *       d. If `fits[k] > 0`, add `fits[k] / 50.0` to `pher[t]` for chosen towers.
 *    3. Print selected towers (`T1..T6`), `Coverage (%)`, and `Total Cost`.
 *
 * 8. Mathematical Formulas:
 *    - Selection Probability : prob(t) = pher[t] / (pher[t] + 1.0)
 *    - City Coverage (%)   : outCov = (coveredZones / 8.0) * 100.0
 *    - Fitness Function    : Fitness = 2.0 * outCov - 0.5 * cost
 *    - Pheromone Update    : pher[t] <- 0.7 * pher[t] + sum_{k : sols[k][t], fits[k]>0} (fits[k] / 50.0)
 *
 * 9. Input Format:
 *    None (6 candidate tower costs and 6x8 coverage matrix are predefined).
 *
 * 10. Output Format:
 *     Prints `Selected Towers: T...` (`T1..T6`), `Coverage: <pct>%`, and
 *     `Total Cost: <cost>`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Telecom Tower Placement (ACO) ===
 *     Selected Towers: T2 T4 T5 
 *     Coverage: 100.0% | Total Cost: 95
 *
 * 13. Sample Execution Explanation:
 *     Selecting `{T2 (40), T4 (35), T5 (20)}` covers `{1,2,3} U {4,5,6} U
 *     {0,6,7}`, reaching all 8 zones (`100.0%`) at cost `95` (fitness
 *     `2*100 - 0.5*95 = 152.5`), though stochastic runs may occasionally
 *     converge to near-optimal subsets like `{T3, T5, T6}` (`87.5%`, cost `90`).
 *
 * 14. Important Variables:
 *     - TOWERS (6), ZONES (8), ANTS (15), ITERS (35).
 *     - towerCost[6] : Installation cost of each candidate tower.
 *     - covers[6][8] : Boolean coverage matrix (tower -> zones).
 *     - pher[6]      : Pheromone strength per candidate tower.
 *     - best[], bestCov, bestCost, bestFit: Best tower subset found.
 *
 * 15. Functions:
 *     - fitness(chosen, outCov, outCost): Computes coverage% and cost, returns
 *       `2.0 * outCov - 0.5 * cost`.
 *     - main(): Runs 35 ACO iterations and prints optimal tower placement.
 *
 * 16. Code Working:
 *     Fixed the earlier output bug `(t << 1)` to `(t + 1)` so towers display
 *     as `T1..T6` instead of `T0, T2, T4...`. Added `srand(time(nullptr))`.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * K * N * Z), where T = 35 iterations,
 *       K = 15 ants, N = 6 towers, and Z = 8 zones.
 *
 * 18. Space Complexity:
 *     - O(K * N + N * Z) for ant solutions and the tower-zone coverage matrix.
 *
 * 19. Applications:
 *     - 4G/5G cellular base-station and Wi-Fi access-point placement.
 *     - Fire-watch tower and CCTV surveillance optimization.
 *     - Emergency siren and sensor network set-cover design.
 *
 * 20. Limitations:
 *     - Binary independent sampling (`pher[t] / (pher[t] + 1)`) assumes no
 *       pairwise synergy visibility, and `2^6 = 64` subsets could also be
 *       checked exactly for small N (ACO scales when N is 100+).
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is the Set Cover Problem in telecom tower placement?
 *     A1: Selecting a minimum-cost subset of candidate towers whose combined
 *         footprints cover all target city zones.
 *     Q2: How does `fitness()` balance coverage vs. cost?
 *     A2: Coverage percentage is rewarded by `+2.0` per percent, while cost
 *         is penalized by `-0.5` per unit (`2.0 * cov - 0.5 * cost`).
 *     Q3: Which 3 towers achieve 100% coverage at minimum cost (95)?
 *     A3: `T2` (cost 40, zones 1,2,3), `T4` (cost 35, zones 4,5,6), and `T5`
 *         (cost 20, zones 0,6,7) cover all 8 zones for total cost `95`.
 *     Q4: Why does `if (fits[k] > 0)` guard pheromone deposition?
 *     A4: If an ant picks zero towers or very expensive low-coverage combinations
 *         giving negative fitness, it should not add negative pheromone.
 *     Q5: Why is `prob = pher[t] / (pher[t] + 1.0)` used?
 *     A5: It converts unbounded positive pheromone `pher[t]` into a valid
 *         selection probability in `[0, 1)`.
 *     Q6: What was fixed in the output print statement?
 *     A6: `(t << 1)` (left shift multiplying by 2) was corrected to `(t + 1)`
 *         so tower numbers print accurately as `T1..T6`.
 *     Q7: How does evaporation `pher[t] *= 0.7` prevent bad towers from staying active?
 *     A7: Towers rarely appearing in top-fitness subsets decay by 30% each
 *         iteration toward 0 probability.
 *     Q8: What happens if two zones are unreachable by any candidate tower?
 *     A8: Maximum achievable coverage caps at `75%` and ACO optimizes cost on
 *         the remaining coverable zones.
 *
 * 22. Key Takeaway:
 *     ACO solves set-cover tower placement by reinforcing candidate sites that
 *     jointly maximize city zone coverage while minimizing installation cost.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <ctime>

using namespace std;

const int TOWERS = 6, ZONES = 8, ANTS = 15, ITERS = 35;

vector<int> towerCost = { 30, 40, 25, 35, 20, 45 };
vector<vector<bool>> covers = {
    { true,  true,  false, false, false, false, false, false }, // T1
    { false, true,  true,  true,  false, false, false, false }, // T2
    { false, false, false, true,  true,  false, false, false }, // T3
    { false, false, false, false, true,  true,  true,  false }, // T4
    { true,  false, false, false, false, false, true,  true  }, // T5
    { false, false, true,  false, false, true,  false, true  }  // T6
};

double fitness(const vector<bool>& chosen, double& outCov, int& outCost) {
    vector<bool> zCov(ZONES, false);
    int cost = 0;
    for (int t = 0; t < TOWERS; t++) {
        if (chosen[t]) {
            cost += towerCost[t];
            for (int z = 0; z < ZONES; z++) {
                if (covers[t][z]) zCov[z] = true;
            }
        }
    }
    int cnt = 0;
    for (bool b : zCov) {
        if (b) cnt++;
    }
    outCov = (cnt * 100.0) / ZONES;
    outCost = cost;
    return outCov * 2.0 - cost * 0.5;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<double> pher(TOWERS, 1.0);
    vector<bool> best(TOWERS, false);
    double bestFit = -1e9, bestCov = 0.0;
    int bestCost = 0;
    double tmpCov = 0.0;
    int tmpCost = 0;

    for (int it = 1; it <= ITERS; it++) {
        vector<vector<bool>> sols(ANTS, vector<bool>(TOWERS));
        vector<double> fits(ANTS);
        for (int k = 0; k < ANTS; k++) {
            for (int t = 0; t < TOWERS; t++) {
                sols[k][t] = (static_cast<double>(rand()) / RAND_MAX) < (pher[t] / (pher[t] + 1.0));
            }
            fits[k] = fitness(sols[k], tmpCov, tmpCost);
            if (fits[k] > bestFit) {
                bestFit = fits[k];
                best = sols[k];
                bestCov = tmpCov;
                bestCost = tmpCost;
            }
        }
        for (int t = 0; t < TOWERS; t++) {
            pher[t] *= 0.7;
        }
        for (int k = 0; k < ANTS; k++) {
            if (fits[k] > 0.0) {
                for (int t = 0; t < TOWERS; t++) {
                    if (sols[k][t]) pher[t] += fits[k] / 50.0;
                }
            }
        }
    }

    cout << "=== Telecom Tower Placement (ACO) ===" << endl;
    cout << "Selected Towers: ";
    for (int t = 0; t < TOWERS; t++) {
        if (best[t]) cout << "T" << (t + 1) << " ";
    }
    printf("\nCoverage: %.1f%% | Total Cost: %d\n", bestCov, bestCost);

    return 0;
}
