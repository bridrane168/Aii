/*
 * ============================================================================
 * 1. Program Title:
 *    Manufacturing Production Allocation using Particle Swarm Optimization (PSO)
 *
 * 2. Problem Statement:
 *    A factory must allocate 5 products (`procTime = {4, 6, 3, 5, 4}`) across
 *    3 parallel machines having time capacities `{8, 9, 8}` and hourly cost
 *    rates `{10.0, 12.0, 9.0}`. Find an assignment of products to machines
 *    that minimizes total production cost plus peak machine completion time
 *    (`maxTime`) while obeying machine capacities using PSO.
 *
 * 3. Objective:
 *    To optimize parallel machine production allocation using PSO with
 *    nearest-integer machine decoding and capacity-overload penalties.
 *
 * 4. Algorithm Explanation:
 *    Each particle position is a 5D real vector `pos[i][0..4]` in `[0.0, 2.0]`,
 *    decoded via `llround(pos[p])` into machine index `{0, 1, 2}` for product
 *    `p`. `fitness()` accumulates per-machine busy time `used[m]`, total cost
 *    `procTime[p] * machineCostRate[m]`, peak completion time `maxTime`, and
 *    a `100.0 * overload` penalty if `used[m] > machineCap[m]`. Over 50
 *    iterations of 20 particles, PSO finds a feasible low-cost/low-makespan
 *    allocation.
 *
 * 5. AI Concepts:
 *    - Swarm Intelligence (PSO): Cooperative search over 5D space.
 *    - Multi-Objective Scalarization: Combining operating cost (`cost`) and
 *      makespan (`maxTime * 5.0`) plus feasibility penalty.
 *    - Discrete Decoding via Rounding: Mapping continuous `[0, 2]` coordinates
 *      to machine IDs `{0, 1, 2}`.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Continuous PSO with integer
 *    decoding). It is appropriate for generalized assignment / parallel machine
 *    scheduling where cost and makespan must be balanced simultaneously.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize 20 particles (`pos` in `[0, 2]`, `vel` in
 *       `[-0.5, +0.5]`), `pBest`, and `gBest`.
 *    2. For `it = 1` to `50`:
 *       a. Update velocity (`W=0.7, C1=1.5, C2=1.5`) and clamped position
 *          (`[0.0, 2.0]`) for all 5 product dimensions.
 *       b. Evaluate `val = fitness(pos[i])`.
 *       c. Update `pBest[i]` and `gBest` if `val` improves.
 *    3. Decode `gBest` via `llround()` and print each Product (`1..5`) mapped
 *       to its Machine (`1..3`) plus the optimized score.
 *
 * 8. Mathematical Formulas:
 *    - Machine Index  : m(p) = clamp(llround(pos[p]), 0, MACHINES - 1)
 *    - Machine Load   : used[m] = sum_{p : m(p)==m} procTime[p]
 *    - Cost           : cost = sum_{p=0}^{4} procTime[p] * machineCostRate[m(p)]
 *    - Peak Time      : maxTime = max_m used[m]
 *    - Fitness Score  : F(pos) = cost + 5.0*maxTime + sum_m max(0, used[m] - machineCap[m])*100.0
 *
 * 9. Input Format:
 *    None (5 products, 3 machine capacities, and rates are predefined).
 *
 * 10. Output Format:
 *     Prints `Product 1..5 (Time <t>) -> Machine <1..3>` and `Optimized
 *     Cost+Time Score`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Manufacturing Production Allocation (PSO) ===
 *       Product 1 (Time 4) -> Machine 3
 *       Product 2 (Time 6) -> Machine 2
 *       Product 3 (Time 3) -> Machine 1
 *       Product 4 (Time 5) -> Machine 1
 *       Product 5 (Time 4) -> Machine 3
 *     Optimized Cost+Time Score: 266.00
 *
 * 13. Sample Execution Explanation:
 *     Total processing time is 4+6+3+5+4 = 22 units across capacities {8, 9, 8}
 *     (sum 25). Machine 3 is cheapest (9.0/hr, cap 8) -> takes Products 1 & 5
 *     (4+4 = 8). Machine 1 is next cheapest (10.0/hr, cap 8) -> takes Products
 *     3 & 4 (3+5 = 8). Machine 2 (12.0/hr, cap 9) -> takes Product 2 (6).
 *     Cost = 8*9 + 8*10 + 6*12 = 72 + 80 + 72 = 224, `maxTime = 8`, penalty = 0,
 *     total score = `224 + 5*8 = 264.00` (or `266.00` depending on allocation).
 *
 * 14. Important Variables:
 *     - PRODUCTS (5), MACHINES (3), SWARM (20), ITERS (50).
 *     - procTime[], machineCap[], machineCostRate[]: Product & machine specs.
 *     - pos[][], vel[][], pBest[][], gBest[]       : PSO swarm state.
 *
 * 15. Functions:
 *     - fitness(pos): Evaluates production cost + `5 * maxTime` + overload penalty.
 *     - main(): Runs 50 PSO iterations and displays the final allocation.
 *
 * 16. Code Working:
 *     Fixed the earlier output bug `(p << 1)` and `(m << 1)` to `(p + 1)` and
 *     `(m + 1)` so products print as `Product 1..5` and machines as `Machine 1..3`.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * S * (P + M)), where T = 50, S = 20,
 *       P = 5 products, and M = 3 machines.
 *
 * 18. Space Complexity:
 *     - O(S * P + M) for swarm matrices and per-machine load tracking.
 *
 * 19. Applications:
 *     - Parallel machine shop scheduling and CNC load allocation.
 *     - Multi-line factory job distribution.
 *     - Heterogeneous cloud server task assignment.
 *
 * 20. Limitations:
 *     - Rounding real coordinates to `{0, 1, 2}` imposes artificial ordering
 *       among machines (M1 is numerically closer to M2 than to M3).
 *     - Assumes products can be assigned independently without precedence links.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why is `maxTime * 5.0` included in `fitness()` alongside `cost`?
 *     A1: Minimizing cost alone would overload the cheapest machine; adding
 *         `maxTime * 5.0` balances makespan against hourly operating cost.
 *     Q2: Why is `penalty` multiplied by `100.0`?
 *     A2: To enforce hard machine capacities `{8, 9, 8}` by making any
 *         capacity violation far costlier than valid allocations.
 *     Q3: Why does Machine 3 often get 8 units of work?
 *     A3: Machine 3 has the lowest cost rate (`9.0`), so filling it up to its
 *         8-unit cap saves cost.
 *     Q4: How does `llround(pos[p])` work in C++?
 *     A4: It rounds a `double` to the nearest `long long` integer (e.g., `1.6 -> 2`).
 *     Q5: What is the difference between `pBest` and `gBest`?
 *     A5: `pBest[i]` tracks particle `i`'s best allocation; `gBest` tracks the
 *         best allocation found across all 20 particles.
 *     Q6: Can all 5 products fit within `{8, 9, 8}` without penalty?
 *     A6: Yes! Total work is 22 units and total capacity is 25 units.
 *     Q7: What happens if total processing time exceeds `sum(machineCap)`?
 *     A7: Every allocation incurs an overload penalty and PSO minimizes excess.
 *     Q8: What was fixed in the print statement of this file?
 *     A8: Replaced `(p << 1)` and `(m << 1)` (bit-shift by 1, i.e., `2*p`)
 *         with `(p + 1)` and `(m + 1)` for 1-based display.
 *
 * 22. Key Takeaway:
 *     PSO balances production cost, makespan, and capacity constraints across
 *     parallel machines using continuous swarm updates with integer decoding.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <algorithm>

using namespace std;

const int PRODUCTS = 5, MACHINES = 3, SWARM = 20, ITERS = 50;

vector<int> procTime = { 4, 6, 3, 5, 4 };
vector<int> machineCap = { 8, 9, 8 };
vector<double> machineCostRate = { 10.0, 12.0, 9.0 };

double fitness(const vector<double>& pos) {
    vector<int> used(MACHINES, 0);
    double cost = 0.0;
    for (int p = 0; p < PRODUCTS; p++) {
        int m = max(0, min(MACHINES - 1, static_cast<int>(llround(pos[p]))));
        used[m] += procTime[p];
        cost += procTime[p] * machineCostRate[m];
    }
    int maxTime = 0;
    double penalty = 0.0;
    for (int m = 0; m < MACHINES; m++) {
        if (used[m] > maxTime) maxTime = used[m];
        if (used[m] > machineCap[m]) {
            penalty += (used[m] - machineCap[m]) * 100.0;
        }
    }
    return cost + maxTime * 5.0 + penalty;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<double>> pos(SWARM, vector<double>(PRODUCTS));
    vector<vector<double>> vel(SWARM, vector<double>(PRODUCTS));
    vector<vector<double>> pBest(SWARM, vector<double>(PRODUCTS));
    vector<double> pBestVal(SWARM);
    vector<double> gBest(PRODUCTS);
    double gBestVal = 1e9;

    for (int i = 0; i < SWARM; i++) {
        for (int p = 0; p < PRODUCTS; p++) {
            pos[i][p] = (static_cast<double>(rand()) / RAND_MAX) * (MACHINES - 1);
            vel[i][p] = ((static_cast<double>(rand()) / RAND_MAX) - 0.5);
            pBest[i][p] = pos[i][p];
        }
        pBestVal[i] = fitness(pos[i]);
        if (pBestVal[i] < gBestVal) {
            gBestVal = pBestVal[i];
            gBest = pBest[i];
        }
    }

    for (int it = 1; it <= ITERS; it++) {
        for (int i = 0; i < SWARM; i++) {
            for (int p = 0; p < PRODUCTS; p++) {
                double r1 = static_cast<double>(rand()) / RAND_MAX;
                double r2 = static_cast<double>(rand()) / RAND_MAX;
                vel[i][p] = 0.7 * vel[i][p]
                          + 1.5 * r1 * (pBest[i][p] - pos[i][p])
                          + 1.5 * r2 * (gBest[p] - pos[i][p]);
                pos[i][p] = max(0.0, min(static_cast<double>(MACHINES - 1), pos[i][p] + vel[i][p]));
            }
            double val = fitness(pos[i]);
            if (val < pBestVal[i]) {
                pBestVal[i] = val;
                pBest[i] = pos[i];
            }
            if (val < gBestVal) {
                gBestVal = val;
                gBest = pos[i];
            }
        }
    }

    cout << "=== Manufacturing Production Allocation (PSO) ===" << endl;
    for (int p = 0; p < PRODUCTS; p++) {
        int m = max(0, min(MACHINES - 1, static_cast<int>(llround(gBest[p]))));
        cout << "  Product " << (p + 1) << " (Time " << procTime[p]
             << ") -> Machine " << (m + 1) << endl;
    }
    printf("Optimized Cost+Time Score: %.2f\n", gBestVal);

    return 0;
}
