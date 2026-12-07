/*
 * ============================================================================
 * 1. Program Title:
 *    Economic Load Dispatch (ELD) Optimization using Particle Swarm Optimization
 *
 * 2. Problem Statement:
 *    A power grid uses 5 generators with distinct `[minCap, maxCap]` MW limits
 *    and per-MW operating costs `{12.0, 10.5, 14.0, 9.8, 13.0}`. Determine
 *    each generator's MW output to meet a total power demand of `300.0 MW`
 *    while minimizing total fuel cost using Particle Swarm Optimization (PSO).
 *
 * 3. Objective:
 *    To apply continuous Particle Swarm Optimization (PSO) with box-clamping
 *    and equality-penalty fitness to the Economic Load Dispatch problem.
 *
 * 4. Algorithm Explanation:
 *    Each particle represents a 5-generator dispatch vector `pos[i][0..4]`
 *    clamped within `[minCap[g], maxCap[g]]`. `fitness()` computes the linear
 *    fuel cost `sum(p[g] * costPerMW[g])` plus a steep penalty `|sum - 300| *
 *    100.0`. Over 80 iterations of 25 particles, velocities pull each particle
 *    toward its `pBest` and the swarm's `gBest`, driving power generation to
 *    300 MW while loading the cheapest generators first.
 *
 * 5. AI Concepts:
 *    - Swarm Intelligence (PSO): Continuous multi-dimensional optimization.
 *    - Equality Constraint Penalty: Converting `sum(P_g) = DEMAND` into an
 *      L1 penalty term inside the fitness function.
 *    - Box Bound Clamping: Ensuring `minCap[g] <= pos[i][g] <= maxCap[g]`.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Continuous PSO). It is widely
 *    used in power systems engineering for ELD because generator outputs are
 *    continuous and real-world cost curves can be non-convex.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize 25 particles inside `[minCap[g], maxCap[g]]`
 *       with velocities in `[-5.0, +5.0]`.
 *    2. Evaluate `pBestVal[i] = fitness(pos[i])` and track `gBest`, `gBestVal`.
 *    3. For `it = 1` to `80`:
 *       a. Update velocity and position for each generator dimension `g = 0..4`.
 *       b. Clamp `pos[i][g]` to `[minCap[g], maxCap[g]]`.
 *       c. Evaluate `val = fitness(pos[i])`; update `pBest` and `gBest` on
 *          improvement.
 *    4. Print each generator's MW output, total MW vs. 300 MW demand, and raw
 *       generation cost.
 *
 * 8. Mathematical Formulas:
 *    - Total Power: P_total = sum_{g=0}^{4} p[g]
 *    - Raw Cost   : C_raw   = sum_{g=0}^{4} p[g] * costPerMW[g]
 *    - Fitness    : F(p)    = C_raw + |P_total - DEMAND| * 100.0
 *
 * 9. Input Format:
 *    None (5 generator specs and 300.0 MW demand are predefined).
 *
 * 10. Output Format:
 *     Prints `Generator 1..5 -> <MW> MW`, total generation vs. demand, and raw
 *     generation cost.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Economic Load Dispatch (PSO) ===
 *       Generator 1 -> 20.00 MW
 *       Generator 2 -> 105.00 MW
 *       Generator 3 -> 25.00 MW
 *       Generator 4 -> 130.00 MW
 *       Generator 5 -> 20.00 MW
 *     Total: 300.00 MW (Demand: 300.00 MW) | Cost: 3226.50
 *
 * 13. Sample Execution Explanation:
 *     Cheapest units G4 (9.80/MW) and G2 (10.50/MW) absorb as much demand as
 *     possible (G4 hits max 130 MW, G2 supplies 105 MW), while costlier units
 *     G1, G3, and G5 sit at their minimums (20, 25, 20 MW), totaling 300.00 MW
 *     at minimum cost ~3226.50.
 *
 * 14. Important Variables:
 *     - GENS (5), SWARM (25), ITERS (80), DEMAND (300.0).
 *     - minCap[], maxCap[], costPerMW[]: Physical bounds and operating costs.
 *     - pos[][], vel[][]  : Particle positions (MW) and velocities.
 *     - pBest[][], gBest[]: Personal best and global best dispatch vectors.
 *
 * 15. Functions:
 *     - fitness(p): Returns operating cost plus `100.0 * |sum - DEMAND|`.
 *     - main(): Runs 80 PSO iterations and outputs the optimized dispatch.
 *
 * 16. Code Working:
 *     Each generator dimension `g` is clamped individually to `[minCap[g],
 *     maxCap[g]]`. Note that the final summary prints `rawCost` (without the
 *     penalty term) alongside `total` MW so the user can directly inspect
 *     both demand satisfaction and true fuel cost.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * S * G), where T = 80 iterations,
 *       S = 25 particles, and G = 5 generators.
 *
 * 18. Space Complexity:
 *     - O(S * G) for swarm position, velocity, and `pBest` arrays.
 *
 * 19. Applications:
 *     - Smart grid Economic Load Dispatch and unit commitment.
 *     - Renewable + thermal hybrid microgrid dispatch.
 *     - Industrial energy cost minimization.
 *
 * 20. Limitations:
 *     - Steep L1 penalty `|sum - DEMAND| * 100` creates a sharp ridge where
 *       particles can stall slightly off 300.00 MW unless slack adjustment is added.
 *     - Does not model quadratic cost functions or ramp-rate limits.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why does Generator 4 receive the highest MW allocation?
 *     A1: Because Generator 4 has the lowest per-MW cost (`9.80`), so pushing
 *         it up to `maxCap = 130` minimizes total cost.
 *     Q2: How is the equality constraint `sum == 300.0 MW` enforced?
 *     A2: Via a penalty `abs(sum - DEMAND) * 100.0`, which makes any 1 MW
 *         deviation far more expensive than fuel cost differences.
 *     Q3: Why is `rawCost` computed separately from `fitness(gBest)` at the end?
 *     A3: `fitness()` includes any residual mismatch penalty, whereas `rawCost`
 *         reports the pure generation cost `sum(gBest[g] * costPerMW[g])`.
 *     Q4: What is the difference between P30 (ELD GA) and P39 (ELD PSO)?
 *     A4: Both solve the exact same 5-generator ELD problem; P30 uses RCGA
 *         arithmetic crossover/mutation while P39 uses PSO velocity updates.
 *     Q5: Why are Generators 1, 3, and 5 not reduced to 0 MW?
 *     A5: Clamping enforces their physical minimum stable generation limits
 *         `minCap = {20, 25, 20}`.
 *     Q6: What is `gBestVal` initialized to?
 *     A6: `1e9`, representing positive infinity for minimization.
 *     Q7: How can we guarantee exact `300.00 MW` equality in ELD?
 *     A7: By using a slack generator or normalizing/repairing outputs to sum to
 *         exactly 300 MW within bounds.
 *     Q8: What happens if all generators have identical `costPerMW`?
 *     A8: Any feasible combination summing to 300 MW yields identical cost.
 *
 * 22. Key Takeaway:
 *     PSO solves Economic Load Dispatch by guiding continuous generator MW
 *     outputs inside operating bounds toward minimum cost and exact demand.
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

const int GENS = 5, SWARM = 25, ITERS = 80;
const double DEMAND = 300.0;

vector<double> minCap = { 20, 30, 25, 40, 20 };
vector<double> maxCap = { 100, 120, 90, 130, 80 };
vector<double> costPerMW = { 12.0, 10.5, 14.0, 9.8, 13.0 };

double fitness(const vector<double>& p) {
    double sum = 0.0, cost = 0.0;
    for (int g = 0; g < GENS; g++) {
        sum += p[g];
        cost += p[g] * costPerMW[g];
    }
    return cost + abs(sum - DEMAND) * 100.0;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<double>> pos(SWARM, vector<double>(GENS));
    vector<vector<double>> vel(SWARM, vector<double>(GENS));
    vector<vector<double>> pBest(SWARM, vector<double>(GENS));
    vector<double> pBestVal(SWARM);
    vector<double> gBest(GENS);
    double gBestVal = 1e9;

    for (int i = 0; i < SWARM; i++) {
        for (int g = 0; g < GENS; g++) {
            pos[i][g] = minCap[g] + (static_cast<double>(rand()) / RAND_MAX) * (maxCap[g] - minCap[g]);
            vel[i][g] = ((static_cast<double>(rand()) / RAND_MAX) - 0.5) * 10.0;
            pBest[i][g] = pos[i][g];
        }
        pBestVal[i] = fitness(pos[i]);
        if (pBestVal[i] < gBestVal) {
            gBestVal = pBestVal[i];
            gBest = pBest[i];
        }
    }

    for (int it = 1; it <= ITERS; it++) {
        for (int i = 0; i < SWARM; i++) {
            for (int g = 0; g < GENS; g++) {
                double r1 = static_cast<double>(rand()) / RAND_MAX;
                double r2 = static_cast<double>(rand()) / RAND_MAX;
                vel[i][g] = 0.7 * vel[i][g]
                          + 1.5 * r1 * (pBest[i][g] - pos[i][g])
                          + 1.5 * r2 * (gBest[g] - pos[i][g]);
                pos[i][g] = max(minCap[g], min(maxCap[g], pos[i][g] + vel[i][g]));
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

    cout << "=== Economic Load Dispatch (PSO) ===" << endl;
    double total = 0.0, rawCost = 0.0;
    for (int g = 0; g < GENS; g++) {
        total += gBest[g];
        rawCost += gBest[g] * costPerMW[g];
        printf("  Generator %d -> %.2f MW\n", g + 1, gBest[g]);
    }
    printf("Total: %.2f MW (Demand: %.2f MW) | Cost: %.2f\n", total, DEMAND, rawCost);

    return 0;
}
