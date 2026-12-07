/*
 * ============================================================================
 * 1. Program Title:
 *    Municipal Water Distribution Pumping Energy Optimization using PSO
 *
 * 2. Problem Statement:
 *    A municipal water utility supplies 5 residential areas with minimum
 *    water demands `{20, 35, 25, 40, 30}`, maximum pipe flow capacities
 *    `{50, 60, 45, 70, 55}`, and pumping energy cost factors `{1.2, 1.5, 1.1,
 *    1.8, 1.3}` per unit flow. Determine the water flow rate for each pipeline
 *    to minimize total pumping energy while meeting all minimum demands and
 *    staying within pipe capacities using PSO.
 *
 * 3. Objective:
 *    To optimize continuous pipeline flow rates within `[0, maxPipeCap]` using
 *    Particle Swarm Optimization (PSO) and deficit-penalty fitness.
 *
 * 4. Algorithm Explanation:
 *    Each particle represents a 5D flow vector `pos[i][0..4]` clamped within
 *    `[0.0, maxPipeCap[a]]`. `fitness()` computes total pumping energy
 *    `sum(flow[a] * energyFactor[a])` and adds a `100.0 * deficit` penalty
 *    whenever `flow[a] < minDemand[a]`. Over 60 iterations of 25 particles,
 *    velocity updates steer flows down toward the exact minimum demands
 *    `{20, 35, 25, 40, 30}` without violating demand constraints.
 *
 * 5. AI Concepts:
 *    - Swarm Intelligence (PSO): Continuous multi-dimensional search.
 *    - Inequality Constraint Penalties: Penalizing demand shortfalls steeply.
 *    - Box-Bounded Velocity Search: Clamping flows to `[0, maxPipeCap]`.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Continuous PSO). It is
 *    appropriate for engineering flow-control problems where continuous flow
 *    rates must satisfy operational bounds and demand requirements.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize 25 particles with random flows in
 *       `[minDemand[a], maxPipeCap[a]]` and velocities in `[-2.0, +2.0]`.
 *    2. Evaluate initial `pBest` and `gBest` using `fitness()`.
 *    3. For `it = 1` to `60`:
 *       a. Update velocity (`W=0.7, C1=1.5, C2=1.5`) and clamped position
 *          (`[0.0, maxPipeCap[a]]`) for all 5 areas.
 *       b. Evaluate `val = fitness(pos[i])`.
 *       c. Update `pBest[i]` and `gBest` if `val` decreases.
 *    4. Print each area's optimized flow, min demand, max capacity, and the
 *       minimum pumping energy.
 *
 * 8. Mathematical Formulas:
 *    - Pumping Energy: E = sum_{a=0}^{4} flow[a] * energyFactor[a]
 *    - Demand Deficit Penalty:
 *        Penalty = sum_{a=0}^{4} max(0, minDemand[a] - flow[a]) * 100.0
 *    - Fitness: F(flow) = E + Penalty
 *
 * 9. Input Format:
 *    None (5 residential area demands, pipe capacities, and energy factors
 *    are predefined).
 *
 * 10. Output Format:
 *     Prints `Area 1..5 -> Flow: <f> (Min Demand: <d>, Max Cap: <c>)` and
 *     `Minimum Pumping Energy`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Municipal Water Distribution (PSO) ===
 *       Area 1 -> Flow: 20.00 (Min Demand: 20, Max Cap: 50)
 *       Area 2 -> Flow: 35.00 (Min Demand: 35, Max Cap: 60)
 *       Area 3 -> Flow: 25.00 (Min Demand: 25, Max Cap: 45)
 *       Area 4 -> Flow: 40.00 (Min Demand: 40, Max Cap: 70)
 *       Area 5 -> Flow: 30.00 (Min Demand: 30, Max Cap: 55)
 *     Minimum Pumping Energy: 215.00
 *
 * 13. Sample Execution Explanation:
 *     Every unit of extra flow above `minDemand` increases pumping energy
 *     linearly (`energyFactor >= 1.1`), whereas dipping below `minDemand`
 *     triggers a `100.0` per-unit penalty. Thus PSO converges cleanly to
 *     `{20, 35, 25, 40, 30}`, giving `20*1.2 + 35*1.5 + 25*1.1 + 40*1.8 +
 *     30*1.3 = 24 + 52.5 + 27.5 + 72 + 39 = 215.00`.
 *
 * 14. Important Variables:
 *     - AREAS (5), SWARM (25), ITERS (60).
 *     - minDemand[], maxPipeCap[], energyFactor[]: Hydraulic parameters.
 *     - pos[][], vel[][], pBest[][], gBest[]     : PSO swarm state.
 *
 * 15. Functions:
 *     - fitness(flow): Computes pumping energy plus `100.0 * demandDeficit`.
 *     - main(): Initializes particles, runs 60 PSO iterations, prints flows.
 *
 * 16. Code Working:
 *     Initial particles start inside `[minDemand, maxPipeCap]` and update with
 *     clamping in `[0, maxPipeCap]`. Because any undershoot incurs `100.0` per
 *     unit while pumping costs `1.1..1.8`, particles settle right at `minDemand`.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * S * A), where T = 60 iterations,
 *       S = 25 particles, and A = 5 residential areas.
 *
 * 18. Space Complexity:
 *     - O(S * A) for particle position, velocity, and `pBest` matrices.
 *
 * 19. Applications:
 *     - Municipal water pumping station and reservoir optimization.
 *     - Oil/gas pipeline compressor scheduling.
 *     - HVAC chilled-water and district cooling distribution.
 *
 * 20. Limitations:
 *     - Models independent pipeline segments rather than a coupled hydraulic
 *       network with Hazen-Williams head-loss and pressure equations.
 *     - Linear cost without clamping directly at `minDemand` relies on PSO
 *       converging smoothly onto the boundary.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why does PSO converge to `flow[a] == minDemand[a]` for all 5 areas?
 *     A1: Because pumping energy increases linearly with flow, so the cheapest
 *         valid flow that avoids the 100x shortfall penalty is the minimum demand.
 *     Q2: What happens if a particle's flow drops slightly below `minDemand[a]`?
 *     A2: `fitness()` adds `(minDemand[a] - flow[a]) * 100.0`, which makes
 *         that particle worse than feasible neighbors, pulling it back up.
 *     Q3: Why is `pos[i][a]` clamped to `[0.0, maxPipeCap[a]]`?
 *     A3: To keep flow non-negative and within the physical pipe capacity.
 *     Q4: What is the theoretical minimum pumping energy here?
 *     A4: `20*1.2 + 35*1.5 + 25*1.1 + 40*1.8 + 30*1.3 = 215.00`.
 *     Q5: Which area is most expensive to pump water to?
 *     A5: Area 4 (`energyFactor = 1.8` and highest demand `40`).
 *     Q6: Why didn't the program just clamp `pos[i][a]` to `minDemand[a]`?
 *     A6: Using a penalty function demonstrates how PSO handles soft/hard
 *         constraints without hard-coding the boundary answer.
 *     Q7: How does inertia weight `0.7` help convergence?
 *     A7: It dampens velocity oscillations as particles approach `minDemand[a]`.
 *     Q8: What if `minDemand[a] > maxPipeCap[a]` for some area?
 *     A8: The demand is physically infeasible; flow caps at `maxPipeCap[a]`
 *         and the shortfall penalty remains non-zero.
 *
 * 22. Key Takeaway:
 *     PSO finds minimum-energy water distribution flows by balancing linear
 *     pumping costs against steep demand-shortfall penalties.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <algorithm>

using namespace std;

const int AREAS = 5, SWARM = 25, ITERS = 60;

vector<double> minDemand = { 20, 35, 25, 40, 30 };
vector<double> maxPipeCap = { 50, 60, 45, 70, 55 };
vector<double> energyFactor = { 1.2, 1.5, 1.1, 1.8, 1.3 };

double fitness(const vector<double>& flow) {
    double energy = 0.0, penalty = 0.0;
    for (int a = 0; a < AREAS; a++) {
        energy += flow[a] * energyFactor[a];
        if (flow[a] < minDemand[a]) {
            penalty += (minDemand[a] - flow[a]) * 100.0;
        }
    }
    return energy + penalty;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<double>> pos(SWARM, vector<double>(AREAS));
    vector<vector<double>> vel(SWARM, vector<double>(AREAS));
    vector<vector<double>> pBest(SWARM, vector<double>(AREAS));
    vector<double> pBestVal(SWARM);
    vector<double> gBest(AREAS);
    double gBestVal = 1e9;

    for (int i = 0; i < SWARM; i++) {
        for (int a = 0; a < AREAS; a++) {
            pos[i][a] = minDemand[a] + (static_cast<double>(rand()) / RAND_MAX) * (maxPipeCap[a] - minDemand[a]);
            vel[i][a] = ((static_cast<double>(rand()) / RAND_MAX) - 0.5) * 4.0;
            pBest[i][a] = pos[i][a];
        }
        pBestVal[i] = fitness(pos[i]);
        if (pBestVal[i] < gBestVal) {
            gBestVal = pBestVal[i];
            gBest = pBest[i];
        }
    }

    for (int it = 1; it <= ITERS; it++) {
        for (int i = 0; i < SWARM; i++) {
            for (int a = 0; a < AREAS; a++) {
                double r1 = static_cast<double>(rand()) / RAND_MAX;
                double r2 = static_cast<double>(rand()) / RAND_MAX;
                vel[i][a] = 0.7 * vel[i][a]
                          + 1.5 * r1 * (pBest[i][a] - pos[i][a])
                          + 1.5 * r2 * (gBest[a] - pos[i][a]);
                pos[i][a] = max(0.0, min(maxPipeCap[a], pos[i][a] + vel[i][a]));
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

    cout << "=== Municipal Water Distribution (PSO) ===" << endl;
    for (int a = 0; a < AREAS; a++) {
        printf("  Area %d -> Flow: %.2f (Min Demand: %.0f, Max Cap: %.0f)\n",
               a + 1, gBest[a], minDemand[a], maxPipeCap[a]);
    }
    printf("Minimum Pumping Energy: %.2f\n", gBestVal);

    return 0;
}
