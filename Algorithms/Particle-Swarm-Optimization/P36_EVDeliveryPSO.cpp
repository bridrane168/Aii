/*
 * ============================================================================
 * 1. Program Title:
 *    Electric Vehicle Delivery Fleet Assignment using Particle Swarm Optimization (PSO)
 *
 * 2. Problem Statement:
 *    A fleet of 10 Electric Vehicles (EVs), each with battery capacity 100
 *    energy units, must serve 30 customers with energy demands randomly
 *    generated in `[10, 24]`. Assign customers to EVs to minimize total energy
 *    score while heavily penalizing battery overloads using PSO.
 *
 * 3. Objective:
 *    To apply Discrete-via-Rounding Particle Swarm Optimization (PSO) to a
 *    capacitated vehicle assignment problem.
 *
 * 4. Algorithm Explanation:
 *    Each particle position is a 30D continuous vector `pos[i][0..29]` in
 *    `[0.0, 9.0]`. During evaluation, `llround(pos[c])` maps each continuous
 *    coordinate to an EV index `0..9`. `fitness()` accumulates battery load per
 *    EV and adds a penalty of `50.0` per unit exceeding `CAP = 100`. Over 60
 *    iterations of 25 particles, velocity updates steer particles toward their
 *    personal best `pBest` and global best `gBest`.
 *
 * 5. AI Concepts:
 *    - Swarm Intelligence (PSO): Cooperative search in continuous space.
 *    - Continuous-to-Discrete Mapping: Rounding real particle coordinates to
 *      discrete EV indices via `llround()`.
 *    - Constraint Penalty Method: Penalizing battery capacity violations.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Continuous PSO with nearest-
 *    integer decoding). It is appropriate for searching large combinatorial
 *    assignments (`10^30`) quickly without explicit crossover operators.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and generate `energy[0..29]` in `[10, 24]`.
 *    2. Initialize 25 particles (`pos` in `[0, 9]`, `vel` in `[-1, 1]`),
 *       `pBest`, `pBestVal`, and `gBest` / `gBestVal`.
 *    3. For `it = 1` to `60`:
 *       a. Update velocity and position (`[0, 9]`) for each particle and customer.
 *       b. Decode `pos[i]` via `llround()` and evaluate `fitness(pos[i])`.
 *       c. Update `pBest[i]` and `gBest` if a lower penalized cost is found.
 *    4. Print final energy load out of 100 for EV 1..EV 10 and total score.
 *
 * 8. Mathematical Formulas:
 *    - Discrete Decoding: ev(c) = clamp(llround(pos[c]), 0, EVS - 1)
 *    - Velocity Update  : v = 0.7*v + 1.5*r1*(pBest - pos) + 1.5*r2*(gBest - pos)
 *    - Penalized Fitness:
 *        Score = sum_{c=0}^{29} energy[c] + sum_{e=0}^{9} max(0, load[e] - 100) * 50.0
 *
 * 9. Input Format:
 *    None (customer energy requirements are randomly generated in `[10, 24]`).
 *
 * 10. Output Format:
 *     Prints `EV 1` through `EV 10` with `Energy: <load> / 100` and the
 *     `Total Fleet Energy Score`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies due to random seed):
 *     === EV Delivery Fleet Optimization (PSO) ===
 *       EV 1 -> Energy: 39 / 100
 *       EV 2 -> Energy: 64 / 100
 *       EV 3 -> Energy: 51 / 100
 *       EV 4 -> Energy: 66 / 100
 *       EV 5 -> Energy: 54 / 100
 *       EV 6 -> Energy: 60 / 100
 *       EV 7 -> Energy: 42 / 100
 *       EV 8 -> Energy: 58 / 100
 *       EV 9 -> Energy: 48 / 100
 *       EV 10 -> Energy: 35 / 100
 *     Total Fleet Energy Score: 517
 *
 * 13. Sample Execution Explanation:
 *     Total customer energy (~517) fits comfortably within total fleet
 *     capacity (1000). PSO shifts continuous coordinates away from overloaded
 *     EVs until all 10 EVs stay below 100 (zero overload penalty).
 *
 * 14. Important Variables:
 *     - EVS (10), CUSTOMERS (30), CAP (100), SWARM (25), ITERS (60).
 *     - energy[30]    : Random energy cost per customer.
 *     - pos[][], vel[][]: Continuous particle coordinates and velocities.
 *     - pBest[][], gBest[]: Personal and global best coordinate vectors.
 *
 * 15. Functions:
 *     - fitness(pos): Decodes EV assignments, sums loads, adds overload penalty.
 *     - main(): Generates demands, runs PSO loop, prints EV load distribution.
 *
 * 16. Code Working:
 *     `max(0, min(EVS - 1, (int)llround(pos[c])))` guards against boundary
 *     rounding edge cases. Fixed the earlier output bug `(e << 1)` to `(e + 1)`
 *     so EVs print as `EV 1..EV 10`.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * S * (C + E)), where T = 60, S = 25,
 *       C = 30 customers, and E = 10 EVs.
 *
 * 18. Space Complexity:
 *     - O(S * C + E) for swarm matrices and per-EV load vector.
 *
 * 19. Applications:
 *     - EV delivery fleet dispatch and battery-aware task assignment.
 *     - Multi-vehicle parcel allocation and charging management.
 *
 * 20. Limitations:
 *     - Rounding continuous positions to unordered EV indices treats EV index 0
 *       as "closer" to 1 than to 9 even though EV indices are nominal labels.
 *     - Does not model inter-customer travel routes or recharging stops.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: How can continuous PSO solve a discrete EV-assignment problem?
 *     A1: By mapping continuous coordinates in `[0, EVS-1]` to integer EV
 *         indices using `llround()` inside `fitness()`.
 *     Q2: Why is `max(0, min(EVS - 1, ...))` used around `llround(pos[c])`?
 *     A2: As a defensive bounds check ensuring the decoded EV index is always
 *         valid inside `[0, 9]`.
 *     Q3: What is the penalty when an EV exceeds `CAP = 100`?
 *     A3: `50.0` multiplied by the overload `(load[e] - 100)`.
 *     Q4: Why is `gBestVal` initialized to `1e9`?
 *     A4: Because energy cost + penalty is minimized, starting from `+infinity`.
 *     Q5: What are `0.7` and `1.5` in the velocity update?
 *     A5: Inertia weight (`W = 0.7`), cognitive coefficient (`C1 = 1.5`), and
 *         social coefficient (`C2 = 1.5`).
 *     Q6: Why might PSO struggle slightly with nominal integer labels like EV IDs?
 *     A6: Moving smoothly from EV 2 to EV 8 passes through EVs 3..7, which has
 *         no physical ordering meaning; Discrete/Permutation PSO or GA avoids this.
 *     Q7: How does this compare to P26 (EV Delivery GA)?
 *     A7: P26 evolves discrete EV integers directly with crossover/mutation;
 *         P36 evolves continuous vectors decoded via rounding.
 *     Q8: What happens if all EVs stay <= 100?
 *     A8: The penalty becomes 0 and `gBestVal` equals the sum of `energy[]`.
 *
 * 22. Key Takeaway:
 *     PSO can tackle discrete capacitated EV assignment by rounding continuous
 *     particle coordinates and penalizing battery capacity violations.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <algorithm>

using namespace std;

const int EVS = 10, CUSTOMERS = 30, CAP = 100, SWARM = 25, ITERS = 60;
vector<int> energy(CUSTOMERS);

double fitness(const vector<double>& pos) {
    vector<int> load(EVS, 0);
    double total = 0.0;
    for (int c = 0; c < CUSTOMERS; c++) {
        int ev = max(0, min(EVS - 1, static_cast<int>(llround(pos[c]))));
        load[ev] += energy[c];
        total += energy[c];
    }
    for (int e = 0; e < EVS; e++) {
        if (load[e] > CAP) {
            total += (load[e] - CAP) * 50.0;
        }
    }
    return total;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    for (int c = 0; c < CUSTOMERS; c++) {
        energy[c] = 10 + (rand() % 15);
    }

    vector<vector<double>> pos(SWARM, vector<double>(CUSTOMERS));
    vector<vector<double>> vel(SWARM, vector<double>(CUSTOMERS));
    vector<vector<double>> pBest(SWARM, vector<double>(CUSTOMERS));
    vector<double> pBestVal(SWARM);
    vector<double> gBest(CUSTOMERS);
    double gBestVal = 1e9;

    for (int i = 0; i < SWARM; i++) {
        for (int c = 0; c < CUSTOMERS; c++) {
            pos[i][c] = (static_cast<double>(rand()) / RAND_MAX) * (EVS - 1);
            vel[i][c] = ((static_cast<double>(rand()) / RAND_MAX) - 0.5) * 2.0;
            pBest[i][c] = pos[i][c];
        }
        pBestVal[i] = fitness(pos[i]);
        if (pBestVal[i] < gBestVal) {
            gBestVal = pBestVal[i];
            gBest = pBest[i];
        }
    }

    for (int it = 1; it <= ITERS; it++) {
        for (int i = 0; i < SWARM; i++) {
            for (int c = 0; c < CUSTOMERS; c++) {
                double r1 = static_cast<double>(rand()) / RAND_MAX;
                double r2 = static_cast<double>(rand()) / RAND_MAX;
                vel[i][c] = 0.7 * vel[i][c]
                          + 1.5 * r1 * (pBest[i][c] - pos[i][c])
                          + 1.5 * r2 * (gBest[c] - pos[i][c]);
                pos[i][c] = max(0.0, min(static_cast<double>(EVS - 1), pos[i][c] + vel[i][c]));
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

    cout << "=== EV Delivery Fleet Optimization (PSO) ===" << endl;
    vector<int> load(EVS, 0);
    for (int c = 0; c < CUSTOMERS; c++) {
        load[max(0, min(EVS - 1, static_cast<int>(llround(gBest[c]))))] += energy[c];
    }
    for (int e = 0; e < EVS; e++) {
        cout << "  EV " << (e + 1) << " -> Energy: " << load[e] << " / " << CAP << endl;
    }
    cout << "Total Fleet Energy Score: " << gBestVal << endl;

    return 0;
}
