/*
 * ============================================================================
 * 1. Program Title:
 *    Traffic Signal Timing Optimization using Particle Swarm Optimization (PSO)
 *
 * 2. Problem Statement:
 *    Optimize the green signal durations (between 15.0 and 60.0 seconds) of 4
 *    interconnected traffic signals having traffic arrival rates `{45.0, 30.0,
 *    60.0, 25.0}` vehicles/min to minimize average vehicle waiting score using
 *    Particle Swarm Optimization (PSO).
 *
 * 3. Objective:
 *    To implement continuous Particle Swarm Optimization (PSO) with inertia
 *    weight `W`, cognitive factor `C1`, and social factor `C2` for traffic
 *    signal timing minimization.
 *
 * 4. Algorithm Explanation:
 *    PSO models a swarm of 20 candidate solutions ("particles") flying through
 *    the 4D continuous search space `[15, 60]^4`. Each particle tracks its own
 *    best position so far (`pBest[i]`) and the swarm's overall best (`gBest`).
 *    At each of 50 iterations, particle velocities update using inertia (`W`),
 *    pull toward `pBest` (`C1`), and pull toward `gBest` (`C2`), moving
 *    particles smoothly toward lower average waiting scores.
 *
 * 5. AI Concepts:
 *    - Swarm Intelligence (PSO): Collective decentralized optimization inspired
 *      by bird flocking and fish schooling.
 *    - Cognitive vs. Social Learning: `pBest - pos` (personal memory) vs.
 *      `gBest - pos` (swarm knowledge).
 *    - Inertia Weight (`W = 0.7`): Balances global exploration vs. local
 *      convergence.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Particle Swarm Optimization).
 *    It is appropriate for continuous parameter optimization `[15, 60]^4`
 *    because velocity updates adjust real-valued timings smoothly without
 *    requiring gradients or crossover operators.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize 20 particles with random positions in `[15, 60]`
 *       and initial velocities in `[-2.5, +2.5]`.
 *    2. Set `pBest[i] = pos[i]`, compute `pBestVal[i] = fitness(pos[i])`, and
 *       initialize `gBest` and `gBestVal`.
 *    3. For `it = 1` to `50`:
 *       a. For each particle `i` and dimension `d = 0..3`:
 *          - Sample random `r1, r2` in `[0, 1]`.
 *          - Update velocity `vel[i][d]` using `W`, `C1`, `C2`.
 *          - Update position `pos[i][d] += vel[i][d]`, clamped to `[15, 60]`.
 *       b. Evaluate `val = fitness(pos[i])`.
 *       c. Update `pBest[i]` if `val < pBestVal[i]` and `gBest` if `val < gBestVal`.
 *    4. Print optimal green durations for Signals 1..4 and minimum waiting score.
 *
 * 8. Mathematical Formulas:
 *    - Velocity Update:
 *        v_i(t+1) = W*v_i(t) + C1*r1*(pBest_i - x_i(t)) + C2*r2*(gBest - x_i(t))
 *      where `W = 0.7`, `C1 = 1.5`, `C2 = 1.5`, `r1, r2 ~ U(0, 1)`.
 *    - Position Update (clamped):
 *        x_i(t+1) = clamp(x_i(t) + v_i(t+1), 15.0, 60.0)
 *    - Fitness (Average Waiting Score):
 *        F(x) = (1 / 4) * sum_{i=0}^{3} ((cycle - x[i]) / cycle) * volume[i]
 *
 * 9. Input Format:
 *    None (4 signal volumes and `[15, 60]` bounds are predefined).
 *
 * 10. Output Format:
 *     Prints continuous green duration in seconds for Signals 1..4 and the
 *     `Minimum Average Waiting Score`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Traffic Signal Optimization (PSO) ===
 *       Signal 1 Green Duration: 15.00 sec
 *       Signal 2 Green Duration: 15.00 sec
 *       Signal 3 Green Duration: 60.00 sec
 *       Signal 4 Green Duration: 15.00 sec
 *     Minimum Average Waiting Score: 27.86
 *
 * 13. Sample Execution Explanation:
 *     Signal 3 carries the highest arrival rate (60 veh/min). By pushing
 *     Signal 3 to `MAX_G = 60.00` and shrinking Signals 1, 2, and 4 to
 *     `MIN_G = 15.00`, total cycle time drops to 105s, maximizing Signal 3's
 *     green ratio (60/105) and achieving the global minimum waiting score `27.86`.
 *
 * 14. Important Variables:
 *     - DIM (4), SWARM (20), ITERS (50), W (0.7), C1 (1.5), C2 (1.5).
 *     - MIN_G (15), MAX_G (60).
 *     - volume[]   : Traffic arrival rates `{45, 30, 60, 25}`.
 *     - pos[][], vel[][]: Particle positions and velocities.
 *     - pBest[][], gBest[]: Personal best and global best signal timings.
 *
 * 15. Functions:
 *     - fitness(pos): Computes red-fraction weighted average waiting score.
 *     - main(): Initializes the swarm, runs 50 PSO iterations, prints `gBest`.
 *
 * 16. Code Working:
 *     PSO updates each dimension independently using random coefficients `r1, r2`,
 *     clamping `pos[i][d]` inside `[MIN_G, MAX_G]` so timings remain physically
 *     valid. Because the objective decreases monotonically as busy signals grow
 *     and quiet signals shrink, PSO reliably hits the `(60, 15, 60, 15)` corner.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * S * D), where T = 50 iterations,
 *       S = 20 particles, and D = 4 dimensions.
 *
 * 18. Space Complexity:
 *     - O(S * D) for storing `pos`, `vel`, and `pBest` matrices.
 *
 * 19. Applications:
 *     - Adaptive urban traffic signal timing and smart intersections.
 *     - Continuous PID controller gain tuning.
 *     - Engineering parameter optimization without derivatives.
 *
 * 20. Limitations:
 *     - Simplified waiting formula omits yellow clearance intervals and queue
 *       spillback constraints.
 *     - No velocity clamping (`V_max`), though position clamping bounds space.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What do `W`, `C1`, and `C2` represent in the PSO velocity equation?
 *     A1: `W` is inertia weight (momentum), `C1` is cognitive weight (trust in
 *         personal best), and `C2` is social weight (trust in swarm global best).
 *     Q2: What is the difference between `pBest` and `gBest`?
 *     A2: `pBest[i]` is the best solution particle `i` has ever visited; `gBest`
 *         is the best solution found by ANY particle in the entire swarm.
 *     Q3: Why are random factors `r1` and `r2` multiplied into the equation?
 *     A3: They add stochastic diversity so particles explore around the line
 *         between `pBest` and `gBest` instead of moving deterministically.
 *     Q4: Why does PSO suit continuous problems better than standard binary GA?
 *     A4: PSO operates directly on real-valued vectors (`double`) using vector
 *         addition, avoiding binary encoding/decoding overhead.
 *     Q5: What happens if `W` is set too large (e.g., `W = 2.0`)?
 *     A5: Particle velocities explode and particles overshoot the optimum
 *         instead of converging.
 *     Q6: What happens if `C2 = 0`?
 *     A6: Particles do not share swarm knowledge (`gBest`) and search
 *         independently like parallel hill-climbers.
 *     Q7: Why is `gBestVal` initialized to `1e9`?
 *     A7: Because this is a minimization problem; `1e9` acts as `+infinity` so
 *         the first particle replaces it cleanly.
 *     Q8: How does this PSO result compare with GA in P29?
 *     A8: Both optimize the same waiting score and converge to the optimal
 *         `15, 15, 60, 15` (score `27.86`).
 *
 * 22. Key Takeaway:
 *     PSO navigates continuous search spaces by steering particles via inertia,
 *     personal experience (`pBest`), and swarm guidance (`gBest`).
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <algorithm>

using namespace std;

const int DIM = 4, SWARM = 20, ITERS = 50;
const double W = 0.7, C1 = 1.5, C2 = 1.5;
const double MIN_G = 15.0, MAX_G = 60.0;

vector<double> volume = { 45.0, 30.0, 60.0, 25.0 };

double fitness(const vector<double>& pos) {
    double cycle = 0.0;
    for (double p : pos) cycle += p;
    double wait = 0.0;
    for (int i = 0; i < DIM; i++) {
        wait += ((cycle - pos[i]) / cycle) * volume[i];
    }
    return wait / DIM;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<double>> pos(SWARM, vector<double>(DIM));
    vector<vector<double>> vel(SWARM, vector<double>(DIM));
    vector<vector<double>> pBest(SWARM, vector<double>(DIM));
    vector<double> pBestVal(SWARM);
    vector<double> gBest(DIM);
    double gBestVal = 1e9;

    for (int i = 0; i < SWARM; i++) {
        for (int d = 0; d < DIM; d++) {
            pos[i][d] = MIN_G + (static_cast<double>(rand()) / RAND_MAX) * (MAX_G - MIN_G);
            vel[i][d] = ((static_cast<double>(rand()) / RAND_MAX) - 0.5) * 5.0;
            pBest[i][d] = pos[i][d];
        }
        pBestVal[i] = fitness(pos[i]);
        if (pBestVal[i] < gBestVal) {
            gBestVal = pBestVal[i];
            gBest = pBest[i];
        }
    }

    for (int it = 1; it <= ITERS; it++) {
        for (int i = 0; i < SWARM; i++) {
            for (int d = 0; d < DIM; d++) {
                double r1 = static_cast<double>(rand()) / RAND_MAX;
                double r2 = static_cast<double>(rand()) / RAND_MAX;
                vel[i][d] = W * vel[i][d]
                          + C1 * r1 * (pBest[i][d] - pos[i][d])
                          + C2 * r2 * (gBest[d] - pos[i][d]);
                pos[i][d] = max(MIN_G, min(MAX_G, pos[i][d] + vel[i][d]));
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

    cout << "=== Traffic Signal Optimization (PSO) ===" << endl;
    for (int d = 0; d < DIM; d++) {
        printf("  Signal %d Green Duration: %.2f sec\n", d + 1, gBest[d]);
    }
    printf("Minimum Average Waiting Score: %.2f\n", gBestVal);

    return 0;
}
