/*
 * ============================================================================
 * 1. Program Title:
 *    Wireless Sensor Network (WSN) Placement using Particle Swarm Optimization (PSO)
 *
 * 2. Problem Statement:
 *    Place 5 wireless sensor nodes, each having sensing radius `R = 3.0`, inside
 *    a 10 x 10 grid area (`[0, 9] x [0, 9]`) to maximize the percentage of grid
 *    points covered using Particle Swarm Optimization (PSO).
 *
 * 3. Objective:
 *    To optimize continuous 2D coordinates `(x_s, y_s)` for 5 sensors in 10D
 *    space using PSO to achieve maximum spatial coverage.
 *
 * 4. Algorithm Explanation:
 *    Each particle represents a complete deployment of 5 sensors as a 10D
 *    vector `[x0, y0, ..., x4, y4]`. `coverage()` counts how many of the 100
 *    integer grid points `(0..9, 0..9)` lie within radius `3.0` of at least
 *    one sensor. Across 50 iterations with 25 particles, velocities update
 *    using inertia `0.7` and cognitive/social weights `1.5`, guiding the
 *    swarm toward higher coverage percentages (`gBestVal` maximized).
 *
 * 5. AI Concepts:
 *    - Swarm Intelligence (PSO): Multi-particle exploration of 10D geometry.
 *    - Maximization Objective: Updating `pBest` and `gBest` whenever `val >`
 *      previous best (unlike minimization PSOs).
 *    - Spatial Coverage Optimization: Avoiding redundant overlapping sensors.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Continuous PSO). It is
 *    appropriate because 2D sensor coordinates are naturally continuous and
 *    the coverage objective has flat plateaus and non-smooth step jumps.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize 25 particles with random 10D coordinates in
 *       `[0.0, 9.0]` and velocities in `[-1.0, 1.0]`.
 *    2. Evaluate `coverage()` for each particle to set initial `pBest` and `gBest`.
 *    3. For `it = 1` to `50`:
 *       a. For each particle `i` and coordinate `d = 0..9`:
 *          - Update velocity with `W=0.7, C1=1.5, C2=1.5`.
 *          - Update `pos[i][d]` and clamp to `[0.0, 9.0]`.
 *       b. Compute `val = coverage(pos[i])`.
 *       c. Update `pBest[i]` if `val > pBestVal[i]` and `gBest` if `val > gBestVal`.
 *    4. Print each sensor's `(x, y)` coordinates and `Maximum Coverage`.
 *
 * 8. Mathematical Formulas:
 *    - Euclidean Distance: d = hypot(x - pos[2*s], y - pos[2*s+1])
 *    - Coverage (%)      : Coverage = (hit / 100.0) * 100.0
 *    - PSO Velocity      : v = 0.7*v + 1.5*r1*(pBest - pos) + 1.5*r2*(gBest - pos)
 *
 * 9. Input Format:
 *    None (5 sensors, radius 3.0, and 10x10 grid are predefined).
 *
 * 10. Output Format:
 *     Prints `Sensor 1..5 -> (x, y)` coordinates and `Maximum Coverage: <pct>%`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Wireless Sensor Placement (PSO) ===
 *       Sensor 1 -> (7.52, 2.09)
 *       Sensor 2 -> (2.11, 2.05)
 *       Sensor 3 -> (2.06, 7.01)
 *       Sensor 4 -> (7.14, 7.42)
 *       Sensor 5 -> (4.62, 4.49)
 *     Maximum Coverage: 98.00%
 *
 * 13. Sample Execution Explanation:
 *     Particles adjust sensor `(x, y)` coordinates continuously across the
 *     `[0, 9] x [0, 9]` plane, spreading sensors into distinct regions so
 *     almost every one of the 100 grid cells lies within radius 3.0 of a node.
 *
 * 14. Important Variables:
 *     - SENSORS (5), DIM (10), GRID (10), SWARM (25), ITERS (50), RADIUS (3.0).
 *     - pos[][], vel[][]  : Continuous 10D sensor positions and velocities.
 *     - pBest[][], gBest[]: Best individual and swarm-wide sensor layouts.
 *     - gBestVal          : Highest coverage percentage achieved.
 *
 * 15. Functions:
 *     - coverage(pos): Evaluates grid coverage percentage for 5 sensors.
 *     - main(): Runs 50 PSO iterations and prints the best sensor coordinates.
 *
 * 16. Code Working:
 *     Notice `gBestVal` starts at `-1` (since we maximize coverage in `[0, 100]`).
 *     Clamping `pos[i][d]` to `[0.0, GRID - 1.0]` ensures sensors never drift
 *     outside the monitored 10x10 region.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * S * M * S_n), where T = 50, S = 25,
 *       M = 100 grid points, and S_n = 5 sensors.
 *
 * 18. Space Complexity:
 *     - O(S * DIM) = O(S * S_n) for particle position, velocity, and `pBest`.
 *
 * 19. Applications:
 *     - Wireless Sensor Network (WSN) and IoT node deployment.
 *     - Cellular / Wi-Fi coverage planning and security camera placement.
 *     - Autonomous drone patrol positioning.
 *
 * 20. Limitations:
 *     - Discrete 1x1 grid sampling may miss small coverage gaps between grid points.
 *     - Does not enforce inter-sensor communication connectivity or obstacles.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why is `gBestVal` initialized to `-1` here instead of `1e9`?
 *     A1: Because coverage is maximized (`val > gBestVal`), so `-1` is smaller
 *         than any valid coverage percentage `[0, 100]`.
 *     Q2: Why is `DIM = 2 * SENSORS = 10`?
 *     A2: Each of the 5 sensors has two coordinates `(x, y)` to optimize.
 *     Q3: How does PSO naturally reduce overlap between sensors?
 *     A3: Each grid cell is counted at most once (`break` after first hit),
 *         so overlapping sensors yield lower coverage and lose to spread layouts.
 *     Q4: What does `hypot(x - pos[2*s], y - pos[2*s+1])` compute?
 *     A4: The Euclidean distance from grid point `(x, y)` to sensor `s`.
 *     Q5: Why is PSO particularly natural for sensor placement?
 *     A5: Sensor coordinates are continuous `(x, y)` values, which map directly
 *         to PSO's continuous position and velocity vectors.
 *     Q6: How does this compare to P34 (Sensor Placement GA)?
 *     A6: Both optimize the exact same 10D coverage problem; P34 uses crossover
 *         and mutation while P38 uses inertia + `pBest` + `gBest` velocities.
 *     Q7: What happens if `RADIUS` is halved to `1.5`?
 *     A7: Coverage drops significantly because 5 small disks cover less area.
 *     Q8: Why clamp coordinates to `[0.0, 9.0]`?
 *     A8: To keep sensors inside the `0..9` coordinate domain of the 10x10 grid.
 *
 * 22. Key Takeaway:
 *     Continuous PSO excels at geometric WSN placement by moving `(x, y)`
 *     coordinates smoothly toward high-coverage, low-overlap configurations.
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

const int SENSORS = 5, DIM = 2 * SENSORS, GRID = 10, SWARM = 25, ITERS = 50;
const double RADIUS = 3.0;

double coverage(const vector<double>& pos) {
    int hit = 0;
    for (int x = 0; x < GRID; x++) {
        for (int y = 0; y < GRID; y++) {
            for (int s = 0; s < SENSORS; s++) {
                if (hypot(x - pos[2 * s], y - pos[2 * s + 1]) <= RADIUS) {
                    hit++;
                    break;
                }
            }
        }
    }
    return (hit * 100.0) / (GRID * GRID);
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<double>> pos(SWARM, vector<double>(DIM));
    vector<vector<double>> vel(SWARM, vector<double>(DIM));
    vector<vector<double>> pBest(SWARM, vector<double>(DIM));
    vector<double> pBestVal(SWARM);
    vector<double> gBest(DIM);
    double gBestVal = -1.0;

    for (int i = 0; i < SWARM; i++) {
        for (int d = 0; d < DIM; d++) {
            pos[i][d] = (static_cast<double>(rand()) / RAND_MAX) * (GRID - 1);
            vel[i][d] = ((static_cast<double>(rand()) / RAND_MAX) - 0.5) * 2.0;
            pBest[i][d] = pos[i][d];
        }
        pBestVal[i] = coverage(pos[i]);
        if (pBestVal[i] > gBestVal) {
            gBestVal = pBestVal[i];
            gBest = pBest[i];
        }
    }

    for (int it = 1; it <= ITERS; it++) {
        for (int i = 0; i < SWARM; i++) {
            for (int d = 0; d < DIM; d++) {
                double r1 = static_cast<double>(rand()) / RAND_MAX;
                double r2 = static_cast<double>(rand()) / RAND_MAX;
                vel[i][d] = 0.7 * vel[i][d]
                          + 1.5 * r1 * (pBest[i][d] - pos[i][d])
                          + 1.5 * r2 * (gBest[d] - pos[i][d]);
                pos[i][d] = max(0.0, min(GRID - 1.0, pos[i][d] + vel[i][d]));
            }
            double val = coverage(pos[i]);
            if (val > pBestVal[i]) {
                pBestVal[i] = val;
                pBest[i] = pos[i];
            }
            if (val > gBestVal) {
                gBestVal = val;
                gBest = pos[i];
            }
        }
    }

    cout << "=== Wireless Sensor Placement (PSO) ===" << endl;
    for (int s = 0; s < SENSORS; s++) {
        printf("  Sensor %d -> (%.2f, %.2f)\n", s + 1, gBest[2 * s], gBest[2 * s + 1]);
    }
    printf("Maximum Coverage: %.2f%%\n", gBestVal);

    return 0;
}
