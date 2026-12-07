/*
 * ============================================================================
 * 1. Program Title:
 *    Wireless Sensor Network (WSN) Placement using Genetic Algorithm
 *
 * 2. Problem Statement:
 *    Deploy 5 wireless sensors, each with sensing radius `R = 3.0`, across a
 *    10 x 10 grid area (`0..9` along X and Y). Find continuous `(x, y)`
 *    coordinates for all 5 sensors that maximize the percentage of grid points
 *    covered using a Real-Coded Genetic Algorithm.
 *
 * 3. Objective:
 *    To optimize 2D geometric sensor coordinates using a Real-Coded Genetic
 *    Algorithm (arithmetic crossover, bounded perturbation mutation, and
 *    elitism) to maximize spatial coverage.
 *
 * 4. Algorithm Explanation:
 *    Each chromosome is a vector of `2 * 5 = 10` doubles `[x0, y0, x1, y1,
 *    ..., x4, y4]` bounded in `[0.0, 9.0]`. `coveragePercent()` evaluates how
 *    many of the `10 x 10 = 100` grid points lie within Euclidean distance
 *    `<= 3.0` of at least one sensor. Over 60 generations of size 30, binary
 *    tournament selection, midpoint arithmetic crossover `0.5*(p1+p2)`,
 *    uniform perturbation `[-1, +1]` (rate 0.2), and elitism maximize coverage.
 *
 * 5. AI Concepts:
 *    - Real-Coded Genetic Algorithm (RCGA): Continuous coordinate optimization.
 *    - Spatial Coverage Optimization (Maximum Coverage Problem): Placing k
 *      disks of radius R to cover maximum discrete targets.
 *    - Arithmetic Crossover & Clamped Mutation: Keeping coordinates within
 *      the `[0, 9]` deployment region.
 *
 * 6. Searching Technique:
 *    Evolutionary Metaheuristic Search (Real-Coded Genetic Algorithm). It is
 *    appropriate because continuous geometric disk-covering over 10D space is
 *    non-linear, non-differentiable on grid hits, and multi-modal.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize 30 random 10D coordinate vectors in `[0, 9]`.
 *    2. Evaluate `best` and `bestCov = coveragePercent(best)`.
 *    3. For `g = 1` to `60`:
 *       a. Copy `best` to `next[0]` (elitism).
 *       b. For `i = 1..29`:
 *          - Select `p1`, `p2` via tournament (higher coverage wins).
 *          - Compute `child[j] = 0.5 * (p1[j] + p2[j])`.
 *          - With probability 0.2, perturb `child[j]` by `[-1.0, +1.0]` and
 *            clamp to `[0.0, 9.0]`.
 *          - Update `best`/`bestCov` if `coveragePercent(child)` improves.
 *       c. Replace `pop` with `next`.
 *    4. Print each sensor's `(x, y)` coordinates and `Optimized Area Coverage`.
 *
 * 8. Mathematical Formulas:
 *    - Sensor-to-Grid Distance: d(gx, gy, s) = sqrt((gx - x_s)^2 + (gy - y_s)^2)
 *    - Point Covered iff      : exists s in {0..4} such that d(gx, gy, s) <= 3.0
 *    - Coverage Percentage    : Coverage(%) = (covered / 100) * 100.0
 *
 * 9. Input Format:
 *    None (5 sensors, radius 3.0, and 10x10 grid are predefined).
 *
 * 10. Output Format:
 *     Prints `Sensor 1..5 -> (x, y)` coordinates and `Optimized Area Coverage: <pct>%`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Wireless Sensor Network Placement (GA) ===
 *       Sensor 1 -> (6.62, 4.80)
 *       Sensor 2 -> (6.60, 8.22)
 *       Sensor 3 -> (2.07, 2.06)
 *       Sensor 4 -> (7.62, 0.28)
 *       Sensor 5 -> (1.45, 6.62)
 *     Optimized Area Coverage: 100.00%
 *
 * 13. Sample Execution Explanation:
 *     By spreading the 5 sensors across the quadrants and edges of the
 *     `[0..9] x [0..9]` grid, every one of the 100 discrete grid points falls
 *     within Euclidean radius `3.0` of at least one sensor, reaching up to
 *     100.00% coverage!
 *
 * 14. Important Variables:
 *     - SENSORS (5), GRID (10), RADIUS (3.0), POP_SIZE (30), GENERATIONS (60).
 *     - pop[][]: 30 chromosomes of length `2 * SENSORS = 10` (`x, y` pairs).
 *     - best[] : Coordinate vector achieving highest grid coverage.
 *     - bestCov: Maximum coverage percentage found.
 *
 * 15. Functions:
 *     - coveragePercent(pos): Counts grid points `(0..9, 0..9)` within
 *       `RADIUS` of at least one sensor and returns percentage.
 *     - main(): Evolves sensor coordinates over 60 generations and prints result.
 *
 * 16. Code Working:
 *     `coveragePercent()` loops over all 100 grid cells and breaks early (`break`)
 *     once any sensor covers `(gx, gy)`, avoiding double-counting overlapping
 *     coverage so sensors naturally spread apart rather than stacking.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(G * P * M * S), where G = 60, P = 30,
 *       M = 100 grid cells (`GRID^2`), and S = 5 sensors.
 *
 * 18. Space Complexity:
 *     - O(P * S) for storing the population of 30 10D coordinate vectors.
 *
 * 19. Applications:
 *     - Wireless Sensor Network (WSN), IoT, and smart agriculture deployment.
 *     - CCTV camera, Wi-Fi access point, and cellular base-station placement.
 *     - Wildfire/environmental monitoring sensor deployment.
 *
 * 20. Limitations:
 *     - Evaluates discrete integer grid points `(0..9, 0..9)` rather than
 *       continuous area integral; ignores obstacles and sensor connectivity.
 *     - Arithmetic averaging crossover can bias children toward the grid
 *       center unless mutation maintains spread.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why does `coveragePercent()` `break` once one sensor covers `(gx, gy)`?
 *     A1: Because a point only needs to be covered by at least one sensor;
 *         not double-counting overlaps forces GA to spread sensors apart.
 *     Q2: How are 5 sensor `(x, y)` pairs stored in a 1D vector `pos`?
 *     A2: Sensor `s` uses `pos[2*s]` for its x-coordinate and `pos[2*s + 1]`
 *         for its y-coordinate.
 *     Q3: Why is `hypot(dx, dy)` used?
 *     A3: `hypot(dx, dy)` computes `sqrt(dx^2 + dy^2)` cleanly and safely.
 *     Q4: What geometric pattern typically gives near-maximum coverage for 5
 *         sensors in a square?
 *     A4: A 5-on-a-die (quincunx) pattern: four sensors toward the four
 *         corners/quadrants and one in the middle.
 *     Q5: Why are coordinates clamped to `[0.0, GRID - 1.0]`?
 *     A5: To prevent mutation from pushing sensors outside the `[0, 9] x [0, 9]`
 *         target field.
 *     Q6: Can a single circle of radius 3.0 cover 100% of a 10x10 area?
 *     A6: No, one disk covers at most ~29 grid points; spreading 5 disks of
 *         radius 3.0 cleanly can cover up to 100% of the 100 grid points.
 *     Q7: How does this compare to P38 (PSO Sensor Placement)?
 *     A7: Both solve the exact same 5-sensor coverage problem: P34 uses RCGA
 *         crossover/mutation, while P38 uses PSO velocity updates.
 *     Q8: What happens if `RADIUS` increases to 8.0?
 *     A8: Fewer sensors are needed and coverage quickly saturates at 100%.
 *
 * 22. Key Takeaway:
 *     Real-coded Genetic Algorithms optimize 2D sensor layouts to maximize
 *     area coverage while naturally avoiding redundant sensor overlap.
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

const int SENSORS = 5;
const int GRID = 10;
const double RADIUS = 3.0;
const int POP_SIZE = 30, GENERATIONS = 60;

double coveragePercent(const vector<double>& pos) {
    int covered = 0;
    for (int gx = 0; gx < GRID; gx++) {
        for (int gy = 0; gy < GRID; gy++) {
            bool hit = false;
            for (int s = 0; s < SENSORS; s++) {
                double dx = gx - pos[2 * s];
                double dy = gy - pos[2 * s + 1];
                if (hypot(dx, dy) <= RADIUS) {
                    hit = true;
                    break;
                }
            }
            if (hit) covered++;
        }
    }
    return (covered * 100.0) / (GRID * GRID);
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<double>> pop(POP_SIZE, vector<double>(2 * SENSORS));
    for (int i = 0; i < POP_SIZE; i++) {
        for (int j = 0; j < 2 * SENSORS; j++) {
            pop[i][j] = (static_cast<double>(rand()) / RAND_MAX) * (GRID - 1);
        }
    }

    vector<double> best = pop[0];
    double bestCov = coveragePercent(best);

    for (int g = 1; g <= GENERATIONS; g++) {
        vector<vector<double>> next(POP_SIZE, vector<double>(2 * SENSORS));
        next[0] = best;
        for (int i = 1; i < POP_SIZE; i++) {
            int a = rand() % POP_SIZE, b = rand() % POP_SIZE;
            const vector<double>& p1 = (coveragePercent(pop[a]) >= coveragePercent(pop[b])) ? pop[a] : pop[b];
            a = rand() % POP_SIZE;
            b = rand() % POP_SIZE;
            const vector<double>& p2 = (coveragePercent(pop[a]) >= coveragePercent(pop[b])) ? pop[a] : pop[b];

            vector<double> child(2 * SENSORS);
            for (int j = 0; j < 2 * SENSORS; j++) {
                child[j] = 0.5 * (p1[j] + p2[j]);
                if ((static_cast<double>(rand()) / RAND_MAX) < 0.2) {
                    child[j] += ((static_cast<double>(rand()) / RAND_MAX) - 0.5) * 2.0;
                }
                child[j] = max(0.0, min(GRID - 1.0, child[j]));
            }
            next[i] = child;
            double cov = coveragePercent(child);
            if (cov > bestCov) {
                bestCov = cov;
                best = child;
            }
        }
        pop = next;
    }

    cout << "=== Wireless Sensor Network Placement (GA) ===" << endl;
    for (int s = 0; s < SENSORS; s++) {
        printf("  Sensor %d -> (%.2f, %.2f)\n", s + 1, best[2 * s], best[2 * s + 1]);
    }
    printf("Optimized Area Coverage: %.2f%%\n", bestCov);

    return 0;
}
