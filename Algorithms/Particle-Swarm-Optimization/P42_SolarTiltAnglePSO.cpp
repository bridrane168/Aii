/*
 * ============================================================================
 * 1. Program Title:
 *    Solar Panel Tilt Angle Optimization using Particle Swarm Optimization (PSO)
 *
 * 2. Problem Statement:
 *    A solar photovoltaic (PV) panel can be tilted between `0.0` and `90.0`
 *    degrees from horizontal. Given a sun elevation angle of `58.0` degrees,
 *    estimated solar energy generation is modeled as `100.0 * sin(angle + 58)`.
 *    Find the optimal tilt angle maximizing solar energy generation using PSO.
 *
 * 3. Objective:
 *    To demonstrate 1D continuous Particle Swarm Optimization (PSO) for
 *    maximizing renewable solar energy output.
 *
 * 4. Algorithm Explanation:
 *    A swarm of 15 particles explores the 1D interval `[0.0, 90.0]` degrees.
 *    Each particle stores its scalar tilt angle `pos[i]`, velocity `vel[i]`,
 *    and personal best `pBest[i]`, while `gBest` holds the highest-energy
 *    angle found by the swarm. Across 40 iterations, velocity updates steer
 *    particles smoothly toward `90 - 58 = 32.00` degrees where `sin(90 deg) = 1`
 *    yields maximum `100.00 kWh`.
 *
 * 5. AI Concepts:
 *    - Swarm Intelligence (PSO): Cooperative 1D continuous optimization.
 *    - Derivative-Free Maximization: Finding the peak of a trigonometric
 *      objective without computing analytical derivatives.
 *    - Boundary Clamping: Restricting tilt angles within `[0, 90]` degrees.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (1D Continuous PSO). It is
 *    appropriate because PSO optimizes nonlinear continuous functions directly
 *    from objective evaluations (`solarEnergy(angle)`).
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize 15 particles with random angles in `[0, 90]`
 *       and velocities in `[-3.0, +3.0]`.
 *    2. Evaluate initial `pBest` and `gBest`, printing `Initial Best Energy`.
 *    3. For `it = 1` to `40`:
 *       a. Update velocity `vel[i]` with inertia `0.7` and cognitive/social
 *          weights `1.5`.
 *       b. Update position `pos[i]` clamped to `[0.0, 90.0]`.
 *       c. Evaluate `val = solarEnergy(pos[i])`; update `pBest[i]` and `gBest`
 *          when `val` increases.
 *    4. Print `Optimal Tilt Angle` and `Maximum Estimated Solar Energy`.
 *
 * 8. Mathematical Formulas:
 *    - Radians Conversion : rad = (pi / 180) * (angle + SUN_ELEVATION)
 *    - Solar Energy Model : E(angle) = max(0, 100.0 * sin(rad))
 *    - Theoretical Peak   : angle + 58 = 90  ==>  angle = 32.00 deg, E = 100.00 kWh
 *    - Velocity Update    : v = 0.7*v + 1.5*r1*(pBest - pos) + 1.5*r2*(gBest - pos)
 *
 * 9. Input Format:
 *    None (`SUN_ELEVATION = 58.0` degrees and `[0, 90]` tilt range are predefined).
 *
 * 10. Output Format:
 *     Prints `Initial Best Energy`, `Optimal Tilt Angle` (degrees), and
 *     `Maximum Estimated Solar Energy` (kWh).
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     Initial Best Energy: 99.94 kWh at 29.98 deg
 *     === Solar Panel Tilt Angle Optimization (PSO) ===
 *     Optimal Tilt Angle: 32.00 deg
 *     Maximum Estimated Solar Energy: 100.00 kWh
 *
 * 13. Sample Execution Explanation:
 *     With `SUN_ELEVATION = 58.0` deg, sunlight strikes the panel
 *     perpendicularly (90 deg incidence) when `tilt = 90 - 58 = 32.00` deg.
 *     Particles quickly home in on `32.00` degrees, reaching `100.00 kWh`.
 *
 * 14. Important Variables:
 *     - SWARM (15), ITERS (40), SUN_ELEVATION (58.0).
 *     - pos[], vel[], pBest[], pBestVal[]: 1D vectors of swarm state.
 *     - gBest, gBestVal                  : Global best tilt angle and energy.
 *
 * 15. Functions:
 *     - solarEnergy(angle): Computes estimated solar energy in kWh from tilt angle.
 *     - main(): Runs 40 iterations of 1D PSO and outputs optimal tilt & kWh.
 *
 * 16. Code Working:
 *     Notice the problem is 1-dimensional, so `pos`, `vel`, and `pBest` are
 *     flat `vector<double>` arrays rather than 2D matrices, making the PSO
 *     loop concise and easy to read for viva preparation.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * S), where T = 40 iterations and
 *       S = 15 particles (1D search space).
 *
 * 18. Space Complexity:
 *     - O(S) for the 1D particle vectors.
 *
 * 19. Applications:
 *     - Automated solar tracker tilt control and PV farm orientation.
 *     - Maximum Power Point Tracking (MPPT) in solar inverters using PSO.
 *     - Wind turbine blade pitch angle optimization.
 *
 * 20. Limitations:
 *     - Assumes clear-sky sinusoidal irradiance at a single fixed sun elevation
 *       rather than seasonal/hourly solar path integration.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why is `32.00 deg` the optimal tilt angle when `SUN_ELEVATION = 58.0`?
 *     A1: Because `sin(angle + 58 deg)` reaches its maximum `1.0` when
 *         `angle + 58 = 90`, i.e., `angle = 32.0` degrees (perpendicular rays).
 *     Q2: Why do we convert degrees to radians before calling `sin()`?
 *     A2: C++ `<cmath>` trigonometric functions (`sin`, `cos`) expect angles in
 *         radians (`degrees * pi / 180`), not degrees.
 *     Q3: Why is `gBestVal` initialized to `-1`?
 *     A3: Because solar energy is maximized (`val > gBestVal`), so `-1` is
 *         strictly below any non-negative energy output.
 *     Q4: Why is this a great introductory PSO example?
 *     A4: It uses a 1D search space with an intuitive physical meaning and a
 *         known exact optimum (`32.00 deg`, `100.00 kWh`) to verify convergence.
 *     Q5: What happens if a particle overshoots past 90 degrees?
 *     A5: `max(0.0, min(90.0, ...))` clamps it back to the physical `[0, 90]` range.
 *     Q6: What is MPPT in solar systems, and why is PSO used for it?
 *     A6: Maximum Power Point Tracking under partial shading creates multiple
 *         local peaks on the P-V curve, where PSO avoids getting stuck unlike
 *         simple Perturb-and-Observe.
 *     Q7: How many function evaluations does this program perform?
 *     A7: `15 + 40 * 15 = 615` evaluations of `solarEnergy()`.
 *     Q8: What if `SUN_ELEVATION` changed to `45.0` degrees?
 *     A8: The optimal tilt angle would shift to `90 - 45 = 45.00` degrees.
 *
 * 22. Key Takeaway:
 *     1D Particle Swarm Optimization quickly locates the peak of nonlinear
 *     energy curves without needing calculus derivatives.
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

const int SWARM = 15, ITERS = 40;
const double SUN_ELEVATION = 58.0; // Optimal incidence at 90 - 58 = 32 deg

double solarEnergy(double angle) {
    double rad = (3.14159265358979323846 / 180.0) * (angle + SUN_ELEVATION);
    return max(0.0, 100.0 * sin(rad));
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<double> pos(SWARM);
    vector<double> vel(SWARM);
    vector<double> pBest(SWARM);
    vector<double> pBestVal(SWARM);
    double gBest = 0.0, gBestVal = -1.0;

    for (int i = 0; i < SWARM; i++) {
        pos[i] = (static_cast<double>(rand()) / RAND_MAX) * 90.0;
        vel[i] = ((static_cast<double>(rand()) / RAND_MAX) - 0.5) * 6.0;
        pBest[i] = pos[i];
        pBestVal[i] = solarEnergy(pos[i]);
        if (pBestVal[i] > gBestVal) {
            gBestVal = pBestVal[i];
            gBest = pBest[i];
        }
    }
    printf("Initial Best Energy: %.2f kWh at %.2f deg\n", gBestVal, gBest);

    for (int it = 1; it <= ITERS; it++) {
        for (int i = 0; i < SWARM; i++) {
            double r1 = static_cast<double>(rand()) / RAND_MAX;
            double r2 = static_cast<double>(rand()) / RAND_MAX;
            vel[i] = 0.7 * vel[i] + 1.5 * r1 * (pBest[i] - pos[i]) + 1.5 * r2 * (gBest - pos[i]);
            pos[i] = max(0.0, min(90.0, pos[i] + vel[i]));
            double val = solarEnergy(pos[i]);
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

    cout << "=== Solar Panel Tilt Angle Optimization (PSO) ===" << endl;
    printf("Optimal Tilt Angle: %.2f deg\n", gBest);
    printf("Maximum Estimated Solar Energy: %.2f kWh\n", gBestVal);

    return 0;
}
