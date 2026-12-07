/*
 * ============================================================================
 * 1. Program Title:
 *    ML Feature Selection using Binary Particle Swarm Optimization (BPSO)
 *
 * 2. Problem Statement:
 *    A dataset has 20 features (`0..19`) with varying importance weights (most
 *    informative features have weights `6.0..9.0`; noisy features have weights
 *    `0.0..0.3`). Use Binary Particle Swarm Optimization (BPSO) with a sigmoid
 *    velocity transfer function to select a compact feature subset maximizing
 *    simulated classification accuracy minus feature-count penalty.
 *
 * 3. Objective:
 *    To implement Kennedy & Eberhart's Binary PSO (BPSO) using sigmoid
 *    probability mapping for discrete `0/1` feature selection.
 *
 * 4. Algorithm Explanation:
 *    Unlike standard continuous PSO, in Binary PSO particle positions `pos[i][f]`
 *    are binary `{0, 1}`. Velocities `vel[i][f]` remain real-valued and are
 *    updated normally using `pBest` and `gBest`. Instead of adding `vel` to
 *    `pos`, the sigmoid transfer function `sig = 1 / (1 + exp(-vel))` converts
 *    velocity into the probability that `pos[i][f]` becomes `1`, sampling
 *    `1` if `rand() / RAND_MAX < sig` else `0`.
 *
 * 5. AI Concepts:
 *    - Binary Particle Swarm Optimization (BPSO): Discrete `0/1` swarm search.
 *    - Sigmoid Transfer Function: Mapping real velocities `(-inf, +inf)` to
 *      flip/selection probabilities `(0, 1)`.
 *    - Feature Selection & Parsimony: Balancing predictive power vs. subset size.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Binary PSO). It is appropriate
 *    for binary subset selection over `2^20` combinations, allowing swarm-based
 *    search directly in `{0, 1}^20` without crossover operators.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize 25 particles with random binary masks in
 *       `{0, 1}^20` and random velocities in `[-1.0, +1.0]`.
 *    2. Evaluate initial `pBest` and `gBest` using `fitness()`.
 *    3. For `it = 1` to `50`:
 *       a. For each particle `i` and feature `f = 0..19`:
 *          - Update real velocity `vel[i][f]` via `W=0.7, C1=1.5, C2=1.5`.
 *          - Compute `sig = 1.0 / (1.0 + exp(-vel[i][f]))`.
 *          - Set `pos[i][f] = 1` if uniform random `[0, 1) < sig`, else `0`.
 *       b. Evaluate `val = fitness(pos[i])`; update `pBest[i]` and `gBest`.
 *    4. Print selected feature indices, count out of 20, and fitness score.
 *
 * 8. Mathematical Formulas:
 *    - Velocity Update:
 *        v_{i,f} = 0.7*v_{i,f} + 1.5*r1*(pBest_{i,f} - x_{i,f}) + 1.5*r2*(gBest_f - x_{i,f})
 *    - Sigmoid Transfer Function:
 *        S(v) = 1 / (1 + e^{-v})
 *    - Position Bit Sampling:
 *        x_{i,f} = 1  if rand(0,1) < S(v_{i,f}),  else 0
 *    - Fitness:
 *        Fitness(x) = min(98.0, 50.0 + 0.75 * sum(x[f]*importance[f])) - 0.4 * count
 *
 * 9. Input Format:
 *    None (20 feature importance weights are predefined).
 *
 * 10. Output Format:
 *     Prints `Selected Features: <indices>`, `Count: <k> / 20 | Fitness Score: <val>`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Feature Selection (Binary PSO) ===
 *     Selected Features: 0 2 4 6 8 10 13 15 17 
 *     Count: 9 / 20 | Fitness Score: 94.40
 *
 * 13. Sample Execution Explanation:
 *     Informative features {0, 2, 4, 6, 8, 10, 13, 15, 17} have weights
 *     `6.0..9.0` summing to 68.5, hitting the 98.0% accuracy cap with a
 *     `0.4 * 9 = 3.6` penalty for an optimal score of `94.40`. Sigmoid
 *     velocities push noisy features (`0.0..0.3`) toward probability 0 (with
 *     stochastic runs occasionally keeping 1 extra feature near `94.00`).
 *
 * 14. Important Variables:
 *     - FEATURES (20), SWARM (25), ITERS (50).
 *     - importance[20]   : Feature predictive weights.
 *     - pos[][], pBest[][], gBest[]: Binary `{0, 1}` feature masks.
 *     - vel[][]          : Continuous velocities driving sigmoid probabilities.
 *
 * 15. Functions:
 *     - fitness(bin): Computes capped accuracy minus `0.4 * cnt` penalty.
 *     - main(): Runs 50 BPSO iterations and prints the winning feature subset.
 *
 * 16. Code Working:
 *     Because `vel[i][f]` is positive when `pBest`/`gBest` equal `1` and `pos`
 *     is `0`, `sig = 1 / (1 + exp(-vel))` rises above `0.5`, increasing the
 *     chance that bit `f` flips to `1`. Conversely, negative velocity drives
 *     `sig` toward `0`, excluding noisy features (`0.0..0.3`).
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * S * F), where T = 50 iterations,
 *       S = 25 particles, and F = 20 features.
 *
 * 18. Space Complexity:
 *     - O(S * F) for `pos`, `vel`, and `pBest` matrices.
 *
 * 19. Applications:
 *     - ML feature selection and bioinformatics gene selection.
 *     - Binary knapsack and unit commitment problems.
 *     - Network sensor on/off scheduling.
 *
 * 20. Limitations:
 *     - Without velocity clamping (`V_max`, e.g., `[-4, 4]`), large velocities
 *       make `sig` saturate near `0` or `1`, reducing bit-flip exploration.
 *     - Simulated additive fitness ignores feature correlation/redundancy.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is the key difference between standard PSO and Binary PSO (BPSO)?
 *     A1: In BPSO, positions are binary `{0, 1}` and velocity determines the
 *         probability of a bit being `1` via a sigmoid transfer function.
 *     Q2: What does `sig = 1.0 / (1.0 + exp(-vel))` produce when `vel = 0`?
 *     A2: `sig = 0.5`, meaning a 50% chance of `1` and 50% chance of `0`.
 *     Q3: What happens as `vel` becomes very positive vs. very negative?
 *     A3: Very positive `vel` pushes `sig -> 1` (feature selected); very
 *         negative `vel` pushes `sig -> 0` (feature excluded).
 *     Q4: Why is `0.4 * cnt` subtracted in `fitness()`?
 *     A4: To penalize unnecessary features so noisy weights (`0.0..0.3`) are
 *         excluded rather than kept.
 *     Q5: Compare P32 (GA), P44 (BPSO), and P55 (ACO) for Feature Selection.
 *     A5: All solve the same 20-feature problem: GA uses crossover + bit-flip,
 *         BPSO uses sigmoid velocity sampling, and ACO uses per-feature pheromones.
 *     Q6: What does `if (cnt == 0) return 0;` prevent?
 *     A6: Selecting an empty feature subset (`0` features).
 *     Q7: Why is BPSO called a wrapper feature selector?
 *     A7: Because it searches candidate subsets directly using the model's
 *         performance score (`fitness`) as feedback.
 *     Q8: What happens if we clamp `vel` in `[-6, 6]`?
 *     A8: Prevents sigmoid saturation (`exp(-vel)` underflow/overflow) and keeps
 *         a small minimum mutation probability for bits.
 *
 * 22. Key Takeaway:
 *     Binary PSO adapts swarm intelligence to discrete `{0, 1}` selection
 *     using a sigmoid function to turn continuous velocities into bit probabilities.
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

const int FEATURES = 20, SWARM = 25, ITERS = 50;

vector<double> importance = {
    8.5, 0.2, 7.0, 0.1, 9.0, 0.0, 6.5, 0.3, 8.0, 0.1,
    7.5, 0.0, 0.2, 8.8, 0.1, 6.0, 0.0, 7.2, 0.3, 0.1
};

double fitness(const vector<int>& bin) {
    double score = 0.0;
    int cnt = 0;
    for (int f = 0; f < FEATURES; f++) {
        if (bin[f] == 1) {
            score += importance[f];
            cnt++;
        }
    }
    if (cnt == 0) return 0.0;
    return min(98.0, 50.0 + score * 0.75) - 0.4 * cnt;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<int>> pos(SWARM, vector<int>(FEATURES));
    vector<vector<double>> vel(SWARM, vector<double>(FEATURES));
    vector<vector<int>> pBest(SWARM, vector<int>(FEATURES));
    vector<double> pBestVal(SWARM);
    vector<int> gBest(FEATURES);
    double gBestVal = -1.0;

    for (int i = 0; i < SWARM; i++) {
        for (int f = 0; f < FEATURES; f++) {
            pos[i][f] = rand() % 2;
            vel[i][f] = ((static_cast<double>(rand()) / RAND_MAX) - 0.5) * 2.0;
            pBest[i][f] = pos[i][f];
        }
        pBestVal[i] = fitness(pos[i]);
        if (pBestVal[i] > gBestVal) {
            gBestVal = pBestVal[i];
            gBest = pBest[i];
        }
    }

    for (int it = 1; it <= ITERS; it++) {
        for (int i = 0; i < SWARM; i++) {
            for (int f = 0; f < FEATURES; f++) {
                double r1 = static_cast<double>(rand()) / RAND_MAX;
                double r2 = static_cast<double>(rand()) / RAND_MAX;
                vel[i][f] = 0.7 * vel[i][f]
                          + 1.5 * r1 * (pBest[i][f] - pos[i][f])
                          + 1.5 * r2 * (gBest[f] - pos[i][f]);
                double sig = 1.0 / (1.0 + exp(-vel[i][f]));
                pos[i][f] = ((static_cast<double>(rand()) / RAND_MAX) < sig) ? 1 : 0;
            }
            double val = fitness(pos[i]);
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

    int cnt = 0;
    cout << "=== Feature Selection (Binary PSO) ===" << endl;
    cout << "Selected Features: ";
    for (int f = 0; f < FEATURES; f++) {
        if (gBest[f] == 1) {
            cout << f << " ";
            cnt++;
        }
    }
    printf("\nCount: %d / %d | Fitness Score: %.2f\n", cnt, FEATURES, gBestVal);

    return 0;
}
