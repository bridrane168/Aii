/*
 * ============================================================================
 * 1. Program Title:
 *    Neural Network Hyperparameter Optimization using PSO
 *
 * 2. Problem Statement:
 *    Tune 4 neural network hyperparameters within continuous/bounded ranges:
 *      - Learning Rate  (`lr`)      : [0.0005, 0.05]
 *      - Hidden Neurons (`neurons`) : [16, 256] (rounded integer)
 *      - Batch Size     (`batch`)   : [16, 128] (rounded integer)
 *      - Hidden Layers  (`layers`)  : [1, 5]    (rounded integer)
 *    Maximize simulated validation accuracy using Particle Swarm Optimization.
 *
 * 3. Objective:
 *    To apply mixed continuous-integer Particle Swarm Optimization (PSO) to
 *    AutoML neural network hyperparameter tuning.
 *
 * 4. Algorithm Explanation:
 *    Each particle moves in a 4D hyper-rectangle defined by `minB[0..3]` and
 *    `maxB[0..3]`. During evaluation in `accuracy()`, `lr = p[0]` stays real-
 *    valued while `neurons`, `batch`, and `layers` are rounded via `llround()`.
 *    The surrogate accuracy peaks at `96.0%` around `(lr=0.002, neurons=128,
 *    batch=32, layers=3)` and drops linearly with distance from those sweet
 *    spots. Over 40 iterations of 20 particles, PSO steers `gBest` toward peak
 *    accuracy.
 *
 * 5. AI Concepts:
 *    - AutoML / Hyperparameter Optimization: Searching network architecture
 *      and optimizer settings automatically.
 *    - Swarm Intelligence (PSO): Mixed continuous-discrete search via rounding.
 *    - Surrogate Objective Modeling: Fast evaluation proxy for validation score.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (4D Continuous PSO). It is
 *    appropriate because hyperparameters include continuous learning rates and
 *    wide integer ranges (`16..256`) where grid search is expensive.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize 20 particles randomly within `[minB[d], maxB[d]]`
 *       with zero initial velocities.
 *    2. Evaluate `accuracy()` for each particle, initialize `pBest` and `gBest`,
 *       and print `Initial Best Accuracy`.
 *    3. For `it = 1` to `40`:
 *       a. Update velocity (`W=0.7, C1=1.5, C2=1.5`) and clamped position
 *          (`[minB[d], maxB[d]]`) for each dimension `d = 0..3`.
 *       b. Evaluate `val = accuracy(pos[i])`.
 *       c. Update `pBest[i]` and `gBest` whenever `val` improves.
 *    4. Print optimal Learning Rate, rounded Hidden Neurons, Batch Size,
 *       Hidden Layers, and `Optimized Validation Accuracy`.
 *
 * 8. Mathematical Formulas:
 *    - Surrogate Accuracy Model:
 *        score = 96.0 - 150*|lr - 0.002| - 0.04*|neurons - 128|
 *                     - 0.05*|batch - 32| - 1.5*|layers - 3|
 *        accuracy = clamp(score, 50.0, 99.0)
 *    - Velocity Update:
 *        v = 0.7*v + 1.5*r1*(pBest - pos) + 1.5*r2*(gBest - pos)
 *
 * 9. Input Format:
 *    None (hyperparameter bounds and accuracy landscape are predefined).
 *
 * 10. Output Format:
 *     Prints `Initial Best Accuracy`, tuned `Learning Rate`, `Hidden Neurons`,
 *     `Batch Size`, `Hidden Layers`, and `Optimized Validation Accuracy`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     Initial Best Accuracy: 90.08%
 *     === Neural Network Hyperparameter Optimization (PSO) ===
 *       Learning Rate : 0.00232
 *       Hidden Neurons: 128
 *       Batch Size    : 32
 *       Hidden Layers : 3
 *     Optimized Validation Accuracy: 95.95%
 *
 * 13. Sample Execution Explanation:
 *     Initial random particles start around ~85-90% accuracy. Over 40 PSO
 *     iterations, particles converge onto `neurons = 128`, `batch = 32`,
 *     `layers = 3`, and `lr ~ 0.002`, pushing validation accuracy near the
 *     theoretical peak of `96.00%`.
 *
 * 14. Important Variables:
 *     - DIM (4), SWARM (20), ITERS (40).
 *     - minB[], maxB[]    : Lower and upper hyperparameter bounds.
 *     - pos[][], vel[][]  : Particle hyperparameter vectors and velocities.
 *     - pBest[][], gBest[]: Personal best and global best tuples.
 *
 * 15. Functions:
 *     - accuracy(p): Decodes continuous/rounded hyperparameters and returns
 *       clamped validation accuracy in `[50.0, 99.0]`.
 *     - main(): Executes 40 PSO iterations and displays the tuned configuration.
 *
 * 16. Code Working:
 *     Using distinct `minB[d]` and `maxB[d]` per dimension lets one clean PSO
 *     loop optimize heterogeneous scales (`0.0005..0.05` alongside `16..256`)
 *     without extra normalization code.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * S * D), where T = 40 iterations,
 *       S = 20 particles, and D = 4 hyperparameters.
 *
 * 18. Space Complexity:
 *     - O(S * D) for `pos`, `vel`, and `pBest` matrices.
 *
 * 19. Applications:
 *     - Deep Neural Network and CNN hyperparameter tuning.
 *     - Random Forest / XGBoost / SVM parameter optimization.
 *     - Automated ML model selection pipelines.
 *
 * 20. Limitations:
 *     - Simulated analytical objective rather than training a real neural network.
 *     - Because `lr` has range ~0.05 while `neurons` has range ~240, a uniform
 *       `lr` initialization can spend many evaluations in suboptimal high-lr
 *       regions compared to log-uniform sampling (`log10(lr)`).
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: How does this PSO handle both continuous (`lr`) and integer (`neurons`,
 *         `batch`, `layers`) hyperparameters?
 *     A1: All 4 dimensions move continuously in PSO, and `llround()` rounds the
 *         3 integer parameters inside `accuracy()` and at output.
 *     Q2: What is the theoretical maximum accuracy in `accuracy()`?
 *     A2: `96.00%` when `lr = 0.002`, `neurons = 128`, `batch = 32`, `layers = 3`.
 *     Q3: Why is `vel[i][d]` initialized to `0` here?
 *     A3: Zero initial velocity lets particles start moving purely from their
 *         first cognitive/social pull toward the best initial random particle.
 *     Q4: Why is `abs(lr - 0.002)` multiplied by `150.0` while `abs(neurons - 128)`
 *         is multiplied by `0.04`?
 *     A4: To scale very small learning-rate differences (~0.01) to a comparable
 *         accuracy impact as neuron count differences (~100).
 *     Q5: How could learning-rate search be improved in real AutoML?
 *     A5: Search `log10(lr)` instead of linear `lr` so values like `0.001..0.01`
 *         get equal resolution to `0.01..0.05`.
 *     Q6: How does this differ from P33 (Hyperparameter Tuning GA)?
 *     A6: P33 picks from small discrete lists, whereas P43 searches continuous
 *         bounded ranges `[minB, maxB]` via PSO.
 *     Q7: What happens if a particle's `lr` goes negative due to velocity?
 *     A7: `max(minB[0], ...)` clamps it safely back to `0.0005`.
 *     Q8: Why is PSO popular for hyperparameter tuning?
 *     A8: It requires no gradients of validation accuracy with respect to
 *         hyperparameters and needs few tuning parameters itself.
 *
 * 22. Key Takeaway:
 *     PSO can tune mixed continuous and integer neural network hyperparameters
 *     simultaneously inside per-dimension box bounds.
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

const int DIM = 4, SWARM = 20, ITERS = 40;

vector<double> minB = { 0.0005, 16, 16, 1 };
vector<double> maxB = { 0.05,   256, 128, 5 };

double accuracy(const vector<double>& p) {
    double lr = p[0];
    int neurons = static_cast<int>(llround(p[1]));
    int batch = static_cast<int>(llround(p[2]));
    int layers = static_cast<int>(llround(p[3]));

    double score = 96.0
                 - abs(lr - 0.002) * 150.0
                 - abs(neurons - 128) * 0.04
                 - abs(batch - 32) * 0.05
                 - abs(layers - 3) * 1.5;
    return max(50.0, min(99.0, score));
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<double>> pos(SWARM, vector<double>(DIM));
    vector<vector<double>> vel(SWARM, vector<double>(DIM, 0.0));
    vector<vector<double>> pBest(SWARM, vector<double>(DIM));
    vector<double> pBestVal(SWARM);
    vector<double> gBest(DIM);
    double gBestVal = -1.0;

    for (int i = 0; i < SWARM; i++) {
        for (int d = 0; d < DIM; d++) {
            pos[i][d] = minB[d] + (static_cast<double>(rand()) / RAND_MAX) * (maxB[d] - minB[d]);
            pBest[i][d] = pos[i][d];
        }
        pBestVal[i] = accuracy(pos[i]);
        if (pBestVal[i] > gBestVal) {
            gBestVal = pBestVal[i];
            gBest = pBest[i];
        }
    }
    printf("Initial Best Accuracy: %.2f%%\n", gBestVal);

    for (int it = 1; it <= ITERS; it++) {
        for (int i = 0; i < SWARM; i++) {
            for (int d = 0; d < DIM; d++) {
                double r1 = static_cast<double>(rand()) / RAND_MAX;
                double r2 = static_cast<double>(rand()) / RAND_MAX;
                vel[i][d] = 0.7 * vel[i][d]
                          + 1.5 * r1 * (pBest[i][d] - pos[i][d])
                          + 1.5 * r2 * (gBest[d] - pos[i][d]);
                pos[i][d] = max(minB[d], min(maxB[d], pos[i][d] + vel[i][d]));
            }
            double val = accuracy(pos[i]);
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

    cout << "=== Neural Network Hyperparameter Optimization (PSO) ===" << endl;
    printf("  Learning Rate : %.5f\n", gBest[0]);
    cout << "  Hidden Neurons: " << llround(gBest[1]) << endl;
    cout << "  Batch Size    : " << llround(gBest[2]) << endl;
    cout << "  Hidden Layers : " << llround(gBest[3]) << endl;
    printf("Optimized Validation Accuracy: %.2f%%\n", gBestVal);

    return 0;
}
