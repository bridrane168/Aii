/*
 * ============================================================================
 * 1. Program Title:
 *    Machine Learning Feature Selection using Ant Colony Optimization (ACO)
 *
 * 2. Problem Statement:
 *    A dataset contains 20 features (`0..19`) with predictive importance
 *    weights (informative features `6.0..9.0` vs. noisy features `0.0..0.3`).
 *    Use Ant Colony Optimization (ACO) where ants construct candidate feature
 *    subsets and update per-feature pheromones to maximize simulated
 *    classification accuracy minus a feature-count penalty.
 *
 * 3. Objective:
 *    To implement subset-selection ACO for dimensionality reduction in ML,
 *    reinforcing informative features through pheromone accumulation.
 *
 * 4. Algorithm Explanation:
 *    Each feature `f` maintains a scalar pheromone `pher[f]` (initially `1.0`).
 *    Over 40 iterations, 20 ants independently decide whether to include each
 *    feature `f` using probability `prob = pher[f] / (pher[f] + 1.0)`.
 *    Each ant's subset is scored by `evaluate()`, which computes capped
 *    accuracy `min(98.0, 50.0 + 0.75 * score) - 0.4 * cnt`. Afterward,
 *    pheromones decay by 30% (`* 0.7`), and each ant deposits `fits[k] / 50.0`
 *    onto every feature it selected.
 *
 * 5. AI Concepts:
 *    - Swarm Intelligence (ACO): Feature-level pheromone learning.
 *    - Dimensionality Reduction / Wrapper Feature Selection: Dropping noisy
 *      features to maximize accuracy and minimize subset size.
 *    - Probabilistic Inclusion Rule: `pher[f] / (pher[f] + 1.0)`.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Binary Subset ACO). It is
 *    appropriate for `2^20` feature-subset spaces where evolutionary/swarm
 *    feedback isolates high-value attributes.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize `pher[0..19] = 1.0`.
 *    2. For `it = 1` to `40`:
 *       a. Each of 20 ants constructs a 20-bit subset `sols[k]` by sampling
 *          each feature `f` with probability `pher[f] / (pher[f] + 1.0)`.
 *       b. Compute `fits[k] = evaluate(sols[k])` and update `bestSel`/`bestFit`.
 *       c. Evaporate all `pher[f] *= 0.7`.
 *       d. For each ant `k` and each selected feature `f` (`sols[k][f] == true`),
 *          add `fits[k] / 50.0` to `pher[f]`.
 *    3. Print selected feature indices, count out of 20, and best fitness score.
 *
 * 8. Mathematical Formulas:
 *    - Selection Probability : prob(f) = pher[f] / (pher[f] + 1.0)
 *    - Fitness Function      : Fitness = min(98.0, 50.0 + 0.75 * sum_sel importance[f]) - 0.4 * cnt
 *    - Pheromone Update      : pher[f] <- 0.7 * pher[f] + sum_{k : sols[k][f]} (fits[k] / 50.0)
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
 *     === ML Feature Selection (ACO) ===
 *     Selected Features: 0 1 2 3 4 5 6 7 8 9 10 13 14 15 16 17 18 19 
 *     Count: 18 / 20 | Fitness Score: 90.80
 *
 * 13. Sample Execution Explanation:
 *     Because all 20 ants deposit `fits[k] / 50.0` (~1.8) onto every feature
 *     they include, both high-importance features and hitchhiking low-weight
 *     features accumulate pheromone together. The algorithm finds a high-
 *     accuracy subset (reaching the 98% accuracy cap) with ~14-18 features
 *     and a fitness score around ~90-92.
 *
 * 14. Important Variables:
 *     - FEATURES (20), ANTS (20), ITERS (40).
 *     - importance[20]: Feature weights.
 *     - pher[20]      : Pheromone trail strength per feature.
 *     - bestSel[20], bestFit: Best feature mask and fitness score found.
 *
 * 15. Functions:
 *     - evaluate(sel): Computes accuracy minus `0.4 * cnt` penalty (0 if empty).
 *     - main(): Executes 40 ACO iterations and displays selected features.
 *
 * 16. Code Working:
 *     Added `srand(time(nullptr))`. Note that `pher[f] / (pher[f] + 1.0)` maps
 *     `pher = 1.0` to `0.5` initially and grows smoothly toward `1.0` as
 *     pheromone accumulates, never exceeding `1.0`.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * K * F), where T = 40 iterations,
 *       K = 20 ants, and F = 20 features.
 *
 * 18. Space Complexity:
 *     - O(K * F) for storing ant solutions `sols[20][20]` and `pher[20]`.
 *
 * 19. Applications:
 *     - Wrapper feature selection for classification/regression datasets.
 *     - Gene biomarker selection in bioinformatics.
 *     - Attribute reduction in intrusion detection systems.
 *
 * 20. Limitations:
 *     - Because every ant (not only the top/elite ants) deposits `fits[k]/50`
 *       onto all features it picked, noisy features can hitchhike along with
 *       good subsets unless only elite ants or heuristic weights `importance[f]`
 *       are used.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: How is probability `prob = pher[f] / (pher[f] + 1.0)` bounded?
 *     A1: Since `pher[f] >= 0`, `prob` always lies strictly in `[0, 1)`.
 *     Q2: What is the initial selection probability of each feature when `pher[f]=1`?
 *     A2: `1.0 / (1.0 + 1.0) = 0.5` (50% unbiased initial exploration).
 *     Q3: Why does `evaluate()` return `0` when `cnt == 0`?
 *     A3: An empty feature set cannot make predictions and must receive zero fitness.
 *     Q4: What is the "hitchhiking" limitation in simple subset ACO?
 *     A4: Irrelevant features that happen to appear alongside strong features
 *         in a high-scoring ant also receive pheromone deposits.
 *     Q5: How could we fix hitchhiking in Feature Selection ACO?
 *     A5: Deposit pheromone ONLY for the iteration-best / global-best ant, or
 *         multiply by a heuristic filter score (e.g., mutual information).
 *     Q6: Compare P32 (GA), P44 (BPSO), and P55 (ACO) for Feature Selection.
 *     A6: P32 uses crossover + bit-flip, P44 uses sigmoid velocity, and P55
 *         uses per-feature pheromone probabilities.
 *     Q7: Why is `- 0.4 * cnt` included in `evaluate()`?
 *     A7: To reward smaller subsets once accuracy saturates at `98.0%`.
 *     Q8: What is the optimal fitness for selecting the 9 informative features?
 *     A8: `98.0 - 0.4 * 9 = 94.40`.
 *
 * 22. Key Takeaway:
 *     Subset ACO uses per-feature pheromone probabilities to search `2^F`
 *     feature combinations, though elite-only deposition helps prevent noisy
 *     features from hitchhiking.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <algorithm>

using namespace std;

const int FEATURES = 20, ANTS = 20, ITERS = 40;

vector<double> importance = {
    8.5, 0.2, 7.0, 0.1, 9.0, 0.0, 6.5, 0.3, 8.0, 0.1,
    7.5, 0.0, 0.2, 8.8, 0.1, 6.0, 0.0, 7.2, 0.3, 0.1
};

double evaluate(const vector<bool>& sel) {
    double score = 0.0;
    int cnt = 0;
    for (int f = 0; f < FEATURES; f++) {
        if (sel[f]) {
            score += importance[f];
            cnt++;
        }
    }
    if (cnt == 0) return 0.0;
    return min(98.0, 50.0 + score * 0.75) - 0.4 * cnt;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<double> pher(FEATURES, 1.0);
    vector<bool> bestSel(FEATURES, false);
    double bestFit = -1.0;

    for (int it = 1; it <= ITERS; it++) {
        vector<vector<bool>> sols(ANTS, vector<bool>(FEATURES));
        vector<double> fits(ANTS);

        for (int k = 0; k < ANTS; k++) {
            for (int f = 0; f < FEATURES; f++) {
                double prob = pher[f] / (pher[f] + 1.0);
                sols[k][f] = (static_cast<double>(rand()) / RAND_MAX) < prob;
            }
            fits[k] = evaluate(sols[k]);
            if (fits[k] > bestFit) {
                bestFit = fits[k];
                bestSel = sols[k];
            }
        }
        for (int f = 0; f < FEATURES; f++) {
            pher[f] *= 0.7;
        }
        for (int k = 0; k < ANTS; k++) {
            double dep = fits[k] / 50.0;
            for (int f = 0; f < FEATURES; f++) {
                if (sols[k][f]) pher[f] += dep;
            }
        }
    }

    int cnt = 0;
    cout << "=== ML Feature Selection (ACO) ===" << endl;
    cout << "Selected Features: ";
    for (int f = 0; f < FEATURES; f++) {
        if (bestSel[f]) {
            cout << f << " ";
            cnt++;
        }
    }
    printf("\nCount: %d / %d | Fitness Score: %.2f\n", cnt, FEATURES, bestFit);

    return 0;
}
