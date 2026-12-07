/*
 * ============================================================================
 * 1. Program Title:
 *    Machine Learning Feature Selection using Binary Genetic Algorithm
 *
 * 2. Problem Statement:
 *    A machine learning dataset contains 20 features (`0..19`) with varying
 *    predictive importance weights (several are noisy or irrelevant with
 *    weights `0.0..0.3`, while informative features have weights `6.0..9.0`).
 *    Represent a feature subset as a 20-bit binary chromosome (`1`=selected,
 *    `0`=excluded) and use a Genetic Algorithm to maximize simulated
 *    classification accuracy while penalizing excessive feature count.
 *
 * 3. Objective:
 *    To perform dimensionality reduction via Binary Genetic Algorithm wrapper
 *    search, selecting only informative features while discarding noisy ones.
 *
 * 4. Algorithm Explanation:
 *    Each individual is a binary vector of length 20 (`0` or `1`).
 *    `evaluateFitness()` sums importance weights of selected features to model
 *    classification accuracy `min(98.0, 50.0 + score * 0.75)` and subtracts a
 *    parsimony penalty `0.4 * count` for every chosen feature. Over 60
 *    generations of size 30, tournament selection, single-point crossover,
 *    bit-flip mutation (`1 - child[f]` at rate 0.08), and elitism select the
 *    lean, high-accuracy subset.
 *
 * 5. AI Concepts:
 *    - Feature Selection / Dimensionality Reduction: Removing redundant/noisy
 *      attributes to prevent overfitting and speed up ML training.
 *    - Binary Chromosome Encoding: Bitstrings naturally represent subset inclusion.
 *    - Multi-Objective Fitness Scalarization: Balancing accuracy maximization
 *      against feature-count parsimony (`accuracy - 0.4 * count`).
 *
 * 6. Searching Technique:
 *    Evolutionary Metaheuristic Search (Binary Genetic Algorithm). It is
 *    appropriate because evaluating all `2^20 = 1,048,576` feature subsets
 *    (or `2^1000` in real datasets) exhaustively is computationally prohibitive.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize 30 random 20-bit binary chromosomes.
 *    2. Evaluate `best` and `bestFit = evaluateFitness(best)`.
 *    3. For `g = 1` to `60`:
 *       a. Copy `best` to `next[0]` (elitism).
 *       b. For `i = 1..29`:
 *          - Pick `p1`, `p2` via tournament selection (higher fitness wins).
 *          - Apply single-point crossover at random `pt` in `0..19`.
 *          - Flip each bit (`1 - child[f]`) with probability 0.08.
 *          - Update `best`/`bestFit` if `evaluateFitness(child)` improves.
 *       c. Set `pop = next`.
 *    4. Print the indices of selected features (`best[f] == 1`), total count
 *       out of 20, and best fitness score.
 *
 * 8. Mathematical Formulas:
 *    - Sum of Selected Importance: score = sum_{f=0}^{19} chrom[f] * importance[f]
 *    - Selected Count           : count = sum_{f=0}^{19} chrom[f]
 *    - Simulated Accuracy       : accuracy = min(98.0, 50.0 + 0.75 * score)
 *    - Fitness Function         : Fitness = accuracy - 0.4 * count  (0 if count==0)
 *
 * 9. Input Format:
 *    None (20 feature importance weights are predefined).
 *
 * 10. Output Format:
 *     Prints `Selected Feature Indices`, `Selected Features: <count> / 20`,
 *     and `Fitness Score`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Feature Selection (Genetic Algorithm) ===
 *     Selected Feature Indices: 0 2 4 6 8 10 13 15 17 
 *     Selected Features: 9 / 20 | Fitness Score: 94.40
 *
 * 13. Sample Execution Explanation:
 *     Features {0, 2, 4, 6, 8, 10, 13, 15, 17} have high importance
 *     (8.5+7.0+9.0+6.5+8.0+7.5+8.8+6.0+7.2 = 68.5 -> 50 + 0.75*68.5 > 98,
 *     capped at 98.0%). Adding any low-weight feature (0.0..0.3) cannot raise
 *     accuracy above 98.0% yet costs `-0.4` penalty! Note that excluding one
 *     of the 6.0/6.5 features (e.g. keeping 8 features totaling 64+ score) can
 *     even reach 98.0 - 0.4*8 = 94.80! GA drops all 0.0..0.3 noisy features.
 *
 * 14. Important Variables:
 *     - FEATURES (20), POP_SIZE (30), GENERATIONS (60).
 *     - importance[20]: Predictive weight of each dataset feature.
 *     - pop[][]       : 30 binary chromosomes of length 20.
 *     - best[]        : Highest-fitness feature mask found.
 *     - bestFit       : Maximum fitness score achieved.
 *
 * 15. Functions:
 *     - evaluateFitness(chrom): Computes accuracy minus `0.4 * count` penalty.
 *     - main(): Evolves feature subsets over 60 generations and prints result.
 *
 * 16. Code Working:
 *     Bit-flip mutation (`1 - child[f]`) toggles 0->1 or 1->0 cleanly. If all
 *     bits happen to be 0 (`count == 0`), `evaluateFitness()` returns 0 so
 *     empty subsets lose tournaments immediately.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(G * P * F), where G = 60, P = 30, and
 *       F = 20 features.
 *
 * 18. Space Complexity:
 *     - O(P * F) for storing 30 binary chromosomes of 20 features.
 *
 * 19. Applications:
 *     - High-dimensional ML preprocessing (gene expression, text, sensor data).
 *     - Reducing model overfitting and inference latency.
 *     - Wrapper-based feature selection with SVM, Random Forest, or Neural Nets.
 *
 * 20. Limitations:
 *     - Uses a simulated additive importance score rather than training an
 *       actual ML classifier with cross-validation (which would be much slower).
 *     - Assumes additive feature contributions (ignores pairwise feature synergy).
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why does this program use binary chromosome encoding?
 *     A1: Each bit corresponds directly to a Yes/No (1/0) decision to include
 *         or exclude a feature.
 *     Q2: What is the purpose of subtracting `0.4 * count` from accuracy?
 *     A2: It acts as a parsimony penalty to discard irrelevant/noisy features
 *         that add complexity without improving accuracy.
 *     Q3: Why is `if (count == 0) return 0;` necessary?
 *     A3: A model with zero features cannot classify anything; returning 0
 *         prevents the empty subset from competing.
 *     Q4: What is bit-flip mutation?
 *     A4: Toggling a binary gene (`1 - child[f]`) with a small probability
 *         (here 0.08) to explore toggling features on or off.
 *     Q5: How does this compare to P44 (Binary PSO) and P55 (ACO)?
 *     A5: All three solve the same 20-feature problem: P32 uses crossover +
 *         bit-flip, P44 uses sigmoid velocity probability, and P55 uses
 *         feature pheromone trails.
 *     Q6: What is the difference between Filter and Wrapper feature selection?
 *     A6: Filter methods rank features statistically before modeling; Wrapper
 *         methods (like GA search) evaluate candidate subsets by an objective
 *         score directly.
 *     Q7: Why are features 1, 5, 11, 16 excluded in the optimal solution?
 *     A7: Their weights are 0.0..0.2, so selecting them incurs `-0.4` penalty
 *         without helping reach higher accuracy.
 *     Q8: What is the search space size for 20 features?
 *     A8: 2^20 = 1,048,576 subsets.
 *
 * 22. Key Takeaway:
 *     Binary Genetic Algorithms select compact, high-accuracy ML feature subsets
 *     by balancing simulated accuracy against a per-feature penalty.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <algorithm>

using namespace std;

const int FEATURES = 20;
const int POP_SIZE = 30, GENERATIONS = 60;

vector<double> importance = {
    8.5, 0.2, 7.0, 0.1, 9.0, 0.0, 6.5, 0.3, 8.0, 0.1,
    7.5, 0.0, 0.2, 8.8, 0.1, 6.0, 0.0, 7.2, 0.3, 0.1
};

double evaluateFitness(const vector<int>& chrom) {
    double score = 0.0;
    int count = 0;
    for (int i = 0; i < FEATURES; i++) {
        if (chrom[i] == 1) {
            score += importance[i];
            count++;
        }
    }
    if (count == 0) return 0.0;
    double accuracy = min(98.0, 50.0 + score * 0.75);
    return accuracy - (0.4 * count);
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<int>> pop(POP_SIZE, vector<int>(FEATURES));
    for (int i = 0; i < POP_SIZE; i++) {
        for (int f = 0; f < FEATURES; f++) {
            pop[i][f] = rand() % 2;
        }
    }

    vector<int> best = pop[0];
    double bestFit = evaluateFitness(best);

    for (int g = 1; g <= GENERATIONS; g++) {
        vector<vector<int>> next(POP_SIZE, vector<int>(FEATURES));
        next[0] = best;
        for (int i = 1; i < POP_SIZE; i++) {
            int a = rand() % POP_SIZE, b = rand() % POP_SIZE;
            const vector<int>& p1 = (evaluateFitness(pop[a]) >= evaluateFitness(pop[b])) ? pop[a] : pop[b];
            a = rand() % POP_SIZE;
            b = rand() % POP_SIZE;
            const vector<int>& p2 = (evaluateFitness(pop[a]) >= evaluateFitness(pop[b])) ? pop[a] : pop[b];

            int pt = rand() % FEATURES;
            vector<int> child(FEATURES);
            for (int f = 0; f < FEATURES; f++) {
                child[f] = (f < pt) ? p1[f] : p2[f];
                if ((static_cast<double>(rand()) / RAND_MAX) < 0.08) {
                    child[f] = 1 - child[f]; // Bit-flip mutation
                }
            }
            next[i] = child;
            double fit = evaluateFitness(child);
            if (fit > bestFit) {
                bestFit = fit;
                best = child;
            }
        }
        pop = next;
    }

    int selectedCount = 0;
    cout << "=== Feature Selection (Genetic Algorithm) ===" << endl;
    cout << "Selected Feature Indices: ";
    for (int f = 0; f < FEATURES; f++) {
        if (best[f] == 1) {
            cout << f << " ";
            selectedCount++;
        }
    }
    printf("\nSelected Features: %d / %d | Fitness Score: %.2f\n",
           selectedCount, FEATURES, bestFit);

    return 0;
}
