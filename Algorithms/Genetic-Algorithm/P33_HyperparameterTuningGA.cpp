/*
 * ============================================================================
 * 1. Program Title:
 *    Neural Network Hyperparameter Tuning using Genetic Algorithm
 *
 * 2. Problem Statement:
 *    Training a neural network requires choosing 4 discrete hyperparameters:
 *      - Learning Rate   : {0.0005, 0.001, 0.005, 0.01, 0.05}
 *      - Hidden Layers   : {1, 2, 3, 4}
 *      - Neurons / Layer : {32, 64, 128, 256}
 *      - Batch Size      : {16, 32, 64, 128}
 *    Use a Genetic Algorithm to search this discrete hyperparameter space and
 *    maximize simulated validation accuracy.
 *
 * 3. Objective:
 *    To demonstrate AutoML / Hyperparameter Optimization (HPO) using an
 *    index-encoded Genetic Algorithm with uniform crossover and single-gene
 *    mutation.
 *
 * 4. Algorithm Explanation:
 *    Each chromosome is a 4-integer tuple `hp[0..3]` storing indices into the
 *    4 hyperparameter choice arrays. `validationAccuracy()` decodes the
 *    indices and computes a simulated validation score (baseline 82% +
 *    bonuses for sweet-spot settings, up to 98.0%). Over 40 generations of
 *    size 20, binary tournament selection, uniform crossover, random
 *    hyperparameter mutation (rate 0.25), and elitism locate the top tuple.
 *
 * 5. AI Concepts:
 *    - Automated Machine Learning (AutoML / HPO): Automating neural network
 *      configuration search instead of manual trial-and-error.
 *    - Discrete Index Encoding: Representing mixed real/integer choices via
 *      compact integer indices.
 *    - Evolutionary Search vs. Grid Search: Avoiding exhaustive evaluation of
 *      all combinations when parameter spaces grow large.
 *
 * 6. Searching Technique:
 *    Evolutionary Metaheuristic Search (Genetic Algorithm). It is appropriate
 *    for black-box hyperparameter tuning where objective functions are
 *    non-differentiable and mixed categorical/discrete.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize 20 random 4-index chromosomes within each
 *       choice list's bounds.
 *    2. Track `best` and `bestAcc = validationAccuracy(best)`.
 *    3. For `g = 1` to `40`:
 *       a. Copy `best` to `next[0]` (elitism).
 *       b. For `i = 1..19`:
 *          - Select `p1`, `p2` via binary tournament (higher accuracy wins).
 *          - Perform uniform crossover across the 4 hyperparameters.
 *          - With probability 0.25, mutate 1 randomly chosen hyperparameter.
 *          - Update `best`/`bestAcc` if improved.
 *       c. Set `pop = next`.
 *    4. Decode `best[0..3]` back to actual hyperparameter values and print
 *       them with `Best Validation Accuracy`.
 *
 * 8. Mathematical Formulas:
 *    - Simulated Validation Accuracy:
 *        acc = 82.0 + 6.5*(lr in {0.001,0.005}) + 4.0*(layers in {2,3})
 *                   + 3.5*(neurons in {64,128}) + 2.0*(batch in {32,64})
 *    - Total Discrete Combinations: 5 * 4 * 4 * 4 = 320 configurations.
 *
 * 9. Input Format:
 *    None (hyperparameter choice lists and validation model are predefined).
 *
 * 10. Output Format:
 *     Prints the optimal Learning Rate, Hidden Layers, Neurons/Layer, Batch
 *     Size, and Best Validation Accuracy percentage.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; multiple optimal ties exist):
 *     === Neural Network Hyperparameter Optimization (GA) ===
 *       Learning Rate : 0.001
 *       Hidden Layers : 2
 *       Neurons/Layer : 64
 *       Batch Size    : 32
 *     Best Validation Accuracy: 98.00%
 *
 * 13. Sample Execution Explanation:
 *     Any configuration combining `lr in {0.001, 0.005}`, `layers in {2, 3}`,
 *     `neurons in {64, 128}`, and `batch in {32, 64}` achieves 82.0 + 6.5 +
 *     4.0 + 3.5 + 2.0 = 98.00%. Within 40 generations, uniform crossover
 *     combines winning parameter choices from different individuals to hit 98%.
 *
 * 14. Important Variables:
 *     - POP_SIZE (20), GENERATIONS (40).
 *     - lrChoices[], layerChoices[], neuronChoices[], batchChoices[]: Choice pools.
 *     - pop[][]: 20 chromosomes of 4 index values.
 *     - best[] : Highest-accuracy hyperparameter index tuple.
 *     - bestAcc: Maximum validation accuracy achieved.
 *
 * 15. Functions:
 *     - validationAccuracy(hp): Decodes `hp[0..3]` and returns simulated
 *       validation accuracy (%).
 *     - main(): Evolves configurations over 40 generations and prints winner.
 *
 * 16. Code Working:
 *     Encoding choices as array indices `0..size-1` ensures every crossover and
 *     mutation step stays strictly within valid discrete hyperparameter values
 *     (never producing invalid values like 37 neurons or 0 layers).
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(G * P * H), where G = 40 generations,
 *       P = 20 individuals, and H = 4 hyperparameters.
 *
 * 18. Space Complexity:
 *     - O(P * H) for the population matrix.
 *
 * 19. Applications:
 *     - Deep Learning AutoML hyperparameter tuning (learning rate, depth, width).
 *     - Neural Architecture Search (NAS) and ML pipeline configuration.
 *     - Compiler flag autotuning.
 *
 * 20. Limitations:
 *     - Uses a fast analytical surrogate accuracy function instead of real
 *       backpropagation training on a dataset.
 *     - No early stopping when theoretical peak is unknown in real AutoML.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is Hyperparameter Tuning?
 *     A1: Selecting external configuration parameters (like learning rate,
 *         layer count, batch size) set before training, rather than weights
 *         learned during training.
 *     Q2: Why encode indices instead of raw numbers in the chromosome?
 *     A2: Because the allowed choices are irregular discrete lists (e.g.,
 *         powers of 2 for neurons/batch), so index encoding guarantees legal values.
 *     Q3: How is mutation performed in this program?
 *     A3: With 25% probability, one of the 4 genes (`idx = rand() % 4`) is
 *         replaced by a valid random choice index for that hyperparameter.
 *     Q4: Why is `validationAccuracy` used as fitness rather than training accuracy?
 *     A4: Tuning on validation accuracy helps avoid configurations that overfit
 *         the training set.
 *     Q5: How does GA improve over Grid Search for HPO?
 *     A5: Grid search scales exponentially (`k^d`) with dimensions `d`, whereas
 *         GA concentrates evaluations around promising regions.
 *     Q6: What is the maximum achievable accuracy in this simulation?
 *     A6: 98.00% (`82.0 + 6.5 + 4.0 + 3.5 + 2.0`).
 *     Q7: How does this differ from P43 (PSO Hyperparameter Tuning)?
 *     A7: This GA picks from discrete choice arrays, while P43 searches a
 *         continuous 4D box `[minB, maxB]` and rounds integers.
 *     Q8: What does Uniform Crossover do here?
 *     A8: For each of the 4 hyperparameters, the child randomly inherits the
 *         setting from either parent 1 or parent 2.
 *
 * 22. Key Takeaway:
 *     Genetic Algorithms provide a clean, black-box AutoML method to tune
 *     discrete neural network hyperparameters toward peak validation accuracy.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <ctime>

using namespace std;

const int POP_SIZE = 20, GENERATIONS = 40;

vector<double> lrChoices = { 0.0005, 0.001, 0.005, 0.01, 0.05 };
vector<int> layerChoices = { 1, 2, 3, 4 };
vector<int> neuronChoices = { 32, 64, 128, 256 };
vector<int> batchChoices = { 16, 32, 64, 128 };

double validationAccuracy(const vector<int>& hp) {
    double lr = lrChoices[hp[0]];
    int layers = layerChoices[hp[1]];
    int neurons = neuronChoices[hp[2]];
    int batch = batchChoices[hp[3]];

    double acc = 82.0;
    if (lr == 0.001 || lr == 0.005) acc += 6.5;
    if (layers == 2 || layers == 3) acc += 4.0;
    if (neurons == 64 || neurons == 128) acc += 3.5;
    if (batch == 32 || batch == 64) acc += 2.0;
    return acc;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<int>> pop(POP_SIZE, vector<int>(4));
    for (int i = 0; i < POP_SIZE; i++) {
        pop[i][0] = rand() % static_cast<int>(lrChoices.size());
        pop[i][1] = rand() % static_cast<int>(layerChoices.size());
        pop[i][2] = rand() % static_cast<int>(neuronChoices.size());
        pop[i][3] = rand() % static_cast<int>(batchChoices.size());
    }

    vector<int> best = pop[0];
    double bestAcc = validationAccuracy(best);

    for (int g = 1; g <= GENERATIONS; g++) {
        vector<vector<int>> next(POP_SIZE, vector<int>(4));
        next[0] = best;
        for (int i = 1; i < POP_SIZE; i++) {
            int a = rand() % POP_SIZE, b = rand() % POP_SIZE;
            const vector<int>& p1 = (validationAccuracy(pop[a]) >= validationAccuracy(pop[b])) ? pop[a] : pop[b];
            a = rand() % POP_SIZE;
            b = rand() % POP_SIZE;
            const vector<int>& p2 = (validationAccuracy(pop[a]) >= validationAccuracy(pop[b])) ? pop[a] : pop[b];

            vector<int> child(4);
            for (int k = 0; k < 4; k++) {
                child[k] = (rand() % 2 == 0) ? p1[k] : p2[k];
            }
            if ((static_cast<double>(rand()) / RAND_MAX) < 0.25) {
                int idx = rand() % 4;
                if (idx == 0) child[0] = rand() % static_cast<int>(lrChoices.size());
                if (idx == 1) child[1] = rand() % static_cast<int>(layerChoices.size());
                if (idx == 2) child[2] = rand() % static_cast<int>(neuronChoices.size());
                if (idx == 3) child[3] = rand() % static_cast<int>(batchChoices.size());
            }
            next[i] = child;
            double acc = validationAccuracy(child);
            if (acc > bestAcc) {
                bestAcc = acc;
                best = child;
            }
        }
        pop = next;
    }

    cout << "=== Neural Network Hyperparameter Optimization (GA) ===" << endl;
    cout << "  Learning Rate : " << lrChoices[best[0]] << endl;
    cout << "  Hidden Layers : " << layerChoices[best[1]] << endl;
    cout << "  Neurons/Layer : " << neuronChoices[best[2]] << endl;
    cout << "  Batch Size    : " << batchChoices[best[3]] << endl;
    printf("Best Validation Accuracy: %.2f%%\n", bestAcc);

    return 0;
}
