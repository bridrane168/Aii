/*
 * ============================================================================
 * 1. Program Title:
 *    Medical Image Segmentation using Ant Colony Optimization (ACO)
 *
 * 2. Problem Statement:
 *    Given a 6x6 grayscale medical image matrix with pixel intensities in
 *    `[0, 255]` (background `[15..40]` and foreground tissue `[175..230]`),
 *    identify an optimal intensity threshold `T` maximizing Otsu's
 *    between-class variance using Ant Colony Optimization (ACO), and print
 *    the binary segmented image.
 *
 * 3. Objective:
 *    To apply discrete pheromone-based Ant Colony Optimization across the
 *    256 grayscale intensity levels (`0..255`) to optimize Otsu thresholding.
 *
 * 4. Algorithm Explanation:
 *    A pheromone vector `pher[0..255]` stores desirability for each candidate
 *    intensity threshold `0..255` (initialized to `1.0`). Over 30 iterations,
 *    15 ants sample candidate thresholds `t` from `pher[]` via roulette-wheel
 *    selection and evaluate `otsu(t)`. All pheromones decay by 30% (`* 0.7`),
 *    and each ant deposits `antVar[k] / 1000.0` onto `pher[antT[k]]`, focusing
 *    search onto high-variance thresholds inside `[40, 174]`.
 *
 * 5. AI Concepts:
 *    - Swarm Intelligence (ACO): Discrete threshold optimization via pheromone
 *      reinforcement.
 *    - Otsu Between-Class Variance: Unsupervised statistical criterion for
 *      foreground/background image separation.
 *    - Roulette-Wheel Sampling: Exploring candidate thresholds proportionally
 *      to pheromone strength.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Discrete Pheromone ACO). While
 *    1D Otsu can scan 256 levels directly, ACO scales the same pheromone
 *    sampling principle to multi-level thresholding (`k` thresholds).
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize `pher[0..255] = 1.0`.
 *    2. For `it = 1` to `30`:
 *       a. Compute `sum` of all 256 pheromone entries.
 *       b. Each of 15 ants draws a random `r` in `[0, sum]`, walks `pher[0..255]`
 *          to pick threshold `t`, evaluates `otsu(t)`, and updates `bestT`/`bestVar`.
 *       c. Evaporate all `pher[i] *= 0.7`.
 *       d. Deposit `antVar[k] / 1000.0` onto `pher[antT[k]]`.
 *    3. Print `Optimal Intensity Threshold`, `Variance`, and the 6x6 binary
 *       segmented image (`1` if `px > bestT`, else `0`).
 *
 * 8. Mathematical Formulas:
 *    - Class Weights : w0 = c0 / (c0 + c1),  w1 = c1 / (c0 + c1)
 *    - Class Means   : m0 = s0 / c0,         m1 = s1 / c1
 *    - Otsu Variance : sigma_B^2(T) = w0 * w1 * (m0 - m1)^2
 *    - Pheromone Deposit: dep = antVar[k] / 1000.0
 *
 * 9. Input Format:
 *    None (6x6 grayscale medical image matrix is predefined).
 *
 * 10. Output Format:
 *     Prints `Optimal Intensity Threshold: <T> (Variance: <val>)` and the
 *     6x6 binary segmented grid.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies within optimal plateau [40..174]):
 *     === Medical Image Segmentation (ACO) ===
 *     Optimal Intensity Threshold: 112 (Variance: 7670.14)
 *     Segmented Image:
 *     0 0 0 1 1 1 
 *     0 0 0 1 1 1 
 *     0 0 0 1 1 1 
 *     0 0 1 1 1 1 
 *     0 0 1 1 1 1 
 *     0 0 0 1 1 1 
 *
 * 13. Sample Execution Explanation:
 *     Any threshold `T` in `[40, 174]` separates the 16 dark pixels (`15..40`)
 *     from the 20 bright pixels (`175..230`), giving Otsu variance `7670.14`.
 *     Thresholds `< 15` or `>= 230` give variance `0`, so zero pheromone is
 *     deposited there, while `[40, 174]` receives `7.67` per ant and dominates.
 *
 * 14. Important Variables:
 *     - ANTS (15), ITERS (30).
 *     - image[6][6]: 6x6 grayscale pixel intensities.
 *     - pher[256]  : Pheromone level for each intensity `0..255`.
 *     - bestT, bestVar: Best threshold and maximum Otsu variance found.
 *
 * 15. Functions:
 *     - otsu(T): Computes Otsu's between-class variance for threshold `T`.
 *     - main(): Runs 30 ACO iterations and prints threshold + segmented image.
 *
 * 16. Code Working:
 *     `otsu()` safely returns `0.0` if `c0 == 0 || c1 == 0`. Added
 *     `srand(time(nullptr))`. Since `450` total ant samples (`15 * 30`) exceed
 *     256 intensity levels, ACO reliably discovers the optimal `7670.14` plateau.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * K * (L + P)), where T = 30,
 *       K = 15 ants, L = 256 intensity levels, and P = 36 pixels.
 *
 * 18. Space Complexity:
 *     - O(L + P) for `pher[256]`, `antT`/`antVar`, and the 6x6 image.
 *
 * 19. Applications:
 *     - Biomedical X-ray, CT, and ultrasound image thresholding.
 *     - Industrial surface crack and PCB solder inspection.
 *     - Document scanning and OCR preprocessing.
 *
 * 20. Limitations:
 *     - Single-threshold Otsu handles bimodal histograms well, but cannot
 *       segment 3+ tissue classes (which requires multilevel thresholding).
 *     - For 1D 256-level Otsu, exhaustive scan is faster than ACO.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is Otsu's method trying to maximize?
 *     A1: Between-class variance `w0 * w1 * (m0 - m1)^2` between background
 *         (`<= T`) and foreground (`> T`) pixels.
 *     Q2: How does ACO explore thresholds `0..255`?
 *     A2: Ants sample an intensity `t` proportionally to `pher[t]` via
 *         roulette-wheel selection.
 *     Q3: Why is `antVar[k] / 1000.0` deposited instead of raw `antVar[k]`?
 *     A3: Dividing by `1000.0` keeps pheromone deposits (`~7.67`) on a balanced
 *         scale relative to initial `pher = 1.0`.
 *     Q4: What happens if an ant selects `t = 5` (below all pixels `15..230`)?
 *     A4: `c0 = 0`, `otsu(5)` returns `0.0`, and zero pheromone is deposited on 5.
 *     Q5: Compare P46 (Image Segmentation PSO) and P56 (Image Segmentation ACO).
 *     A5: P46 searches continuous `[0, 255]` with velocities and rounds, while
 *         P56 samples discrete `[0..255]` bins from a pheromone histogram.
 *     Q6: Why do `0`s and `1`s appear in the output grid?
 *     A6: Pixels `<= bestT` print as `0` (background) and pixels `> bestT`
 *         print as `1` (foreground).
 *     Q7: What happens to `pher[i]` after 30 iterations with `0.7` decay if no
 *         ant visits `i`?
 *     A7: It decays exponentially: `0.7^30 ~ 2.25e-5` (virtually zero).
 *     Q8: How many foreground pixels are in the 6x6 sample image?
 *     A8: 20 foreground pixels (`175..230`) and 16 background pixels (`15..40`).
 *
 * 22. Key Takeaway:
 *     ACO optimizes grayscale thresholding by reinforcing high-Otsu-variance
 *     intensity levels with pheromone deposits and decaying poor thresholds.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <ctime>

using namespace std;

const int ANTS = 15, ITERS = 30;

vector<vector<int>> image = {
    {  20,  25,  30, 180, 190, 200 },
    {  22,  28,  35, 185, 210, 205 },
    {  18,  24,  40, 195, 220, 215 },
    {  30,  32, 175, 200, 225, 210 },
    {  25,  29, 180, 210, 230, 220 },
    {  15,  20,  35, 190, 205, 215 }
};

double otsu(int T) {
    int c0 = 0, c1 = 0;
    double s0 = 0.0, s1 = 0.0;
    for (const vector<int>& row : image) {
        for (int px : row) {
            if (px <= T) {
                c0++;
                s0 += px;
            } else {
                c1++;
                s1 += px;
            }
        }
    }
    if (c0 == 0 || c1 == 0) return 0.0;
    double w0 = static_cast<double>(c0) / (c0 + c1);
    double w1 = static_cast<double>(c1) / (c0 + c1);
    double m0 = s0 / c0;
    double m1 = s1 / c1;
    return w0 * w1 * (m0 - m1) * (m0 - m1);
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<double> pher(256, 1.0);
    int bestT = 128;
    double bestVar = -1.0;

    for (int it = 1; it <= ITERS; it++) {
        double sum = 0.0;
        for (double p : pher) sum += p;

        vector<int> antT(ANTS);
        vector<double> antVar(ANTS);
        for (int k = 0; k < ANTS; k++) {
            double r = (static_cast<double>(rand()) / RAND_MAX) * sum;
            double acc = 0.0;
            int t = 128;
            for (int i = 0; i < 256; i++) {
                acc += pher[i];
                if (acc >= r) {
                    t = i;
                    break;
                }
            }
            antT[k] = t;
            antVar[k] = otsu(t);
            if (antVar[k] > bestVar) {
                bestVar = antVar[k];
                bestT = t;
            }
        }
        for (int i = 0; i < 256; i++) {
            pher[i] *= 0.7;
        }
        for (int k = 0; k < ANTS; k++) {
            pher[antT[k]] += antVar[k] / 1000.0;
        }
    }

    cout << "=== Medical Image Segmentation (ACO) ===" << endl;
    printf("Optimal Intensity Threshold: %d (Variance: %.2f)\n", bestT, bestVar);
    cout << "Segmented Image:" << endl;
    for (const vector<int>& row : image) {
        for (int px : row) cout << (px > bestT ? "1 " : "0 ");
        cout << endl;
    }

    return 0;
}
