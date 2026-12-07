/*
 * ============================================================================
 * 1. Program Title:
 *    Medical Image Segmentation using PSO (Otsu Thresholding)
 *
 * 2. Problem Statement:
 *    Given a 6x6 grayscale medical image matrix with pixel intensities in
 *    `[0, 255]` (representing dark background `[15..40]` and bright foreground
 *    tissue `[175..230]`), find the optimal intensity threshold `T` that
 *    maximizes Otsu's between-class variance using Particle Swarm Optimization
 *    (PSO), then display the binary segmented image.
 *
 * 3. Objective:
 *    To combine classical Otsu multilevel thresholding with 1D continuous PSO
 *    for automated medical image segmentation.
 *
 * 4. Algorithm Explanation:
 *    Otsu's method separates pixels into Background (`<= T`) and Foreground
 *    (`> T`) by maximizing the between-class variance `w0 * w1 * (m0 - m1)^2`.
 *    A swarm of 15 particles searches the 1D intensity range `[0.0, 255.0]`
 *    over 40 iterations. Each particle updates its velocity using inertia `0.7`
 *    and cognitive/social factors `1.5`, rounds its position via `llround()`,
 *    and evaluates `otsuVariance(T)` to locate the best threshold `optT`.
 *
 * 5. AI Concepts:
 *    - Swarm Intelligence (PSO): Derivative-free 1D threshold search.
 *    - Computer Vision / Image Segmentation: Binarizing grayscale pixels into
 *      meaningful anatomical foreground vs. background regions.
 *    - Otsu's Between-Class Variance: Measuring class separability without
 *      requiring manual threshold tuning.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (1D Continuous PSO). While 256
 *    single-threshold levels can be scanned exhaustively, PSO demonstrates the
 *    exact scalable framework used for multilevel thresholding (`k` thresholds
 *    in `256^k` space).
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and define the 6x6 grayscale `image` matrix.
 *    2. Initialize 15 particles with random thresholds in `[0, 255]` and
 *       velocities in `[-7.5, +7.5]`.
 *    3. Evaluate `otsuVariance(llround(pos[i]))` to set initial `pBest` and
 *       `gBest`.
 *    4. For `it = 1` to `40`:
 *       a. Update velocity `vel[i]` and position `pos[i]` clamped to `[0, 255]`.
 *       b. Evaluate `val = otsuVariance(llround(pos[i]))`.
 *       c. Update `pBest[i]` and `gBest` if `val` increases.
 *    5. Compute `optT = llround(gBest)`, print threshold and variance, and
 *       output the 6x6 binary segmented image (`0` if `px <= optT`, else `1`).
 *
 * 8. Mathematical Formulas:
 *    - Class Probabilities: w0 = cnt0 / total,   w1 = cnt1 / total
 *    - Class Means        : m0 = sum0 / cnt0,    m1 = sum1 / cnt1
 *    - Otsu Between-Class Variance:
 *        sigma_B^2(T) = w0 * w1 * (m0 - m1)^2
 *    - PSO Velocity Update:
 *        v = 0.7*v + 1.5*r1*(pBest - pos) + 1.5*r2*(gBest - pos)
 *
 * 9. Input Format:
 *    None (6x6 grayscale medical image matrix is predefined).
 *
 * 10. Output Format:
 *     Prints `Optimal Threshold: <T> (Between-Class Variance: <val>)` and the
 *     6x6 binary segmented grid (`0` = Background, `1` = Foreground).
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly within flat plateau [40..174]):
 *     === Medical Image Segmentation (PSO - Otsu) ===
 *     Optimal Threshold: 127 (Between-Class Variance: 7670.14)
 *     Segmented Image (0=Background, 1=Foreground):
 *     0 0 0 1 1 1 
 *     0 0 0 1 1 1 
 *     0 0 0 1 1 1 
 *     0 0 1 1 1 1 
 *     0 0 1 1 1 1 
 *     0 0 0 1 1 1 
 *
 * 13. Sample Execution Explanation:
 *     Background pixels lie in `[15, 40]` (16 pixels) and foreground pixels
 *     lie in `[175, 230]` (20 pixels). Every threshold `T` in `[40, 174]`
 *     produces the exact same clean split with between-class variance
 *     `7670.14`, so PSO converges anywhere in `[40, 174]` and segments all
 *     20 foreground pixels as `1` and all 16 background pixels as `0`.
 *
 * 14. Important Variables:
 *     - SWARM (15), ITERS (40).
 *     - image[6][6]       : Grayscale pixel intensities (`0..255`).
 *     - pos[], vel[], pBest[]: 1D PSO particle thresholds and velocities.
 *     - gBest, gBestVal   : Optimal global threshold and max Otsu variance.
 *
 * 15. Functions:
 *     - otsuVariance(T): Computes Otsu's between-class variance for threshold `T`.
 *     - main(): Runs 40 PSO iterations and displays threshold + segmented grid.
 *
 * 16. Code Working:
 *     If `cnt0 == 0 || cnt1 == 0`, `otsuVariance()` returns `0` to avoid
 *     division by zero when all pixels fall on one side of `T`. Clamping
 *     `pos[i]` to `[0.0, 255.0]` ensures valid 8-bit grayscale thresholds.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * S * P), where T = 40 iterations,
 *       S = 15 particles, and P = 36 pixels (`6 x 6`).
 *
 * 18. Space Complexity:
 *     - O(S + P) for swarm 1D vectors and the 6x6 image matrix.
 *
 * 19. Applications:
 *     - Medical MRI/CT/X-ray tumor and tissue segmentation.
 *     - Document OCR binarization (separating ink from paper).
 *     - Automated industrial defect inspection.
 *
 * 20. Limitations:
 *     - Single global threshold fails under uneven lighting or heavy noise.
 *     - For a single threshold on 8-bit images, scanning `0..255` takes 256
 *       evaluations; PSO shines mainly for multi-thresholding (`3+` classes).
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is Otsu's thresholding criterion?
 *     A1: Finding the intensity threshold `T` that maximizes between-class
 *         variance `w0 * w1 * (m0 - m1)^2` (equivalently minimizing intra-class
 *         variance).
 *     Q2: Why do multiple thresholds (e.g., 85, 109, 127) give the exact same
 *         variance `7670.14` on this image?
 *     A2: Because there are no pixels between 40 and 175 in the sample image,
 *         creating a flat maximum plateau across `[40, 174]`.
 *     Q3: Why does `otsuVariance()` return `0` if `cnt0 == 0` or `cnt1 == 0`?
 *     A3: To prevent division by zero in `sum0 / cnt0` or `sum1 / cnt1`, and
 *         because putting all pixels in one class provides no segmentation.
 *     Q4: Why is `gBestVal` initialized to `-1`?
 *     A4: Because Otsu's variance is maximized (`val > gBestVal`).
 *     Q5: How does this differ from P56 (Image Segmentation ACO)?
 *     A5: P46 searches `[0, 255]` continuously using PSO velocities, whereas
 *         P56 selects discrete intensities `0..255` using a pheromone array.
 *     Q6: Can Otsu's method be computed faster on large images?
 *     A6: Yes, by precomputing a 256-bin intensity histogram once in `O(P)`
 *         so each threshold evaluation takes `O(256)` instead of `O(P)`.
 *     Q7: What do `0` and `1` mean in the printed segmented image?
 *     A7: `0` indicates background (`px <= optT`) and `1` indicates foreground
 *         (`px > optT`).
 *     Q8: When is PSO genuinely preferred over exhaustive Otsu search?
 *     A8: In multilevel Otsu segmentation (e.g., 4 thresholds -> `256^4` = 4.3
 *         billion combinations).
 *
 * 22. Key Takeaway:
 *     PSO locates the threshold maximizing Otsu's between-class variance to
 *     cleanly separate foreground structures from medical image backgrounds.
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

vector<vector<int>> image = {
    {  20,  25,  30, 180, 190, 200 },
    {  22,  28,  35, 185, 210, 205 },
    {  18,  24,  40, 195, 220, 215 },
    {  30,  32, 175, 200, 225, 210 },
    {  25,  29, 180, 210, 230, 220 },
    {  15,  20,  35, 190, 205, 215 }
};

double otsuVariance(int T) {
    int cnt0 = 0, cnt1 = 0;
    double sum0 = 0.0, sum1 = 0.0;
    for (const vector<int>& row : image) {
        for (int px : row) {
            if (px <= T) {
                cnt0++;
                sum0 += px;
            } else {
                cnt1++;
                sum1 += px;
            }
        }
    }
    if (cnt0 == 0 || cnt1 == 0) return 0.0;
    int total = cnt0 + cnt1;
    double w0 = static_cast<double>(cnt0) / total;
    double w1 = static_cast<double>(cnt1) / total;
    double m0 = sum0 / cnt0;
    double m1 = sum1 / cnt1;
    return w0 * w1 * (m0 - m1) * (m0 - m1);
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<double> pos(SWARM);
    vector<double> vel(SWARM);
    vector<double> pBest(SWARM);
    vector<double> pBestVal(SWARM);
    double gBest = 128.0, gBestVal = -1.0;

    for (int i = 0; i < SWARM; i++) {
        pos[i] = rand() % 256;
        vel[i] = ((static_cast<double>(rand()) / RAND_MAX) - 0.5) * 15.0;
        pBest[i] = pos[i];
        pBestVal[i] = otsuVariance(static_cast<int>(llround(pos[i])));
        if (pBestVal[i] > gBestVal) {
            gBestVal = pBestVal[i];
            gBest = pBest[i];
        }
    }

    for (int it = 1; it <= ITERS; it++) {
        for (int i = 0; i < SWARM; i++) {
            double r1 = static_cast<double>(rand()) / RAND_MAX;
            double r2 = static_cast<double>(rand()) / RAND_MAX;
            vel[i] = 0.7 * vel[i] + 1.5 * r1 * (pBest[i] - pos[i]) + 1.5 * r2 * (gBest - pos[i]);
            pos[i] = max(0.0, min(255.0, pos[i] + vel[i]));
            double val = otsuVariance(static_cast<int>(llround(pos[i])));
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

    int optT = static_cast<int>(llround(gBest));
    cout << "=== Medical Image Segmentation (PSO - Otsu) ===" << endl;
    printf("Optimal Threshold: %d (Between-Class Variance: %.2f)\n", optT, gBestVal);
    cout << "Segmented Image (0=Background, 1=Foreground):" << endl;
    for (const vector<int>& row : image) {
        for (int px : row) cout << (px > optT ? "1 " : "0 ");
        cout << endl;
    }

    return 0;
}
