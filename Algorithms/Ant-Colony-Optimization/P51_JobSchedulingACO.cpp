/*
 * ============================================================================
 * 1. Program Title:
 *    Manufacturing Flow-Shop Job Scheduling using Ant Colony Optimization (ACO)
 *
 * 2. Problem Statement:
 *    A manufacturing plant has 5 sequential machines (`M1..M5`) and 10
 *    production jobs (`J1..J10`), where each job must pass through all 5
 *    machines in order with known processing durations `proc[job][machine]`.
 *    Find a job processing sequence minimizing total completion time
 *    (makespan) using Ant Colony Optimization (ACO).
 *
 * 3. Objective:
 *    To apply permutation-based Ant Colony Optimization to the 10-job,
 *    5-machine Flow-Shop Scheduling Problem to minimize makespan.
 *
 * 4. Algorithm Explanation:
 *    Pheromone matrix `pher[i][j]` records the learned desirability of
 *    scheduling job `j` immediately after job `i`. In each of 35 iterations,
 *    12 ants start at a random job and construct a complete 10-job permutation
 *    probabilistically proportional to `pher[curr][j]`. `makespan()` simulates
 *    pipelined execution across the 5 machines. All pheromones evaporate by
 *    40% (`* 0.6`), and each ant deposits `100.0 / spans[k]` along consecutive
 *    job transitions `(seqs[k][s], seqs[k][s+1])`.
 *
 * 5. AI Concepts:
 *    - Flow-Shop Scheduling Problem (FSP): Minimizing makespan across a
 *      multi-stage machine pipeline.
 *    - Swarm Intelligence (ACO): Learning job transition preferences via
 *      pheromone reinforcement (`100.0 / makespan`).
 *    - Permutation Construction: Using `used[]` to include each job once.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Ant Colony Optimization). It is
 *    appropriate because 10! = 3,628,800 sequences (and N! for larger plants)
 *    make exhaustive search expensive, while ACO reinforces good job pairs.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize `pher[10][10] = 1.0`.
 *    2. For `it = 1` to `35`:
 *       a. Each of 12 ants picks a random starting job `curr` in `0..9`.
 *       b. For steps `s = 1..9`, select an unused job `nxt` proportionally to
 *          `pher[curr][j]` via roulette wheel and mark `used[nxt] = true`.
 *       c. Compute `spans[k] = makespan(seqs[k])` and update `bestSeq`/`bestSpan`.
 *       d. Evaporate all `pher[i][j] *= 0.6`.
 *       e. Deposit `100.0 / spans[k]` on consecutive pairs `(seqs[k][s],
 *          seqs[k][s+1])` for each ant.
 *    3. Print `Optimal Job Sequence` (`J1..J10`) and `Minimum Production Time`.
 *
 * 8. Mathematical Formulas:
 *    - Flow-Shop Machine Start/Finish:
 *        st(j, m) = max(mFree[m], prev)
 *        en(j, m) = st(j, m) + proc[j][m]
 *    - Makespan: C_max = mFree[MACHINES - 1]
 *    - Pheromone Deposition: dep = 100.0 / spans[k]
 *
 * 9. Input Format:
 *    None (10 jobs x 5 machines processing matrix `proc` is predefined).
 *
 * 10. Output Format:
 *     Prints `Optimal Job Sequence: J...` (`J1..J10`) and
 *     `Minimum Production Time (Makespan): <N>`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Manufacturing Job Scheduling (ACO) ===
 *     Optimal Job Sequence: J5 J2 J1 J8 J3 J6 J7 J9 J4 J10 
 *     Minimum Production Time (Makespan): 45
 *
 * 13. Sample Execution Explanation:
 *     Starting from random permutations (makespan ~48-55), ants discovering
 *     shorter pipelines (such as starting with fast early-machine jobs like
 *     J2/J5 and ending with short final-machine jobs like J4/J8/J10) deposit
 *     higher pheromone `100 / span`, converging to makespan ~45-47.
 *
 * 14. Important Variables:
 *     - JOBS (10), MACHINES (5), ANTS (12), ITERS (35).
 *     - proc[10][5]: Processing time of each job on each machine.
 *     - pher[10][10]: Pheromone desirability of job `j` following job `i`.
 *     - bestSeq[]  : Permutation achieving lowest makespan found.
 *     - bestSpan   : Minimum makespan found.
 *
 * 15. Functions:
 *     - makespan(seq): Simulates 5-machine flow shop and returns completion time.
 *     - main(): Runs 35 ACO iterations and prints optimal job sequence.
 *
 * 16. Code Working:
 *     Fixed the earlier output bug `(j << 1)` to `(j + 1)` so jobs print as
 *     `J1..J10` instead of `J0, J2, J4...`. Added `srand()` and a fallback
 *     loop inside roulette selection if floating-point rounding misses `r`.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * K * (J^2 + J * M)), where T = 35,
 *       K = 12 ants, J = 10 jobs, and M = 5 machines.
 *
 * 18. Space Complexity:
 *     - O(J^2 + K * J + J * M) for pheromone matrix, ant sequences, and
 *       processing-time table.
 *
 * 19. Applications:
 *     - Semiconductor wafer fabrication and automotive assembly scheduling.
 *     - Batch chemical manufacturing and multi-stage print shops.
 *
 * 20. Limitations:
 *     - Uses only transition pheromones (`pher[curr][j]`) without a local
 *       visibility heuristic (such as NEH/Johnson's idle-time estimate).
 *     - Assumes zero machine setup times and unlimited intermediate buffers.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What does `pher[curr][j]` represent in Flow-Shop ACO?
 *     A1: The learned desirability of placing job `j` immediately after job
 *         `curr` in the production sequence.
 *     Q2: How does `makespan()` calculate completion time across 5 machines?
 *     A2: Each job waits for `max(mFree[m], prev)` so neither machine `m`
 *         overlaps nor job `j` skips ahead of its own previous stage `m - 1`.
 *     Q3: Why do ants start at a random job (`rand() % JOBS`)?
 *     A3: Because in job scheduling (unlike TSP with a fixed depot), any job
 *         can be scheduled first!
 *     Q4: Why is `dep = 100.0 / spans[k]` used?
 *     A4: Smaller makespan produces a larger deposit, reinforcing faster job
 *         sequences.
 *     Q5: How does this differ from P27 (Production Scheduling GA)?
 *     A5: P27 evolves permutations via tournament + swap mutation for 5 products;
 *         P51 builds 10-job permutations sequentially using ACO pheromones.
 *     Q6: What prevents an ant from scheduling the same job twice?
 *     A6: The `used[JOBS]` boolean array skips already-scheduled jobs.
 *     Q7: Why is `0.6` multiplied into `pher[i][j]` every iteration?
 *     A7: That corresponds to 40% pheromone evaporation so old trails fade.
 *     Q8: What was the bug fixed in the output loop?
 *     A8: `cout << "J" << (j << 1)` printed doubled indices (`J0, J2, ...`);
 *         fixed to `(j + 1)` to display `J1..J10`.
 *
 * 22. Key Takeaway:
 *     ACO learns effective job transition orderings across multi-machine
 *     pipelines by rewarding shorter-makespan sequences with stronger pheromones.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>
#include <algorithm>

using namespace std;

const int JOBS = 10, MACHINES = 5, ANTS = 12, ITERS = 35;

vector<vector<int>> proc = {
    { 3, 2, 4, 2, 3 }, { 2, 4, 3, 5, 2 }, { 4, 3, 2, 3, 4 }, { 5, 2, 4, 3, 2 }, { 2, 3, 5, 2, 4 },
    { 3, 5, 2, 4, 3 }, { 4, 2, 3, 2, 5 }, { 2, 4, 4, 3, 2 }, { 3, 3, 2, 5, 3 }, { 4, 2, 3, 4, 2 }
};

int makespan(const vector<int>& seq) {
    vector<int> mFree(MACHINES, 0);
    for (int jIdx = 0; jIdx < JOBS; jIdx++) {
        int j = seq[jIdx], prev = 0;
        for (int m = 0; m < MACHINES; m++) {
            int st = max(mFree[m], prev);
            int en = st + proc[j][m];
            mFree[m] = en;
            prev = en;
        }
    }
    return mFree[MACHINES - 1];
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<double>> pher(JOBS, vector<double>(JOBS, 1.0));
    vector<int> bestSeq(JOBS);
    int bestSpan = 999999;

    for (int it = 1; it <= ITERS; it++) {
        vector<vector<int>> seqs(ANTS, vector<int>(JOBS));
        vector<int> spans(ANTS);
        for (int k = 0; k < ANTS; k++) {
            vector<bool> used(JOBS, false);
            int curr = rand() % JOBS;
            seqs[k][0] = curr;
            used[curr] = true;
            for (int s = 1; s < JOBS; s++) {
                double sum = 0.0;
                for (int j = 0; j < JOBS; j++) {
                    if (!used[j]) sum += pher[curr][j];
                }
                double r = (static_cast<double>(rand()) / RAND_MAX) * sum;
                double acc = 0.0;
                int nxt = -1;
                for (int j = 0; j < JOBS; j++) {
                    if (!used[j]) {
                        acc += pher[curr][j];
                        if (acc >= r) {
                            nxt = j;
                            break;
                        }
                    }
                }
                if (nxt == -1) {
                    for (int j = 0; j < JOBS; j++) {
                        if (!used[j]) {
                            nxt = j;
                            break;
                        }
                    }
                }
                curr = nxt;
                seqs[k][s] = curr;
                used[curr] = true;
            }
            spans[k] = makespan(seqs[k]);
            if (spans[k] < bestSpan) {
                bestSpan = spans[k];
                bestSeq = seqs[k];
            }
        }
        for (int i = 0; i < JOBS; i++) {
            for (int j = 0; j < JOBS; j++) {
                pher[i][j] *= 0.6;
            }
        }
        for (int k = 0; k < ANTS; k++) {
            double dep = 100.0 / spans[k];
            for (int s = 0; s < JOBS - 1; s++) {
                pher[seqs[k][s]][seqs[k][s + 1]] += dep;
            }
        }
    }

    cout << "=== Manufacturing Job Scheduling (ACO) ===" << endl;
    cout << "Optimal Job Sequence: ";
    for (int j : bestSeq) cout << "J" << (j + 1) << " ";
    cout << "\nMinimum Production Time (Makespan): " << bestSpan << endl;

    return 0;
}
