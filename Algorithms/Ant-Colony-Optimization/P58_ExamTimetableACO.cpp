/*
 * ============================================================================
 * 1. Program Title:
 *    Examination Timetable Optimization using Ant Colony Optimization (ACO)
 *
 * 2. Problem Statement:
 *    Schedule 8 university subjects (`1..8`) across 6 available time slots
 *    (`1..6`) given 10 pairs of subjects that share common enrolled students
 *    (`conflicts`). Minimize the total number of scheduling conflicts using
 *    Ant Colony Optimization (ACO).
 *
 * 3. Objective:
 *    To apply matrix-pheromone Ant Colony Optimization (`pher[subject][slot]`)
 *    to graph coloring / examination timetabling and stop immediately once a
 *    zero-conflict schedule is found.
 *
 * 4. Algorithm Explanation:
 *    Pheromone matrix `pher[8][6]` stores the desirability of placing subject
 *    `s` in time slot `sl` (initialized to `1.0`). Over up to 40 iterations
 *    (stopping early if `bestConf == 0`), 15 ants build complete 8-subject
 *    timetables by sampling each subject's slot proportionally to `pher[s][sl]`.
 *    After 40% pheromone evaporation (`* 0.6`), each ant deposits `10.0 / (1.0
 *    + confs[k])` onto its chosen `(s, slot)` pairs, reinforcing low-conflict
 *    assignments.
 *
 * 5. AI Concepts:
 *    - Swarm Intelligence (ACO): Matrix-based assignment pheromone learning.
 *    - Constraint Optimization / Graph Coloring: Assigning slots (`colors`)
 *      to minimize edge clashes (`conflicts`).
 *    - Early Termination: Exiting as soon as `bestConf == 0` is reached.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Assignment ACO). It is
 *    appropriate for timetabling because pheromone trails accumulate on
 *    conflict-free `(subject, slot)` pairs across iterations.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize `pher[8][6] = 1.0`.
 *    2. Loop `it = 1..40` while `bestConf > 0`:
 *       a. Each of 15 ants selects a time slot `0..5` for every subject `0..7`
 *          via roulette wheel over `pher[s][0..5]`.
 *       b. Count conflicts via `countConflicts(sols[k])` and update `best` /
 *          `bestConf`.
 *       c. Evaporate all `pher[s][sl] *= 0.6`.
 *       d. Deposit `10.0 / (1.0 + confs[k])` on `(s, sols[k][s])` for each ant.
 *    3. Print each Subject (`1..8`) mapped to Time Slot (`1..6`) and total
 *       conflicts.
 *
 * 8. Mathematical Formulas:
 *    - Conflict Count    : confs(tt) = sum_{(u,v) in conflicts} [ tt[u] == tt[v] ]
 *    - Pheromone Deposit : dep = 10.0 / (1.0 + confs[k])
 *    - Evaporation       : pher[s][sl] <- 0.6 * pher[s][sl]
 *
 * 9. Input Format:
 *    None (8 subjects, 6 slots, and 10 conflict pairs are predefined).
 *
 * 10. Output Format:
 *     Prints `Subject 1..8 -> Time Slot <1..6>` and `Total Conflicts: <c>`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies due to random seed):
 *     === Examination Timetable Optimization (ACO) ===
 *       Subject 1 -> Time Slot 4
 *       Subject 2 -> Time Slot 2
 *       Subject 3 -> Time Slot 1
 *       Subject 4 -> Time Slot 5
 *       Subject 5 -> Time Slot 3
 *       Subject 6 -> Time Slot 6
 *       Subject 7 -> Time Slot 1
 *       Subject 8 -> Time Slot 4
 *     Total Conflicts: 0
 *
 * 13. Sample Execution Explanation:
 *     With 6 slots available and sparse student conflicts (at most 3 conflicts
 *     per subject), ants rapidly discover a 0-conflict timetable (`bestConf = 0`)
 *     within the first few iterations and terminate early.
 *
 * 14. Important Variables:
 *     - SUBJECTS (8), SLOTS (6), ANTS (15), ITERS (40).
 *     - conflicts[][]: 10 conflicting subject pairs.
 *     - pher[8][6]   : Pheromone strength for assigning subject `s` to slot `sl`.
 *     - best[], bestConf: Best timetable and minimum conflict count found.
 *
 * 15. Functions:
 *     - countConflicts(tt): Counts how many conflicting pairs share a slot.
 *     - main(): Runs ACO loop until 40 iterations or `bestConf == 0`, prints table.
 *
 * 16. Code Working:
 *     Adding `1.0` to the denominator `1.0 + confs[k]` avoids division by zero
 *     when `confs[k] == 0`. Fixed the earlier output bug `(s << 1)` and
 *     `(best[s] << 1)` to `(s + 1)` and `(best[s] + 1)` so subjects display as
 *     `1..8` and slots as `1..6`.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(K * (S * L + C)) if a 0-conflict timetable is found in
 *                     iteration 1.
 *     - Average/Worst Case: O(T * K * (S * L + C)), where T = 40, K = 15,
 *                           S = 8 subjects, L = 6 slots, and C = 10 pairs.
 *
 * 18. Space Complexity:
 *     - O(S * L + K * S + C) for the pheromone matrix, ant solutions, and
 *       conflict pairs.
 *
 * 19. Applications:
 *     - University examination and course timetabling.
 *     - Sports tournament and conference track scheduling.
 *     - Frequency/channel assignment in wireless networks.
 *
 * 20. Limitations:
 *     - Samples slots independently per subject without checking conflicts
 *       during construction (unlike greedy DSATUR-guided ACO), which relies on
 *       having enough slots to hit 0 conflicts quickly.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why is `1.0` added in `10.0 / (1.0 + confs[k])`?
 *     A1: Because when an ant finds a perfect 0-conflict schedule (`confs[k]=0`),
 *         dividing by `confs[k]` directly would cause division by zero!
 *     Q2: What does `pher[s][sl]` represent here?
 *     A2: The desirability of assigning Subject `s` to Time Slot `sl`.
 *     Q3: Why does the loop check `bestConf > 0` in the `for` condition?
 *     A3: Once `bestConf == 0`, a completely conflict-free schedule has been
 *         found, so further iterations are unnecessary.
 *     Q4: Compare P14 (Exam CSP), P25 (Exam GA), and P58 (Exam ACO).
 *     A4: P14 uses deterministic CSP backtracking, P25 uses GA crossover/
 *         mutation, and P58 uses ACO pheromone sampling per `(subject, slot)`.
 *     Q5: What happens if we reduce `SLOTS` from 6 to 2?
 *     A5: Odd cycles in `conflicts` (e.g., `1 - 3 - 5 - 2 - 4 - 1`, a 5-cycle)
 *         make 2-coloring impossible, so ACO minimizes conflicts to 1 instead of 0.
 *     Q6: Why is `int chosen = 0` initialized before the roulette loop?
 *     A6: Acts as a safe default if floating-point rounding keeps `acc < r`.
 *     Q7: What was the bug fixed in the final print loop?
 *     A7: `(s << 1)` and `(best[s] << 1)` were replaced with `(s + 1)` and
 *         `(best[s] + 1)` for accurate 1-based numbering.
 *     Q8: Why does `pher[s][sl] *= 0.6` execute before deposition?
 *     A8: Standard ACO evaporation decays old trails first so new iteration
 *         deposits stand out cleanly.
 *
 * 22. Key Takeaway:
 *     ACO solves examination timetabling by reinforcing low-conflict
 *     `(subject, slot)` assignments with pheromone deposits until clashes vanish.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>

using namespace std;

const int SUBJECTS = 8, SLOTS = 6, ANTS = 15, ITERS = 40;

vector<vector<int>> conflicts = {
    {0,1}, {0,2}, {1,3}, {2,4}, {3,5}, {4,6}, {5,7}, {6,7}, {1,4}, {2,5}
};

int countConflicts(const vector<int>& tt) {
    int c = 0;
    for (const vector<int>& p : conflicts) {
        if (tt[p[0]] == tt[p[1]]) c++;
    }
    return c;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<double>> pher(SUBJECTS, vector<double>(SLOTS, 1.0));
    vector<int> best(SUBJECTS);
    int bestConf = 999999;

    for (int it = 1; it <= ITERS && bestConf > 0; it++) {
        vector<vector<int>> sols(ANTS, vector<int>(SUBJECTS));
        vector<int> confs(ANTS);

        for (int k = 0; k < ANTS; k++) {
            for (int s = 0; s < SUBJECTS; s++) {
                double sum = 0.0;
                for (int sl = 0; sl < SLOTS; sl++) sum += pher[s][sl];
                double r = (static_cast<double>(rand()) / RAND_MAX) * sum;
                double acc = 0.0;
                int chosen = SLOTS - 1;
                for (int sl = 0; sl < SLOTS; sl++) {
                    acc += pher[s][sl];
                    if (acc >= r) {
                        chosen = sl;
                        break;
                    }
                }
                sols[k][s] = chosen;
            }
            confs[k] = countConflicts(sols[k]);
            if (confs[k] < bestConf) {
                bestConf = confs[k];
                best = sols[k];
            }
        }
        for (int s = 0; s < SUBJECTS; s++) {
            for (int sl = 0; sl < SLOTS; sl++) {
                pher[s][sl] *= 0.6;
            }
        }
        for (int k = 0; k < ANTS; k++) {
            double dep = 10.0 / (1.0 + confs[k]);
            for (int s = 0; s < SUBJECTS; s++) {
                pher[s][sols[k][s]] += dep;
            }
        }
    }

    cout << "=== Examination Timetable Optimization (ACO) ===" << endl;
    for (int s = 0; s < SUBJECTS; s++) {
        cout << "  Subject " << (s + 1) << " -> Time Slot " << (best[s] + 1) << endl;
    }
    cout << "Total Conflicts: " << bestConf << endl;

    return 0;
}
