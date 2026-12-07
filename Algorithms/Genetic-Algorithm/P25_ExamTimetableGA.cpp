/*
 * ============================================================================
 * 1. Program Title:
 *    Examination Timetable Optimization using Genetic Algorithm
 *
 * 2. Problem Statement:
 *    Schedule 10 subjects (0..9) across 5 days with 3 time slots per day
 *    (15 total slots, indexed 0..14). Given 12 pairs of subjects that share
 *    common enrolled students (`conflicts`), find an exam timetable that
 *    minimizes the total number of scheduling conflicts using a Genetic
 *    Algorithm.
 *
 * 3. Objective:
 *    To apply integer-encoded Genetic Algorithm optimization (Tournament
 *    Selection, Single-Point Crossover, Random Slot Mutation, and Elitism)
 *    to minimize exam clashes.
 *
 * 4. Algorithm Explanation:
 *    Each chromosome is an integer array of length 10 where `chrom[s]` in
 *    `0..14` represents the assigned time slot for subject `s`. The penalty
 *    function `countConflicts()` counts how many conflicting pairs share the
 *    same slot. Starting from 40 random timetables, the GA runs up to 100
 *    generations (stopping early if `bestConf == 0`), using tournament selection,
 *    single-point crossover, and random gene mutation (rate 0.15).
 *
 * 5. AI Concepts:
 *    - Evolutionary Optimization (Genetic Algorithm): Searching 15^10 possible
 *      timetables stochastically.
 *    - Penalty / Conflict Minimization: Guiding evolution toward zero clashes.
 *    - Early Stopping & Elitism: Halting immediately once `bestConf == 0` and
 *      preserving the lowest-conflict timetable each generation.
 *
 * 6. Searching Technique:
 *    Evolutionary Metaheuristic Search (Genetic Algorithm). It is appropriate
 *    because university exam timetabling has an exponential search space
 *    (S^N) where evolutionary search rapidly finds conflict-free schedules.
 *
 * 7. Step-by-Step Working:
 *    1. Seed the random generator and initialize 40 random chromosomes with
 *       slot values `0..14`.
 *    2. Evaluate `best` and `bestConf = countConflicts(best)`.
 *    3. Loop `g = 1..100` while `bestConf > 0`:
 *       a. Copy `best` to `next[0]` (elitism).
 *       b. For `i = 1..39`:
 *          - Select two parents `p1`, `p2` via binary tournament (lower
 *            conflicts wins).
 *          - Choose random crossover `point` in `0..9`.
 *          - Copy `p1[j]` for `j < point`, `p2[j]` for `j >= point`, and
 *            randomly reassign any gene to `0..14` with probability 0.15.
 *          - Update `best`/`bestConf` if the child has fewer conflicts.
 *       c. Replace `pop` with `next`.
 *    4. Decode each `best[s]` into Day `(best[s] / 3) + 1` and Slot
 *       `(best[s] % 3) + 1` and print the schedule and conflict count.
 *
 * 8. Mathematical Formulas:
 *    - Conflict Count:
 *        Conflicts(chrom) = sum_{(u,v) in conflicts} [ chrom[u] == chrom[v] ]
 *    - Day & Slot Mapping:
 *        Day  = (slotIndex / 3) + 1
 *        Slot = (slotIndex % 3) + 1
 *
 * 9. Input Format:
 *    None (10 subjects, 15 slots, and 12 conflict pairs are predefined).
 *
 * 10. Output Format:
 *     Prints each Subject (1..10) with its assigned Day (1..5) and Slot (1..3),
 *     followed by `Total Conflicts: <count>`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies due to random seed):
 *     === Examination Timetable Optimization (Genetic Algorithm) ===
 *       Subject 1 -> Day 2, Slot 3
 *       Subject 2 -> Day 1, Slot 2
 *       Subject 3 -> Day 4, Slot 1
 *       Subject 4 -> Day 5, Slot 2
 *       Subject 5 -> Day 3, Slot 1
 *       Subject 6 -> Day 1, Slot 3
 *       Subject 7 -> Day 2, Slot 1
 *       Subject 8 -> Day 4, Slot 2
 *       Subject 9 -> Day 5, Slot 1
 *       Subject 10 -> Day 3, Slot 3
 *     Total Conflicts: 0
 *
 * 13. Sample Execution Explanation:
 *     With 15 available slots and sparse conflicts (degree <= 3 per subject),
 *     the GA rapidly eliminates overlapping slots through crossover and
 *     mutation, reaching `Total Conflicts: 0` within the first few generations.
 *
 * 14. Important Variables:
 *     - SUBJECTS (10), SLOTS (15), POP_SIZE (40), GENERATIONS (100).
 *     - conflicts[][]: List of 12 subject pairs sharing students.
 *     - pop[][]      : Population of 40 candidate timetables.
 *     - best[]       : Lowest-conflict timetable found.
 *     - bestConf     : Minimum number of conflicts achieved.
 *
 * 15. Functions:
 *     - countConflicts(chrom): Counts pairs in `conflicts` sharing a slot.
 *     - main(): Runs the GA optimization loop and prints the decoded schedule.
 *
 * 16. Code Working:
 *     Unlike TSP (which needs permutation crossover), exam slots can repeat
 *     for non-conflicting subjects, so standard single-point integer crossover
 *     is directly valid. Fixed the earlier bug `(s << 1)` to `(s + 1)` so
 *     subjects display as `Subject 1 .. Subject 10` instead of `0, 2, 4...`.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(P * (S + C)) if a conflict-free timetable is found in
 *                     generation 1.
 *     - Average/Worst Case: O(G * P * (S + C)), where G = 100, P = 40, S = 10,
 *                           and C = 12 conflict pairs.
 *
 * 18. Space Complexity:
 *     - O(P * S + C) for the population matrix and conflict list.
 *
 * 19. Applications:
 *     - University examination and lecture timetabling.
 *     - Sports league fixture scheduling without venue/team clashes.
 *     - Radio frequency assignment in wireless networks.
 *
 * 20. Limitations:
 *     - Minimizes hard conflicts only; does not enforce soft preferences like
 *       spacing out consecutive exams for students.
 *     - Stochastic search may not find 0 conflicts if the graph is very dense
 *       and slots are tight (whereas CSP backtracking guarantees finding one
 *       if it exists).
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What does each gene in a chromosome represent here?
 *     A1: Gene `j` holds an integer `0..14` indicating the time slot assigned
 *         to Subject `j`.
 *     Q2: Why is single-point crossover valid here without repair, unlike P23?
 *     A2: Multiple non-conflicting subjects are allowed to share the same slot,
 *         so duplicate values in a chromosome are completely legal.
 *     Q3: What is the stopping condition of the GA loop?
 *     A3: Either 100 generations complete OR `bestConf` drops to 0 (early exit).
 *     Q4: How is flat slot `0..14` converted to Day and Slot?
 *     A4: `Day = (slot / 3) + 1` and `Slot = (slot % 3) + 1`.
 *     Q5: How does Tournament Selection work for minimization?
 *     A5: It compares two random timetables and picks the one with fewer
 *         conflicts (`<=`).
 *     Q6: What is the role of mutation rate `0.15`?
 *     A6: With 15% probability per gene, it assigns a subject to a random new
 *         slot to resolve stubborn conflicts.
 *     Q7: How does this GA approach compare to P14 (CSP Backtracking)?
 *     A7: CSP guarantees an exact valid solution if one exists, whereas GA
 *         scales better to large campuses with hundreds of subjects and soft
 *         objectives.
 *     Q8: What happens if all 12 conflict pairs are satisfied?
 *     A8: `countConflicts(best)` equals 0 and the loop exits early.
 *
 * 22. Key Takeaway:
 *     Integer-encoded Genetic Algorithms rapidly evolve conflict-free exam
 *     timetables by minimizing clash penalties via selection, crossover, and
 *     mutation.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>

using namespace std;

const int SUBJECTS = 10;
const int SLOTS = 15; // 5 days x 3 slots/day
const int POP_SIZE = 40;
const int GENERATIONS = 100;

vector<vector<int>> conflicts = {
    {0,1}, {0,2}, {1,3}, {2,4}, {3,5}, {4,6}, {5,7}, {6,8}, {7,9}, {8,9}, {1,4}, {2,5}
};

int countConflicts(const vector<int>& chrom) {
    int c = 0;
    for (const vector<int>& pair : conflicts) {
        if (chrom[pair[0]] == chrom[pair[1]]) c++;
    }
    return c;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<int>> pop(POP_SIZE, vector<int>(SUBJECTS));
    for (int i = 0; i < POP_SIZE; i++) {
        for (int j = 0; j < SUBJECTS; j++) {
            pop[i][j] = rand() % SLOTS;
        }
    }

    vector<int> best = pop[0];
    int bestConf = countConflicts(best);

    for (int g = 1; g <= GENERATIONS && bestConf > 0; g++) {
        vector<vector<int>> next(POP_SIZE, vector<int>(SUBJECTS));
        next[0] = best;
        for (int i = 1; i < POP_SIZE; i++) {
            int a = rand() % POP_SIZE, b = rand() % POP_SIZE;
            const vector<int>& p1 = (countConflicts(pop[a]) <= countConflicts(pop[b])) ? pop[a] : pop[b];
            a = rand() % POP_SIZE;
            b = rand() % POP_SIZE;
            const vector<int>& p2 = (countConflicts(pop[a]) <= countConflicts(pop[b])) ? pop[a] : pop[b];

            int point = rand() % SUBJECTS;
            vector<int> child(SUBJECTS);
            for (int j = 0; j < SUBJECTS; j++) {
                child[j] = (j < point) ? p1[j] : p2[j];
                if ((static_cast<double>(rand()) / RAND_MAX) < 0.15) {
                    child[j] = rand() % SLOTS;
                }
            }
            next[i] = child;
            int c = countConflicts(child);
            if (c < bestConf) {
                bestConf = c;
                best = child;
            }
        }
        pop = next;
    }

    cout << "=== Examination Timetable Optimization (Genetic Algorithm) ===" << endl;
    for (int s = 0; s < SUBJECTS; s++) {
        int day = (best[s] / 3) + 1;
        int slot = (best[s] % 3) + 1;
        cout << "  Subject " << (s + 1) << " -> Day " << day << ", Slot " << slot << endl;
    }
    cout << "Total Conflicts: " << bestConf << endl;

    return 0;
}
