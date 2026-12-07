/*
 * ============================================================================
 * 1. Program Title:
 *    Examination Timetable Scheduling using Constraint Satisfaction Problem (CSP)
 *
 * 2. Problem Statement:
 *    Schedule examinations for 5 subjects (Artificial Intelligence, Computer
 *    Networks, DBMS, Operating Systems, Machine Learning) across 3 days with
 *    4 time slots per day (12 slots total). Subjects that share common enrolled
 *    students (given by a conflict matrix) cannot be scheduled in the same
 *    time slot.
 *
 * 3. Objective:
 *    To formulate examination timetabling as a Constraint Satisfaction Problem
 *    (CSP) and find a valid conflict-free schedule via Backtracking Search.
 *
 * 4. Algorithm Explanation:
 *    A CSP consists of Variables (5 subjects), Domains (12 time slots 0..11),
 *    and Binary Constraints (`conflict[i][j] == 1 => slot[i] != slot[j]`).
 *    Backtracking Search assigns one subject at a time, checks consistency
 *    against already assigned subjects, recurses forward on valid slots, and
 *    backtracks (`assignedSlot[i] = -1`) if a dead end is encountered.
 *
 * 5. AI Concepts:
 *    - Constraint Satisfaction Problem (CSP): Variables, finite domains, and
 *      relational constraints.
 *    - Backtracking Search: Depth-first variable assignment with incremental
 *      consistency checking.
 *    - Graph Coloring Equivalence: Exam timetabling with conflicts is
 *      isomorphic to graph vertex coloring where slots are colors.
 *
 * 6. Searching Technique:
 *    CSP Backtracking Search (Depth-First Search with early constraint
 *    pruning). It is appropriate because checking conflicts incrementally at
 *    each subject prunes invalid subtrees immediately before reaching leaves.
 *
 * 7. Step-by-Step Working:
 *    1. Define the 5 subjects and the 5 x 5 symmetric `conflict[][]` matrix.
 *    2. Initialize `assignedSlot[0..4] = -1`.
 *    3. Call `solveCSP(0, assignedSlot)`:
 *       a. If `subjectIdx == 5`, all subjects are scheduled -> return true.
 *       b. For `slot = 0` to `11`:
 *          - Check `isConsistent(subjectIdx, slot, assignedSlot)`.
 *          - If consistent, assign `assignedSlot[subjectIdx] = slot` and
 *            recurse for `subjectIdx + 1`.
 *          - If recursion fails, reset `assignedSlot[subjectIdx] = -1`.
 *    4. Convert each flat slot index (0..11) into Day `(slot / 4) + 1` and
 *       Slot `(slot % 4) + 1` and print the formatted timetable.
 *
 * 8. Mathematical Formulas:
 *    - Total Slots: TOTAL_SLOTS = DAYS * SLOTS_PER_DAY = 3 * 4 = 12
 *    - Slot Decoding:
 *        Day  = (slotIndex / SLOTS_PER_DAY) + 1
 *        Slot = (slotIndex % SLOTS_PER_DAY) + 1
 *    - Binary Constraint:
 *        conflict[i][j] = 1  ==>  assignedSlot[i] != assignedSlot[j]
 *
 * 9. Input Format:
 *    None (subjects, 3x4 slot grid, and conflict matrix are predefined).
 *
 * 10. Output Format:
 *     Prints a table mapping each subject to its assigned Day (1..3) and
 *     Time Slot (1..4), or a failure message if unsatisfiable.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output:
 *     === Examination Timetable (CSP) ===
 *     Subject                 | Day   | Time Slot
 *     ----------------------------------------------------
 *     Artificial Intelligence | Day 1 | Slot 1
 *     Computer Networks       | Day 1 | Slot 2
 *     DBMS                    | Day 1 | Slot 2
 *     Operating Systems       | Day 1 | Slot 1
 *     Machine Learning        | Day 1 | Slot 3
 *
 * 13. Sample Execution Explanation:
 *     - AI (0) gets Slot 0 (Day 1, Slot 1).
 *     - CN (1) conflicts with AI -> skips 0, gets Slot 1 (Day 1, Slot 2).
 *     - DBMS (2) conflicts with AI, NOT CN -> skips 0, gets Slot 1 (Day 1, Slot 2).
 *     - OS (3) conflicts with CN and DBMS, NOT AI -> gets Slot 0 (Day 1, Slot 1).
 *     - ML (4) conflicts with AI(0), CN(1), OS(0) -> skips 0 and 1, gets
 *       Slot 2 (Day 1, Slot 3). All constraints are satisfied!
 *
 * 14. Important Variables:
 *     - NUM_SUBJECTS (5), DAYS (3), SLOTS_PER_DAY (4), TOTAL_SLOTS (12).
 *     - subjects[]    : Names of the 5 examination subjects.
 *     - conflict[5][5]: Symmetric matrix (1 = common students, 0 = none).
 *     - assignedSlot[]: Flat slot index (0..11) assigned to each subject.
 *
 * 15. Functions:
 *     - isConsistent(subjectIdx, slot, assignedSlot):
 *         Verifies no previously scheduled conflicting subject uses `slot`.
 *     - solveCSP(subjectIdx, assignedSlot):
 *         Recursive backtracking solver assigning slots to all subjects.
 *     - main():
 *         Initializes `assignedSlot`, calls `solveCSP()`, and prints table.
 *
 * 16. Code Working:
 *     `assignedSlot` stores flat indices 0..11 so a single loop tries every
 *     (Day, Slot) pair cleanly. `isConsistent()` only checks `prev < subjectIdx`
 *     because later subjects are still unassigned. `printf` prints
 *     `subjects[i].c_str()` safely for C-string `%s` formatting.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(N^2) (constant O(1) for N=5) if first non-conflicting
 *                     slots succeed without backtracking.
 *     - Average Case: Much smaller than O(D^N) thanks to immediate conflict
 *                     pruning.
 *     - Worst Case  : O(N * D^N), where N = 5 subjects and D = 12 slots.
 *
 * 18. Space Complexity:
 *     - O(N) for `assignedSlot` and recursion depth N, plus O(N^2) for the
 *       conflict matrix (overall O(1) for fixed N = 5).
 *
 * 19. Applications:
 *     - University examination and classroom timetabling.
 *     - Conference session scheduling without speaker/attendee clashes.
 *     - Register allocation in compilers (graph coloring).
 *
 * 20. Limitations:
 *     - Uses static subject and conflict data rather than file/user input.
 *     - Does not spread exams across days for student study gaps (packs into
 *       Day 1 first because slots are tried in ascending order).
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What are the three main components of a CSP?
 *     A1: Variables (subjects), Domains (12 time slots), and Constraints
 *         (no conflicting subjects in the same slot).
 *     Q2: How is flat slot index `s` converted to Day and Slot?
 *     A2: Day = (s / 4) + 1 and Slot = (s % 4) + 1.
 *     Q3: Why can Operating Systems and Artificial Intelligence share Day 1 Slot 1?
 *     A3: Because `conflict[0][3] == 0`, meaning AI and OS share no students.
 *     Q4: Why did the original `printf` with `%s` and `std::string` cause a bug?
 *     A4: `printf("%s", ...)` expects a `const char*` pointer, not a C++
 *         `std::string` object; `.c_str()` is required.
 *     Q5: How is this problem related to Graph Coloring?
 *     A5: Subjects are vertices, conflicts are edges, and time slots are
 *         colors; no adjacent vertices may share a color.
 *     Q6: What is the minimum number of slots needed for these 5 subjects?
 *     A6: 3 slots (chromatic number of the conflict graph is 3).
 *     Q7: How could we make the schedule spread exams evenly across the 3 days?
 *     A7: By adding a soft constraint or ordering slots by Day-major round-robin
 *         (Day 1 Slot 1, Day 2 Slot 1, Day 3 Slot 1, ...).
 *     Q8: What happens if `TOTAL_SLOTS` is reduced to 2?
 *     A8: Since {AI, CN, ML} form a triangle of mutual conflicts, 2 slots are
 *         insufficient and `solveCSP` returns false.
 *
 * 22. Key Takeaway:
 *     CSP Backtracking solves conflict-free exam timetabling by assigning one
 *     subject at a time and pruning conflicting slots immediately.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>
#include <cstdio>

using namespace std;

const int NUM_SUBJECTS = 5;
const int DAYS = 3;
const int SLOTS_PER_DAY = 4;
const int TOTAL_SLOTS = DAYS * SLOTS_PER_DAY;

vector<string> subjects = {
    "Artificial Intelligence",
    "Computer Networks",
    "DBMS",
    "Operating Systems",
    "Machine Learning"
};

// conflict[i][j] = 1 means subjects i and j share enrolled students.
vector<vector<int>> conflict = {
    // AI  CN  DB  OS  ML
    {  0,  1,  1,  0,  1 }, // AI shares students with CN, DBMS, ML
    {  1,  0,  0,  1,  1 }, // CN shares students with AI, OS, ML
    {  1,  0,  0,  1,  0 }, // DBMS shares students with AI, OS
    {  0,  1,  1,  0,  1 }, // OS shares students with CN, DBMS, ML
    {  1,  1,  0,  1,  0 }  // ML shares students with AI, CN, OS
};

bool isConsistent(int subjectIdx, int slot, const vector<int>& assignedSlot) {
    for (int prev = 0; prev < subjectIdx; prev++) {
        if (conflict[subjectIdx][prev] == 1 && assignedSlot[prev] == slot) {
            return false;
        }
    }
    return true;
}

bool solveCSP(int subjectIdx, vector<int>& assignedSlot) {
    if (subjectIdx == NUM_SUBJECTS) {
        return true;
    }

    for (int slot = 0; slot < TOTAL_SLOTS; slot++) {
        if (isConsistent(subjectIdx, slot, assignedSlot)) {
            assignedSlot[subjectIdx] = slot;
            if (solveCSP(subjectIdx + 1, assignedSlot)) {
                return true;
            }
            assignedSlot[subjectIdx] = -1; // Backtrack
        }
    }
    return false;
}

int main() {
    vector<int> assignedSlot(NUM_SUBJECTS, -1);

    cout << "=== Examination Timetable (CSP) ===" << endl;
    if (solveCSP(0, assignedSlot)) {
        cout << "Subject                 | Day   | Time Slot" << endl;
        cout << "---------------------------------------------" << endl;
        for (int i = 0; i < NUM_SUBJECTS; i++) {
            int day = (assignedSlot[i] / SLOTS_PER_DAY) + 1;
            int slot = (assignedSlot[i] % SLOTS_PER_DAY) + 1;
            printf("%-23s | Day %d | Slot %d\n", subjects[i].c_str(), day, slot);
        }
    } else {
        cout << "No valid examination timetable exists." << endl;
    }

    return 0;
}
