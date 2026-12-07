/*
 * ============================================================================
 * 1. Program Title:
 *    College Timetable Generator using Constraint Satisfaction Problem (CSP)
 *
 * 2. Problem Statement:
 *    A college department must schedule 5 courses:
 *      - AI   : Faculty A, Group 1
 *      - CN   : Faculty B, Group 1
 *      - DBMS : Faculty A, Group 2
 *      - OS   : Faculty C, Group 2
 *      - ML   : Faculty B, Group 3
 *    across 4 time slots (`Slot 1..4`) and 3 classrooms (`Room 1..3`) subject to:
 *      1. Same faculty cannot teach two courses simultaneously.
 *      2. Same student group cannot attend two courses simultaneously.
 *      3. Same classroom cannot host two courses in the same time slot.
 *    Formulate and solve the problem as a Constraint Satisfaction Problem (CSP).
 *
 * 3. Objective:
 *    To express university timetabling in standard CSP form (Variables,
 *    Cartesian Product Domain of `(Slot, Room)` pairs, and Binary Constraints)
 *    and solve it via Backtracking Search.
 *
 * 4. Algorithm Explanation:
 *    The problem is modeled as a CSP with 5 variables (courses `0..4`), each
 *    having a 12-element domain `{1..4} x {1..3}` of `(slot, room)` pairs.
 *    `solveTimetableCSP()` assigns variables sequentially, testing binary
 *    consistency via `isConsistent()` against already-assigned courses and
 *    backtracking (`-1`) whenever all domain pairs conflict.
 *
 * 5. AI Concepts:
 *    - Constraint Satisfaction Problem (CSP): Declarative separation of
 *      domain values `(Slot, Room)` and constraint predicates (`isConsistent`).
 *    - Binary Inequality Constraints: Conditional non-equality whenever two
 *      variables share the same time slot.
 *    - Backtracking Search: Systematic depth-first assignment with pruning.
 *
 * 6. Searching Technique:
 *    CSP Backtracking Search. It is appropriate because course timetabling
 *    has hard, coupled resource conflicts where testing consistency at every
 *    step prunes invalid partial schedules immediately.
 *
 * 7. Step-by-Step Working:
 *    1. Define the 5 courses with their faculty and student group attributes.
 *    2. Initialize `assignedSlot[0..4] = -1` and `assignedRoom[0..4] = -1`.
 *    3. Call `solveTimetableCSP(0, assignedSlot, assignedRoom)`:
 *       a. If `courseIdx == 5`, all variables are validly assigned -> return true.
 *       b. For each `(slot, room)` in `{1..4} x {1..3}`:
 *          - Check `isConsistent(courseIdx, slot, room, ...)`.
 *          - If consistent, assign slot & room and recurse on `courseIdx + 1`.
 *          - Reset to `-1` upon failure to backtrack.
 *    4. Print the generated valid timetable table.
 *
 * 8. Mathematical Formulas:
 *    - Domain Size per Variable: |D| = NUM_SLOTS * NUM_ROOMS = 4 * 3 = 12
 *    - Binary Constraints for all `prev < courseIdx` with `assignedSlot[prev] == slot`:
 *        faculty[prev] != faculty[courseIdx]
 *        groups[prev]  != groups[courseIdx]
 *        assignedRoom[prev] != room
 *
 * 9. Input Format:
 *    None (5 courses, 4 slots, and 3 classrooms are predefined).
 *
 * 10. Output Format:
 *     Prints `=== College Timetable Generator (CSP) ===` followed by a
 *     table mapping each Course to Faculty, Student Group, Time Slot, and Room.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output:
 *     === College Timetable Generator (CSP) ===
 *     Course	| Faculty	| Student Group	| Time Slot	| Classroom
 *     --------------------------------------------------------------------
 *     AI	| Faculty A	| Group 1	| Slot 1	| Room 1
 *     CN	| Faculty B	| Group 1	| Slot 2	| Room 1
 *     DBMS	| Faculty A	| Group 2	| Slot 2	| Room 2
 *     OS	| Faculty C	| Group 2	| Slot 1	| Room 2
 *     ML	| Faculty B	| Group 3	| Slot 1	| Room 3
 *
 * 13. Sample Execution Explanation:
 *     AI takes `(Slot 1, Room 1)`. CN avoids Group 1 clash in Slot 1 and
 *     takes `(Slot 2, Room 1)`. DBMS avoids Faculty A clash in Slot 1 and
 *     Room 1 clash in Slot 2, taking `(Slot 2, Room 2)`. OS takes `(Slot 1,
 *     Room 2)` and ML takes `(Slot 1, Room 3)` with zero conflicts.
 *
 * 14. Important Variables:
 *     - NUM_COURSES (5), NUM_SLOTS (4), NUM_ROOMS (3).
 *     - courses[], faculty[], groups[]: Course properties.
 *     - assignedSlot[], assignedRoom[]: CSP assignment arrays.
 *
 * 15. Functions:
 *     - isConsistent(courseIdx, slot, room, assignedSlot, assignedRoom):
 *         Verifies all 3 CSP constraints against previously scheduled courses.
 *     - solveTimetableCSP(courseIdx, assignedSlot, assignedRoom):
 *         Recursive backtracking CSP solver.
 *     - main(): Initializes assignments, runs `solveTimetableCSP()`, prints table.
 *
 * 16. Code Working:
 *     Each variable has a composite value `(slot, room)` stored across two
 *     parallel integer vectors `assignedSlot` and `assignedRoom`. `isConsistent`
 *     checks only `prev < courseIdx`, ensuring O(N) verification per step.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(N^2) (constant O(1) for N=5, D=12) when no backtracking
 *                     occurs.
 *     - Average Case: Heavily pruned below O(D^N) via early consistency checks.
 *     - Worst Case  : O(N * D^N), where N = 5 courses and D = 12 `(Slot, Room)` pairs.
 *
 * 18. Space Complexity:
 *     - O(N) (constant O(1) for N = 5) for assignment vectors and recursion stack.
 *
 * 19. Applications:
 *     - College and school course-faculty-room timetabling.
 *     - Meeting room and resource reservation systems.
 *     - Cloud/cluster container co-scheduling with anti-affinity rules.
 *
 * 20. Limitations:
 *     - Static 5-course dataset; does not support soft preferences (e.g.,
 *       avoiding back-to-back classes or morning-only faculty preferences).
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: How is this problem formulated as a CSP?
 *     A1: Variables are the 5 courses, domain is the 12 `(Slot, Room)` pairs,
 *         and constraints forbid same faculty, same group, or same room in
 *         the same slot.
 *     Q2: What is the domain size `|D|` for each course?
 *     A2: `4 slots * 3 rooms = 12` possible `(Slot, Room)` pairs.
 *     Q3: Why can ML and AI both run in Slot 1?
 *     A3: AI has Faculty A / Group 1 / Room 1, while ML has Faculty B / Group 3
 *         / Room 3—all three resources are distinct.
 *     Q4: What is Arc Consistency / Forward Checking, and could it help here?
 *     A4: Forward checking removes conflicting `(Slot, Room)` values from
 *         future courses' domains immediately after an assignment, detecting
 *         dead ends earlier on large campuses.
 *     Q5: How do P61 and P62 compare?
 *     A5: Both solve the same 5-course timetabling problem using backtracking;
 *         P61 presents it as DFS state-space search and P62 as CSP formulation.
 *     Q6: What happens if `NUM_ROOMS` is reduced to `1` and `NUM_SLOTS = 4`?
 *     A6: 5 courses cannot fit into `4 * 1 = 4` `(Slot, Room)` pairs by the
 *         Pigeonhole Principle, so `solveTimetableCSP()` returns false.
 *     Q7: Why is `assignedSlot[courseIdx] = -1` needed after recursion fails?
 *     A7: To clear the failed assignment during backtracking before trying the
 *         next `(slot, room)` pair.
 *     Q8: Can a faculty member teach in two different rooms in two different slots?
 *     A8: Yes! Constraints only apply when `assignedSlot[prev] == slot`.
 *
 * 22. Key Takeaway:
 *     CSP Backtracking provides a clean declarative framework for multi-resource
 *     college timetabling by enforcing faculty, group, and room consistency.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>

using namespace std;

const int NUM_COURSES = 5;
const int NUM_SLOTS = 4;
const int NUM_ROOMS = 3;

vector<string> courses = { "AI", "CN", "DBMS", "OS", "ML" };
vector<string> faculty = { "Faculty A", "Faculty B", "Faculty A", "Faculty C", "Faculty B" };
vector<string> groups  = { "Group 1",   "Group 1",   "Group 2",   "Group 2",   "Group 3" };

bool isConsistent(int courseIdx, int slot, int room,
                  const vector<int>& assignedSlot,
                  const vector<int>& assignedRoom) {
    for (int prev = 0; prev < courseIdx; prev++) {
        if (assignedSlot[prev] == slot) {
            if (faculty[prev] == faculty[courseIdx]) return false;
            if (groups[prev] == groups[courseIdx]) return false;
            if (assignedRoom[prev] == room) return false;
        }
    }
    return true;
}

bool solveTimetableCSP(int courseIdx, vector<int>& assignedSlot, vector<int>& assignedRoom) {
    if (courseIdx == NUM_COURSES) {
        return true;
    }

    for (int slot = 1; slot <= NUM_SLOTS; slot++) {
        for (int room = 1; room <= NUM_ROOMS; room++) {
            if (isConsistent(courseIdx, slot, room, assignedSlot, assignedRoom)) {
                assignedSlot[courseIdx] = slot;
                assignedRoom[courseIdx] = room;

                if (solveTimetableCSP(courseIdx + 1, assignedSlot, assignedRoom)) {
                    return true;
                }

                assignedSlot[courseIdx] = -1;
                assignedRoom[courseIdx] = -1;
            }
        }
    }
    return false;
}

int main() {
    vector<int> assignedSlot(NUM_COURSES, -1);
    vector<int> assignedRoom(NUM_COURSES, -1);

    cout << "=== College Timetable Generator (CSP) ===" << endl;
    if (solveTimetableCSP(0, assignedSlot, assignedRoom)) {
        cout << "Course\t| Faculty\t| Student Group\t| Time Slot\t| Classroom" << endl;
        cout << "--------------------------------------------------------------------" << endl;
        for (int i = 0; i < NUM_COURSES; i++) {
            cout << courses[i] << "\t| " << faculty[i] << "\t| " << groups[i]
                 << "\t| Slot " << assignedSlot[i] << "\t| Room " << assignedRoom[i] << endl;
        }
    } else {
        cout << "No valid timetable satisfies all CSP constraints." << endl;
    }

    return 0;
}
