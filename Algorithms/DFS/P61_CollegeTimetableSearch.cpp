/*
 * ============================================================================
 * 1. Program Title:
 *    College Timetable Generator using Depth-First State-Space Search (DFS)
 *
 * 2. Problem Statement:
 *    A college department needs to schedule 5 courses:
 *      - AI   : Faculty A, Group 1
 *      - CN   : Faculty B, Group 1
 *      - DBMS : Faculty A, Group 2
 *      - OS   : Faculty C, Group 2
 *      - ML   : Faculty B, Group 3
 *    across 4 available time slots (`Slot 1..4`) and 3 classrooms (`Room 1..3`)
 *    satisfying three clash constraints:
 *      1. Same faculty cannot teach two courses in the same time slot.
 *      2. Same student group cannot attend two courses in the same time slot.
 *      3. Two courses cannot occupy the same classroom in the same time slot.
 *    Implement a Depth-First State-Space Search algorithm to generate a valid
 *    timetable.
 *
 * 3. Objective:
 *    To model course timetabling as a tree of partial `(slot, room)`
 *    assignments and explore it via Depth-First Search (DFS) with constraint
 *    pruning until a complete conflict-free timetable is found.
 *
 * 4. Algorithm Explanation:
 *    `searchTimetable()` performs a recursive Depth-First Search over the
 *    5 course levels (`courseIdx = 0..4`). At each course, it iterates through
 *    every `(slot, room)` combination (`4 * 3 = 12` branches), calls
 *    `isValidAssignment()` to verify no faculty, group, or room clash occurs
 *    with previously scheduled courses in the same slot, assigns tentatively,
 *    and recurses deeper—undoing the assignment (`-1`) if a subtree fails.
 *
 * 5. AI Concepts:
 *    - State-Space Search (DFS): Treating partial timetables as search states
 *      and `(slot, room)` assignments as actions.
 *    - Pruning / Early Consistency Check: Rejecting invalid branches as soon
 *      as a faculty/group/room conflict appears.
 *    - Knowledge Representation: Tabular course-faculty-group mapping.
 *
 * 6. Searching Technique:
 *    Uninformed Depth-First State-Space Search (DFS) with constraint checking.
 *    It is appropriate because all valid timetables sit at fixed depth `5`
 *    and DFS uses O(N) memory while quickly diving to the first valid leaf.
 *
 * 7. Step-by-Step Working:
 *    1. Define the 5 courses, their assigned faculties, and student groups.
 *    2. Initialize `assignedSlot[0..4] = -1` and `assignedRoom[0..4] = -1`.
 *    3. Call `searchTimetable(0, assignedSlot, assignedRoom)`:
 *       a. If `courseIdx == 5`, all 5 courses are validly placed -> return true.
 *       b. Loop `slot = 1..4` and `room = 1..3`:
 *          - Check `isValidAssignment(courseIdx, slot, room, ...)`.
 *          - Assign `assignedSlot[courseIdx] = slot` and `assignedRoom[courseIdx] = room`.
 *          - Recurse on `courseIdx + 1`; return true if it succeeds.
 *          - Else undo both to `-1` and try the next pair.
 *    4. Print the formatted timetable table (`Course | Faculty | Group | Slot | Room`).
 *
 * 8. Mathematical Formulas:
 *    No numerical optimization formula is used. Feasibility rules for any two
 *    courses `i != j` sharing `assignedSlot[i] == assignedSlot[j]` are:
 *      faculty[i] != faculty[j]  AND  groups[i] != groups[j]  AND  assignedRoom[i] != assignedRoom[j]
 *
 * 9. Input Format:
 *    None (5 courses, 4 slots, and 3 rooms are predefined).
 *
 * 10. Output Format:
 *     Prints a formatted table showing Course, Faculty, Student Group, Time
 *     Slot, and Classroom for all 5 courses.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output:
 *     Valid College Timetable Generated:
 *     Course	| Faculty	| Student Group	| Time Slot	| Classroom
 *     --------------------------------------------------------------------
 *     AI	| Faculty A	| Group 1	| Slot 1	| Room 1
 *     CN	| Faculty B	| Group 1	| Slot 2	| Room 1
 *     DBMS	| Faculty A	| Group 2	| Slot 2	| Room 2
 *     OS	| Faculty C	| Group 2	| Slot 1	| Room 2
 *     ML	| Faculty B	| Group 3	| Slot 1	| Room 3
 *
 * 13. Sample Execution Explanation:
 *     - AI (Fac A, Grp 1) takes Slot 1, Room 1.
 *     - CN (Fac B, Grp 1) clashes with AI on Grp 1 in Slot 1 -> moves to Slot 2, Room 1.
 *     - DBMS (Fac A, Grp 2) clashes with AI on Fac A in Slot 1, and with CN on
 *       Room 1 in Slot 2 -> takes Slot 2, Room 2!
 *     - OS (Fac C, Grp 2) has no clash in Slot 1 with AI (except Room 1 taken)
 *       -> takes Slot 1, Room 2.
 *     - ML (Fac B, Grp 3) has no clash in Slot 1 -> takes Slot 1, Room 3.
 *     All 5 courses fit cleanly into just 2 time slots!
 *
 * 14. Important Variables:
 *     - NUM_COURSES (5), NUM_SLOTS (4), NUM_ROOMS (3).
 *     - courses[], faculty[], groups[]: Course metadata.
 *     - assignedSlot[], assignedRoom[]: Slot and classroom per course.
 *
 * 15. Functions:
 *     - isValidAssignment(courseIdx, slot, room, assignedSlot, assignedRoom):
 *         Checks faculty, student-group, and room conflicts in `slot`.
 *     - searchTimetable(courseIdx, assignedSlot, assignedRoom):
 *         Recursive DFS state-space search over `(slot, room)` pairs.
 *     - main(): Initializes arrays, runs `searchTimetable()`, prints timetable.
 *
 * 16. Code Working:
 *     `isValidAssignment()` only checks courses `0..courseIdx - 1` whose
 *     `assignedSlot[prev] == slot`, since courses in different time slots never
 *     conflict. Nested loops over `slot = 1..4` and `room = 1..3` test the 12
 *     branch choices per level in deterministic order.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(N^2) (constant O(1) for fixed N=5, S=4, R=3) if first
 *                     valid choices succeed without deep backtracking.
 *     - Average Case: Much smaller than O((S*R)^N) due to constraint pruning.
 *     - Worst Case  : O(N * (S * R)^N), where N = 5, S = 4, R = 3 (B = 12).
 *
 * 18. Space Complexity:
 *     - O(N) (constant O(1) for fixed N = 5) for `assignedSlot`, `assignedRoom`,
 *       and DFS recursion stack depth N.
 *
 * 19. Applications:
 *     - University and school lecture/lab timetable generation.
 *     - Conference room and speaker scheduling.
 *     - Operating room and surgical team rostering.
 *
 * 20. Limitations:
 *     - Predefined 5-course dataset; does not accept dynamic user courses.
 *     - Packs all courses into the earliest possible slots (Slot 1 & Slot 2)
 *       without balancing daily workload or room utilization.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why is `if (assignedSlot[prev] == slot)` checked first in `isValidAssignment()`?
 *     A1: Because two courses in DIFFERENT time slots can freely share the
 *         same faculty, student group, or classroom without conflict.
 *     Q2: Why couldn't CN be placed in Slot 1?
 *     A2: Because AI is already in Slot 1 and both belong to `Group 1`.
 *     Q3: Why couldn't DBMS be placed in Slot 1?
 *     A3: Because AI is in Slot 1 and both are taught by `Faculty A`.
 *     Q4: How many time slots were actually needed in the generated timetable?
 *     A4: Only 2 slots (`Slot 1` and `Slot 2`), even though 4 were available.
 *     Q5: What is the difference between this DFS approach (P61) and CSP (P62)?
 *     A5: Structurally they execute identical backtracking search; P61 frames
 *         it as Depth-First State-Space Search while P62 frames it explicitly
 *         in CSP terminology (variables, domains, consistency).
 *     Q6: What is the branching factor of the search tree?
 *     A6: `NUM_SLOTS * NUM_ROOMS = 4 * 3 = 12` candidate pairs per course.
 *     Q7: What happens if `NUM_SLOTS` is reduced to `1`?
 *     A7: Since AI and DBMS share `Faculty A`, they cannot run in the same
 *         slot, so no valid timetable exists and DFS returns false.
 *     Q8: Why do we reset `assignedSlot[courseIdx] = -1` on failure?
 *     A8: To undo the failed branch cleanly during backtracking.
 *
 * 22. Key Takeaway:
 *     Depth-First State-Space Search with incremental clash checks generates
 *     valid multi-resource college timetables cleanly in O(N) space.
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

bool isValidAssignment(int courseIdx, int slot, int room,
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

bool searchTimetable(int courseIdx, vector<int>& assignedSlot, vector<int>& assignedRoom) {
    if (courseIdx == NUM_COURSES) {
        return true;
    }

    for (int slot = 1; slot <= NUM_SLOTS; slot++) {
        for (int room = 1; room <= NUM_ROOMS; room++) {
            if (isValidAssignment(courseIdx, slot, room, assignedSlot, assignedRoom)) {
                assignedSlot[courseIdx] = slot;
                assignedRoom[courseIdx] = room;

                if (searchTimetable(courseIdx + 1, assignedSlot, assignedRoom)) {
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

    if (searchTimetable(0, assignedSlot, assignedRoom)) {
        cout << "Valid College Timetable Generated:" << endl;
        cout << "Course\t| Faculty\t| Student Group\t| Time Slot\t| Classroom" << endl;
        cout << "--------------------------------------------------------------------" << endl;
        for (int i = 0; i < NUM_COURSES; i++) {
            cout << courses[i] << "\t| " << faculty[i] << "\t| " << groups[i]
                 << "\t| Slot " << assignedSlot[i] << "\t| Room " << assignedRoom[i] << endl;
        }
    } else {
        cout << "No valid timetable could be generated." << endl;
    }

    return 0;
}
