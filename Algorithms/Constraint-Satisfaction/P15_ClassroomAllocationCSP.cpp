/*
 * ============================================================================
 * 1. Program Title:
 *    University Classroom Allocation System using CSP Backtracking
 *
 * 2. Problem Statement:
 *    A university has R classrooms with varying seating capacities and C
 *    courses with given student strengths that must run simultaneously in the
 *    same time period. Assign each course to a classroom such that:
 *      1. Classroom capacity >= Course student strength.
 *      2. No two courses are allocated to the same classroom simultaneously.
 *
 * 3. Objective:
 *    To model simultaneous classroom allocation as a Constraint Satisfaction
 *    Problem (CSP) and solve it using Backtracking Search with capacity and
 *    uniqueness pruning.
 *
 * 4. Algorithm Explanation:
 *    The solver treats each course as a CSP variable whose domain is the set
 *    of classrooms `{0..R-1}`. Backtracking tries assigning a room to course
 *    `courseIdx`, verifies `roomCapacity[r] >= courseStrength[courseIdx]` and
 *    that room `r` is not already assigned to an earlier course, and recurses
 *    to `courseIdx + 1`. If later courses fail to fit, it backtracks and tries
 *    a different room for earlier courses (crucial when a large room was used
 *    by a small course).
 *
 * 5. AI Concepts:
 *    - Constraint Satisfaction Problem (CSP): Variables (courses), Domains
 *      (classrooms), Unary constraint (capacity), Binary all-different
 *      constraint (uniqueness).
 *    - Backtracking Search: Automatically reassignments when greedy assignment
 *      wastes a large classroom on a small course.
 *
 * 6. Searching Technique:
 *    CSP Backtracking Search. It is appropriate because greedy room allocation
 *    fails when small courses occupy large rooms needed later, whereas
 *    backtracking systematically explores alternatives until a valid 1-to-1
 *    matching is found.
 *
 * 7. Step-by-Step Working:
 *    1. Read and validate number of classrooms `numRooms` and their capacities.
 *    2. Read and validate number of courses `numCourses` and student strengths.
 *    3. Initialize `assignedRoom[0..numCourses-1] = -1`.
 *    4. Call `allocateClassrooms(0, ...)`:
 *       a. If `courseIdx == numCourses`, return true.
 *       b. For each room `r = 0` to `numRooms - 1`:
 *          - Check `isSafe()` (capacity >= strength and room unused).
 *          - Assign `assignedRoom[courseIdx] = r` and recurse.
 *          - On failure, reset `assignedRoom[courseIdx] = -1` (backtrack).
 *    5. Print each course (1-indexed) and its allocated classroom (1-indexed),
 *       or report that no valid simultaneous allocation exists.
 *
 * 8. Mathematical Formulas:
 *    - Capacity Constraint   : roomCapacity[r] >= courseStrength[c]
 *    - Uniqueness Constraint : assignedRoom[c1] != assignedRoom[c2] for c1 != c2
 *    - Pigeonhole Necessary Condition: If numCourses > numRooms, no valid
 *      simultaneous 1-to-1 allocation can exist.
 *
 * 9. Input Format:
 *    - numRooms: Positive integer number of classrooms.
 *    - numRooms positive integers: seating capacity of each classroom.
 *    - numCourses: Positive integer number of courses.
 *    - numCourses positive integers: student strength of each course.
 *
 * 10. Output Format:
 *     Lists each Course (1..C) with its student strength mapped to its
 *     allocated Classroom (1..R) and capacity, or an unsatisfiability message.
 *
 * 11. Sample Input:
 *     6
 *     30 50 60 40 80 45
 *     5
 *     35 55 25 70 40
 *
 * 12. Sample Output:
 *     --- Classroom Allocation (CSP) ---
 *     Valid Classroom Allocation Found:
 *     Course 1 (Strength: 35) -> Classroom 2 (Capacity: 50)
 *     Course 2 (Strength: 55) -> Classroom 3 (Capacity: 60)
 *     Course 3 (Strength: 25) -> Classroom 1 (Capacity: 30)
 *     Course 4 (Strength: 70) -> Classroom 5 (Capacity: 80)
 *     Course 5 (Strength: 40) -> Classroom 4 (Capacity: 40)
 *
 * 13. Sample Execution Explanation:
 *     - Course 1 (35) skips Classroom 1 (cap 30) and gets Classroom 2 (cap 50).
 *     - Course 2 (55) skips 1, 2 (used) and gets Classroom 3 (cap 60).
 *     - Course 3 (25) fits in Classroom 1 (cap 30).
 *     - Course 4 (70) needs Classroom 5 (cap 80).
 *     - Course 5 (40) gets Classroom 4 (cap 40). Every constraint holds!
 *
 * 14. Important Variables:
 *     - numRooms, numCourses: Counts of classrooms and courses.
 *     - roomCapacity[]      : Seating capacity of each classroom.
 *     - courseStrength[]    : Number of students in each course.
 *     - assignedRoom[]      : Assigned classroom index per course (-1 = none).
 *
 * 15. Functions:
 *     - isSafe(courseIdx, roomIdx, courseStrength, roomCapacity, assignedRoom):
 *         Checks capacity sufficiency and classroom availability. Returns bool.
 *     - allocateClassrooms(courseIdx, numCourses, numRooms, ...):
 *         Recursive backtracking CSP solver. Returns bool.
 *     - main():
 *         Reads and validates input, invokes solver, prints allocation.
 *
 * 16. Code Working:
 *     The solver recursively assigns rooms 0..R-1 to courses 0..C-1. Input
 *     validation rejects non-positive counts or capacities. Notice that in
 *     earlier buggy code `(i << 1)` caused wrong 1-based numbering (0, 2, 4...);
 *     this is fixed to `(i + 1)` and `(r + 1)`.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(C^2) when each course picks its first valid room with
 *                     no backtracking (checking up to C previous assignments).
 *     - Average Case: Much less than O(R^C) due to capacity & uniqueness pruning.
 *     - Worst Case  : O(C * R^C) when exploring unsatisfiable assignments.
 *
 * 18. Space Complexity:
 *     - O(C + R) for input vectors, `assignedRoom`, and recursion stack of
 *       depth C.
 *
 * 19. Applications:
 *     - University room and lab scheduling.
 *     - Cloud VM-to-host bin packing and memory allocation.
 *     - Conference hall assignment and hotel room booking.
 *
 * 20. Limitations:
 *     - Exponential worst-case complexity if many courses have similar small
 *       capacities and an impossible large course is placed last.
 *     - Optimizes feasibility only, not minimizing wasted empty seats.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why is CSP Backtracking better than a simple greedy loop here?
 *     A1: A greedy loop might assign a 30-student course to an 80-seat room,
 *         blocking a later 75-student course; backtracking undoes that choice.
 *     Q2: What happens if `numCourses > numRooms`?
 *     A2: By the Pigeonhole Principle, two courses would have to share a room,
 *         so no simultaneous 1-to-1 allocation exists and the solver returns false.
 *     Q3: What are the unary and binary constraints in this problem?
 *     A3: Unary: `roomCapacity[r] >= courseStrength[c]`. Binary: `assignedRoom[i]
 *         != assignedRoom[j]` for all `i != j`.
 *     Q4: Why does `isSafe` only check `prev < courseIdx`?
 *     A4: Courses with index `>= courseIdx` have not been assigned yet (`-1`).
 *     Q5: How could we speed up backtracking on hard instances?
 *     A5: Use Minimum Remaining Values (MRV) — assign the largest courses
 *         (fewest valid rooms) first.
 *     Q6: What is the domain of each course variable?
 *     A6: All classroom indices `{0, 1, ..., numRooms - 1}`.
 *     Q7: What happens when a course fits in no remaining room?
 *     A7: The loop over `r` finishes and returns `false`, triggering backtracking
 *         to reassign `courseIdx - 1`.
 *     Q8: Does this program minimize wasted classroom seats?
 *     A8: No, it finds the first valid assignment; best-fit sorting or branch-
 *         and-bound would be needed to minimize waste.
 *
 * 22. Key Takeaway:
 *     CSP Backtracking cleanly solves resource-matching problems with capacity
 *     and exclusivity constraints by undoing choices that cause later dead ends.
 * ============================================================================
 */

#include <iostream>
#include <vector>

using namespace std;

bool isSafe(int courseIdx, int roomIdx, const vector<int>& courseStrength,
            const vector<int>& roomCapacity, const vector<int>& assignedRoom) {
    if (roomCapacity[roomIdx] < courseStrength[courseIdx]) {
        return false;
    }

    for (int prev = 0; prev < courseIdx; prev++) {
        if (assignedRoom[prev] == roomIdx) {
            return false;
        }
    }
    return true;
}

bool allocateClassrooms(int courseIdx, int numCourses, int numRooms,
                        const vector<int>& courseStrength,
                        const vector<int>& roomCapacity,
                        vector<int>& assignedRoom) {
    if (courseIdx == numCourses) {
        return true;
    }

    for (int r = 0; r < numRooms; r++) {
        if (isSafe(courseIdx, r, courseStrength, roomCapacity, assignedRoom)) {
            assignedRoom[courseIdx] = r;
            if (allocateClassrooms(courseIdx + 1, numCourses, numRooms,
                                   courseStrength, roomCapacity, assignedRoom)) {
                return true;
            }
            assignedRoom[courseIdx] = -1; // Backtrack
        }
    }
    return false;
}

int main() {
    cout << "Enter number of classrooms: " << endl;
    int numRooms;
    if (!(cin >> numRooms) || numRooms <= 0) {
        cout << "Invalid input: number of classrooms must be a positive integer." << endl;
        return 1;
    }

    vector<int> roomCapacity(numRooms);
    cout << "Enter seating capacity of each classroom:" << endl;
    for (int i = 0; i < numRooms; i++) {
        if (!(cin >> roomCapacity[i]) || roomCapacity[i] <= 0) {
            cout << "Invalid capacity: must be a positive integer." << endl;
            return 1;
        }
    }

    cout << "Enter number of courses: " << endl;
    int numCourses;
    if (!(cin >> numCourses) || numCourses <= 0) {
        cout << "Invalid input: number of courses must be a positive integer." << endl;
        return 1;
    }

    vector<int> courseStrength(numCourses);
    cout << "Enter student strength of each course:" << endl;
    for (int i = 0; i < numCourses; i++) {
        if (!(cin >> courseStrength[i]) || courseStrength[i] <= 0) {
            cout << "Invalid student strength: must be a positive integer." << endl;
            return 1;
        }
    }

    vector<int> assignedRoom(numCourses, -1);

    cout << "\n--- Classroom Allocation (CSP) ---" << endl;
    if (allocateClassrooms(0, numCourses, numRooms, courseStrength, roomCapacity, assignedRoom)) {
        cout << "Valid Classroom Allocation Found:" << endl;
        for (int i = 0; i < numCourses; i++) {
            int r = assignedRoom[i];
            cout << "Course " << (i + 1) << " (Strength: " << courseStrength[i]
                 << ") -> Classroom " << (r + 1) << " (Capacity: " << roomCapacity[r] << ")" << endl;
        }
    } else {
        cout << "No valid simultaneous classroom allocation exists (insufficient classrooms or capacities)." << endl;
    }

    return 0;
}
