/*
 * ============================================================================
 * 1. Program Title:
 *    Hospital Employee Shift Scheduling using Constraint Satisfaction (CSP)
 *
 * 2. Problem Statement:
 *    A hospital must assign 6 employees to Morning, Afternoon, and Night
 *    shifts for a day. Each employee has a personal availability schedule
 *    (`available[emp][shift]`), and every shift requires a minimum number of
 *    staff: Morning >= 2, Afternoon >= 2, Night >= 1. Find a valid assignment.
 *
 * 3. Objective:
 *    To model shift rostering with availability and minimum-staffing
 *    constraints as a CSP and solve it using Backtracking Search.
 *
 * 4. Algorithm Explanation:
 *    The 6 employees are CSP variables, each with domain {0: Morning,
 *    1: Afternoon, 2: Night}. Backtracking assigns an available shift to each
 *    employee in sequence (`empIdx = 0..5`). When all 6 employees are
 *    assigned, `meetsMinimumStaffing()` verifies that shift counts satisfy
 *    `minRequired = {2, 2, 1}`. If not, recursion backtracks to try other
 *    available shifts for earlier employees.
 *
 * 5. AI Concepts:
 *    - Constraint Satisfaction Problem (CSP): Variables, discrete domains,
 *      unary availability constraints, and global cardinality constraints.
 *    - Backtracking Search: Systematic exploration of feasible assignments.
 *    - Early Pruning: Unavailable shifts are skipped immediately at each node.
 *
 * 6. Searching Technique:
 *    CSP Backtracking Search (Depth-First Search with availability pruning).
 *    It is appropriate because employee shift rosters have strict hard
 *    constraints where invalid combinations must be rejected cleanly.
 *
 * 7. Step-by-Step Working:
 *    1. Define `available[6][3]` and `minRequired = {2, 2, 1}`.
 *    2. Initialize `assignedShift[0..5] = -1`.
 *    3. Call `solveShiftCSP(0, assignedShift)`:
 *       a. If `empIdx == 6`, check `meetsMinimumStaffing(assignedShift)` and
 *          return its boolean result.
 *       b. For `s = 0` to `2`:
 *          - If `available[empIdx][s]` is true, assign `assignedShift[empIdx] = s`
 *            and recurse to `empIdx + 1`.
 *          - If recursion fails, reset `assignedShift[empIdx] = -1` (backtrack).
 *    4. Print each Employee (1..6) with their assigned shift and the staffing
 *       summary per shift.
 *
 * 8. Mathematical Formulas:
 *    - Availability Constraint:
 *        available[e][assignedShift[e]] == true   for all e in {0..5}
 *    - Minimum Staffing (Cardinality) Constraint:
 *        count(s) = |{ e : assignedShift[e] == s }| >= minRequired[s]
 *
 * 9. Input Format:
 *    None (availability table and minimum shift requirements are predefined).
 *
 * 10. Output Format:
 *     Prints each Employee (1..6) mapped to Morning/Afternoon/Night, followed
 *     by the staffing summary comparing actual counts to minimum required.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output:
 *     === Hospital Employee Shift Scheduling (CSP) ===
 *     Valid Shift Schedule Generated:
 *       Employee 1 -> Morning
 *       Employee 2 -> Morning
 *       Employee 3 -> Afternoon
 *       Employee 4 -> Morning
 *       Employee 5 -> Afternoon
 *       Employee 6 -> Night
 *
 *     Staffing Summary:
 *       Morning: 3 employee(s) (Min required: 2)
 *       Afternoon: 2 employee(s) (Min required: 2)
 *       Night: 1 employee(s) (Min required: 1)
 *
 * 13. Sample Execution Explanation:
 *     Employees 1, 2, 3, 4, and 5 first take their earliest available shifts
 *     (Morning, Morning, Afternoon, Morning, Afternoon). When Employee 6
 *     tries Morning, counts become (4, 2, 0), failing `minRequired[2] >= 1`.
 *     Backtracking at Employee 6 immediately selects Night, yielding counts
 *     (3, 2, 1), which satisfies all availability and staffing constraints.
 *
 * 14. Important Variables:
 *     - NUM_EMPLOYEES (6), NUM_SHIFTS (3).
 *     - shiftNames[]   : Names `{"Morning", "Afternoon", "Night"}`.
 *     - available[][]  : Boolean matrix of employee-shift eligibility.
 *     - minRequired[]  : Minimum headcount `{2, 2, 1}` per shift.
 *     - assignedShift[]: Assigned shift index (0..2) for each employee.
 *
 * 15. Functions:
 *     - meetsMinimumStaffing(assignedShift):
 *         Counts employees per shift and verifies all meet `minRequired`.
 *     - solveShiftCSP(empIdx, assignedShift):
 *         Recursive backtracking solver checking availability and staffing.
 *     - main():
 *         Invokes `solveShiftCSP()` and prints roster plus staffing summary.
 *
 * 16. Code Working:
 *     Availability is checked immediately before recursing at each level,
 *     while global minimum staffing is verified at the base case `empIdx == 6`.
 *     The earlier bug `(e << 1)` printed `0, 2, 4, 6, 8, 10`; fixed to `(e + 1)`.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(E * S) (constant O(1) for fixed E=6, S=3).
 *     - Average Case: Much smaller than O(S^E) due to availability pruning.
 *     - Worst Case  : O(E * S^E), where E = 6 employees and S = 3 shifts.
 *
 * 18. Space Complexity:
 *     - O(E) for `assignedShift` and recursion stack depth E, plus O(E * S)
 *       for the availability matrix (constant O(1) for fixed E = 6, S = 3).
 *
 * 19. Applications:
 *     - Hospital nurse and doctor duty rostering.
 *     - Call center, security, and retail shift scheduling.
 *     - 24/7 factory operator staffing.
 *
 * 20. Limitations:
 *     - Hardcoded availability matrix for 6 employees.
 *     - Global cardinality (`meetsMinimumStaffing`) is only checked at leaves
 *       rather than forward-checking remaining unassigned employees.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What are the variables, domains, and constraints in this CSP?
 *     A1: Variables are the 6 employees; domains are {Morning, Afternoon,
 *         Night}; constraints are employee availability (unary) and minimum
 *         staffing per shift (global cardinality).
 *     Q2: Why is `available[empIdx][s]` checked inside the loop while
 *         `meetsMinimumStaffing()` is checked at `empIdx == NUM_EMPLOYEES`?
 *     A2: Availability applies to each individual employee immediately, whereas
 *         total headcount per shift depends on all 6 assignments combined.
 *     Q3: Could forward checking make this solver faster for larger hospitals?
 *     A3: Yes; tracking `remainingEmployees < remainingNeeded` can prune dead
 *         branches long before reaching the leaf level.
 *     Q4: What happens if Employee 5 has no available shifts?
 *     A4: No `s` satisfies `available[4][s]`, so the solver immediately
 *         returns false.
 *     Q5: Why is backtracking needed if Employee 6 is available for both
 *         Morning and Night?
 *     A5: Assigning Morning leaves Night with 0 staff (< 1), so the solver
 *         backtracks and reassigns a Night-capable employee to Night.
 *     Q6: What is a global constraint in CSP?
 *     A6: A constraint involving an arbitrary number of variables simultaneously,
 *         like minimum shift headcount across all employees.
 *     Q7: How many total assignments exist without pruning?
 *     A7: 3^6 = 729 assignments.
 *     Q8: What does `assignedShift[empIdx] = -1` do?
 *     A8: It resets the tentative assignment during backtracking.
 *
 * 22. Key Takeaway:
 *     CSP Backtracking balances individual availability rules and team-wide
 *     minimum staffing quotas to produce valid shift schedules automatically.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>

using namespace std;

const int NUM_EMPLOYEES = 6;
const int NUM_SHIFTS = 3;

vector<string> shiftNames = { "Morning", "Afternoon", "Night" };

vector<vector<bool>> available = {
    { true,  true,  false }, // Emp 1: Morning, Afternoon
    { true,  false, true  }, // Emp 2: Morning, Night
    { false, true,  true  }, // Emp 3: Afternoon, Night
    { true,  true,  true  }, // Emp 4: All shifts
    { false, true,  false }, // Emp 5: Afternoon only
    { true,  false, true  }  // Emp 6: Morning, Night
};

vector<int> minRequired = { 2, 2, 1 };

bool meetsMinimumStaffing(const vector<int>& assignedShift) {
    vector<int> counts(NUM_SHIFTS, 0);
    for (int e = 0; e < NUM_EMPLOYEES; e++) {
        counts[assignedShift[e]]++;
    }
    for (int s = 0; s < NUM_SHIFTS; s++) {
        if (counts[s] < minRequired[s]) {
            return false;
        }
    }
    return true;
}

bool solveShiftCSP(int empIdx, vector<int>& assignedShift) {
    if (empIdx == NUM_EMPLOYEES) {
        return meetsMinimumStaffing(assignedShift);
    }

    for (int s = 0; s < NUM_SHIFTS; s++) {
        if (available[empIdx][s]) {
            assignedShift[empIdx] = s;
            if (solveShiftCSP(empIdx + 1, assignedShift)) {
                return true;
            }
            assignedShift[empIdx] = -1; // Backtrack
        }
    }
    return false;
}

int main() {
    vector<int> assignedShift(NUM_EMPLOYEES, -1);

    cout << "=== Hospital Employee Shift Scheduling (CSP) ===" << endl;
    if (solveShiftCSP(0, assignedShift)) {
        cout << "Valid Shift Schedule Generated:" << endl;
        vector<int> counts(NUM_SHIFTS, 0);
        for (int e = 0; e < NUM_EMPLOYEES; e++) {
            int s = assignedShift[e];
            counts[s]++;
            cout << "  Employee " << (e + 1) << " -> " << shiftNames[s] << endl;
        }
        cout << "\nStaffing Summary:" << endl;
        for (int s = 0; s < NUM_SHIFTS; s++) {
            cout << "  " << shiftNames[s] << ": " << counts[s]
                 << " employee(s) (Min required: " << minRequired[s] << ")" << endl;
        }
    } else {
        cout << "No valid shift schedule satisfies all constraints." << endl;
    }

    return 0;
}
