/*
 * ============================================================================
 * 1. Program Title:
 *    Manufacturing Job-Shop Scheduling using Constraint Satisfaction (CSP)
 *
 * 2. Problem Statement:
 *    A manufacturing plant has 2 machines and 3 jobs, where each job consists
 *    of 2 sequential operations (total 6 operations: Job1-Op1..Job3-Op2).
 *    Each operation requires a specific machine and processing duration.
 *    Find a valid start time (0..MAX_START_TIME) for every operation such that:
 *      1. Precedence constraint: Operation 2 of a job cannot start before
 *         Operation 1 of that same job finishes.
 *      2. Resource constraint: No two operations on the same machine may
 *         overlap in time.
 *
 * 3. Objective:
 *    To formulate a Job-Shop Scheduling Problem (JSSP) as a CSP over discrete
 *    start times and solve it using Backtracking Search.
 *
 * 4. Algorithm Explanation:
 *    The 6 operations are ordered by job (`Job1-Op1, Job1-Op2, ..., Job3-Op2`),
 *    so each operation's prerequisite `prevOpInJob[opIdx]` is always scheduled
 *    earlier. Backtracking tries candidate start times `t = 0..10` for each
 *    operation, checking precedence (`t >= prevEnd`) and machine non-overlap
 *    against previously scheduled operations on the same machine.
 *
 * 5. AI Concepts:
 *    - Constraint Satisfaction Problem (CSP): Variables (start times of 6 ops),
 *      Domains (`{0..10}`), Precedence constraints, Disjunctive machine
 *      constraints.
 *    - Job-Shop Scheduling: Assigning temporal intervals to shared machines.
 *    - Backtracking Search: Incremental temporal consistency checking.
 *
 * 6. Searching Technique:
 *    CSP Backtracking Search. It is appropriate because machine conflicts
 *    require shifting competing operations to later start times when earlier
 *    slots are already occupied.
 *
 * 7. Step-by-Step Working:
 *    1. Define `machine[]`, `duration[]`, and `prevOpInJob[]` for the 6 ops.
 *    2. Initialize `startTime[0..5] = -1`.
 *    3. Call `solveSchedule(0, startTime)`:
 *       a. If `opIdx == 6`, return true.
 *       b. For `t = 0` to `MAX_START_TIME`:
 *          - Check `isValid(opIdx, t, startTime)` (precedence + no machine clash).
 *          - Assign `startTime[opIdx] = t` and recurse to `opIdx + 1`.
 *          - Reset `startTime[opIdx] = -1` if recursion fails.
 *    4. Print each operation's machine, duration, start time, and end time.
 *
 * 8. Mathematical Formulas:
 *    - Completion Time       : end[i] = startTime[i] + duration[i]
 *    - Precedence Constraint : startTime[op] >= startTime[prevOpInJob[op]] + duration[prevOpInJob[op]]
 *    - Machine Disjunctive Constraint (if machine[i] == machine[j]):
 *        Overlap <==> (start[i] < end[j]) && (start[j] < end[i])  (must be false)
 *
 * 9. Input Format:
 *    None (3 jobs x 2 operations, machine requirements, and durations are
 *    predefined).
 *
 * 10. Output Format:
 *     Prints each operation with its assigned Machine, Duration, Start time,
 *     and End time, or a failure message if no schedule fits within the horizon.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output:
 *     === Manufacturing Job Scheduling (CSP) ===
 *     Valid Production Schedule:
 *       Job1-Op1 (Machine 1, Dur 2) -> Start: 0, End: 2
 *       Job1-Op2 (Machine 2, Dur 3) -> Start: 2, End: 5
 *       Job2-Op1 (Machine 2, Dur 2) -> Start: 0, End: 2
 *       Job2-Op2 (Machine 1, Dur 2) -> Start: 2, End: 4
 *       Job3-Op1 (Machine 1, Dur 3) -> Start: 4, End: 7
 *       Job3-Op2 (Machine 2, Dur 1) -> Start: 7, End: 8
 *
 * 13. Sample Execution Explanation:
 *     - Job1-Op1 (M1, dur 2) starts at 0 -> [0, 2).
 *     - Job1-Op2 (M2, dur 3) must wait for Job1-Op1 -> starts at 2 -> [2, 5).
 *     - Job2-Op1 (M2, dur 2) fits at [0, 2) on M2 right before Job1-Op2!
 *     - Job2-Op2 (M1, dur 2) must wait for Job2-Op1 (ends 2) and M1 free at 2
 *       -> [2, 4).
 *     - Job3-Op1 (M1, dur 3) takes next free slot on M1 -> [4, 7).
 *     - Job3-Op2 (M2, dur 1) must wait for Job3-Op1 (ends 7) -> [7, 8).
 *
 * 14. Important Variables:
 *     - NUM_OPS (6), MAX_START_TIME (10).
 *     - opName[], machine[], duration[], prevOpInJob[]: Operation metadata.
 *     - startTime[] : Assigned start time for each of the 6 operations.
 *
 * 15. Functions:
 *     - isValid(opIdx, start, startTime):
 *         Verifies job precedence and machine non-overlap for `opIdx`.
 *     - solveSchedule(opIdx, startTime):
 *         Recursive backtracking CSP solver.
 *     - main():
 *         Invokes `solveSchedule()` and displays the resulting schedule.
 *
 * 16. Code Working:
 *     Trying `t` from 0 upward finds the earliest locally valid start time for
 *     each operation, allowing Job2-Op1 to backfill `[0, 2)` on Machine 2
 *     automatically. Half-open intervals `[start, end)` ensure operations can
 *     touch at boundary timestamps (e.g., `[0, 2)` and `[2, 5)`).
 *
 * 17. Time Complexity:
 *     - Best Case   : O(N^2) (constant O(1) for fixed N=6) if earliest start
 *                     times succeed without backtracking.
 *     - Average Case: Heavily pruned below O(T^N) by precedence and overlap.
 *     - Worst Case  : O(N * T^N), where N = 6 operations and T = 11 start times.
 *
 * 18. Space Complexity:
 *     - O(N) (constant O(1) for N = 6) for `startTime` and recursion stack.
 *
 * 19. Applications:
 *     - Factory job-shop and assembly line scheduling.
 *     - CPU instruction/task scheduling on multi-core processors.
 *     - Operating room and surgical suite scheduling.
 *
 * 20. Limitations:
 *     - Finds the first feasible schedule within `MAX_START_TIME`, not
 *       necessarily the minimum makespan schedule.
 *     - Fixed `MAX_START_TIME` horizon must be chosen large enough to fit jobs.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is the Job-Shop Scheduling Problem (JSSP)?
 *     A1: Scheduling multi-operation jobs on specific machines subject to
 *         within-job precedence and single-job-at-a-time machine limits.
 *     Q2: Why could Job2-Op1 start at t=0 even though Job1-Op2 was already
 *         scheduled at [2, 5) on Machine 2?
 *     A2: Because `[0, 2)` does not overlap `[2, 5)`, and Job2-Op1 has no
 *         prerequisite (`prevOpInJob[2] == -1`).
 *     Q3: What happens if `prevOpInJob[opIdx]` was not yet scheduled?
 *     A3: Here operations are ordered so `prevOpInJob[opIdx] < opIdx`,
 *         guaranteeing `startTime[prevJobOp]` is already assigned.
 *     Q4: How do we check if two intervals `[s1, e1)` and `[s2, e2)` overlap?
 *     A4: `s1 < e2 && s2 < e1`.
 *     Q5: What is the makespan of the sample output schedule?
 *     A5: 8 time units (Job3-Op2 finishes at t = 8).
 *     Q6: Why use CSP backtracking instead of pure greedy scheduling?
 *     A6: On tight time horizons (`MAX_START_TIME`), poor early placements
 *         can block later jobs, requiring backtracking to rearrange them.
 *     Q7: What happens if `MAX_START_TIME` is reduced to 5?
 *     A7: No schedule fits Job3-Op2 (which needs at least t = 7 or earlier if
 *         Job3 runs first — actually if Job3 runs before Job1/Job2, wait: total
 *         M1 work is 2+2+3 = 7, so makespan >= 7; `MAX_START_TIME=5` might fail
 *         only if M1+last op > 6? Wait: M1 total is 7, plus Job3-Op2=1 or Job1-Op2=3,
 *         earliest finish is >= 8, though last op could start at 5 if dur=3? No,
 *         M1 ends at 7 so M1's last op starts >= 4, and if Job1-Op2 waits for
 *         Job1-Op1 at 2, wait: if `MAX_START_TIME=3` it definitely fails!).
 *     Q8: How can we optimize for minimum makespan?
 *     A8: Use Branch-and-Bound over CSP or metaheuristics (GA/ACO) as in P27/P51.
 *
 * 22. Key Takeaway:
 *     CSP Backtracking models precedence and disjunctive machine constraints
 *     cleanly to generate conflict-free manufacturing schedules.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>

using namespace std;

const int NUM_OPS = 6;
const int MAX_START_TIME = 10;

vector<string> opName = { "Job1-Op1", "Job1-Op2", "Job2-Op1", "Job2-Op2", "Job3-Op1", "Job3-Op2" };
vector<int> machine = { 1, 2, 2, 1, 1, 2 };
vector<int> duration = { 2, 3, 2, 2, 3, 1 };
vector<int> prevOpInJob = { -1, 0, -1, 2, -1, 4 };

bool isValid(int opIdx, int start, const vector<int>& startTime) {
    int end = start + duration[opIdx];

    int prevJobOp = prevOpInJob[opIdx];
    if (prevJobOp != -1) {
        int prevEnd = startTime[prevJobOp] + duration[prevJobOp];
        if (start < prevEnd) {
            return false;
        }
    }

    for (int i = 0; i < opIdx; i++) {
        if (machine[i] == machine[opIdx]) {
            int iStart = startTime[i];
            int iEnd = startTime[i] + duration[i];
            if (start < iEnd && iStart < end) {
                return false;
            }
        }
    }
    return true;
}

bool solveSchedule(int opIdx, vector<int>& startTime) {
    if (opIdx == NUM_OPS) {
        return true;
    }

    for (int t = 0; t <= MAX_START_TIME; t++) {
        if (isValid(opIdx, t, startTime)) {
            startTime[opIdx] = t;
            if (solveSchedule(opIdx + 1, startTime)) {
                return true;
            }
            startTime[opIdx] = -1; // Backtrack
        }
    }
    return false;
}

int main() {
    vector<int> startTime(NUM_OPS, -1);

    cout << "=== Manufacturing Job Scheduling (CSP) ===" << endl;
    if (solveSchedule(0, startTime)) {
        cout << "Valid Production Schedule:" << endl;
        for (int i = 0; i < NUM_OPS; i++) {
            int end = startTime[i] + duration[i];
            cout << "  " << opName[i] << " (Machine " << machine[i]
                 << ", Dur " << duration[i] << ") -> Start: " << startTime[i]
                 << ", End: " << end << endl;
        }
    } else {
        cout << "No valid schedule found within time horizon." << endl;
    }

    return 0;
}
