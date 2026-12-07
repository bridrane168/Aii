/*
 * ============================================================================
 * 1. Program Title:
 *    Technical Symposium Event Planning using Partial Order Planning (POP)
 *
 * 2. Problem Statement:
 *    A university is organizing a technical symposium consisting of 5 tasks:
 *      0: Venue Booking
 *      1: Speaker Confirmation
 *      2: Invitation Distribution
 *      3: Equipment Installation
 *      4: Final Event Preparation
 *    Certain ordering constraints must hold (e.g., Venue Booking precedes
 *    Equipment Installation and Invitation Distribution; Speaker Confirmation
 *    precedes Invitation Distribution; both Equipment Installation and
 *    Invitation Distribution precede Final Event Preparation), while unrelated
 *    tasks can occur in parallel. Implement Partial Order Planning (POP) and
 *    produce a valid linearized execution plan.
 *
 * 3. Objective:
 *    To represent causal ordering constraints as a Directed Acyclic Graph (DAG)
 *    in Partial Order Planning and compute a valid total-order schedule via
 *    Kahn's Topological Sort algorithm.
 *
 * 4. Algorithm Explanation:
 *    Partial Order Planning (POP) avoids prematurely committing to a strict
 *    sequential order for independent tasks. Instead, it maintains a partial
 *    order (u < v) capturing only necessary causal dependencies. Once all
 *    ordering constraints are recorded, any topological linearization of the
 *    constraint DAG yields a valid sequential schedule (while parallel tasks
 *    can execute concurrently in practice).
 *
 * 5. AI Concepts:
 *    - Partial Order Planning (Non-Linear Planning): Deferring ordering
 *      decisions unless required by causal links or threat resolution.
 *    - Principle of Least Commitment: Only imposing ordering constraints when
 *      logically necessary.
 *    - Topological Linearization: Converting a partial order into a concrete
 *      total-order execution plan.
 *
 * 6. Searching Technique:
 *    No graph path search (BFS/DFS/A*) is used; the program applies Kahn's
 *    Topological Sort (in-degree queue traversal) on the partial-order DAG.
 *
 * 7. Step-by-Step Working:
 *    1. Define the 5 symposium tasks and the 5 x 5 ordering matrix `order[][]`.
 *    2. Populate `order[u][v] = 1` for every prerequisite constraint `u < v`.
 *    3. Print all ordering constraints (`tasks[u] --> tasks[v]`).
 *    4. Compute `inDegree[v]` (number of prerequisites) for each task `v`.
 *    5. Enqueue all tasks with `inDegree == 0` (Venue Booking, Speaker Confirmation).
 *    6. Loop while queue is non-empty:
 *       a. Dequeue task `u` and append it to `plan`.
 *       b. For each dependent task `v` (`order[u][v] == 1`), decrement
 *          `inDegree[v]`; if it reaches 0, enqueue `v`.
 *    7. Verify `count == N` (no cycle) and print the numbered execution plan.
 *
 * 8. Mathematical Formulas:
 *    - In-Degree Formula:
 *        inDegree[v] = sum_{u=0}^{N-1} order[u][v]
 *    - A valid linearization exists if and only if the constraint graph is
 *      a Directed Acyclic Graph (DAG), i.e., sorted count == N.
 *
 * 9. Input Format:
 *    None (the 5 symposium tasks and their causal constraints are predefined).
 *
 * 10. Output Format:
 *     Displays all partial ordering constraints (`u --> v`) followed by the
 *     numbered linearized execution plan (`1.` to `5.`).
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output:
 *     === Technical Symposium - Partial Order Planning (POP) ===
 *     Ordering Constraints (u < v):
 *       Venue Booking  -->  Invitation Distribution
 *       Venue Booking  -->  Equipment Installation
 *       Speaker Confirmation  -->  Invitation Distribution
 *       Invitation Distribution  -->  Final Event Preparation
 *       Equipment Installation  -->  Final Event Preparation
 *
 *     Generated Linearized Execution Plan:
 *     1. Venue Booking
 *     2. Speaker Confirmation
 *     3. Equipment Installation
 *     4. Invitation Distribution
 *     5. Final Event Preparation
 *
 * 13. Sample Execution Explanation:
 *     - Initially, Venue Booking (0) and Speaker Confirmation (1) have
 *       inDegree = 0 and enter the queue as [0, 1].
 *     - Dequeuing Venue Booking (0) reduces inDegree of Invitation Distribution
 *       (2) from 2 to 1 and Equipment Installation (3) from 1 to 0, enqueuing 3.
 *     - Dequeuing Speaker Confirmation (1) reduces inDegree of Invitation
 *       Distribution (2) to 0, enqueuing 2.
 *     - Next, Equipment Installation (3) and Invitation Distribution (2) are
 *       dequeued in FIFO order, bringing Final Event Preparation (4) to
 *       inDegree = 0, which completes the 5-step plan.
 *
 * 14. Important Variables:
 *     - N (5)      : Total number of symposium tasks.
 *     - tasks[]    : Human-readable names of the 5 tasks.
 *     - order[N][N]: Adjacency matrix where 1 means task u precedes task v.
 *     - inDegree[] : Number of unsatisfied prerequisites per task.
 *     - queue[]    : FIFO queue of ready tasks (`inDegree == 0`).
 *     - plan[]     : Linearized task sequence.
 *
 * 15. Functions:
 *     - main(): Builds the partial-order constraint matrix, prints causal
 *       links, runs Kahn's topological sort, detects cycles, and prints plan.
 *
 * 16. Code Working:
 *     `order[u][v]` encodes directed edges in an adjacency matrix. Kahn's
 *     algorithm processes zero-in-degree tasks using a FIFO queue, ensuring
 *     every prerequisite appears earlier in `plan[]` than its dependents.
 *     Checking `count != N` catches contradictory cyclic constraints.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(V^2), where V = N tasks (constant O(1)
 *       for N = 5), because inspecting `order[V][V]` takes V^2 operations.
 *
 * 18. Space Complexity:
 *     - O(V^2) for the N x N `order` matrix and O(V) for `inDegree`, `queue`,
 *       and `plan`.
 *
 * 19. Applications:
 *     - Event management and project scheduling (PERT/CPM).
 *     - Build systems (Make, CMake) and parallel task execution.
 *     - Course prerequisite scheduling and AI workflow planning.
 *
 * 20. Limitations:
 *     - Predefined fixed 5-task matrix; does not model task durations or
 *       resource limits (who executes parallel tasks).
 *     - Produces only one valid linearization out of several possible ones.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is Partial Order Planning (POP)?
 *     A1: A planning approach that orders actions only when a causal or
 *         conflict constraint requires it, leaving independent actions unordered.
 *     Q2: How does POP differ from Total Order Planning (like GSP)?
 *     A2: Total order planning commits to a strict sequence at every step,
 *         whereas POP keeps parallel tasks flexible via partial ordering.
 *     Q3: Why can Venue Booking and Speaker Confirmation run concurrently?
 *     A3: Neither depends on the other (`order[0][1] == 0` and `order[1][0] == 0`).
 *     Q4: Which algorithm linearizes the partial order into a schedule?
 *     A4: Kahn's Topological Sort algorithm using `inDegree[]` and a queue.
 *     Q5: How does the program detect impossible cyclic constraints?
 *     A5: If a cycle exists, some tasks never reach `inDegree == 0`, so the
 *         scheduled task count `count` is less than `N`.
 *     Q6: Is the generated linearized plan unique?
 *     A6: No, any topological order (e.g., Speaker Confirmation before Venue
 *         Booking, or Invitation Distribution before Equipment Installation) is valid.
 *     Q7: What is the Principle of Least Commitment?
 *     A7: Deferring ordering and variable-binding choices until strictly needed,
 *         reducing unnecessary backtracking.
 *     Q8: What is `inDegree[v]`?
 *     A8: The count of direct prerequisite tasks that must finish before task `v`.
 *
 * 22. Key Takeaway:
 *     Partial Order Planning captures essential causal dependencies as a DAG
 *     and uses topological sorting to produce a valid conflict-free schedule.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>

using namespace std;

const int N = 5;

vector<string> tasks = {
    "Venue Booking",
    "Speaker Confirmation",
    "Invitation Distribution",
    "Equipment Installation",
    "Final Event Preparation"
};

int main() {
    // order[u][v] = 1 means task u must precede task v.
    vector<vector<int>> order(N, vector<int>(N, 0));

    order[0][3] = 1; // Venue Booking < Equipment Installation
    order[0][2] = 1; // Venue Booking < Invitation Distribution
    order[1][2] = 1; // Speaker Confirmation < Invitation Distribution
    order[3][4] = 1; // Equipment Installation < Final Event Preparation
    order[2][4] = 1; // Invitation Distribution < Final Event Preparation

    cout << "=== Technical Symposium - Partial Order Planning (POP) ===" << endl;
    cout << "Ordering Constraints (u < v):" << endl;
    for (int u = 0; u < N; u++) {
        for (int v = 0; v < N; v++) {
            if (order[u][v] == 1) {
                cout << "  " << tasks[u] << "  -->  " << tasks[v] << endl;
            }
        }
    }

    vector<int> inDegree(N, 0);
    for (int u = 0; u < N; u++) {
        for (int v = 0; v < N; v++) {
            if (order[u][v] == 1) {
                inDegree[v]++;
            }
        }
    }

    vector<int> queue(N);
    int front = 0, rear = 0;

    for (int i = 0; i < N; i++) {
        if (inDegree[i] == 0) {
            queue[rear++] = i;
        }
    }

    vector<int> plan(N);
    int count = 0;

    while (front < rear) {
        int u = queue[front++];
        plan[count++] = u;

        for (int v = 0; v < N; v++) {
            if (order[u][v] == 1) {
                inDegree[v]--;
                if (inDegree[v] == 0) {
                    queue[rear++] = v;
                }
            }
        }
    }

    cout << "\nGenerated Linearized Execution Plan:" << endl;
    if (count != N) {
        cout << "Cycle detected in ordering constraints! No valid plan." << endl;
    } else {
        for (int i = 0; i < count; i++) {
            cout << (i + 1) << ". " << tasks[plan[i]] << endl;
        }
    }

    return 0;
}
