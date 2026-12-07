/*
 * ============================================================================
 * 1. Program Title:
 *    N-Queens Problem Solver using Constraint Satisfaction Problem (CSP)
 *
 * 2. Problem Statement:
 *    Place N chess queens on an N x N chessboard such that no two queens
 *    attack each other—meaning no two queens share the same row, same column,
 *    or same diagonal. Given N, find and display a valid board configuration.
 *
 * 3. Objective:
 *    To formulate the N-Queens puzzle concisely as a 1D Constraint Satisfaction
 *    Problem (one queen per row) and solve it via Backtracking Search.
 *
 * 4. Algorithm Explanation:
 *    By representing the board with a 1D array `colOfRow[0..N-1]` where
 *    `colOfRow[r]` stores the column of the queen in row `r`, row conflicts
 *    are eliminated automatically. Backtracking places one queen per row from
 *    row 0 to N-1, checking column and diagonal constraints against all
 *    previously placed rows `0..row-1` and backtracking on dead ends.
 *
 * 5. AI Concepts:
 *    - Constraint Satisfaction Problem (CSP): Variables `colOfRow[r]`, Domain
 *      `{0..N-1}`, Binary constraints (column inequality & diagonal inequality).
 *    - Symmetry & Compact Representation: Using a 1D vector instead of an N x N
 *      board cuts memory and eliminates same-row checks.
 *    - Backtracking Search: Pruning partial placements immediately on attack.
 *
 * 6. Searching Technique:
 *    CSP Backtracking Search (Depth-First Search with constraint pruning).
 *    It is appropriate because testing all N^N placements blindly is infeasible,
 *    whereas pruning attacks row-by-row avoids huge invalid subtrees.
 *
 * 7. Step-by-Step Working:
 *    1. Read and validate positive integer N.
 *    2. Initialize `colOfRow[0..N-1] = -1`.
 *    3. Call `solveNQueensCSP(0, n, colOfRow)`:
 *       a. If `row == n`, all N queens are placed safely -> return true.
 *       b. For `col = 0` to `n - 1`:
 *          - Call `isConsistent(row, col, colOfRow)` to check all `prev < row`.
 *          - If consistent, set `colOfRow[row] = col` and recurse on `row + 1`.
 *          - On failure, reset `colOfRow[row] = -1` (backtrack).
 *    4. Print the N x N board (`Q` for queen, `.` for empty) or report no
 *       solution (e.g., N = 2 or N = 3).
 *
 * 8. Mathematical Formulas:
 *    For every pair of rows `prev < row`:
 *    - Column Constraint  : colOfRow[prev] != col
 *    - Diagonal Constraint: |colOfRow[prev] - col| != |prev - row|
 *      (Two cells share a diagonal iff row difference equals column difference.)
 *
 * 9. Input Format:
 *    A single positive integer N (number of queens and board dimension).
 *
 * 10. Output Format:
 *     Displays an N x N chessboard with `Q` marking queen positions and `.`
 *     marking empty squares, or a message stating no solution exists.
 *
 * 11. Sample Input:
 *     4
 *
 * 12. Sample Output:
 *     Valid N-Queens CSP Solution:
 *     . Q . . 
 *     . . . Q 
 *     Q . . . 
 *     . . Q . 
 *
 * 13. Sample Execution Explanation:
 *     - Row 0 tries col 0 -> Row 1 can take col 2 -> Row 2 has no safe col
 *       -> backtracks to Row 1 col 3 -> Row 2 takes col 1 -> Row 3 has no safe
 *       col -> backtracks all the way to Row 0!
 *     - Row 0 tries col 1 -> Row 1 takes col 3 -> Row 2 takes col 0 -> Row 3
 *       takes col 2 -> all 4 queens safe!
 *
 * 14. Important Variables:
 *     - n         : Number of queens and board size N.
 *     - colOfRow[]: 1D CSP variable array; `colOfRow[r]` = column of row `r`'s queen.
 *
 * 15. Functions:
 *     - isConsistent(row, col, colOfRow):
 *         Checks column and diagonal conflicts against rows `0..row-1`.
 *     - solveNQueensCSP(row, n, colOfRow):
 *         Recursive backtracking CSP solver. Returns bool.
 *     - main():
 *         Reads and validates N, runs solver, and prints the chessboard.
 *
 * 16. Code Working:
 *     `abs(colOfRow[prev] - col) == abs(prev - row)` detects both main (`\`)
 *     and anti-diagonal (`/`) attacks in one condition. Input validation
 *     handles non-integer or non-positive inputs gracefully.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(N!) / O(N^2) for trivial N = 1.
 *     - Average Case: Much smaller than O(N!) due to early column/diagonal
 *                     pruning.
 *     - Worst Case  : O(N! * N) (since at most one column per row is viable,
 *                     and `isConsistent` scans up to N previous rows).
 *
 * 18. Space Complexity:
 *     - O(N) auxiliary space for `colOfRow[N]` and recursion stack depth N.
 *
 * 19. Applications:
 *     - Classic AI benchmark for CSP solvers and backtracking heuristics.
 *     - VLSI chip layout, non-interfering sensor/router placement, and
 *       parallel memory banking conflict avoidance.
 *
 * 20. Limitations:
 *     - Plain backtracking becomes slow for large N (e.g., N > 30); local
 *       search (Min-Conflicts) or bitmask pruning handles N = 1,000,000+.
 *     - Stops after finding the first valid solution rather than counting all.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why does `colOfRow[r]` only store one integer per row?
 *     A1: Because no two queens can occupy the same row, assigning one variable
 *         per row implicitly enforces the row constraint.
 *     Q2: How does `abs(colOfRow[prev] - col) == abs(prev - row)` check diagonals?
 *     A2: Cells on the same 45-degree diagonal have equal horizontal and
 *         vertical distance (`|dr| == |dc|`).
 *     Q3: For which positive values of N does N-Queens have NO solution?
 *     A3: N = 2 and N = 3 have no valid solution; all N >= 4 (and N = 1) do.
 *     Q4: What is the difference between backtracking and brute force here?
 *     A4: Brute force checks all N^N boards at the end, while backtracking
 *         prunes invalid branches as soon as a queen attacks an earlier queen.
 *     Q5: How can `isConsistent()` be made O(1) instead of O(N)?
 *     A5: By keeping boolean arrays `colUsed[N]`, `diag1[2N]`, `diag2[2N]`
 *         indexed by `c`, `r - c + N - 1`, and `r + c`.
 *     Q6: Why is the space complexity O(N) instead of O(N^2)?
 *     A6: Because we only store `colOfRow[N]` and print the N x N grid directly
 *         without allocating an N x N matrix.
 *     Q7: What algorithm solves 1-million-Queens in milliseconds?
 *     A7: The Min-Conflicts local search CSP heuristic.
 *     Q8: What happens if the user enters N = 0 or negative N?
 *     A8: Input validation prints a message that N must be a positive integer
 *         and exits cleanly.
 *
 * 22. Key Takeaway:
 *     Choosing a smart 1D CSP state representation (`colOfRow[r]`) and pruning
 *     column/diagonal conflicts early solves N-Queens cleanly in O(N) space.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cmath>

using namespace std;

bool isConsistent(int row, int col, const vector<int>& colOfRow) {
    for (int prev = 0; prev < row; prev++) {
        if (colOfRow[prev] == col) {
            return false;
        }
        if (abs(colOfRow[prev] - col) == abs(prev - row)) {
            return false;
        }
    }
    return true;
}

bool solveNQueensCSP(int row, int n, vector<int>& colOfRow) {
    if (row == n) {
        return true;
    }

    for (int col = 0; col < n; col++) {
        if (isConsistent(row, col, colOfRow)) {
            colOfRow[row] = col;
            if (solveNQueensCSP(row + 1, n, colOfRow)) {
                return true;
            }
            colOfRow[row] = -1; // Backtrack
        }
    }
    return false;
}

int main() {
    cout << "Enter N (number of queens): " << endl;
    int n;
    if (!(cin >> n) || n <= 0) {
        cout << "Invalid input: N must be a positive integer." << endl;
        return 1;
    }

    vector<int> colOfRow(n, -1);

    if (solveNQueensCSP(0, n, colOfRow)) {
        cout << "\nValid N-Queens CSP Solution:" << endl;
        for (int r = 0; r < n; r++) {
            for (int c = 0; c < n; c++) {
                cout << (colOfRow[r] == c ? "Q " : ". ");
            }
            cout << endl;
        }
    } else {
        cout << "No solution exists for N = " << n << "." << endl;
    }

    return 0;
}
