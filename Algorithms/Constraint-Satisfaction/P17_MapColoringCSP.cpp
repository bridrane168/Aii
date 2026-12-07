/*
 * ============================================================================
 * 1. Program Title:
 *    Map Coloring (7 Neighboring States, 4 Colors) using CSP Backtracking
 *
 * 2. Problem Statement:
 *    Color a geographical map consisting of 7 states (WA, NT, SA, Q, NSW, V, T)
 *    using 4 available colors (Red, Green, Blue, Yellow) such that no two
 *    bordering (adjacent) states receive the same color.
 *
 * 3. Objective:
 *    To formulate the classic map coloring problem as a Constraint Satisfaction
 *    Problem (CSP) and solve it using Backtracking Search.
 *
 * 4. Algorithm Explanation:
 *    Map coloring is a classical graph-coloring CSP where each state is a
 *    variable and the 4 colors form its domain. Backtracking assigns colors
 *    sequentially to states `0..6`, verifying via `isSafe()` that no adjacent
 *    state already shares that color. When a conflict blocks all 4 colors,
 *    the solver backtracks to recolor an earlier state.
 *
 * 5. AI Concepts:
 *    - Constraint Satisfaction Problem (CSP): Variables (7 states), Domains
 *      (4 colors), Binary inequality constraints (`color[u] != color[v]`).
 *    - Four Color Theorem: Any planar map can be colored using at most 4 colors.
 *    - Backtracking Search: Depth-first assignment with neighbor pruning.
 *
 * 6. Searching Technique:
 *    CSP Backtracking Search. It is appropriate because checking neighbor
 *    colors incrementally prunes conflicting color assignments immediately.
 *
 * 7. Step-by-Step Working:
 *    1. Define the 7 state names, 4 color names, and 7 x 7 adjacency matrix `adj`.
 *    2. Initialize `assignedColor[0..6] = -1`.
 *    3. Call `solveMapColoring(0, assignedColor)`:
 *       a. If `state == 7`, all states are colored -> return true.
 *       b. For `c = 0` to `3`:
 *          - Check `isSafe(state, c, assignedColor)` across all neighbors.
 *          - If safe, assign `assignedColor[state] = c` and recurse to `state + 1`.
 *          - On failure, reset `assignedColor[state] = -1`.
 *    4. Print each state and its assigned color name.
 *
 * 8. Mathematical Formulas:
 *    - Binary Inequality Constraint:
 *        adj[u][v] = 1  ==>  assignedColor[u] != assignedColor[v]
 *
 * 9. Input Format:
 *    None (7 Australian states adjacency graph and 4 colors are predefined).
 *
 * 10. Output Format:
 *     Prints each of the 7 states alongside its valid color assignment.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output:
 *     === 7-State Map Coloring (CSP, 4 Colors) ===
 *     Valid Map Coloring Solution:
 *       State WA	-> Red
 *       State NT	-> Green
 *       State SA	-> Blue
 *       State Q	-> Red
 *       State NSW	-> Green
 *       State V	-> Red
 *       State T	-> Red
 *
 * 13. Sample Execution Explanation:
 *     - WA (0) takes Red.
 *     - NT (1) borders WA -> skips Red, takes Green.
 *     - SA (2) borders WA (Red) and NT (Green) -> takes Blue.
 *     - Q (3) borders NT (Green) and SA (Blue) -> takes Red.
 *     - NSW (4) borders SA (Blue) and Q (Red) -> takes Green.
 *     - V (5) borders SA (Blue) and NSW (Green) -> takes Red.
 *     - T (6, Tasmania) borders no state on this map -> takes Red.
 *
 * 14. Important Variables:
 *     - NUM_STATES (7), NUM_COLORS (4).
 *     - states[]       : Names of the 7 states.
 *     - colorNames[]   : Names `{"Red", "Green", "Blue", "Yellow"}`.
 *     - adj[7][7]      : Symmetric adjacency matrix of state borders.
 *     - assignedColor[]: Color index (0..3) assigned to each state.
 *
 * 15. Functions:
 *     - isSafe(state, color, assignedColor):
 *         Checks if any adjacent state already has `color`. Returns bool.
 *     - solveMapColoring(state, assignedColor):
 *         Recursive backtracking CSP solver. Returns bool.
 *     - main():
 *         Initializes `assignedColor`, invokes solver, and prints result.
 *
 * 16. Code Working:
 *     `assignedColor` starts at `-1` for all states so `isSafe()` safely skips
 *     unassigned neighbors (`assignedColor[neighbor] == -1 != color`). Notice
 *     4 colors suffice without backtracking here (in fact, 3 colors also work
 *     for this specific map).
 *
 * 17. Time Complexity:
 *     - Best Case   : O(V^2) (constant O(1) for V=7, C=4) when each state
 *                     finds a valid color immediately.
 *     - Average Case: Much smaller than O(C^V) due to neighbor pruning.
 *     - Worst Case  : O(V * C^V), where V = 7 states and C = 4 colors.
 *
 * 18. Space Complexity:
 *     - O(V) for `assignedColor` and recursion stack depth V, plus O(V^2) for
 *       `adj` (constant O(1) for fixed V = 7).
 *
 * 19. Applications:
 *     - Cartography and GIS map coloring.
 *     - Radio frequency / Wi-Fi channel assignment without interference.
 *     - Exam timetabling and compiler register allocation.
 *
 * 20. Limitations:
 *     - Static 7-state adjacency matrix; does not accept dynamic maps at runtime.
 *     - Does not use MRV or degree heuristics for larger hard graphs.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is the Four Color Theorem?
 *     A1: Any planar map divided into contiguous regions can be colored using
 *         at most 4 colors so that no two adjacent regions share a color.
 *     Q2: Can this specific 7-state Australian map be colored with 3 colors?
 *     A2: Yes! Even with 4 colors available, the solution above only uses Red,
 *         Green, and Blue (3 colors).
 *     Q3: Why does Tasmania (T) have all zeros in its row of `adj`?
 *     A3: Because Tasmania is an island and shares no land border with the
 *         mainland states, so any color is valid for it.
 *     Q4: What are the variables and constraints in Map Coloring CSP?
 *     A4: Variables are the 7 states, domains are the 4 colors, and constraints
 *         are `color[u] != color[v]` for every shared border `(u, v)`.
 *     Q5: Why does `isSafe()` loop over all `0..NUM_STATES-1` neighbors?
 *     A5: Checking `assignedColor[neighbor] == color` works for all neighbors;
 *         unassigned ones hold `-1`, which never equals `color` (0..3).
 *     Q6: What is a constraint graph?
 *     A6: A graph where vertices represent CSP variables and edges represent
 *         binary constraints between them (here identical to the state border graph).
 *     Q7: How do variable-ordering heuristics like Degree Heuristic help?
 *     A7: Coloring the most constrained state first (like SA, which borders 5
 *         states) detects conflicts earlier on large maps.
 *     Q8: What happens if `NUM_COLORS` is set to 2?
 *     A8: Since {WA, NT, SA} form a 3-cycle (odd cycle), 2-coloring is
 *         impossible and `solveMapColoring()` returns false.
 *
 * 22. Key Takeaway:
 *     Map Coloring is a foundational CSP benchmark solved cleanly by
 *     Backtracking Search checking binary inequality constraints at each step.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>

using namespace std;

const int NUM_STATES = 7;
const int NUM_COLORS = 4;

vector<string> states = { "WA", "NT", "SA", "Q", "NSW", "V", "T" };
vector<string> colorNames = { "Red", "Green", "Blue", "Yellow" };

vector<vector<int>> adj = {
    // WA NT SA  Q NSW V  T
    {  0, 1, 1, 0,  0, 0, 0 }, // WA
    {  1, 0, 1, 1,  0, 0, 0 }, // NT
    {  1, 1, 0, 1,  1, 1, 0 }, // SA
    {  0, 1, 1, 0,  1, 0, 0 }, // Q
    {  0, 0, 1, 1,  0, 1, 0 }, // NSW
    {  0, 0, 1, 0,  1, 0, 0 }, // V
    {  0, 0, 0, 0,  0, 0, 0 }  // T
};

bool isSafe(int state, int color, const vector<int>& assignedColor) {
    for (int neighbor = 0; neighbor < NUM_STATES; neighbor++) {
        if (adj[state][neighbor] == 1 && assignedColor[neighbor] == color) {
            return false;
        }
    }
    return true;
}

bool solveMapColoring(int state, vector<int>& assignedColor) {
    if (state == NUM_STATES) {
        return true;
    }

    for (int c = 0; c < NUM_COLORS; c++) {
        if (isSafe(state, c, assignedColor)) {
            assignedColor[state] = c;
            if (solveMapColoring(state + 1, assignedColor)) {
                return true;
            }
            assignedColor[state] = -1; // Backtrack
        }
    }
    return false;
}

int main() {
    vector<int> assignedColor(NUM_STATES, -1);

    cout << "=== 7-State Map Coloring (CSP, 4 Colors) ===" << endl;
    if (solveMapColoring(0, assignedColor)) {
        cout << "Valid Map Coloring Solution:" << endl;
        for (int i = 0; i < NUM_STATES; i++) {
            cout << "  State " << states[i] << "\t-> " << colorNames[assignedColor[i]] << endl;
        }
    } else {
        cout << "No valid 4-coloring exists." << endl;
    }

    return 0;
}
