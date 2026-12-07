/*
 * ============================================================================
 * 1. Program Title:
 *    Warehouse Robot 6x6 Grid Navigation using A* Search Algorithm
 *
 * 2. Problem Statement:
 *    An autonomous warehouse robot must transport a package from a starting
 *    storage cell `'S'` to a dispatch station `'G'` on a 6x6 grid containing
 *    free cells (`'0'`) and obstacles (`'1'`). The robot moves in 4 cardinal
 *    directions (Up, Down, Left, Right) with cost 1 per step. Implement A*
 *    Search using Manhattan distance as the heuristic, print Open and Closed
 *    lists after each iteration, and display the final grid with the optimal
 *    path marked by `'*'`.
 *
 * 3. Objective:
 *    To implement informed A* pathfinding on a 2D obstacle grid using an
 *    admissible Manhattan heuristic, trace Open/Closed sets per iteration,
 *    and visualize the shortest collision-free trajectory.
 *
 * 4. Algorithm Explanation:
 *    A* evaluates each grid cell `(r, c)` with `f(r, c) = g(r, c) + h(r, c)`,
 *    where `g(r, c)` is the exact number of steps from `S` and `h(r, c) =
 *    |r - gr| + |c - gc|` is the Manhattan distance to `G`. At each iteration,
 *    A* picks the Open List cell with minimum `f`, moves it to the Closed
 *    List, stops if `(ur, uc) == (gr, gc)`, or relaxes its 4 obstacle-free
 *    neighbors whenever `newG = g[ur][uc] + 1` improves `g[nr][nc]`.
 *
 * 5. AI Concepts:
 *    - Informed Heuristic Grid Search: Using Manhattan distance on 4-connected
 *      grids as an admissible & consistent heuristic (`h <= h*`).
 *    - State-Space Path Planning: Grid cells as states, cardinal steps as
 *      unit-cost actions, `'1'` cells as blocked states.
 *    - Optimality Guarantee: First expansion of `G` yields the minimum steps.
 *
 * 6. Searching Technique:
 *    Informed Best-First Search (A* Search). It is ideal for 2D grid robot
 *    navigation because Manhattan distance is exact when no obstacles block
 *    the path and never overestimates when detours are required.
 *
 * 7. Step-by-Step Working:
 *    1. Read and validate the 6x6 character grid (`'0'`, `'1'`, `'S'`, `'G'`),
 *       ensuring exactly one `'S'` and one `'G'`.
 *    2. Initialize `g = INF`, `f = INF`, `parentR = parentC = -1`, and put
 *       `(sr, sc)` in Open List with `g = 0` and `f = |sr - gr| + |sc - gc|`.
 *    3. Loop while Open List is non-empty:
 *       a. Select `(ur, uc)` in Open List with smallest `f[ur][uc]`.
 *       b. Move `(ur, uc)` to Closed List and increment `iter`.
 *       c. If `(ur, uc) == (gr, gc)`, print lists and break.
 *       d. For each of 4 neighbors `(nr, nc)` that is in bounds, not `'1'`,
 *          and not Closed: compute `newG = g[ur][uc] + 1` and `h`. If not in
 *          Open or `newG < g[nr][nc]`, update parent, `g`, `f`, and Open.
 *       e. Print Open and Closed lists for this iteration.
 *    4. Reconstruct the path via `parentR`/`parentC`, mark intermediate cells
 *       with `'*'`, and print coordinates, total steps, and the annotated grid.
 *
 * 8. Mathematical Formulas:
 *    - Manhattan Heuristic : h(r, c) = |r - gr| + |c - gc|
 *    - Evaluation Function : f(r, c) = g(r, c) + h(r, c)
 *    - Step Transition     : newG = g[ur][uc] + 1
 *
 * 9. Input Format:
 *    36 space- or newline-separated characters forming a 6x6 grid using:
 *      `'0'` (free), `'1'` (obstacle), `'S'` (start, once), `'G'` (goal, once).
 *
 * 10. Output Format:
 *     - Open List (`(r,c,f=...)`) and Closed List (`(r,c)`) per iteration.
 *     - `Optimal Path (A*)` coordinate list and `Total Steps`.
 *     - 6x6 grid showing `'*'` along the optimal path.
 *
 * 11. Sample Input:
 *     S 0 0 1 0 0
 *     1 1 0 1 0 1
 *     0 0 0 0 0 0
 *     0 1 1 1 1 0
 *     0 0 0 1 0 0
 *     1 1 0 0 0 G
 *
 * 12. Sample Output:
 *     --- Warehouse Robot A* Search ---
 *     Iteration 1:
 *       Open List   : (0,1,f=10) 
 *       Closed List : (0,0) 
 *     Iteration 2:
 *       Open List   : (0,2,f=10) 
 *       Closed List : (0,0) (0,1) 
 *     ...
 *     Iteration 11:
 *       Open List   : (1,4,f=12) (2,1,f=12) (4,4,f=12) 
 *       Closed List : (0,0) (0,1) (0,2) (1,2) (2,2) (2,3) (2,4) (2,5) (3,5) (4,5) (5,5) 
 *
 *     Optimal Path (A*): (0,0) -> (0,1) -> (0,2) -> (1,2) -> (2,2) -> (2,3) -> (2,4) -> (2,5) -> (3,5) -> (4,5) -> (5,5)
 *     Total Steps: 10
 *
 *     Warehouse Grid with Optimal Path (*):
 *     S * * 1 0 0 
 *     1 1 * 1 0 1 
 *     0 0 * * * * 
 *     0 1 1 1 1 * 
 *     0 0 0 1 0 * 
 *     1 1 0 0 0 G 
 *
 * 13. Sample Execution Explanation:
 *     Because moving right/down from `(0,0)` toward `(5,5)` matches the
 *     Manhattan gradient (`f = g + h = 10` at every step along the corridor),
 *     A* expands ONLY the 11 cells on the exact optimal 10-step route without
 *     exploring the dead-end side branches `(2,1)` or `(4,4)`!
 *
 * 14. Important Variables:
 *     - N (6), INF.
 *     - dRow[], dCol[]  : Cardinal offsets `{Up, Down, Left, Right}`.
 *     - grid[6][6]      : Input warehouse map.
 *     - g[][], f[][]    : Actual step cost and A* score `g + h`.
 *     - parentR[][], parentC[][]: Predecessor coordinates for path traceback.
 *     - inOpen[][], inClosed[][]: Open and Closed membership flags.
 *
 * 15. Functions:
 *     - printOpenClosed(inOpen, inClosed, f, iter): Displays Open and Closed lists.
 *     - solveGridAStar(grid, sr, sc, gr, gc): Runs A* Search and prints path + grid.
 *     - main(): Reads and validates the 6x6 grid, locates S and G, calls A*.
 *
 * 16. Code Working:
 *     Input validation checks for invalid characters outside `{'0','1','S','G'}`,
 *     duplicate `'S'` or `'G'` markers, missing `'S'`/`'G'`, and premature EOF.
 *     Using `(ur == -1 || f[r][c] < minF)` ensures Open List selection works
 *     for any finite cost.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(V) (O(1) for fixed 6x6 grid) along a clear gradient.
 *     - Average/Worst Case: O(V^2) where V = R * C = 36 cells, since each
 *                           iteration scans V cells for minimum `f`.
 *
 * 18. Space Complexity:
 *     - O(V) = O(R * C) for the 6x6 grid and tracking matrices.
 *
 * 19. Applications:
 *     - Autonomous warehouse AGV and fulfillment-center robots.
 *     - 2D/3D video game NPC pathfinding (often using A* on tilemaps).
 *     - Robotics SLAM navigation and floor-cleaning robot planning.
 *
 * 20. Limitations:
 *     - Fixed 6x6 grid size `N = 6` and 4-directional movement only (no diagonals).
 *     - Linear O(V) scan of Open List; a `priority_queue` scales better on
 *       large 1000 x 1000 grids.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why is Manhattan distance admissible for 4-directional grid movement?
 *     A1: Moving 1 step horizontally or vertically changes `|r - gr| + |c - gc|`
 *         by at most 1, so the robot must take at least `h(r, c)` steps to reach G.
 *     Q2: Would Euclidean distance also work here?
 *     A2: Yes, Euclidean is also admissible, though Manhattan is tighter (closer
 *         to true cost) on 4-connected grids, pruning more cells.
 *     Q3: Why is Manhattan NOT admissible if diagonal moves of cost 1 are allowed?
 *     A3: Because moving diagonally from `(0,0)` to `(1,1)` takes 1 step while
 *         Manhattan distance is 2 (overestimates!). Chebyshev distance is used
 *         for 8-directional unit-cost grids.
 *     Q4: Why did A* expand only 11 cells in the sample input?
 *     A4: Side cells `(2,1)`, `(1,4)`, and `(4,4)` enter Open List with `f=12`
 *         and remain unexpanded because the corridor `(0,0)->...->(5,5)` stays
 *         at `f=10` all the way to the goal.
 *     Q5: How is the optimal path drawn on the warehouse grid?
 *     A5: By copying `grid` into `display` and replacing intermediate path cells
 *         (excluding `S` and `G`) with `'*'`.
 *     Q6: What happens if obstacles completely wall off `G` from `S`?
 *     A6: The Open List becomes empty without popping `(gr, gc)`, and the
 *         program prints `"No collision-free path exists from S to G."`.
 *     Q7: Compare P59 (Grid A*) with P60 (Grid Greedy BFS).
 *     A7: P59 uses `f = g + h` (guaranteed shortest path), whereas P60 uses
 *         only `h` (can take suboptimal detours around walls).
 *     Q8: What happens if the user enters `'X'` or duplicate `'S'` in the grid?
 *     A8: Input validation detects invalid characters or duplicate `S`/`G`
 *         and exits cleanly with an informative error message.
 *
 * 22. Key Takeaway:
 *     A* Search with Manhattan distance finds provably shortest collision-free
 *     paths on 4-connected warehouse grids while avoiding wasteful exploration.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>

using namespace std;

const int N = 6;
const int INF = numeric_limits<int>::max();

vector<int> dRow = { -1, 1, 0, 0 };
vector<int> dCol = { 0, 0, -1, 1 };

void printOpenClosed(const vector<vector<bool>>& inOpen,
                     const vector<vector<bool>>& inClosed,
                     const vector<vector<int>>& f, int iter) {
    cout << "Iteration " << iter << ":" << endl;
    cout << "  Open List   : ";
    bool anyOpen = false;
    for (int r = 0; r < N; r++) {
        for (int c = 0; c < N; c++) {
            if (inOpen[r][c]) {
                cout << "(" << r << "," << c << ",f=" << f[r][c] << ") ";
                anyOpen = true;
            }
        }
    }
    if (!anyOpen) cout << "Empty";
    cout << endl;

    cout << "  Closed List : ";
    bool anyClosed = false;
    for (int r = 0; r < N; r++) {
        for (int c = 0; c < N; c++) {
            if (inClosed[r][c]) {
                cout << "(" << r << "," << c << ") ";
                anyClosed = true;
            }
        }
    }
    if (!anyClosed) cout << "Empty";
    cout << endl;
}

void solveGridAStar(const vector<vector<char>>& grid, int sr, int sc, int gr, int gc) {
    vector<vector<int>> g(N, vector<int>(N, INF));
    vector<vector<int>> f(N, vector<int>(N, INF));
    vector<vector<int>> parentR(N, vector<int>(N, -1));
    vector<vector<int>> parentC(N, vector<int>(N, -1));
    vector<vector<bool>> inOpen(N, vector<bool>(N, false));
    vector<vector<bool>> inClosed(N, vector<bool>(N, false));

    g[sr][sc] = 0;
    f[sr][sc] = abs(sr - gr) + abs(sc - gc);
    inOpen[sr][sc] = true;

    int iter = 0;
    bool found = false;

    while (true) {
        int ur = -1, uc = -1, minF = INF;
        for (int r = 0; r < N; r++) {
            for (int c = 0; c < N; c++) {
                if (inOpen[r][c] && (ur == -1 || f[r][c] < minF)) {
                    minF = f[r][c];
                    ur = r;
                    uc = c;
                }
            }
        }

        if (ur == -1) break;

        inOpen[ur][uc] = false;
        inClosed[ur][uc] = true;
        iter++;

        if (ur == gr && uc == gc) {
            printOpenClosed(inOpen, inClosed, f, iter);
            found = true;
            break;
        }

        for (int d = 0; d < 4; d++) {
            int nr = ur + dRow[d];
            int nc = uc + dCol[d];

            if (nr >= 0 && nr < N && nc >= 0 && nc < N
                    && grid[nr][nc] != '1' && !inClosed[nr][nc]) {
                int newG = g[ur][uc] + 1;
                int h = abs(nr - gr) + abs(nc - gc);
                if (!inOpen[nr][nc] || newG < g[nr][nc]) {
                    parentR[nr][nc] = ur;
                    parentC[nr][nc] = uc;
                    g[nr][nc] = newG;
                    f[nr][nc] = newG + h;
                    inOpen[nr][nc] = true;
                }
            }
        }

        printOpenClosed(inOpen, inClosed, f, iter);
    }

    if (!found) {
        cout << "\nNo collision-free path exists from S to G." << endl;
        return;
    }

    vector<vector<char>> display = grid;
    vector<int> pathR, pathC;
    int cr = gr, cc = gc;
    while (cr != -1 && cc != -1) {
        pathR.push_back(cr);
        pathC.push_back(cc);
        if (!(cr == sr && cc == sc) && !(cr == gr && cc == gc)) {
            display[cr][cc] = '*';
        }
        int pr = parentR[cr][cc];
        int pc = parentC[cr][cc];
        cr = pr;
        cc = pc;
    }

    cout << "\nOptimal Path (A*): ";
    for (int i = static_cast<int>(pathR.size()) - 1; i >= 0; i--) {
        cout << "(" << pathR[i] << "," << pathC[i] << ")";
        if (i > 0) cout << " -> ";
    }
    cout << "\nTotal Steps: " << g[gr][gc] << endl;

    cout << "\nWarehouse Grid with Optimal Path (*):" << endl;
    for (int r = 0; r < N; r++) {
        for (int c = 0; c < N; c++) {
            cout << display[r][c] << " ";
        }
        cout << endl;
    }
}

int main() {
    vector<vector<char>> grid(N, vector<char>(N));
    int sr = -1, scCol = -1, gr = -1, gc = -1;

    cout << "Enter the 6x6 warehouse grid (0=free, 1=obstacle, S=start, G=goal):" << endl;
    for (int r = 0; r < N; r++) {
        for (int c = 0; c < N; c++) {
            if (!(cin >> grid[r][c])) {
                cout << "Invalid or incomplete grid input." << endl;
                return 1;
            }
            char ch = grid[r][c];
            if (ch != '0' && ch != '1' && ch != 'S' && ch != 'G') {
                cout << "Invalid grid character '" << ch << "'. Allowed: 0, 1, S, G." << endl;
                return 1;
            }
            if (ch == 'S') {
                if (sr != -1) {
                    cout << "Grid must contain only one 'S'." << endl;
                    return 1;
                }
                sr = r;
                scCol = c;
            } else if (ch == 'G') {
                if (gr != -1) {
                    cout << "Grid must contain only one 'G'." << endl;
                    return 1;
                }
                gr = r;
                gc = c;
            }
        }
    }

    if (sr == -1 || gr == -1) {
        cout << "Grid must contain both S and G." << endl;
        return 1;
    }

    cout << "\n--- Warehouse Robot A* Search ---" << endl;
    solveGridAStar(grid, sr, scCol, gr, gc);
    return 0;
}
