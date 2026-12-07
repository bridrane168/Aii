/*
 * ============================================================================
 * 1. Program Title:
 *    Warehouse Robot 6x6 Grid Navigation using Greedy Best-First Search
 *
 * 2. Problem Statement:
 *    An autonomous warehouse robot must travel from start cell `'S'` to
 *    dispatch station `'G'` on a 6x6 obstacle grid (`'0'` = free, `'1'` =
 *    obstacle) using 4-directional movement (Up, Down, Left, Right).
 *    Implement Greedy Best-First Search (GBFS) using Manhattan distance `h(r, c)`
 *    alone, print Open and Closed lists per iteration, and draw the discovered
 *    path on the grid using `'*'`.
 *
 * 3. Objective:
 *    To implement Greedy Best-First Search on a 2D warehouse grid, trace its
 *    Open and Closed lists, and observe how greedy heuristic-only expansion
 *    differs from A* Search (P59).
 *
 * 4. Algorithm Explanation:
 *    Greedy Best-First Search selects the Open List cell with the smallest
 *    Manhattan distance `h(r, c) = |r - gr| + |c - gc|` to the goal `'G'`,
 *    ignoring the actual number of steps `g` already taken from `'S'`. Each
 *    valid, unvisited 4-directional free neighbor is added to the Open List
 *    with `steps[nr][nc] = steps[ur][uc] + 1` until `(gr, gc)` is expanded
 *    or Open List becomes empty.
 *
 * 5. AI Concepts:
 *    - Greedy Informed Search: Guiding robot movement solely by `f(n) = h(n)`.
 *    - Manhattan Heuristic: 4-connected grid distance to goal.
 *    - Speed vs. Optimality Trade-off: Fast direct movement in open corridors,
 *      but no guarantee of shortest path around complex obstacle walls.
 *
 * 6. Searching Technique:
 *    Greedy Best-First Search (Informed Heuristic Search). It is appropriate
 *    when minimizing exploration steps/runtime matters more than guaranteeing
 *    the shortest path around U-shaped obstacles.
 *
 * 7. Step-by-Step Working:
 *    1. Read and validate the 6x6 grid (`'0'`, `'1'`, `'S'`, `'G'`), verifying
 *       exactly one `'S'` and one `'G'`.
 *    2. Initialize `steps[sr][sc] = 0` and put `(sr, sc)` in Open List.
 *    3. Loop while Open List is non-empty:
 *       a. Pick cell `(ur, uc)` in Open List with minimum `h = |r - gr| + |c - gc|`.
 *       b. Move `(ur, uc)` to Closed List and increment `iter`.
 *       c. If `(ur, uc) == (gr, gc)`, print lists and break.
 *       d. Enqueue valid free 4-neighbors not in Open or Closed, setting
 *          `parentR`, `parentC`, and `steps`.
 *       e. Print Open and Closed lists.
 *    4. Reconstruct the path via `parentR`/`parentC`, mark `'*'`, and print
 *       coordinates, total steps, and the annotated 6x6 grid.
 *
 * 8. Mathematical Formulas:
 *    - Evaluation Function : f(r, c) = h(r, c) = |r - gr| + |c - gc|
 *    - Step Counter        : steps[nr][nc] = steps[ur][uc] + 1
 *
 * 9. Input Format:
 *    36 characters (`0`, `1`, `S`, `G`) representing the 6x6 warehouse grid.
 *
 * 10. Output Format:
 *     - Open List (`(r,c,h=...)`) and Closed List (`(r,c)`) per iteration.
 *     - `Path Found (Greedy BFS)` coordinates and `Total Steps`.
 *     - 6x6 grid with path marked by `'*'`.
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
 *     --- Warehouse Robot Greedy Best-First Search ---
 *     Iteration 1:
 *       Open List   : (0,1,h=9) 
 *       Closed List : (0,0) 
 *     ...
 *     Path Found (Greedy BFS): (0,0) -> (0,1) -> (0,2) -> (1,2) -> (2,2) -> (2,3) -> (2,4) -> (2,5) -> (3,5) -> (4,5) -> (5,5)
 *     Total Steps: 10
 *
 *     Warehouse Grid with Path (*):
 *     S * * 1 0 0 
 *     1 1 * 1 0 1 
 *     0 0 * * * * 
 *     0 1 1 1 1 * 
 *     0 0 0 1 0 * 
 *     1 1 0 0 0 G 
 *
 * 13. Sample Execution Explanation:
 *     At every step along the clear corridor around the obstacles, the
 *     next cell toward `(5,5)` strictly decreases `h` from 10 down to 0, so
 *     Greedy BFS discovers the exact 10-step route in 11 iterations. On maps
 *     with deep U-shaped detours, however, Greedy BFS can walk into the
 *     detour first and return a longer path than A*.
 *
 * 14. Important Variables:
 *     - N (6), INF.
 *     - dRow[], dCol[]  : Cardinal movement offsets.
 *     - grid[6][6]      : Input 6x6 warehouse map.
 *     - steps[][]       : Step count from `S` along discovered path.
 *     - parentR[][], parentC[][]: Predecessor coordinates for path reconstruction.
 *     - inOpen[][], inClosed[][]: Open and Closed list flags.
 *
 * 15. Functions:
 *     - printOpenClosed(inOpen, inClosed, gr, gc, iter): Prints Open (`h`) and Closed.
 *     - solveGridGreedyBFS(grid, sr, sc, gr, gc): Runs Greedy BFS and prints path + grid.
 *     - main(): Reads and validates the 6x6 grid, locates S and G, calls GBFS.
 *
 * 16. Code Working:
 *     Added full input validation for characters (`0, 1, S, G`), uniqueness of
 *     `S` and `G`, and premature EOF, plus `(ur == -1 || h < minH)` to safely
 *     pick the minimum-heuristic cell from Open List.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(V) (O(1) for 6x6) when Manhattan gradient has no traps.
 *     - Average/Worst Case: O(V^2) where V = 36 cells (array-based Open scan).
 *
 * 18. Space Complexity:
 *     - O(V) = O(R * C) for grid and tracking matrices.
 *
 * 19. Applications:
 *     - Fast real-time robot and drone navigation when suboptimality is tolerable.
 *     - Heuristic-guided game pathfinding under strict CPU budgets.
 *
 * 20. Limitations:
 *     - Not optimal: ignores path cost `g`, so detours around large walls can
 *       produce longer routes than A* (P59).
 *     - Fixed 6x6 dimensions and 4-directional movement.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: How does Greedy BFS decide which cell to expand next?
 *     A1: It selects the Open List cell with the smallest Manhattan distance
 *         `h = |r - gr| + |c - gc|` to the goal.
 *     Q2: Why is Greedy BFS not guaranteed to find the shortest path on grids?
 *     A2: Because it ignores `g` (steps already traveled); if a misleading
 *         corridor moves temporarily close to `G` before hitting a wall and
 *         looping back, Greedy BFS may still follow that longer path.
 *     Q3: Why does `solveGridGreedyBFS` check `!inOpen[nr][nc]` unlike A*?
 *     A3: Because Greedy BFS never updates `g` of already-discovered cells (it
 *         only cares about `h`, which is fixed per cell).
 *     Q4: Is Greedy BFS complete on this finite 6x6 grid?
 *     A4: Yes, because `inClosed` prevents revisiting cells, so all reachable
 *         free cells are eventually explored if needed.
 *     Q5: Why is `steps[][]` still tracked if Greedy BFS doesn't use `g`?
 *     A5: Only to report the total number of steps of the final path.
 *     Q6: Compare the Open List printout of P59 (A*) and P60 (Greedy BFS).
 *     A6: P59 prints `f = g + h` values (around 10..12 here), whereas P60
 *         prints `h` values decreasing from `9` down to `0`.
 *     Q7: What happens if `'S'` and `'G'` are in the same cell?
 *     A7: With unique `'S'` and `'G'` validation, `'S'` and `'G'` must occupy
 *         distinct cells; if adjacent, Total Steps = 1.
 *     Q8: What happens if `'G'` is surrounded by `'1'` obstacles?
 *     A8: Open List empties without reaching `'G'` and prints `"No collision-free
 *         path exists from S to G."`.
 *
 * 22. Key Takeaway:
 *     Greedy Best-First Search navigates grids rapidly by following `h(r, c)`
 *     toward the goal, sacrificing A*'s shortest-path guarantee for simplicity.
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
                     int gr, int gc, int iter) {
    cout << "Iteration " << iter << ":" << endl;
    cout << "  Open List   : ";
    bool anyOpen = false;
    for (int r = 0; r < N; r++) {
        for (int c = 0; c < N; c++) {
            if (inOpen[r][c]) {
                int h = abs(r - gr) + abs(c - gc);
                cout << "(" << r << "," << c << ",h=" << h << ") ";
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

void solveGridGreedyBFS(const vector<vector<char>>& grid, int sr, int sc, int gr, int gc) {
    vector<vector<int>> steps(N, vector<int>(N, 0));
    vector<vector<int>> parentR(N, vector<int>(N, -1));
    vector<vector<int>> parentC(N, vector<int>(N, -1));
    vector<vector<bool>> inOpen(N, vector<bool>(N, false));
    vector<vector<bool>> inClosed(N, vector<bool>(N, false));

    steps[sr][sc] = 0;
    inOpen[sr][sc] = true;

    int iter = 0;
    bool found = false;

    while (true) {
        int ur = -1, uc = -1, minH = INF;
        for (int r = 0; r < N; r++) {
            for (int c = 0; c < N; c++) {
                if (inOpen[r][c]) {
                    int h = abs(r - gr) + abs(c - gc);
                    if (ur == -1 || h < minH) {
                        minH = h;
                        ur = r;
                        uc = c;
                    }
                }
            }
        }

        if (ur == -1) break;

        inOpen[ur][uc] = false;
        inClosed[ur][uc] = true;
        iter++;

        if (ur == gr && uc == gc) {
            printOpenClosed(inOpen, inClosed, gr, gc, iter);
            found = true;
            break;
        }

        for (int d = 0; d < 4; d++) {
            int nr = ur + dRow[d];
            int nc = uc + dCol[d];

            if (nr >= 0 && nr < N && nc >= 0 && nc < N
                    && grid[nr][nc] != '1' && !inClosed[nr][nc] && !inOpen[nr][nc]) {
                parentR[nr][nc] = ur;
                parentC[nr][nc] = uc;
                steps[nr][nc] = steps[ur][uc] + 1;
                inOpen[nr][nc] = true;
            }
        }

        printOpenClosed(inOpen, inClosed, gr, gc, iter);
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

    cout << "\nPath Found (Greedy BFS): ";
    for (int i = static_cast<int>(pathR.size()) - 1; i >= 0; i--) {
        cout << "(" << pathR[i] << "," << pathC[i] << ")";
        if (i > 0) cout << " -> ";
    }
    cout << "\nTotal Steps: " << steps[gr][gc] << endl;

    cout << "\nWarehouse Grid with Path (*):" << endl;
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

    cout << "\n--- Warehouse Robot Greedy Best-First Search ---" << endl;
    solveGridGreedyBFS(grid, sr, scCol, gr, gc);
    return 0;
}
