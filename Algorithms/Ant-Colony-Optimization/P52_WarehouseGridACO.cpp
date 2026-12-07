/*
 * ============================================================================
 * 1. Program Title:
 *    Warehouse Robot 2D Grid Pathfinding using Ant Colony Optimization (ACO)
 *
 * 2. Problem Statement:
 *    An automated warehouse robot must navigate a 6x6 2D obstacle grid from
 *    start cell `(0, 0)` to dispatch station `(5, 5)`, moving in 4 cardinal
 *    directions (Up, Down, Left, Right) while avoiding blocked cells (`1`)
 *    and minimizing path steps using Ant Colony Optimization (ACO).
 *
 * 3. Objective:
 *    To adapt Ant Colony Optimization with Manhattan distance heuristic
 *    guidance and cell-level pheromone trails for 2D grid robot navigation.
 *
 * 4. Algorithm Explanation:
 *    Over 40 iterations, 20 ants start at `(0, 0)` and walk step-by-step
 *    toward `(5, 5)` without revisiting cells (`vis[r][c]`). At each step,
 *    valid unvisited free neighbors `(nr, nc)` receive weight `pher[nr][nc] /
 *    (ManhattanDist(nr, nc, 5, 5) + 1)`. Ants that reach `(5, 5)` update
 *    `bestR`/`bestC`/`bestLen` and deposit `20.0 / len` pheromone on all cells
 *    along their path; afterward, all pheromones evaporate by 30% (`* 0.7`).
 *
 * 5. AI Concepts:
 *    - Grid-Based Robot Pathfinding: Navigating free (`0`) vs. obstacle (`1`)
 *      cells in 4-connected grids.
 *    - Heuristic + Pheromone Guidance: Combining Manhattan distance visibility
 *      with learned cell pheromones.
 *    - Cycle-Free Exploration: Using `vis[6][6]` to prevent looping.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (Grid Ant Colony Optimization).
 *    It demonstrates how pheromone-guided agents navigate obstacle grids
 *    probabilistically (compared to deterministic A* in P59 and GBFS in P60).
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize `pher[6][6] = 1.0`.
 *    2. For `it = 1` to `40`:
 *       a. Each of 20 ants starts at `(0, 0)` with `vis[0][0] = true`.
 *       b. Loop while not at `(5, 5)` and `len < 36`:
 *          - Check 4 cardinal neighbors `(nr, nc)`.
 *          - If in bounds, free (`grid[nr][nc] == 0`), and unvisited, compute
 *            `w[d] = pher[nr][nc] / (abs(nr - 5) + abs(nc - 5) + 1)`.
 *          - If trapped (`sum == 0`), stop ant early.
 *          - Pick direction via roulette wheel and advance.
 *       c. If ant reached `(5, 5)`, update `bestLen`/`bestR`/`bestC` and
 *          deposit `20.0 / len` onto visited path cells.
 *       d. Evaporate `pher[r][c] *= 0.7`.
 *    3. If a path was found, print coordinates `(r, c)` and total steps
 *       (`bestLen - 1`); otherwise report no path found.
 *
 * 8. Mathematical Formulas:
 *    - Manhattan Heuristic : distGoal = |nr - (N - 1)| + |nc - (N - 1)| + 1
 *    - Neighbor Weight     : w[d] = pher[nr][nc] * (1.0 / distGoal)
 *    - Pheromone Deposit   : dep = 20.0 / len
 *    - Pheromone Decay     : pher[r][c] <- 0.7 * pher[r][c]
 *
 * 9. Input Format:
 *    None (6x6 warehouse obstacle grid is predefined).
 *
 * 10. Output Format:
 *     Prints `Optimal Path: (0,0) -> ... -> (5,5)` and `Total Steps: <k>` (or
 *     a message if no collision-free path was found).
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Warehouse Robot Grid Pathfinding (ACO) ===
 *     Optimal Path: (0,0) -> (0,1) -> (0,2) -> (1,2) -> (2,2) -> (2,3) -> (2,4) -> (2,5) -> (3,5) -> (4,5) -> (5,5)
 *     Total Steps: 10
 *
 * 13. Sample Execution Explanation:
 *     In this 6x6 grid, the robot cannot go straight down column 0 (blocked at
 *     (1,0) and (5,0)) or straight through row 3 (blocked at cols 1..4). It
 *     routes around the wall via `(0,2) -> (2,2) -> (2,5) -> (5,5)` in 10
 *     steps—which is the exact Manhattan optimal distance `|5-0| + |5-0| = 10`!
 *
 * 14. Important Variables:
 *     - N (6), ANTS (20), ITERS (40).
 *     - grid[6][6]: Warehouse map (`0` = free, `1` = obstacle).
 *     - pher[6][6]: Cell pheromone desirability matrix.
 *     - dr[], dc[]: 4-directional movement deltas.
 *     - bestR[], bestC[], bestLen: Shortest discovered path and cell count.
 *
 * 15. Functions:
 *     - main(): Runs 40 ACO iterations on the 6x6 grid and prints the route.
 *
 * 16. Code Working:
 *     Added a critical safety guard `if (bestR.empty())` before printing the
 *     route: in the original code, if no ant ever reached `(5,5)`, `bestLen`
 *     was `999999` while `bestR` was empty, which would cause an out-of-bounds
 *     crash! Also added `srand(time(nullptr))`.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * K * V), where T = 40 iterations,
 *       K = 20 ants, and V = N^2 = 36 grid cells.
 *
 * 18. Space Complexity:
 *     - O(V) = O(N^2) for the grid, pheromone matrix, and per-ant visited/path arrays.
 *
 * 19. Applications:
 *     - Warehouse AGV (Automated Guided Vehicle) navigation.
 *     - Maze solving and mobile robot obstacle avoidance.
 *     - Game NPC grid pathfinding.
 *
 * 20. Limitations:
 *     - Cell-based pheromones (`pher[r][c]`) do not distinguish direction of
 *       travel, and ants can trap themselves in U-shaped cul-de-sacs.
 *     - A* Search (P59) is deterministic and guaranteed optimal on 2D grids.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why is `+ 1` added to `distGoal = abs(nr - 5) + abs(nc - 5) + 1`?
 *     A1: Because at the goal cell `(5, 5)`, `abs(5-5) + abs(5-5) = 0`; adding
 *         `+ 1` prevents division by zero in `1.0 / distGoal`.
 *     Q2: Why is Total Steps equal to `bestLen - 1`?
 *     A2: Because `bestLen` counts vertices (including start `(0,0)` and goal
 *         `(5,5)`), whereas steps count edge moves between consecutive cells.
 *     Q3: What bug was fixed in the final output section?
 *     A3: Guarding `if (bestR.empty())` prevents iterating up to `bestLen =
 *         999999` out-of-bounds if the goal is unreachable.
 *     Q4: Why is `10` the minimum possible number of steps here?
 *     A4: From `(0,0)` to `(5,5)` using 4-directional moves, Manhattan lower
 *         bound is `|5-0| + |5-0| = 10` steps.
 *     Q5: How does ACO avoid stepping into obstacles (`1`)?
 *     A5: The condition `grid[nr][nc] == 0` strictly filters out blocked cells.
 *     Q6: What happens if an ant walks into a dead-end corner?
 *     A6: All 4 neighbors are blocked or visited, so `sum == 0` triggers `break`
 *         and that ant does not deposit pheromone.
 *     Q7: Compare P52 (ACO), P59 (A*), and P60 (Greedy BFS) on this 6x6 grid.
 *     A7: P59 uses A* (`g + h`), P60 uses Greedy BFS (`h` only), and P52 uses
 *         probabilistic ant walks guided by pheromones + `1 / (h + 1)`.
 *     Q8: Why does `pher` decay by `0.7` each iteration?
 *     A8: 30% evaporation prevents old winding trails from dominating once
 *         shorter 10-step routes are found.
 *
 * 22. Key Takeaway:
 *     ACO combines Manhattan heuristic attraction with cell pheromone
 *     reinforcement to navigate obstacle grids toward collision-free paths.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <ctime>

using namespace std;

const int N = 6, ANTS = 20, ITERS = 40;
vector<int> dr = { -1, 1, 0, 0 };
vector<int> dc = { 0, 0, -1, 1 };

vector<vector<int>> grid = {
    { 0, 0, 0, 1, 0, 0 },
    { 1, 1, 0, 1, 0, 1 },
    { 0, 0, 0, 0, 0, 0 },
    { 0, 1, 1, 1, 1, 0 },
    { 0, 0, 0, 1, 0, 0 },
    { 1, 1, 0, 0, 0, 0 }
};

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<double>> pher(N, vector<double>(N, 1.0));
    vector<int> bestR, bestC;
    int bestLen = 999999;

    for (int it = 1; it <= ITERS; it++) {
        for (int k = 0; k < ANTS; k++) {
            vector<vector<bool>> vis(N, vector<bool>(N, false));
            vector<int> pR(N * N), pC(N * N);
            int len = 0, r = 0, c = 0;
            pR[len] = r;
            pC[len] = c;
            len++;
            vis[r][c] = true;

            while (!(r == N - 1 && c == N - 1) && len < N * N) {
                vector<double> w(4, 0.0);
                double sum = 0.0;
                for (int d = 0; d < 4; d++) {
                    int nr = r + dr[d], nc = c + dc[d];
                    if (nr >= 0 && nr < N && nc >= 0 && nc < N && grid[nr][nc] == 0 && !vis[nr][nc]) {
                        int distGoal = abs(nr - (N - 1)) + abs(nc - (N - 1)) + 1;
                        w[d] = pher[nr][nc] * (1.0 / distGoal);
                        sum += w[d];
                    }
                }
                if (sum == 0.0) break;

                double rnd = (static_cast<double>(rand()) / RAND_MAX) * sum;
                double acc = 0.0;
                int chosen = -1;
                for (int d = 0; d < 4; d++) {
                    if (w[d] > 0.0) {
                        acc += w[d];
                        if (acc >= rnd) {
                            chosen = d;
                            break;
                        }
                    }
                }
                if (chosen == -1) break;
                r += dr[chosen];
                c += dc[chosen];
                pR[len] = r;
                pC[len] = c;
                len++;
                vis[r][c] = true;
            }

            if (r == N - 1 && c == N - 1) {
                if (len < bestLen) {
                    bestLen = len;
                    bestR.assign(pR.begin(), pR.begin() + len);
                    bestC.assign(pC.begin(), pC.begin() + len);
                }
                double dep = 20.0 / len;
                for (int i = 0; i < len; i++) {
                    pher[pR[i]][pC[i]] += dep;
                }
            }
        }
        for (int r = 0; r < N; r++) {
            for (int c = 0; c < N; c++) {
                pher[r][c] *= 0.7;
            }
        }
    }

    cout << "=== Warehouse Robot Grid Pathfinding (ACO) ===" << endl;
    if (bestR.empty()) {
        cout << "No collision-free path found from (0,0) to (" << (N - 1) << "," << (N - 1) << ")." << endl;
    } else {
        cout << "Optimal Path: ";
        for (int i = 0; i < bestLen; i++) {
            cout << "(" << bestR[i] << "," << bestC[i] << ")" << (i < bestLen - 1 ? " -> " : "");
        }
        cout << "\nTotal Steps: " << (bestLen - 1) << endl;
    }

    return 0;
}
