/*
 * ============================================================================
 * 1. Program Title:
 *    Tourist Route Recommendation using Greedy Best-First Search (GBFS)
 *
 * 2. Problem Statement:
 *    A tourist wants to reach a destination in a city from their hotel.
 *    Locations are connected by weighted roads, and each location has a
 *    heuristic straight-line distance h(n) to the destination. Recommend a
 *    route using Greedy Best-First Search and display Open and Closed lists
 *    after each iteration.
 *
 * 3. Objective:
 *    To implement Greedy Best-First Search (evaluating nodes strictly by h(n))
 *    and observe how greedy heuristic expansion behaves compared to A* Search.
 *
 * 4. Algorithm Explanation:
 *    Greedy Best-First Search is an informed search algorithm that always
 *    expands the frontier node appearing closest to the goal according to the
 *    heuristic alone: f(n) = h(n). It completely ignores the path cost g(n)
 *    already incurred. As a result, it often reaches a goal quickly in few
 *    steps, but does NOT guarantee the shortest total route distance.
 *
 * 5. AI Concepts:
 *    - Greedy Informed Search: Makes locally optimal choices based solely on
 *      the heuristic h(n).
 *    - Evaluation Function f(n) = h(n): Ignores past path cost g(n).
 *    - Suboptimality Trade-off: Faster/fewer expansions in simple layouts,
 *      but vulnerable to heuristic traps and suboptimal routes.
 *
 * 6. Searching Technique:
 *    Greedy Best-First Search (Informed Heuristic Search). It is appropriate
 *    when speed and low node expansion count are prioritized over guaranteed
 *    shortest-path optimality, and heuristic estimates h(n) are available.
 *
 * 7. Step-by-Step Working:
 *    1. Read tourist locations V, their names, and heuristic values h[0..V-1].
 *    2. Read connecting roads E and build the undirected adjacency matrix.
 *    3. Read hotel (start) and destination (goal) indices.
 *    4. Put hotel in Open List with g[hotel] = 0.
 *    5. Loop while Open List is non-empty:
 *       a. Pick node u in Open List with minimum h[u].
 *       b. Move u to Closed List and increment iteration counter.
 *       c. If u == destination, print lists and stop.
 *       d. For each neighbor v not in Open or Closed List, set parent[v] = u,
 *          g[v] = g[u] + graph[u][v], and add v to Open List.
 *       e. Print Open and Closed lists.
 *    6. Reconstruct and print the recommended route and total distance g[goal].
 *
 * 8. Mathematical Formulas:
 *    - Evaluation Function : f(n) = h(n)
 *        * h(n): Heuristic estimate from node n to the destination.
 *    - Accumulated Distance: g[v] = g[u] + graph[u][v] (tracked for reporting).
 *
 * 9. Input Format:
 *    - n: Positive integer number of tourist locations.
 *    - n single-word location names.
 *    - n non-negative integers: heuristic h[i] to destination.
 *    - e: Non-negative integer number of roads.
 *    - e lines of (u v distance) with indices in [0, n-1] and distance > 0.
 *    - hotel and destination indices in [0, n-1].
 *
 * 10. Output Format:
 *     - Open List (with h-values) and Closed List after each iteration.
 *     - Recommended Tourist Route (Greedy BFS) and Total Route Distance.
 *
 * 11. Sample Input:
 *     5
 *     Hotel Museum Fort LakeView Palace
 *     12 8 5 4 0
 *     6
 *     0 1 4
 *     0 2 7
 *     1 3 5
 *     2 3 2
 *     2 4 6
 *     3 4 3
 *     0
 *     4
 *
 * 12. Sample Output:
 *     --- Tourist Route Recommendation (Greedy Best-First Search) ---
 *     Iteration 1:
 *       Open List   : Museum(h=8) Fort(h=5)
 *       Closed List : Hotel
 *     Iteration 2:
 *       Open List   : Museum(h=8) LakeView(h=4) Palace(h=0)
 *       Closed List : Hotel Fort
 *     Iteration 3:
 *       Open List   : Museum(h=8) LakeView(h=4)
 *       Closed List : Hotel Fort Palace
 *
 *     Recommended Tourist Route (Greedy BFS): Hotel -> Fort -> Palace
 *     Total Route Distance: 13
 *
 * 13. Sample Execution Explanation:
 *     - From Hotel (0), neighbors Museum (h=8) and Fort (h=5) enter Open.
 *     - Greedy BFS picks Fort because h=5 < 8 (ignoring that road 0->2 costs 7
 *       while 0->1 costs 4).
 *     - From Fort (2), neighbors LakeView (h=4) and Palace (h=0) enter Open.
 *     - Palace has h=0, so it is picked next and search ends in 3 iterations!
 *     - However, route Hotel -> Fort -> Palace costs 7 + 6 = 13, whereas A*
 *       (P07) finds Hotel -> Museum -> LakeView -> Palace of cost 12.
 *
 * 14. Important Variables:
 *     - graph[n][n]: Adjacency matrix of road distances.
 *     - h[]        : Heuristic distance to destination (primary priority).
 *     - g[]        : Distance along the discovered path (for display only).
 *     - parent[]   : Predecessor location for route reconstruction.
 *     - inOpen[], inClosed[]: Open and Closed list state flags.
 *
 * 15. Functions:
 *     - printLists(inOpen, inClosed, h, places, n, iter):
 *         Displays Open List (with h-values) and Closed List.
 *     - recommendRouteGreedy(graph, h, places, n, hotel, destination):
 *         Runs Greedy BFS and outputs the discovered route and distance.
 *     - main():
 *         Reads and validates input, builds graph, invokes Greedy BFS.
 *
 * 16. Code Working:
 *     Each iteration selects the Open node with minimum h[u], moves it to
 *     Closed, and adds neighbors that are neither in Open nor Closed. Because
 *     discovered nodes are never re-relaxed, g[v] records the distance of the
 *     first discovered path to v.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(V) when heuristic leads directly to destination.
 *     - Average Case: O(V^2) for linear Open-list min-h scan and matrix scan.
 *     - Worst Case  : O(V^2) when all V nodes are explored before reaching goal.
 *
 * 18. Space Complexity:
 *     - O(V^2) for the adjacency matrix plus O(V) for Open/Closed, parent, g, h.
 *
 * 19. Applications:
 *     - Fast approximate navigation when compute time is strictly limited.
 *     - Real-time game AI pathfinding where "good enough" speed beats optimality.
 *     - Heuristic-guided web crawling and puzzle heuristics.
 *
 * 20. Limitations:
 *     - Not optimal: can return longer routes (e.g., 13 vs. 12 in sample).
 *     - In unweighted infinite graphs without cycle checking, can get trapped;
 *       here inClosed[] guarantees termination on finite graphs.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is the evaluation function of Greedy Best-First Search?
 *     A1: f(n) = h(n), relying solely on the estimated cost to the goal.
 *     Q2: Why did Greedy BFS choose Fort over Museum in iteration 1?
 *     A2: Because h(Fort) = 5 is smaller than h(Museum) = 8, and Greedy BFS
 *         ignores the road lengths from Hotel (7 vs 4).
 *     Q3: Is Greedy Best-First Search optimal?
 *     A3: No. As shown in the sample output, it returns distance 13 instead of
 *         the true shortest distance 12.
 *     Q4: Is Greedy BFS complete on finite graphs?
 *     A4: Yes, when a Closed List (visited tracking) prevents revisiting nodes.
 *     Q5: Why does Greedy BFS take fewer iterations (3 vs 5) than A* here?
 *     A5: It rushes straight toward nodes with small h-values without spending
 *         iterations verifying whether earlier paths had smaller g-values.
 *     Q6: What is the difference between A* and Greedy Best-First Search?
 *     A6: A* uses f(n) = g(n) + h(n) (optimal if h admissible), while Greedy
 *         BFS uses f(n) = h(n) (fast but not guaranteed optimal).
 *     Q7: Why do we still compute g[v] in this program?
 *     A7: Only to display the total road distance of the recommended route.
 *     Q8: What happens if all neighbors of the current node are already visited?
 *     A8: It backtracks implicitly by selecting the next lowest-h node still
 *         remaining in the Open List.
 *
 * 22. Key Takeaway:
 *     Greedy Best-First Search expands the node closest to the goal by h(n),
 *     trading guaranteed shortest-path optimality for faster, direct search.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>
#include <limits>

using namespace std;

const int INF = numeric_limits<int>::max();

void printLists(const vector<bool>& inOpen, const vector<bool>& inClosed,
                const vector<int>& h, const vector<string>& places,
                int n, int iter) {
    cout << "Iteration " << iter << ":" << endl;
    cout << "  Open List   : ";
    bool anyOpen = false;
    for (int i = 0; i < n; i++) {
        if (inOpen[i]) {
            cout << places[i] << "(h=" << h[i] << ") ";
            anyOpen = true;
        }
    }
    if (!anyOpen) cout << "Empty";
    cout << endl;

    cout << "  Closed List : ";
    bool anyClosed = false;
    for (int i = 0; i < n; i++) {
        if (inClosed[i]) {
            cout << places[i] << " ";
            anyClosed = true;
        }
    }
    if (!anyClosed) cout << "Empty";
    cout << endl;
}

void recommendRouteGreedy(const vector<vector<int>>& graph, const vector<int>& h,
                          const vector<string>& places, int n, int hotel, int destination) {
    vector<int> g(n, 0);
    vector<int> parent(n, -1);
    vector<bool> inOpen(n, false);
    vector<bool> inClosed(n, false);

    inOpen[hotel] = true;
    int iter = 0;
    bool found = false;

    while (true) {
        int u = -1;
        int minH = INF;
        for (int i = 0; i < n; i++) {
            if (inOpen[i] && (u == -1 || h[i] < minH)) {
                minH = h[i];
                u = i;
            }
        }

        if (u == -1) break;

        inOpen[u] = false;
        inClosed[u] = true;
        iter++;

        if (u == destination) {
            printLists(inOpen, inClosed, h, places, n, iter);
            found = true;
            break;
        }

        for (int v = 0; v < n; v++) {
            if (graph[u][v] > 0 && !inClosed[v] && !inOpen[v]) {
                parent[v] = u;
                g[v] = g[u] + graph[u][v];
                inOpen[v] = true;
            }
        }

        printLists(inOpen, inClosed, h, places, n, iter);
    }

    if (!found) {
        cout << "\nNo route found from " << places[hotel] << " to " << places[destination] << "." << endl;
        return;
    }

    vector<int> path;
    for (int curr = destination; curr != -1; curr = parent[curr]) {
        path.push_back(curr);
    }

    cout << "\nRecommended Tourist Route (Greedy BFS): ";
    for (int i = static_cast<int>(path.size()) - 1; i >= 0; i--) {
        cout << places[path[i]];
        if (i > 0) cout << " -> ";
    }
    cout << "\nTotal Route Distance: " << g[destination] << endl;
}

int main() {
    cout << "Enter number of tourist locations: " << endl;
    int n;
    if (!(cin >> n) || n <= 0) {
        cout << "Invalid input: number of locations must be a positive integer." << endl;
        return 1;
    }

    vector<string> places(n);
    cout << "Enter location names (one word each):" << endl;
    for (int i = 0; i < n; i++) {
        if (!(cin >> places[i])) {
            cout << "Invalid location name." << endl;
            return 1;
        }
    }

    vector<int> h(n);
    cout << "Enter heuristic distance to destination for each location:" << endl;
    for (int i = 0; i < n; i++) {
        if (!(cin >> h[i]) || h[i] < 0) {
            cout << "Invalid heuristic value: must be non-negative." << endl;
            return 1;
        }
    }

    vector<vector<int>> graph(n, vector<int>(n, 0));
    cout << "Enter number of connecting roads: " << endl;
    int e;
    if (!(cin >> e) || e < 0) {
        cout << "Invalid input: number of roads must be non-negative." << endl;
        return 1;
    }

    cout << "Enter each road (u v distance):" << endl;
    for (int i = 0; i < e; i++) {
        int u, v, d;
        if (!(cin >> u >> v >> d) || u < 0 || u >= n || v < 0 || v >= n || d <= 0) {
            cout << "Invalid road entry. Indices must be in [0, " << (n - 1)
                 << "] and distance must be positive." << endl;
            return 1;
        }
        if (u != v && (graph[u][v] == 0 || d < graph[u][v])) {
            graph[u][v] = d;
            graph[v][u] = d;
        }
    }

    cout << "Enter Hotel index (0 to " << (n - 1) << "): " << endl;
    int hotel;
    if (!(cin >> hotel) || hotel < 0 || hotel >= n) {
        cout << "Invalid Hotel index." << endl;
        return 1;
    }

    cout << "Enter Destination index (0 to " << (n - 1) << "): " << endl;
    int destination;
    if (!(cin >> destination) || destination < 0 || destination >= n) {
        cout << "Invalid Destination index." << endl;
        return 1;
    }

    cout << "\n--- Tourist Route Recommendation (Greedy Best-First Search) ---" << endl;
    recommendRouteGreedy(graph, h, places, n, hotel, destination);
    return 0;
}
