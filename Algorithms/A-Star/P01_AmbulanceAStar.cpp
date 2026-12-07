/*
 * ============================================================================
 * 1. Program Title:
 *    Emergency Ambulance Dispatch System using A* Search Algorithm
 *
 * 2. Problem Statement:
 *    A city road network is modeled as a weighted, undirected graph G = (V, E),
 *    where vertices represent intersections with 2D GPS coordinates (x, y) and
 *    edges represent two-way roads with travel times w(u, v) in minutes.
 *    Given an ambulance starting intersection S and an accident site G, find
 *    the fastest route from S to G and display the Open and Closed lists
 *    after each iteration of the A* search.
 *
 * 3. Objective:
 *    To implement the informed A* Search algorithm using Euclidean distance as
 *    a heuristic function, trace the Open and Closed lists step by step, and
 *    reconstruct the minimum-time ambulance route from start to goal.
 *
 * 4. Algorithm Explanation:
 *    A* (A-Star) Search is a best-first informed pathfinding algorithm that
 *    combines the actual cost incurred from the start node, g(n), with an
 *    estimated remaining cost to the goal, h(n). At each step, A* expands the
 *    undiscovered frontier node with the smallest evaluation value f(n) =
 *    g(n) + h(n). When h(n) is admissible (never overestimates the true cost),
 *    A* is guaranteed to find an optimal minimum-cost path.
 *
 * 5. AI Concepts:
 *    - State-Space Representation: Intersections are states and roads are
 *      transitions with positive travel-time costs.
 *    - Informed (Heuristic) Search: Domain knowledge (GPS coordinates) guides
 *      the search toward the accident site instead of blind expansion.
 *    - Admissibility & Optimality: Euclidean straight-line distance is used
 *      as the heuristic estimate h(n) to prioritize promising directions.
 *
 * 6. Searching Technique:
 *    Informed Best-First Search (A* Search Algorithm). It is appropriate here
 *    because road networks have physical coordinates for computing distance
 *    estimates and varying edge weights (travel times), where unweighted BFS
 *    fails to minimize time and blind Dijkstra explores unnecessarily away
 *    from the goal.
 *
 * 7. Step-by-Step Working:
 *    1. Read the number of intersections V and their (x, y) GPS coordinates.
 *    2. Read the number of roads E and populate the undirected adjacency matrix.
 *    3. Read the ambulance start node S and accident goal node G.
 *    4. Precompute the Euclidean heuristic h[i] from every node i to goal G.
 *    5. Initialize g[i] = INF, f[i] = INF, parent[i] = -1, and mark S in Open.
 *    6. Set g[S] = 0 and f[S] = h[S].
 *    7. Loop while the Open List is non-empty:
 *       a. Select node u in Open List with the minimum f[u].
 *       b. Move u from Open List to Closed List.
 *       c. If u == G, print lists and stop (optimal path found).
 *       d. For each neighbor v not in Closed List, compute tentativeG = g[u] + w.
 *          If v is not in Open List or tentativeG < g[v], update parent[v],
 *          g[v], f[v], and mark v in Open List.
 *       e. Print Open and Closed lists for the current iteration.
 *    8. Reconstruct the route from G back to S using parent[] and print it.
 *
 * 8. Mathematical Formulas:
 *    - Evaluation Function : f(n) = g(n) + h(n)
 *        * g(n): Actual shortest known travel time from start S to node n.
 *        * h(n): Estimated remaining cost from node n to goal G.
 *        * f(n): Estimated total travel time from S to G passing through n.
 *    - Euclidean Heuristic : h(n) = sqrt((x[n] - x[G])^2 + (y[n] - y[G])^2)
 *    - Path Relaxation     : tentativeG = g[u] + graph[u][v]
 *
 * 9. Input Format:
 *    - Line 1: Integer V (number of intersections, V >= 1).
 *    - Next V lines: Two numbers x y (GPS coordinates of intersection 0..V-1).
 *    - Next line: Integer E (number of roads, E >= 0).
 *    - Next E lines: u v travelTime (endpoints 0..V-1 and positive time).
 *    - Last two integers: S (start index) and G (goal index).
 *
 * 10. Output Format:
 *     - Open List (with f-values) and Closed List after every iteration.
 *     - Optimal Ambulance Route (node sequence from S to G).
 *     - Total Travel Time in minutes (or an unreachable message if no path).
 *
 * 11. Sample Input:
 *     5
 *     0 0
 *     2 1
 *     1 3
 *     4 2
 *     5 4
 *     6
 *     0 1 3
 *     0 2 4
 *     1 3 4
 *     2 3 3
 *     1 4 9
 *     3 4 3
 *     0
 *     4
 *
 * 12. Sample Output:
 *     --- A* Emergency Ambulance Dispatch ---
 *     Iteration 1:
 *       Open List   : 1(f=7.24) 2(f=8.12)
 *       Closed List : 0
 *     Iteration 2:
 *       Open List   : 2(f=8.12) 3(f=9.24) 4(f=12.00)
 *       Closed List : 0 1
 *     Iteration 3:
 *       Open List   : 3(f=9.24) 4(f=12.00)
 *       Closed List : 0 1 2
 *     Iteration 4:
 *       Open List   : 4(f=10.00)
 *       Closed List : 0 1 2 3
 *     Iteration 5:
 *       Open List   : Empty
 *       Closed List : 0 1 2 3 4
 *
 *     Optimal Ambulance Route: 0 -> 1 -> 3 -> 4
 *     Total Travel Time: 10.00 minutes
 *
 * 13. Sample Execution Explanation:
 *     - Start at node 0: g[0]=0, h[0]=sqrt(25+16)=6.40. Expand 0 -> neighbors
 *       1 (g=3, h=sqrt(9+9)=4.24, f=7.24) and 2 (g=4, h=sqrt(16+1)=4.12,
 *       f=8.12) enter Open.
 *     - Min f in Open is node 1 (7.24). Expand 1 -> updates 3 (g=7, h=2.24,
 *       f=9.24) and 4 (g=12, h=0, f=12.00).
 *     - Min f in Open is node 2 (8.12). Expand 2 -> path 0->2->3 has g=7 (not
 *       better than existing g[3]=7), so parent[3] stays 1.
 *     - Min f in Open is node 3 (9.24). Expand 3 -> relaxes 4 to g=7+3=10.00,
 *       parent[4]=3, f[4]=10.00.
 *     - Min f in Open is node 4 (10.00), which is the goal G. Search stops and
 *       reconstructs 0 -> 1 -> 3 -> 4 with total time 10.00 minutes.
 *
 * 14. Important Variables:
 *     - graph[V][V]: Adjacency matrix holding road travel times (0 = no road).
 *     - x[], y[]   : Coordinates of each intersection.
 *     - g[], h[], f[]: Actual cost, heuristic estimate, and total f = g + h.
 *     - parent[]   : Predecessor intersection for path reconstruction.
 *     - inOpen[]   : Boolean flags indicating membership in Open List.
 *     - inClosed[] : Boolean flags indicating membership in Closed List.
 *
 * 15. Functions:
 *     - printLists(inOpen, inClosed, f, n, iter):
 *         Prints the current Open List (with f-values) and Closed List. Returns void.
 *     - aStarDispatch(graph, x, y, n, start, goal):
 *         Executes the A* search loop, relaxes edges, tracks lists, and
 *         prints the optimal path and total time. Returns void.
 *     - main():
 *         Reads and validates input data, builds the graph, and calls
 *         aStarDispatch(). Returns 0 on completion.
 *
 * 16. Code Working:
 *     The program stores the city network in an n x n vector<vector<double>>
 *     adjacency matrix. Each iteration scans inOpen[0..n-1] linearly to find
 *     the node with the lowest f-value, moves it to inClosed, and checks all
 *     n columns of row u for positive edge weights to relax neighbors. Input
 *     validation guards against out-of-range node indices, negative travel
 *     times, and malformed input streams.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(V) when start == goal (terminates in iteration 1).
 *     - Average Case: O(V^2) because selecting the minimum f-value from the
 *                     boolean array and scanning adjacency matrix rows each
 *                     take O(V) per expanded vertex.
 *     - Worst Case  : O(V^2) when all V vertices are expanded before reaching G
 *                     or concluding G is unreachable.
 *
 * 18. Space Complexity:
 *     - O(V^2) due to the V x V adjacency matrix storing road travel times.
 *       Auxiliary arrays (g, h, f, parent, inOpen, inClosed, path) take O(V).
 *
 * 19. Applications:
 *     - Emergency dispatch systems (ambulances, fire trucks, police routing).
 *     - GPS navigation apps and vehicle routing software.
 *     - Autonomous robot and drone path planning.
 *     - Video game NPC navigation meshes.
 *
 * 20. Limitations:
 *     - Uses an O(V^2) adjacency matrix, unsuitable for huge sparse graphs.
 *     - Optimality requires an admissible heuristic (Euclidean distance must
 *       not exceed actual travel time; if speeds vary drastically or coordinates
 *       are not scaled to minutes, h(n) can overestimate).
 *     - Static edge weights do not model real-time traffic changes.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is the evaluation function in A* Search?
 *     A1: f(n) = g(n) + h(n), where g(n) is the actual cost from start to n
 *         and h(n) is the heuristic estimate from n to the goal.
 *     Q2: What makes a heuristic admissible?
 *     A2: A heuristic h(n) is admissible if it never overestimates the true
 *         minimum cost from node n to the goal (h(n) <= h*(n)).
 *     Q3: What is the difference between Open List and Closed List?
 *     A3: Open List holds discovered nodes awaiting expansion; Closed List
 *         holds nodes that have already been selected and expanded.
 *     Q4: How does A* differ from Dijkstra's Algorithm?
 *     A4: Dijkstra uses f(n) = g(n) (i.e., h(n) = 0), exploring uniformly in
 *         all directions, whereas A* adds h(n) to focus toward the goal.
 *     Q5: How does A* differ from Greedy Best-First Search?
 *     A5: Greedy BFS uses only f(n) = h(n) and ignores g(n), so it is not
 *         guaranteed to find the shortest path; A* includes g(n) for optimality.
 *     Q6: Why is Euclidean distance used here?
 *     A6: Because each intersection has 2D coordinates (x, y), giving a
 *         straight-line lower-bound distance estimate to the accident site.
 *     Q7: What happens if the accident site is disconnected from the start?
 *     A7: The Open List eventually becomes empty without reaching G, and the
 *         program reports that no route was found.
 *     Q8: How is the final route reconstructed?
 *     A8: By following parent[] pointers backward from goal G to start S and
 *         printing them in reverse order.
 *
 * 22. Key Takeaway:
 *     A* Search combines actual path cost g(n) and heuristic estimate h(n) to
 *     find the shortest route efficiently while exploring far fewer nodes than
 *     uninformed search algorithms.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <limits>

using namespace std;

const double INF = numeric_limits<double>::infinity();

void printLists(const vector<bool>& inOpen, const vector<bool>& inClosed,
                const vector<double>& f, int n, int iter) {
    cout << "Iteration " << iter << ":" << endl;
    cout << "  Open List   : ";
    bool anyOpen = false;
    cout << fixed << setprecision(2);
    for (int i = 0; i < n; i++) {
        if (inOpen[i]) {
            cout << i << "(f=" << f[i] << ") ";
            anyOpen = true;
        }
    }
    if (!anyOpen) cout << "Empty";
    cout << endl;

    cout << "  Closed List : ";
    bool anyClosed = false;
    for (int i = 0; i < n; i++) {
        if (inClosed[i]) {
            cout << i << " ";
            anyClosed = true;
        }
    }
    if (!anyClosed) cout << "Empty";
    cout << endl;
}

void aStarDispatch(const vector<vector<double>>& graph, const vector<double>& x,
                   const vector<double>& y, int n, int start, int goal) {
    vector<double> g(n, INF);
    vector<double> h(n, 0.0);
    vector<double> f(n, INF);
    vector<int> parent(n, -1);
    vector<bool> inOpen(n, false);
    vector<bool> inClosed(n, false);

    for (int i = 0; i < n; i++) {
        double dx = x[i] - x[goal];
        double dy = y[i] - y[goal];
        h[i] = sqrt(dx * dx + dy * dy);
    }

    g[start] = 0.0;
    f[start] = h[start];
    inOpen[start] = true;

    int iteration = 0;
    bool found = false;

    while (true) {
        int u = -1;
        double minF = INF;
        for (int i = 0; i < n; i++) {
            if (inOpen[i] && (u == -1 || f[i] < minF)) {
                minF = f[i];
                u = i;
            }
        }

        if (u == -1) {
            break;
        }

        inOpen[u] = false;
        inClosed[u] = true;
        iteration++;

        if (u == goal) {
            printLists(inOpen, inClosed, f, n, iteration);
            found = true;
            break;
        }

        for (int v = 0; v < n; v++) {
            if (graph[u][v] > 0.0 && !inClosed[v]) {
                double tentativeG = g[u] + graph[u][v];
                if (!inOpen[v] || tentativeG < g[v]) {
                    parent[v] = u;
                    g[v] = tentativeG;
                    f[v] = g[v] + h[v];
                    inOpen[v] = true;
                }
            }
        }

        printLists(inOpen, inClosed, f, n, iteration);
    }

    if (!found) {
        cout << "\nNo route found from intersection " << start << " to " << goal << "." << endl;
        return;
    }

    vector<int> path;
    for (int curr = goal; curr != -1; curr = parent[curr]) {
        path.push_back(curr);
    }

    cout << "\nOptimal Ambulance Route: ";
    for (int i = static_cast<int>(path.size()) - 1; i >= 0; i--) {
        cout << path[i];
        if (i > 0) cout << " -> ";
    }
    cout << fixed << setprecision(2);
    cout << "\nTotal Travel Time: " << g[goal] << " minutes" << endl;
}

int main() {
    cout << "Enter number of intersections (V): " << endl;
    int n;
    if (!(cin >> n) || n <= 0) {
        cout << "Invalid input: number of intersections must be a positive integer." << endl;
        return 1;
    }

    vector<double> x(n), y(n);
    cout << "Enter GPS coordinates (x y) for each intersection (0 to " << (n - 1) << "):" << endl;
    for (int i = 0; i < n; i++) {
        if (!(cin >> x[i] >> y[i])) {
            cout << "Invalid GPS coordinates." << endl;
            return 1;
        }
    }

    vector<vector<double>> graph(n, vector<double>(n, 0.0));
    cout << "Enter number of roads (E): " << endl;
    int e;
    if (!(cin >> e) || e < 0) {
        cout << "Invalid input: number of roads must be non-negative." << endl;
        return 1;
    }

    cout << "Enter each road (u v travelTimeInMinutes):" << endl;
    for (int i = 0; i < e; i++) {
        int u, v;
        double w;
        if (!(cin >> u >> v >> w) || u < 0 || u >= n || v < 0 || v >= n || w <= 0.0) {
            cout << "Invalid road entry. Indices must be in [0, " << (n - 1)
                 << "] and travel time must be positive." << endl;
            return 1;
        }
        if (u != v && (graph[u][v] == 0.0 || w < graph[u][v])) {
            graph[u][v] = w;
            graph[v][u] = w;
        }
    }

    cout << "Enter Ambulance start node (S): " << endl;
    int start;
    if (!(cin >> start) || start < 0 || start >= n) {
        cout << "Invalid start node index." << endl;
        return 1;
    }

    cout << "Enter Accident site node (G): " << endl;
    int goal;
    if (!(cin >> goal) || goal < 0 || goal >= n) {
        cout << "Invalid goal node index." << endl;
        return 1;
    }

    cout << "\n--- A* Emergency Ambulance Dispatch ---" << endl;
    aStarDispatch(graph, x, y, n, start, goal);
    return 0;
}
