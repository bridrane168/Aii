/*
 * ============================================================================
 * 1. Program Title:
 *    Smart City Navigation System using A* Search Algorithm
 *
 * 2. Problem Statement:
 *    A smart city navigation system must find the minimum-distance route from
 *    a source location to a destination. Locations are connected by two-way
 *    roads with known distances, and each location has a given straight-line
 *    heuristic estimate h(n) to the destination. Implement A* Search and
 *    display the Open and Closed lists after each iteration.
 *
 * 3. Objective:
 *    To implement A* Search on a named city graph with user-supplied heuristic
 *    values, trace Open/Closed list evolution, and reconstruct the optimal path.
 *
 * 4. Algorithm Explanation:
 *    A* Search evaluates candidate nodes using f(n) = g(n) + h(n), where g(n)
 *    is the exact distance traveled from the source and h(n) is the estimated
 *    straight-line distance remaining to the destination. At each step, it
 *    selects the Open List node with the lowest f(n), moves it to the Closed
 *    List, and relaxes its unclosed neighbors whenever a shorter g-cost path
 *    is discovered.
 *
 * 5. AI Concepts:
 *    - Informed Heuristic Search: Uses domain-specific distance estimates h(n)
 *      to prioritize promising intersections.
 *    - Admissible Heuristic: When h(n) never exceeds true remaining road
 *      distance, A* guarantees the shortest possible route.
 *    - Best-First Expansion: Always expands the lowest total estimated cost
 *      node first.
 *
 * 6. Searching Technique:
 *    Informed Best-First Search (A* Search). It is appropriate because both
 *    actual road edge weights and destination-directed heuristic estimates are
 *    available, allowing optimal pathfinding with fewer expansions than
 *    uninformed Dijkstra or BFS.
 *
 * 7. Step-by-Step Working:
 *    1. Read number of locations V, their names, and heuristic values h[0..V-1].
 *    2. Read number of roads E and build the undirected adjacency matrix.
 *    3. Read source index and destination index.
 *    4. Initialize g[i] = INF, f[i] = INF, parent[i] = -1; set g[start] = 0,
 *       f[start] = h[start], and insert start into the Open List.
 *    5. Loop while Open List is non-empty:
 *       a. Select node u in Open List with smallest f[u].
 *       b. Move u to Closed List and increment iteration counter.
 *       c. If u == goal, print lists and break.
 *       d. For each unclosed neighbor v, compute newG = g[u] + graph[u][v].
 *          If v is not in Open List or newG < g[v], update parent[v], g[v],
 *          f[v] = newG + h[v], and add v to Open List.
 *       e. Print Open and Closed lists.
 *    6. Reconstruct and print the optimal route and total distance.
 *
 * 8. Mathematical Formulas:
 *    - Evaluation Function : f(n) = g(n) + h(n)
 *        * g(n): Actual shortest path distance from source to node n.
 *        * h(n): Straight-line heuristic distance from node n to destination.
 *        * f(n): Estimated total distance from source to destination via n.
 *    - Edge Relaxation     : newG = g[u] + graph[u][v]
 *
 * 9. Input Format:
 *    - V: Positive integer number of city locations.
 *    - V single-word location names.
 *    - V non-negative integers: heuristic h[i] for each location.
 *    - E: Non-negative integer number of roads.
 *    - E lines of (u v distance) with indices in [0, V-1] and distance > 0.
 *    - start and goal indices in [0, V-1].
 *
 * 10. Output Format:
 *     - Open List (name and f-value) and Closed List after each iteration.
 *     - Optimal Smart City Route using location names.
 *     - Total Distance (or unreachable notice).
 *
 * 11. Sample Input:
 *     5
 *     Home Mall Station Park Airport
 *     10 7 4 3 0
 *     6
 *     0 1 3
 *     0 2 6
 *     1 3 4
 *     2 3 2
 *     2 4 5
 *     3 4 3
 *     0
 *     4
 *
 * 12. Sample Output:
 *     --- Smart City Navigation (A* Search) ---
 *     Iteration 1:
 *       Open List   : Mall(f=10) Station(f=10)
 *       Closed List : Home
 *     Iteration 2:
 *       Open List   : Station(f=10) Park(f=10)
 *       Closed List : Home Mall
 *     Iteration 3:
 *       Open List   : Park(f=10) Airport(f=11)
 *       Closed List : Home Mall Station
 *     Iteration 4:
 *       Open List   : Airport(f=10)
 *       Closed List : Home Mall Station Park
 *     Iteration 5:
 *       Open List   : Empty
 *       Closed List : Home Mall Station Park Airport
 *
 *     Optimal Smart City Route: Home -> Mall -> Park -> Airport
 *     Total Distance: 10
 *
 * 13. Sample Execution Explanation:
 *     - Home expands to Mall (g=3, h=7, f=10) and Station (g=6, h=4, f=10).
 *     - Mall (first with f=10) expands to Park (g=7, h=3, f=10).
 *     - Station (f=10) expands to Airport (g=11, h=0, f=11); Park already has
 *       g=7 < 6+2=8 so Park stays via Mall.
 *     - Park (f=10) relaxes Airport to g=7+3=10 (f=10, parent=Park).
 *     - Airport (f=10) is popped as goal -> route Home -> Mall -> Park ->
 *       Airport with total distance 10.
 *
 * 14. Important Variables:
 *     - graph[V][V]: Adjacency matrix of road distances.
 *     - h[]        : Heuristic estimates from each location to destination.
 *     - g[], f[]   : Actual path cost and total A* evaluation score.
 *     - names[]    : Human-readable location names.
 *     - parent[]   : Predecessor index for path reconstruction.
 *     - inOpen[], inClosed[]: Open and Closed list state flags.
 *
 * 15. Functions:
 *     - printOpenClosed(inOpen, inClosed, f, names, n, iter):
 *         Displays Open List with f-values and Closed List for iteration iter.
 *     - runAStar(graph, h, names, n, start, goal):
 *         Executes A* Search and prints lists, optimal route, and distance.
 *     - main():
 *         Reads and validates inputs, builds the graph, and invokes runAStar().
 *
 * 16. Code Working:
 *     An n x n adjacency matrix stores positive bidirectional road weights.
 *     runAStar() initializes start in Open, repeatedly picks the minimum f-value
 *     Open node via linear scan, relaxes unclosed neighbors when newG < g[v],
 *     and traces parent[] backward from goal to reconstruct the route.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(V) when start == goal (1 iteration scanning O(V)).
 *     - Average Case: O(V^2) due to linear Open-list min scan and matrix row
 *                     scan per expanded node.
 *     - Worst Case  : O(V^2) when all V nodes are expanded.
 *
 * 18. Space Complexity:
 *     - O(V^2) for the adjacency matrix plus O(V) for g, h, f, parent, inOpen,
 *       inClosed, and path vectors.
 *
 * 19. Applications:
 *     - Urban smart city navigation and turn-by-turn GPS routing.
 *     - Ride-sharing and parcel courier route optimization.
 *     - Autonomous vehicle path planning.
 *
 * 20. Limitations:
 *     - If user-supplied h(n) overestimates true remaining cost, A* may return
 *       a suboptimal route.
 *     - Adjacency matrix uses O(V^2) memory even for sparse road networks.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What does f(n) = g(n) + h(n) mean in this program?
 *     A1: g(n) is the road distance from source to n, h(n) is the estimated
 *         straight-line distance from n to destination, and f(n) is their sum.
 *     Q2: Why is Airport placed in Open with f=11 first and later updated to f=10?
 *     A2: Station reaches Airport at distance 11, then Park finds a shorter
 *         path of distance 10, so A* updates parent[Airport] and f[Airport].
 *     Q3: When does A* guarantee optimality?
 *     A3: Whenever the heuristic h(n) is admissible (never overestimates) and
 *         all edge weights are non-negative.
 *     Q4: What is the role of the Closed List?
 *     A4: It stores already expanded nodes so they are not re-expanded.
 *     Q5: Why did Home -> Mall -> Park -> Airport beat Home -> Station -> Airport?
 *     A5: Total road distance via Mall and Park is 3+4+3 = 10, whereas via
 *         Station directly it is 6+5 = 11.
 *     Q6: What happens if h(n) = 0 for all nodes?
 *     A6: A* reduces to Dijkstra's shortest-path algorithm.
 *     Q7: How does the program handle disconnected destinations?
 *     A7: The Open List empties without selecting goal, and a message reports
 *         that no route exists.
 *     Q8: Can we optimize minimum-f lookup for large graphs?
 *     A8: Yes, using a min-heap (priority_queue) with an adjacency list reduces
 *         time complexity to O((V + E) log V).
 *
 * 22. Key Takeaway:
 *     A* Search uses both actual traveled distance and heuristic guidance to
 *     update suboptimal paths dynamically and guarantee the shortest city route.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>
#include <limits>

using namespace std;

const int INF = numeric_limits<int>::max();

void printOpenClosed(const vector<bool>& inOpen, const vector<bool>& inClosed,
                     const vector<int>& f, const vector<string>& names,
                     int n, int iter) {
    cout << "Iteration " << iter << ":" << endl;
    cout << "  Open List   : ";
    bool emptyOpen = true;
    for (int i = 0; i < n; i++) {
        if (inOpen[i]) {
            cout << names[i] << "(f=" << f[i] << ") ";
            emptyOpen = false;
        }
    }
    if (emptyOpen) cout << "Empty";
    cout << endl;

    cout << "  Closed List : ";
    bool emptyClosed = true;
    for (int i = 0; i < n; i++) {
        if (inClosed[i]) {
            cout << names[i] << " ";
            emptyClosed = false;
        }
    }
    if (emptyClosed) cout << "Empty";
    cout << endl;
}

void runAStar(const vector<vector<int>>& graph, const vector<int>& h,
              const vector<string>& names, int n, int start, int goal) {
    vector<int> g(n, INF);
    vector<int> f(n, INF);
    vector<int> parent(n, -1);
    vector<bool> inOpen(n, false);
    vector<bool> inClosed(n, false);

    g[start] = 0;
    f[start] = h[start];
    inOpen[start] = true;

    int iter = 0;
    bool reached = false;

    while (true) {
        int u = -1;
        int minF = INF;
        for (int i = 0; i < n; i++) {
            if (inOpen[i] && (u == -1 || f[i] < minF)) {
                minF = f[i];
                u = i;
            }
        }

        if (u == -1) break;

        inOpen[u] = false;
        inClosed[u] = true;
        iter++;

        if (u == goal) {
            printOpenClosed(inOpen, inClosed, f, names, n, iter);
            reached = true;
            break;
        }

        for (int v = 0; v < n; v++) {
            if (graph[u][v] > 0 && !inClosed[v]) {
                int newG = g[u] + graph[u][v];
                if (!inOpen[v] || newG < g[v]) {
                    parent[v] = u;
                    g[v] = newG;
                    f[v] = g[v] + h[v];
                    inOpen[v] = true;
                }
            }
        }

        printOpenClosed(inOpen, inClosed, f, names, n, iter);
    }

    if (!reached) {
        cout << "\nNo route exists from " << names[start] << " to " << names[goal] << "." << endl;
        return;
    }

    vector<int> path;
    for (int curr = goal; curr != -1; curr = parent[curr]) {
        path.push_back(curr);
    }

    cout << "\nOptimal Smart City Route: ";
    for (int i = static_cast<int>(path.size()) - 1; i >= 0; i--) {
        cout << names[path[i]];
        if (i > 0) cout << " -> ";
    }
    cout << "\nTotal Distance: " << g[goal] << endl;
}

int main() {
    cout << "Enter number of city locations: " << endl;
    int n;
    if (!(cin >> n) || n <= 0) {
        cout << "Invalid input: number of locations must be a positive integer." << endl;
        return 1;
    }

    vector<string> names(n);
    cout << "Enter location names (one word each):" << endl;
    for (int i = 0; i < n; i++) {
        if (!(cin >> names[i])) {
            cout << "Invalid location name." << endl;
            return 1;
        }
    }

    vector<int> h(n);
    cout << "Enter straight-line heuristic distance to destination for each location:" << endl;
    for (int i = 0; i < n; i++) {
        if (!(cin >> h[i]) || h[i] < 0) {
            cout << "Invalid heuristic value: must be a non-negative integer." << endl;
            return 1;
        }
    }

    vector<vector<int>> graph(n, vector<int>(n, 0));
    cout << "Enter number of roads: " << endl;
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

    cout << "Enter source location index (0 to " << (n - 1) << "): " << endl;
    int start;
    if (!(cin >> start) || start < 0 || start >= n) {
        cout << "Invalid source location index." << endl;
        return 1;
    }

    cout << "Enter destination location index (0 to " << (n - 1) << "): " << endl;
    int goal;
    if (!(cin >> goal) || goal < 0 || goal >= n) {
        cout << "Invalid destination location index." << endl;
        return 1;
    }

    cout << "\n--- Smart City Navigation (A* Search) ---" << endl;
    runAStar(graph, h, names, n, start, goal);
    return 0;
}
