/*
 * ============================================================================
 * 1. Program Title:
 *    Tourist Route Recommendation System using A* Search Algorithm
 *
 * 2. Problem Statement:
 *    A tourist starting at a hotel wants to travel to a major city attraction
 *    along the shortest road route. The city consists of tourist spots
 *    connected by two-way roads with known distances, plus heuristic distance
 *    estimates h(n) to the destination. Implement A* Search and show Open and
 *    Closed lists after every iteration.
 *
 * 3. Objective:
 *    To recommend the optimal shortest-distance tourist route using informed
 *    A* Search and illustrate how Open and Closed lists evolve per step.
 *
 * 4. Algorithm Explanation:
 *    A* Search balances known path distance g(n) from the hotel and estimated
 *    remaining distance h(n) to the destination via f(n) = g(n) + h(n). At
 *    each iteration, the node in the Open List with minimum f(n) is expanded,
 *    moved to the Closed List, and its neighbors are relaxed if a shorter path
 *    is discovered.
 *
 * 5. AI Concepts:
 *    - Informed Heuristic Search: Uses straight-line distance estimates to
 *      guide route selection.
 *    - Optimality with Admissible Heuristics: Guarantees shortest tourist path
 *      when h(n) never overestimates remaining road distance.
 *    - Dynamic Path Updating: Relaxes f-values when better intermediate routes
 *      are discovered.
 *
 * 6. Searching Technique:
 *    Informed Best-First Search (A* Search). It is appropriate for weighted
 *    tourist maps with destination heuristics because it guarantees the
 *    minimum-distance itinerary while pruning irrelevant detours.
 *
 * 7. Step-by-Step Working:
 *    1. Read number of tourist locations V, their names, and h[0..V-1].
 *    2. Read E connecting roads and populate undirected matrix graph[V][V].
 *    3. Read hotel (start) and destination (goal) indices.
 *    4. Set g[hotel] = 0, f[hotel] = h[hotel], and put hotel in Open List.
 *    5. While Open List is not empty:
 *       a. Pick node u in Open List with smallest f[u].
 *       b. Move u to Closed List and increment iteration counter.
 *       c. If u == destination, print lists and stop.
 *       d. For each unclosed neighbor v, compute newG = g[u] + graph[u][v].
 *          Update parent[v], g[v], f[v], and Open List if improved.
 *       e. Print Open and Closed lists.
 *    6. Reconstruct and display the recommended route and total distance.
 *
 * 8. Mathematical Formulas:
 *    - Evaluation Function : f(n) = g(n) + h(n)
 *        * g(n): Actual road distance from hotel to location n.
 *        * h(n): Heuristic distance estimate from location n to destination.
 *        * f(n): Estimated total trip distance via location n.
 *    - Relaxation          : newG = g[u] + graph[u][v]
 *
 * 9. Input Format:
 *    - n: Positive integer number of tourist locations.
 *    - n single-word location names.
 *    - n non-negative integers: heuristic h[i] to destination.
 *    - e: Non-negative integer number of connecting roads.
 *    - e lines of (u v distance) with indices in [0, n-1] and distance > 0.
 *    - hotel and destination indices in [0, n-1].
 *
 * 10. Output Format:
 *     - Open List (with f-values) and Closed List per iteration.
 *     - Recommended Tourist Route (A*) and Total Route Distance.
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
 *     --- Tourist Route Recommendation (A* Search) ---
 *     Iteration 1:
 *       Open List   : Museum(f=12) Fort(f=12)
 *       Closed List : Hotel
 *     Iteration 2:
 *       Open List   : Fort(f=12) LakeView(f=13)
 *       Closed List : Hotel Museum
 *     Iteration 3:
 *       Open List   : LakeView(f=13) Palace(f=13)
 *       Closed List : Hotel Museum Fort
 *     Iteration 4:
 *       Open List   : Palace(f=12)
 *       Closed List : Hotel Museum Fort LakeView
 *     Iteration 5:
 *       Open List   : Empty
 *       Closed List : Hotel Museum Fort LakeView Palace
 *
 *     Recommended Tourist Route (A*): Hotel -> Museum -> LakeView -> Palace
 *     Total Route Distance: 12
 *
 * 13. Sample Execution Explanation:
 *     - Hotel expands to Museum (g=4, h=8, f=12) and Fort (g=7, h=5, f=12).
 *     - Museum (f=12) expands to LakeView (g=9, h=4, f=13).
 *     - Fort (f=12) reaches Palace at g=13 (f=13); LakeView already has g=9
 *       (equal to 7+2=9), keeping parent Museum.
 *     - LakeView (f=13) relaxes Palace to g=9+3=12 (f=12, parent=LakeView).
 *     - Palace (f=12) is expanded as goal -> Hotel -> Museum -> LakeView ->
 *       Palace (distance 12).
 *
 * 14. Important Variables:
 *     - graph[n][n]: Adjacency matrix of tourist road distances.
 *     - h[]        : Heuristic estimates to destination.
 *     - g[], f[]   : Path cost from hotel and total estimated cost.
 *     - places[]   : Names of tourist attractions.
 *     - parent[]   : Predecessor location for route reconstruction.
 *
 * 15. Functions:
 *     - printLists(inOpen, inClosed, f, places, n, iter):
 *         Displays Open and Closed lists for the current iteration.
 *     - recommendRouteAStar(graph, h, places, n, hotel, destination):
 *         Runs A* Search and prints the optimal tourist itinerary.
 *     - main():
 *         Reads and validates input, constructs the map graph, runs A*.
 *
 * 16. Code Working:
 *     Uses an n x n matrix and boolean Open/Closed arrays. Each step picks the
 *     lowest f-value node in Open, marks it Closed, updates neighbors if a
 *     smaller g-value is found, and reconstructs the route from destination
 *     back to hotel using parent[].
 *
 * 17. Time Complexity:
 *     - Best Case   : O(V) if hotel == destination.
 *     - Average Case: O(V^2) due to array-based min-f scan and matrix scan.
 *     - Worst Case  : O(V^2) when all V locations are expanded.
 *
 * 18. Space Complexity:
 *     - O(V^2) for the adjacency matrix plus O(V) for A* tracking arrays.
 *
 * 19. Applications:
 *     - Travel itinerary and sightseeing route planners.
 *     - City transit and pedestrian navigation systems.
 *     - Shortest path optimization in weighted map networks.
 *
 * 20. Limitations:
 *     - Optimality depends on h(n) being admissible; non-admissible guesses
 *       can lead to non-optimal routes.
 *     - Uses O(V^2) memory for the adjacency matrix.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is the difference between this A* program and Greedy BFS (P08)?
 *     A1: A* minimizes f(n) = g(n) + h(n), guaranteeing the shortest route
 *         (distance 12), whereas Greedy BFS uses only h(n) and may take a
 *         longer route (distance 13 via Fort -> Palace).
 *     Q2: Why is LakeView updated or kept with parent Museum?
 *     A2: Via Museum, g(LakeView) = 4+5 = 9; via Fort, g = 7+2 = 9 (not
 *         strictly smaller), so Museum remains its parent.
 *     Q3: What is an admissible heuristic in tourist routing?
 *     A3: Straight-line distance that never exceeds actual road travel distance.
 *     Q4: What happens if two nodes in Open have the same minimum f-value?
 *     A4: The linear scan breaks ties by choosing the lower vertex index.
 *     Q5: Why do we skip nodes already in the Closed List?
 *     A5: Under a consistent heuristic, a closed node already has its optimal
 *         g-value and does not need re-expansion.
 *     Q6: What does parent[] store?
 *     A6: For each node v, parent[v] stores the previous node on the best
 *         known path from the hotel.
 *     Q7: How does the program handle disconnected attractions?
 *     A7: When Open becomes empty without reaching destination, it reports
 *         that no route was found.
 *     Q8: What is the time complexity if we switch to a binary heap + adj list?
 *     A8: O((V + E) log V).
 *
 * 22. Key Takeaway:
 *     A* Search finds the shortest tourist route by combining actual distance
 *     traveled g(n) with heuristic distance h(n) to avoid greedy traps.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>
#include <limits>

using namespace std;

const int INF = numeric_limits<int>::max();

void printLists(const vector<bool>& inOpen, const vector<bool>& inClosed,
                const vector<int>& f, const vector<string>& places,
                int n, int iter) {
    cout << "Iteration " << iter << ":" << endl;
    cout << "  Open List   : ";
    bool anyOpen = false;
    for (int i = 0; i < n; i++) {
        if (inOpen[i]) {
            cout << places[i] << "(f=" << f[i] << ") ";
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

void recommendRouteAStar(const vector<vector<int>>& graph, const vector<int>& h,
                         const vector<string>& places, int n, int hotel, int destination) {
    vector<int> g(n, INF);
    vector<int> f(n, INF);
    vector<int> parent(n, -1);
    vector<bool> inOpen(n, false);
    vector<bool> inClosed(n, false);

    g[hotel] = 0;
    f[hotel] = h[hotel];
    inOpen[hotel] = true;

    int iter = 0;
    bool found = false;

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

        if (u == destination) {
            printLists(inOpen, inClosed, f, places, n, iter);
            found = true;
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

        printLists(inOpen, inClosed, f, places, n, iter);
    }

    if (!found) {
        cout << "\nNo route found from " << places[hotel] << " to " << places[destination] << "." << endl;
        return;
    }

    vector<int> path;
    for (int curr = destination; curr != -1; curr = parent[curr]) {
        path.push_back(curr);
    }

    cout << "\nRecommended Tourist Route (A*): ";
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

    cout << "\n--- Tourist Route Recommendation (A* Search) ---" << endl;
    recommendRouteAStar(graph, h, places, n, hotel, destination);
    return 0;
}
