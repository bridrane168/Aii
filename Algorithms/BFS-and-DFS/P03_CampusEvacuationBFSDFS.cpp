/*
 * ============================================================================
 * 1. Program Title:
 *    University Campus Evacuation Route Finder using BFS and DFS
 *
 * 2. Problem Statement:
 *    A university campus consists of multiple buildings connected by corridors
 *    modeled as an unweighted undirected graph. During a fire emergency,
 *    students must evacuate from a source building to a safe assembly point.
 *    Implement both Breadth-First Search (BFS) and Depth-First Search (DFS)
 *    to find evacuation routes, display traversal orders, compare edge counts,
 *    and identify which algorithm guarantees the shortest route.
 *
 * 3. Objective:
 *    To compare uninformed graph traversal algorithms (BFS vs. DFS) in an
 *    evacuation routing scenario and verify that BFS always finds the path
 *    with the fewest corridor hops in an unweighted graph.
 *
 * 4. Algorithm Explanation:
 *    - Breadth-First Search (BFS): Explores the graph level by level starting
 *      from the source vertex using a FIFO queue. All nodes at distance k are
 *      visited before any node at distance k + 1, guaranteeing the shortest
 *      path in terms of edge count.
 *    - Depth-First Search (DFS): Explores as deeply as possible along one
 *      corridor branch before backtracking, implemented recursively using the
 *      call stack. It finds a valid path quickly in deep branches, though not
 *      necessarily the shortest one.
 *
 * 5. AI Concepts:
 *    - Uninformed (Blind) Search: Neither BFS nor DFS uses heuristic estimates
 *      about where the assembly point lies; both rely solely on graph edges.
 *    - State-Space Exploration: Campus buildings are states and corridors are
 *      unit-cost actions.
 *    - Completeness & Optimality: Both are complete on finite graphs with cycle
 *      checking (`visited[]`), while only BFS is optimal for unweighted steps.
 *
 * 6. Searching Technique:
 *    Uninformed Search (Breadth-First Search and Depth-First Search). They are
 *    appropriate because the campus corridor network is unweighted (every
 *    corridor counts as 1 edge) and no geometric heuristic coordinates are
 *    provided.
 *
 * 7. Step-by-Step Working:
 *    1. Read the number of buildings V and their names.
 *    2. Read the number of corridors E and construct an undirected V x V
 *       adjacency matrix.
 *    3. Read the source building index and safe assembly point index.
 *    4. Run BFS:
 *       a. Mark start visited and enqueue it into an array-based queue.
 *       b. Dequeue u, print name, and stop if u == goal.
 *       c. Enqueue each unvisited neighbor v, marking visited[v] and parent[v].
 *       d. Reconstruct the BFS path and return its edge count.
 *    5. Run DFS:
 *       a. Mark current building visited and print name.
 *       b. If current == goal, return true.
 *       c. Recursively visit each unvisited neighbor v and record parent[v].
 *       d. Reconstruct the DFS path and return its edge count.
 *    6. Compare BFS and DFS edge counts and report the shorter route.
 *
 * 8. Mathematical Formulas:
 *    No complex mathematical formulas are used; path length is measured simply
 *    as the number of edges:
 *      Path Length (Edges) = Number of Vertices in Path - 1
 *
 * 9. Input Format:
 *    - V: Integer number of buildings (V >= 1).
 *    - V single-word building names.
 *    - E: Integer number of corridors (E >= 0).
 *    - E pairs of integers (u v), each in [0, V-1].
 *    - start: Source building index in [0, V-1].
 *    - goal : Safe assembly point index in [0, V-1].
 *
 * 10. Output Format:
 *     - BFS traversal sequence, BFS evacuation path, and edge count.
 *     - DFS traversal sequence, DFS evacuation path, and edge count.
 *     - Comparison showing which path has fewer edges and noting BFS optimality.
 *
 * 11. Sample Input:
 *     6
 *     MainBlock Library LabBlock Hostel Canteen AssemblyPoint
 *     7
 *     0 1
 *     0 2
 *     1 3
 *     2 3
 *     2 4
 *     3 5
 *     4 5
 *     0
 *     5
 *
 * 12. Sample Output:
 *     --- Evacuation Route Results ---
 *     BFS Traversal Sequence: MainBlock -> Library -> LabBlock -> Hostel -> Canteen -> AssemblyPoint
 *     BFS Evacuation Path: MainBlock -> Library -> Hostel -> AssemblyPoint (Edges: 3)
 *     DFS Traversal Sequence: MainBlock -> Library -> Hostel -> LabBlock -> Canteen -> AssemblyPoint
 *     DFS Evacuation Path: MainBlock -> Library -> Hostel -> LabBlock -> Canteen -> AssemblyPoint (Edges: 5)
 *
 *     --- Comparison ---
 *     BFS path edges: 3 | DFS path edges: 5
 *     BFS found a shorter evacuation path than DFS.
 *     Note: BFS always guarantees the shortest path in terms of number of edges in an unweighted graph.
 *
 * 13. Sample Execution Explanation:
 *     - BFS visits level 0 (MainBlock), level 1 (Library, LabBlock), level 2
 *       (Hostel, Canteen), and reaches AssemblyPoint at level 3 via
 *       MainBlock -> Library -> Hostel -> AssemblyPoint (3 edges).
 *     - DFS follows lowest-index unvisited neighbors: 0 -> 1 -> 3 -> 2 -> 4 -> 5,
 *       taking 5 edges instead of the shortest 3-edge route.
 *
 * 14. Important Variables:
 *     - graph[V][V]: Adjacency matrix (1 if corridor exists, 0 otherwise).
 *     - names[]    : Names of the V campus buildings.
 *     - visited[]  : Tracks visited buildings to prevent infinite cycles.
 *     - parent[]   : Stores predecessor building for path reconstruction.
 *     - queue[]    : Array-based FIFO queue used by BFS.
 *
 * 15. Functions:
 *     - printPath(parent, names, start, goal, label):
 *         Reconstructs and prints the route using parent[]; returns edge count
 *         or -1 if unreachable.
 *     - runBFS(graph, names, n, start, goal):
 *         Performs BFS traversal, prints sequence and path, returns edge count.
 *     - dfsHelper(graph, names, visited, parent, current, goal, n, isFirst):
 *         Recursive DFS helper that stops once goal is reached. Returns bool.
 *     - runDFS(graph, names, n, start, goal):
 *         Initializes DFS state, invokes dfsHelper(), prints path, returns edges.
 *     - main():
 *         Reads and validates input, calls BFS and DFS, and compares results.
 *
 * 16. Code Working:
 *     The campus graph is stored in an n x n adjacency matrix. runBFS uses an
 *     integer array queue with front and rear pointers to expand neighbors in
 *     increasing index order. runDFS uses recursion via dfsHelper, returning
 *     true early upon hitting the goal. Both populate parent[] so printPath()
 *     can trace backward from goal to start.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(V) when start == goal.
 *     - Average Case: O(V^2) because scanning all V columns for each visited
 *                     vertex in an adjacency matrix takes O(V^2) time.
 *     - Worst Case  : O(V^2) when all V buildings are explored (or goal is
 *                     unreachable). With an adjacency list, this would be O(V+E).
 *
 * 18. Space Complexity:
 *     - O(V^2) for the V x V adjacency matrix. Auxiliary arrays (visited,
 *       parent, queue, and DFS recursion call stack) use O(V) space.
 *
 * 19. Applications:
 *     - Emergency evacuation routing in buildings and campuses.
 *     - Finding shortest hop count in computer/social networks (BFS).
 *     - Maze solving, cycle detection, and topological sorting (DFS).
 *
 * 20. Limitations:
 *     - Does not account for varying corridor lengths or congestion (weights).
 *     - Adjacency matrix uses O(V^2) memory even for sparse building layouts.
 *     - DFS can return a long, winding evacuation route if deep wrong branches
 *       are explored first.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Which algorithm guarantees the shortest evacuation path here?
 *     A1: BFS guarantees the shortest path in terms of edge count because it
 *         explores vertices in non-decreasing distance from the start.
 *     Q2: What data structure does BFS use?
 *     A2: A First-In, First-Out (FIFO) queue.
 *     Q3: What data structure does DFS use?
 *     A3: A Last-In, First-Out (LIFO) stack, here implicitly via recursion.
 *     Q4: Why do we need a visited[] array?
 *     A4: To mark already-discovered nodes and avoid revisiting cycles infinitely.
 *     Q5: When can DFS return a longer path than BFS?
 *     A5: Whenever a deeper indirect path happens to be explored before a
 *         shorter branch due to neighbor ordering.
 *     Q6: Why is the time complexity O(V^2) instead of O(V + E)?
 *     A6: Because the program uses an adjacency matrix, so checking neighbors of
 *         a node requires scanning an entire row of length V.
 *     Q7: How does the program handle disconnected buildings?
 *     A7: If goal is never reached, parent[goal] remains -1 and printPath()
 *         reports that no evacuation route exists.
 *     Q8: Can BFS find the shortest path if corridors have different lengths?
 *     A8: No, weighted graphs require Dijkstra's or A* algorithm.
 *
 * 22. Key Takeaway:
 *     In unweighted graphs, BFS explores level by level to guarantee the
 *     minimum-edge evacuation path, whereas DFS dives deep first and may find
 *     a non-optimal route.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>

using namespace std;

int printPath(const vector<int>& parent, const vector<string>& names,
              int start, int goal, const string& label) {
    if (start != goal && parent[goal] == -1) {
        cout << label << " Evacuation Path: No path found." << endl;
        return -1;
    }

    vector<int> path;
    for (int current = goal; current != -1; current = parent[current]) {
        path.push_back(current);
    }

    cout << label << " Evacuation Path: ";
    for (int i = static_cast<int>(path.size()) - 1; i >= 0; i--) {
        cout << names[path[i]];
        if (i > 0) {
            cout << " -> ";
        }
    }
    int edges = static_cast<int>(path.size()) - 1;
    cout << " (Edges: " << edges << ")" << endl;
    return edges;
}

int runBFS(const vector<vector<int>>& graph, const vector<string>& names,
           int n, int start, int goal) {
    vector<bool> visited(n, false);
    vector<int> parent(n, -1);
    vector<int> queue(n);
    int front = 0, rear = 0;

    visited[start] = true;
    queue[rear++] = start;

    cout << "BFS Traversal Sequence: ";
    bool found = false;

    while (front < rear) {
        int u = queue[front++];
        cout << names[u];
        if (u == goal) {
            found = true;
            break;
        }
        cout << " -> ";

        for (int v = 0; v < n; v++) {
            if (graph[u][v] == 1 && !visited[v]) {
                visited[v] = true;
                parent[v] = u;
                queue[rear++] = v;
            }
        }
    }
    cout << endl;

    if (!found) {
        parent[goal] = -1;
    }
    return printPath(parent, names, start, goal, "BFS");
}

bool dfsHelper(const vector<vector<int>>& graph, const vector<string>& names,
               vector<bool>& visited, vector<int>& parent,
               int current, int goal, int n, bool& isFirst) {
    visited[current] = true;

    if (!isFirst) {
        cout << " -> ";
    }
    cout << names[current];
    isFirst = false;

    if (current == goal) {
        return true;
    }

    for (int v = 0; v < n; v++) {
        if (graph[current][v] == 1 && !visited[v]) {
            parent[v] = current;
            if (dfsHelper(graph, names, visited, parent, v, goal, n, isFirst)) {
                return true;
            }
        }
    }
    return false;
}

int runDFS(const vector<vector<int>>& graph, const vector<string>& names,
           int n, int start, int goal) {
    vector<bool> visited(n, false);
    vector<int> parent(n, -1);
    bool isFirst = true;

    cout << "DFS Traversal Sequence: ";
    bool found = dfsHelper(graph, names, visited, parent, start, goal, n, isFirst);
    cout << endl;

    if (!found) {
        parent[goal] = -1;
    }
    return printPath(parent, names, start, goal, "DFS");
}

int main() {
    cout << "Enter number of buildings: " << endl;
    int n;
    if (!(cin >> n) || n <= 0) {
        cout << "Invalid input: number of buildings must be a positive integer." << endl;
        return 1;
    }

    vector<string> names(n);
    cout << "Enter building names (one word each):" << endl;
    for (int i = 0; i < n; i++) {
        if (!(cin >> names[i])) {
            cout << "Invalid building name input." << endl;
            return 1;
        }
    }

    vector<vector<int>> graph(n, vector<int>(n, 0));
    cout << "Enter number of corridors (edges): " << endl;
    int e;
    if (!(cin >> e) || e < 0) {
        cout << "Invalid input: number of corridors must be non-negative." << endl;
        return 1;
    }

    cout << "Enter each corridor as (buildingIndex1 buildingIndex2):" << endl;
    for (int i = 0; i < e; i++) {
        int u, v;
        if (!(cin >> u >> v) || u < 0 || u >= n || v < 0 || v >= n) {
            cout << "Invalid corridor indices. Must be in [0, " << (n - 1) << "]." << endl;
            return 1;
        }
        if (u != v) {
            graph[u][v] = 1;
            graph[v][u] = 1;
        }
    }

    cout << "Enter source building index (0 to " << (n - 1) << "): " << endl;
    int start;
    if (!(cin >> start) || start < 0 || start >= n) {
        cout << "Invalid source building index." << endl;
        return 1;
    }

    cout << "Enter safe assembly point index (0 to " << (n - 1) << "): " << endl;
    int goal;
    if (!(cin >> goal) || goal < 0 || goal >= n) {
        cout << "Invalid assembly point index." << endl;
        return 1;
    }

    cout << "\n--- Evacuation Route Results ---" << endl;
    int bfsEdges = runBFS(graph, names, n, start, goal);
    int dfsEdges = runDFS(graph, names, n, start, goal);

    cout << "\n--- Comparison ---" << endl;
    if (bfsEdges == -1) {
        cout << "No evacuation route exists between " << names[start] << " and " << names[goal] << "." << endl;
    } else {
        cout << "BFS path edges: " << bfsEdges << " | DFS path edges: " << dfsEdges << endl;
        if (bfsEdges < dfsEdges) {
            cout << "BFS found a shorter evacuation path than DFS." << endl;
        } else if (bfsEdges == dfsEdges) {
            cout << "Both BFS and DFS found paths of equal edge length (" << bfsEdges << ")." << endl;
        }
        cout << "Note: BFS always guarantees the shortest path in terms of number of edges in an unweighted graph." << endl;
    }

    return 0;
}
