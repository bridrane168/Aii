/*
 * ============================================================================
 * 1. Program Title:
 *    Hospital Medicine Delivery Robot Navigation using BFS and DFS
 *
 * 2. Problem Statement:
 *    An autonomous delivery robot inside a hospital must transport medicines
 *    from the Pharmacy to a Patient's Room across interconnected hospital
 *    locations (wards, corridors, lifts, reception). Model the hospital as an
 *    undirected graph, run both BFS and DFS, display visited locations and the
 *    final route, and compare how many nodes each algorithm explores.
 *
 * 3. Objective:
 *    To apply BFS and DFS to indoor robot pathfinding and measure the search
 *    effort (number of explored nodes) required by each uninformed strategy.
 *
 * 4. Algorithm Explanation:
 *    - BFS (Breadth-First Search): Uses a FIFO queue to explore locations in
 *      waves of increasing distance (1 hop, 2 hops, ...). It increments
 *      exploredCount each time a node is dequeued and inspected.
 *    - DFS (Depth-First Search): Uses recursion (call stack) to follow a
 *      corridor branch as far as possible before backtracking, counting each
 *      newly visited node until the destination is reached.
 *
 * 5. AI Concepts:
 *    - Autonomous Robot Navigation: Translating physical floor connectivity
 *      into a graph state space for path planning.
 *    - Uninformed Search Comparison: Evaluating node expansion count as a
 *      metric of search efficiency when no heuristic is available.
 *    - Path Reconstruction: Maintaining parent pointers to convert graph
 *      exploration into an actionable sequence of waypoints.
 *
 * 6. Searching Technique:
 *    Uninformed Search (Breadth-First Search and Depth-First Search). It is
 *    appropriate because hospital connectivity is represented as an unweighted
 *    graph without coordinate heuristics or variable corridor costs.
 *
 * 7. Step-by-Step Working:
 *    1. Read the number of hospital locations V and their names.
 *    2. Read E connections and build the undirected adjacency matrix graph[V][V].
 *    3. Read the Pharmacy (start) and Patient Room (goal) indices.
 *    4. Execute runBFS():
 *       a. Enqueue Pharmacy and mark visited.
 *       b. Dequeue nodes one by one, incrementing exploredCount and printing
 *          visited order until Patient Room is dequeued or queue empties.
 *       c. Reconstruct and print the final route and explored node count.
 *    5. Execute runDFS():
 *       a. Recursively visit unvisited neighbors starting from Pharmacy,
 *          incrementing exploredCount on each visit until Patient Room is hit.
 *       b. Reconstruct and print the final route and explored node count.
 *    6. Compare bfsNodes vs. dfsNodes and report which explored fewer nodes.
 *
 * 8. Mathematical Formulas:
 *    No mathematical optimization formula is used. Node exploration efficiency
 *    is compared directly using:
 *      Explored Difference = |bfsNodes - dfsNodes|
 *
 * 9. Input Format:
 *    - n: Integer number of hospital locations (n >= 1).
 *    - n single-word location names.
 *    - e: Integer number of connections (e >= 0).
 *    - e pairs (u v) with 0 <= u, v < n.
 *    - pharmacy: Start location index in [0, n-1].
 *    - patientRoom: Goal location index in [0, n-1].
 *
 * 10. Output Format:
 *     - BFS visited sequence, final route, and nodes explored.
 *     - DFS visited sequence, final route, and nodes explored.
 *     - Summary comparing which algorithm explored fewer nodes.
 *
 * 11. Sample Input:
 *     6
 *     Pharmacy Reception Corridor1 Lift WardA PatientRoom
 *     6
 *     0 1
 *     0 2
 *     1 3
 *     2 4
 *     3 5
 *     4 5
 *     0
 *     5
 *
 * 12. Sample Output:
 *     --- Hospital Delivery Robot Navigation ---
 *     BFS Visited Locations: Pharmacy -> Reception -> Corridor1 -> Lift -> WardA -> PatientRoom
 *     BFS Final Route: Pharmacy -> Reception -> Lift -> PatientRoom
 *     Nodes explored by BFS: 6
 *
 *     DFS Visited Locations: Pharmacy -> Reception -> Lift -> PatientRoom
 *     DFS Final Route: Pharmacy -> Reception -> Lift -> PatientRoom
 *     Nodes explored by DFS: 4
 *
 *     --- Exploration Comparison ---
 *     BFS explored 6 node(s), DFS explored 4 node(s).
 *     DFS explored fewer nodes for this hospital layout.
 *
 * 13. Sample Execution Explanation:
 *     - BFS explores level by level: Pharmacy (1), Reception (2), Corridor1 (3),
 *       Lift (4), WardA (5), and finally PatientRoom (6) -> 6 nodes explored.
 *     - DFS dives along the first branch: Pharmacy (1) -> Reception (2) ->
 *       Lift (3) -> PatientRoom (4), finding the target immediately without
 *       visiting Corridor1 or WardA -> 4 nodes explored.
 *
 * 14. Important Variables:
 *     - graph[n][n] : Adjacency matrix representing bidirectional corridors.
 *     - locations[] : Names of the hospital locations.
 *     - visited[]   : Prevents revisiting nodes in cycles.
 *     - parent[]    : Records predecessor node for route reconstruction.
 *     - exploredCount: Counter of nodes inspected by BFS or DFS.
 *
 * 15. Functions:
 *     - printRoute(parent, locations, start, goal, algoName):
 *         Prints the reconstructed route from start to goal or no-route message.
 *     - runBFS(graph, locations, n, start, goal):
 *         Runs BFS, prints visited nodes and route, returns exploredCount.
 *     - dfsHelper(graph, locations, visited, parent, curr, goal, n, exploredCount):
 *         Recursive DFS function stopping when goal is reached. Returns bool.
 *     - runDFS(graph, locations, n, start, goal):
 *         Runs DFS, prints visited nodes and route, returns exploredCount.
 *     - main():
 *         Reads and validates input, invokes BFS/DFS, and compares counts.
 *
 * 16. Code Working:
 *     An n x n adjacency matrix stores connections. runBFS maintains a manual
 *     FIFO queue array and counts dequeued nodes. runDFS delegates traversal
 *     to recursive dfsHelper, returning early when curr == goal. Both populate
 *     parent[] so printRoute() can reverse-trace the path cleanly.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(V) if pharmacy == patientRoom.
 *     - Average Case: O(V^2) because each explored node scans a row of length V
 *                     in the adjacency matrix.
 *     - Worst Case  : O(V^2) when all V locations are explored.
 *
 * 18. Space Complexity:
 *     - O(V^2) for the adjacency matrix; visited[], parent[], queue[], and the
 *       DFS recursion stack require O(V) auxiliary space.
 *
 * 19. Applications:
 *     - Autonomous hospital logistics and medicine delivery robots.
 *     - Indoor warehouse and hotel service robot pathfinding.
 *     - Graph reachability and traversal benchmarking.
 *
 * 20. Limitations:
 *     - Ignores physical distances, elevator wait times, and corridor traffic.
 *     - DFS may explore fewer nodes when lucky (as in the sample), or many
 *       more nodes if it enters a large dead-end wing first.
 *     - Adjacency matrix consumes O(V^2) memory.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why did DFS explore fewer nodes than BFS in the sample input?
 *     A1: Because the first neighbor chain (0->1->3->5) happened to lead
 *         directly to the Patient Room without exploring parallel branches.
 *     Q2: Does exploring fewer nodes mean DFS always finds a shorter path?
 *     A2: No. DFS only finds a path; BFS guarantees the minimum-edge path.
 *     Q3: What happens if two paths have equal length in BFS?
 *     A3: BFS discovers the path whose intermediate nodes appear earlier in
 *         neighbor index order.
 *     Q4: Why are parent[] entries initialized to -1?
 *     A4: To identify the start node (which has no parent) and detect when
 *         the goal node was never reached (if start != goal).
 *     Q5: How does the robot avoid going around loops like 0-1-3-5-4-2-0?
 *     A5: The visited[] boolean array ensures each node is explored at most once.
 *     Q6: What is the space complexity of DFS recursion in the worst case?
 *     A6: O(V), when the graph forms a single long chain of V locations.
 *     Q7: How can we handle weighted corridor distances in this problem?
 *     A7: Replace BFS/DFS with Dijkstra's algorithm or A* Search.
 *     Q8: What occurs if the Patient Room is in an isolated ward?
 *     A8: Both BFS and DFS exhaust the reachable component and report that no
 *         route is available.
 *
 * 22. Key Takeaway:
 *     DFS can sometimes reach a target faster by exploring fewer nodes along a
 *     lucky branch, while BFS explores breadth-wise to guarantee minimum hops.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>

using namespace std;

void printRoute(const vector<int>& parent, const vector<string>& locations,
                int start, int goal, const string& algoName) {
    if (start != goal && parent[goal] == -1) {
        cout << algoName << " Final Route: No route available." << endl;
        return;
    }

    vector<int> route;
    for (int curr = goal; curr != -1; curr = parent[curr]) {
        route.push_back(curr);
    }

    cout << algoName << " Final Route: ";
    for (int i = static_cast<int>(route.size()) - 1; i >= 0; i--) {
        cout << locations[route[i]];
        if (i > 0) {
            cout << " -> ";
        }
    }
    cout << endl;
}

int runBFS(const vector<vector<int>>& graph, const vector<string>& locations,
           int n, int start, int goal) {
    vector<bool> visited(n, false);
    vector<int> parent(n, -1);
    vector<int> queue(n);
    int front = 0, rear = 0;

    visited[start] = true;
    queue[rear++] = start;

    int exploredCount = 0;
    bool found = false;

    cout << "BFS Visited Locations: ";
    while (front < rear) {
        int u = queue[front++];
        exploredCount++;

        cout << locations[u];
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
    printRoute(parent, locations, start, goal, "BFS");
    cout << "Nodes explored by BFS: " << exploredCount << endl;
    return exploredCount;
}

bool dfsHelper(const vector<vector<int>>& graph, const vector<string>& locations,
               vector<bool>& visited, vector<int>& parent,
               int curr, int goal, int n, int& exploredCount) {
    visited[curr] = true;
    exploredCount++;

    if (exploredCount > 1) {
        cout << " -> ";
    }
    cout << locations[curr];

    if (curr == goal) {
        return true;
    }

    for (int v = 0; v < n; v++) {
        if (graph[curr][v] == 1 && !visited[v]) {
            parent[v] = curr;
            if (dfsHelper(graph, locations, visited, parent, v, goal, n, exploredCount)) {
                return true;
            }
        }
    }
    return false;
}

int runDFS(const vector<vector<int>>& graph, const vector<string>& locations,
           int n, int start, int goal) {
    vector<bool> visited(n, false);
    vector<int> parent(n, -1);
    int exploredCount = 0;

    cout << "DFS Visited Locations: ";
    bool found = dfsHelper(graph, locations, visited, parent, start, goal, n, exploredCount);
    cout << endl;

    if (!found) {
        parent[goal] = -1;
    }
    printRoute(parent, locations, start, goal, "DFS");
    cout << "Nodes explored by DFS: " << exploredCount << endl;
    return exploredCount;
}

int main() {
    cout << "Enter number of hospital locations: " << endl;
    int n;
    if (!(cin >> n) || n <= 0) {
        cout << "Invalid input: number of locations must be a positive integer." << endl;
        return 1;
    }

    vector<string> locations(n);
    cout << "Enter location names (one word each):" << endl;
    for (int i = 0; i < n; i++) {
        if (!(cin >> locations[i])) {
            cout << "Invalid location name input." << endl;
            return 1;
        }
    }

    vector<vector<int>> graph(n, vector<int>(n, 0));
    cout << "Enter number of connections: " << endl;
    int e;
    if (!(cin >> e) || e < 0) {
        cout << "Invalid input: number of connections must be non-negative." << endl;
        return 1;
    }

    cout << "Enter each connection (locIndex1 locIndex2):" << endl;
    for (int i = 0; i < e; i++) {
        int u, v;
        if (!(cin >> u >> v) || u < 0 || u >= n || v < 0 || v >= n) {
            cout << "Invalid connection indices. Must be in [0, " << (n - 1) << "]." << endl;
            return 1;
        }
        if (u != v) {
            graph[u][v] = 1;
            graph[v][u] = 1;
        }
    }

    cout << "Enter Pharmacy index (0 to " << (n - 1) << "): " << endl;
    int pharmacy;
    if (!(cin >> pharmacy) || pharmacy < 0 || pharmacy >= n) {
        cout << "Invalid Pharmacy index." << endl;
        return 1;
    }

    cout << "Enter Patient Room index (0 to " << (n - 1) << "): " << endl;
    int patientRoom;
    if (!(cin >> patientRoom) || patientRoom < 0 || patientRoom >= n) {
        cout << "Invalid Patient Room index." << endl;
        return 1;
    }

    cout << "\n--- Hospital Delivery Robot Navigation ---" << endl;
    int bfsNodes = runBFS(graph, locations, n, pharmacy, patientRoom);
    cout << endl;
    int dfsNodes = runDFS(graph, locations, n, pharmacy, patientRoom);

    cout << "\n--- Exploration Comparison ---" << endl;
    cout << "BFS explored " << bfsNodes << " node(s), DFS explored " << dfsNodes << " node(s)." << endl;
    if (bfsNodes < dfsNodes) {
        cout << "BFS explored fewer nodes for this hospital layout." << endl;
    } else if (dfsNodes < bfsNodes) {
        cout << "DFS explored fewer nodes for this hospital layout." << endl;
    } else {
        cout << "Both BFS and DFS explored the same number of nodes." << endl;
    }

    return 0;
}
