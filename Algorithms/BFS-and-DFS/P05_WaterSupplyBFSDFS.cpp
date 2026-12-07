/*
 * ============================================================================
 * 1. Program Title:
 *    Municipal Water Supply Network Connectivity Analysis using DFS and BFS
 *
 * 2. Problem Statement:
 *    A municipal water supply network consists of interconnected junctions and
 *    pipelines. Determine whether water from the main reservoir can reach a
 *    target residential junction, display the flow path and visited junctions,
 *    and identify all unreachable junctions in the network.
 *
 * 3. Objective:
 *    To use complete graph component traversal via DFS and BFS to check network
 *    reachability, trace paths, and detect isolated/disconnected junctions.
 *
 * 4. Algorithm Explanation:
 *    Unlike goal-stopping searches, this program runs full connected-component
 *    traversal from the reservoir:
 *    - DFS traverses the entire reachable component recursively from the
 *      reservoir, recording parent[] pointers to report a path to target.
 *    - BFS traverses the entire reachable component level by level using a
 *      queue, reporting the minimum-hop path to target and scanning visited[]
 *      afterward to list all unvisited (unreachable) junctions.
 *
 * 5. AI Concepts:
 *    - Graph Connectivity & Reachability: Modeling physical infrastructure as
 *      a state graph to verify goal reachability.
 *    - Uninformed Search: Exhaustive exploration of the reachable state space
 *      without heuristic guidance.
 *    - Connected Component Analysis: Identifying isolated subgraphs that are
 *      disconnected from the source state.
 *
 * 6. Searching Technique:
 *    Uninformed Search (Full-Component DFS and BFS). It is appropriate because
 *    detecting all unreachable junctions requires visiting every node reachable
 *    from the reservoir, regardless of where the target junction sits.
 *
 * 7. Step-by-Step Working:
 *    1. Read the number of junctions V and their names.
 *    2. Read the number of pipelines E and construct an undirected V x V
 *       adjacency matrix.
 *    3. Read the Reservoir index and Target Residential Junction index.
 *    4. Run full-component DFS from Reservoir:
 *       a. Visit every reachable junction recursively and print traversal order.
 *       b. Check parent[target] to report whether water reaches Target via DFS.
 *    5. Run full-component BFS from Reservoir:
 *       a. Enqueue Reservoir and explore all reachable junctions via FIFO queue.
 *       b. Report whether water reaches Target via BFS and print the path.
 *       c. Scan visited[0..V-1]: any false entry is printed as unreachable.
 *
 * 8. Mathematical Formulas:
 *    No numeric optimization formula is used. Reachability is determined by:
 *      Reachable(v) = true  iff  visited[v] == true after full traversal
 *      Unreachable Set = { v in V | visited[v] == false }
 *
 * 9. Input Format:
 *    - n: Integer number of junctions (n >= 1).
 *    - n single-word junction names.
 *    - e: Integer number of pipelines (e >= 0).
 *    - e pairs (u v) with 0 <= u, v < n.
 *    - reservoir: Index of the main reservoir in [0, n-1].
 *    - target   : Index of the target residential junction in [0, n-1].
 *
 * 10. Output Format:
 *     - DFS visited junctions and DFS reachability/path result.
 *     - BFS visited junctions, BFS reachability/path result, and list of
 *       unreachable junctions (or "None").
 *
 * 11. Sample Input:
 *     6
 *     Reservoir J1 J2 ResidentialArea J4 J5
 *     4
 *     0 1
 *     1 2
 *     2 3
 *     4 5
 *     0
 *     3
 *
 * 12. Sample Output:
 *     --- Municipal Water Supply Analysis ---
 *     DFS Visited Junctions: Reservoir -> J1 -> J2 -> ResidentialArea
 *     DFS: Water CAN reach ResidentialArea from Reservoir.
 *     DFS Path: Reservoir -> J1 -> J2 -> ResidentialArea
 *
 *     BFS Visited Junctions: Reservoir -> J1 -> J2 -> ResidentialArea
 *     BFS: Water CAN reach ResidentialArea from Reservoir.
 *     BFS Path: Reservoir -> J1 -> J2 -> ResidentialArea
 *     Unreachable Junctions from Reservoir: J4 J5
 *
 * 13. Sample Execution Explanation:
 *     Pipelines connect 0-1-2-3 in one component and 4-5 in a separate
 *     disconnected component. Starting from Reservoir (0), both DFS and BFS
 *     visit Reservoir, J1, J2, and ResidentialArea, confirming water reaches
 *     ResidentialArea. Junctions J4 and J5 remain unvisited (visited[4]=false,
 *     visited[5]=false) and are flagged as unreachable.
 *
 * 14. Important Variables:
 *     - graph[n][n]: Undirected adjacency matrix of pipeline connections.
 *     - junctions[]: Names of water network junctions.
 *     - visited[]  : Boolean array marking reachable junctions.
 *     - parent[]   : Predecessor array for path reconstruction.
 *     - reservoir  : Source node index; target: residential node index.
 *
 * 15. Functions:
 *     - printPath(parent, junctions, start, target, algo):
 *         Reports whether target is reachable and prints the path if found.
 *     - dfsTraverse(graph, junctions, visited, parent, curr, n, isFirst):
 *         Recursively visits all junctions in the reservoir's component.
 *     - runDFS(graph, junctions, n, reservoir, target):
 *         Executes full-component DFS and prints the DFS path result.
 *     - runBFS(graph, junctions, n, reservoir, target):
 *         Executes full-component BFS, prints path, and lists unreachable nodes.
 *     - main():
 *         Reads and validates input, builds the network, runs DFS and BFS.
 *
 * 16. Code Working:
 *     Unlike early-exit search, dfsTraverse and runBFS intentionally do NOT
 *     stop upon reaching target, because they must mark the entire connected
 *     component reachable from reservoir so that unvisited nodes accurately
 *     represent disconnected junctions.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(V^2) because full component traversal scans matrix rows
 *                     even when target is near the reservoir (or O(V) if only
 *                     the reservoir is isolated with no neighbors, wait: even
 *                     then one row of V is scanned, and if connected to all,
 *                     V rows of V are scanned -> O(V^2) overall).
 *     - Average Case: O(V^2) for adjacency matrix traversal.
 *     - Worst Case  : O(V^2) when all V junctions are reachable from reservoir.
 *
 * 18. Space Complexity:
 *     - O(V^2) for the V x V adjacency matrix; visited[], parent[], queue[],
 *       and DFS recursion stack take O(V) space.
 *
 * 19. Applications:
 *     - Utility network connectivity checks (water, gas, power grids).
 *     - Finding disconnected components in computer networks.
 *     - Dead-code/unreachable-state detection in software and state machines.
 *
 * 20. Limitations:
 *     - Does not model pipe flow direction (assumes bidirectional flow), pipe
 *       diameter/capacity, or water pressure drop.
 *     - Adjacency matrix takes O(V^2) memory for large city networks.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why does this program NOT stop BFS/DFS as soon as target is found?
 *     A1: Because it also needs to find all unreachable junctions, which requires
 *         visiting the entire connected component of the reservoir.
 *     Q2: How are unreachable junctions identified?
 *     A2: Any junction i with visited[i] == false after full BFS/DFS from the
 *         reservoir has no path to it and is unreachable.
 *     Q3: What is a connected component?
 *     A3: A maximal subgraph in which every pair of vertices has a path between
 *         them.
 *     Q4: How is reachability to target checked in printPath()?
 *     A4: If start != target and parent[target] == -1, then target was never
 *         visited and is unreachable.
 *     Q5: What happens if reservoir == target?
 *     A5: Water is already at the target; parent[target] is -1, start == target
 *         is true, and it prints the single-node path.
 *     Q6: Can this network handle one-way valves (directed pipelines)?
 *     A6: Currently edges are undirected (graph[u][v] = graph[v][u] = 1). For
 *         one-way pipes, only graph[u][v] = 1 should be set.
 *     Q7: How does BFS differ from DFS in the order of visited junctions?
 *     A7: BFS visits junctions layer by layer from the reservoir, whereas DFS
 *         explores one pipeline branch completely before backtracking.
 *     Q8: What would be the time complexity with an adjacency list instead?
 *     A8: O(V + E), which is much faster for sparse pipeline networks.
 *
 * 22. Key Takeaway:
 *     Full-component BFS and DFS traversals both check point-to-point
 *     connectivity and reveal every disconnected node in a utility network.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>

using namespace std;

void printPath(const vector<int>& parent, const vector<string>& junctions,
               int start, int target, const string& algo) {
    if (start != target && parent[target] == -1) {
        cout << algo << ": Water CANNOT reach " << junctions[target]
             << " from " << junctions[start] << "." << endl;
        return;
    }

    vector<int> path;
    for (int curr = target; curr != -1; curr = parent[curr]) {
        path.push_back(curr);
    }

    cout << algo << ": Water CAN reach " << junctions[target]
         << " from " << junctions[start] << "." << endl;
    cout << algo << " Path: ";
    for (int i = static_cast<int>(path.size()) - 1; i >= 0; i--) {
        cout << junctions[path[i]];
        if (i > 0) {
            cout << " -> ";
        }
    }
    cout << endl;
}

void dfsTraverse(const vector<vector<int>>& graph, const vector<string>& junctions,
                 vector<bool>& visited, vector<int>& parent,
                 int curr, int n, bool& isFirst) {
    visited[curr] = true;

    if (!isFirst) {
        cout << " -> ";
    }
    cout << junctions[curr];
    isFirst = false;

    for (int v = 0; v < n; v++) {
        if (graph[curr][v] == 1 && !visited[v]) {
            parent[v] = curr;
            dfsTraverse(graph, junctions, visited, parent, v, n, isFirst);
        }
    }
}

void runDFS(const vector<vector<int>>& graph, const vector<string>& junctions,
            int n, int reservoir, int target) {
    vector<bool> visited(n, false);
    vector<int> parent(n, -1);
    bool isFirst = true;

    cout << "DFS Visited Junctions: ";
    dfsTraverse(graph, junctions, visited, parent, reservoir, n, isFirst);
    cout << endl;

    printPath(parent, junctions, reservoir, target, "DFS");
}

void runBFS(const vector<vector<int>>& graph, const vector<string>& junctions,
            int n, int reservoir, int target) {
    vector<bool> visited(n, false);
    vector<int> parent(n, -1);
    vector<int> queue(n);
    int front = 0, rear = 0;

    visited[reservoir] = true;
    queue[rear++] = reservoir;

    cout << "BFS Visited Junctions: ";
    bool first = true;

    while (front < rear) {
        int u = queue[front++];

        if (!first) {
            cout << " -> ";
        }
        cout << junctions[u];
        first = false;

        for (int v = 0; v < n; v++) {
            if (graph[u][v] == 1 && !visited[v]) {
                visited[v] = true;
                parent[v] = u;
                queue[rear++] = v;
            }
        }
    }
    cout << endl;

    printPath(parent, junctions, reservoir, target, "BFS");

    cout << "Unreachable Junctions from " << junctions[reservoir] << ": ";
    bool anyUnreachable = false;
    for (int i = 0; i < n; i++) {
        if (!visited[i]) {
            cout << junctions[i] << " ";
            anyUnreachable = true;
        }
    }
    if (!anyUnreachable) {
        cout << "None (all junctions are reachable)";
    }
    cout << endl;
}

int main() {
    cout << "Enter number of junctions: " << endl;
    int n;
    if (!(cin >> n) || n <= 0) {
        cout << "Invalid input: number of junctions must be a positive integer." << endl;
        return 1;
    }

    vector<string> junctions(n);
    cout << "Enter junction names (one word each):" << endl;
    for (int i = 0; i < n; i++) {
        if (!(cin >> junctions[i])) {
            cout << "Invalid junction name input." << endl;
            return 1;
        }
    }

    vector<vector<int>> graph(n, vector<int>(n, 0));
    cout << "Enter number of pipelines: " << endl;
    int e;
    if (!(cin >> e) || e < 0) {
        cout << "Invalid input: number of pipelines must be non-negative." << endl;
        return 1;
    }

    cout << "Enter each pipeline connection (junctionIndex1 junctionIndex2):" << endl;
    for (int i = 0; i < e; i++) {
        int u, v;
        if (!(cin >> u >> v) || u < 0 || u >= n || v < 0 || v >= n) {
            cout << "Invalid pipeline indices. Must be in [0, " << (n - 1) << "]." << endl;
            return 1;
        }
        if (u != v) {
            graph[u][v] = 1;
            graph[v][u] = 1;
        }
    }

    cout << "Enter Reservoir index (0 to " << (n - 1) << "): " << endl;
    int reservoir;
    if (!(cin >> reservoir) || reservoir < 0 || reservoir >= n) {
        cout << "Invalid Reservoir index." << endl;
        return 1;
    }

    cout << "Enter Target Residential Junction index (0 to " << (n - 1) << "): " << endl;
    int target;
    if (!(cin >> target) || target < 0 || target >= n) {
        cout << "Invalid Target junction index." << endl;
        return 1;
    }

    cout << "\n--- Municipal Water Supply Analysis ---" << endl;
    runDFS(graph, junctions, n, reservoir, target);
    cout << endl;
    runBFS(graph, junctions, n, reservoir, target);

    return 0;
}
