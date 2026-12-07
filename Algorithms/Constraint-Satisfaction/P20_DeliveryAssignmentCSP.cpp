/*
 * ============================================================================
 * 1. Program Title:
 *    Logistics Delivery Vehicle Assignment using CSP Backtracking
 *
 * 2. Problem Statement:
 *    A logistics company has 5 delivery vehicles with limited carrying
 *    capacities and 10 delivery locations, each having a package weight and
 *    a required delivery time window (Morning or Afternoon). Assign every
 *    location to a vehicle such that:
 *      1. The vehicle is available during the location's required time window.
 *      2. Total package weight assigned to each vehicle does not exceed its
 *         carrying capacity.
 *
 * 3. Objective:
 *    To formulate constrained vehicle-to-delivery assignment as a CSP and
 *    solve it using Backtracking Search with incremental load tracking.
 *
 * 4. Algorithm Explanation:
 *    The 10 delivery locations are CSP variables whose domain is the set of 5
 *    vehicles `{0..4}`. Backtracking processes locations `0..9` sequentially,
 *    checking `vehicleAvail[v][locWindow[loc]]` and `currentLoad[v] +
 *    locWeight[loc] <= vehicleCapacity[v]`. When assigned, `currentLoad[v]`
 *    is incremented; upon backtracking, `currentLoad[v]` is restored.
 *
 * 5. AI Concepts:
 *    - Constraint Satisfaction Problem (CSP): Variables (10 locations), Domains
 *      (5 vehicles), Unary time-window constraints, Cumulative capacity
 *      constraints (Bin Packing).
 *    - Incremental State Maintenance: Updating `currentLoad[v]` in O(1) instead
 *      of recomputing vehicle sums at every node.
 *    - Backtracking Search: Reversing partial assignments when capacity fills up.
 *
 * 6. Searching Technique:
 *    CSP Backtracking Search. It is appropriate because bin-packing capacity
 *    limits and restricted time windows interact across deliveries, requiring
 *    backtracking whenever greedy placement strands a heavy package.
 *
 * 7. Step-by-Step Working:
 *    1. Define weights and windows for 10 locations, plus capacities and
 *       window availabilities for 5 vehicles.
 *    2. Initialize `assignedVehicle[0..9] = -1` and `currentLoad[0..4] = 0`.
 *    3. Call `solveDeliveryCSP(0, assignedVehicle, currentLoad)`:
 *       a. If `loc == 10`, all locations are assigned -> return true.
 *       b. For `v = 0` to `4`:
 *          - Check `isSafe(loc, v, currentLoad)`.
 *          - If safe, set `assignedVehicle[loc] = v`, add `locWeight[loc]` to
 *            `currentLoad[v]`, and recurse to `loc + 1`.
 *          - On failure, subtract `locWeight[loc]` and reset `assignedVehicle[loc] = -1`.
 *    4. Print each location's assigned vehicle and the vehicle load summary.
 *
 * 8. Mathematical Formulas:
 *    - Time-Window Constraint:
 *        vehicleAvail[v][locWindow[loc]] == true
 *    - Capacity Constraint:
 *        sum_{i : assignedVehicle[i] == v} locWeight[i] <= vehicleCapacity[v]
 *
 * 9. Input Format:
 *    None (10 delivery locations and 5 vehicle specs are predefined).
 *
 * 10. Output Format:
 *     Prints each Location (1..10) with weight, window, and assigned Vehicle
 *     (1..5), followed by each vehicle's total load vs. capacity.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output:
 *     === Logistics Delivery Assignment (CSP) ===
 *     Valid Vehicle-to-Location Assignment:
 *       Location 1 (Weight: 10, Morning) -> Vehicle 1
 *       Location 2 (Weight: 15, Afternoon) -> Vehicle 1
 *       Location 3 (Weight: 12, Morning) -> Vehicle 2
 *       Location 4 (Weight: 8, Afternoon) -> Vehicle 1
 *       Location 5 (Weight: 20, Morning) -> Vehicle 4
 *       Location 6 (Weight: 14, Afternoon) -> Vehicle 3
 *       Location 7 (Weight: 9, Morning) -> Vehicle 2
 *       Location 8 (Weight: 16, Afternoon) -> Vehicle 3
 *       Location 9 (Weight: 11, Morning) -> Vehicle 5
 *       Location 10 (Weight: 13, Afternoon) -> Vehicle 5
 *
 *     Vehicle Load Summary:
 *       Vehicle 1: 33 / 35
 *       Vehicle 2: 21 / 30
 *       Vehicle 3: 30 / 40
 *       Vehicle 4: 20 / 25
 *       Vehicle 5: 24 / 35
 *
 * 13. Sample Execution Explanation:
 *     Total package weight is 10+15+12+8+20+14+9+16+11+13 = 128, while total
 *     fleet capacity is 35+30+40+25+35 = 165. Notice Vehicle 2 only serves
 *     Morning and Vehicle 3 only serves Afternoon, so Afternoon packages
 *     route to Vehicles 1, 3, 4, or 5. Backtracking packs all 10 locations
 *     within every vehicle's capacity and time window.
 *
 * 14. Important Variables:
 *     - NUM_LOCATIONS (10), NUM_VEHICLES (5).
 *     - locWeight[], locWindow[]      : Weight and Morning(0)/Afternoon(1) flag.
 *     - vehicleCapacity[], vehicleAvail[][]: Capacity and window support.
 *     - assignedVehicle[]             : Assigned vehicle index per location.
 *     - currentLoad[]                 : Running weight sum per vehicle.
 *
 * 15. Functions:
 *     - isSafe(loc, v, currentLoad):
 *         Verifies time-window availability and capacity feasibility in O(1).
 *     - solveDeliveryCSP(loc, assignedVehicle, currentLoad):
 *         Recursive backtracking solver maintaining `currentLoad`.
 *     - main():
 *         Initializes state, invokes solver, prints assignments & load summary.
 *
 * 16. Code Working:
 *     Maintaining `currentLoad[v]` incrementally avoids looping over previous
 *     locations inside `isSafe()`, making each check O(1). Fixed earlier bugs
 *     where `(i << 1)`, `(assignedVehicle[i] << 1)`, and `(v << 1)` printed
 *     shifted numbers instead of `+ 1`, and removed unused parameter
 *     `assignedVehicle` from `isSafe()`.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(L) (constant O(1) for fixed L=10, V=5) when each
 *                     location fits in the first eligible vehicle.
 *     - Average Case: Much smaller than O(V^L) due to capacity/window pruning.
 *     - Worst Case  : O(V^L), where L = 10 locations and V = 5 vehicles.
 *
 * 18. Space Complexity:
 *     - O(L + V) (constant O(1) for fixed L = 10, V = 5) for assignment, load
 *       arrays, and recursion depth L.
 *
 * 19. Applications:
 *     - Last-mile parcel delivery and fleet capacity assignment.
 *     - Bin-packing with category/time compatibility constraints.
 *     - Warehouse order-to-tote or truck-to-dock assignment.
 *
 * 20. Limitations:
 *     - Models capacity and time windows only, not driving distances or route
 *       ordering between locations.
 *     - Worst-case exponential in L if capacities are tightly packed.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why is `currentLoad[v]` decremented upon backtracking?
 *     A1: Because `currentLoad` is passed by reference; undoing `locWeight[loc]`
 *         restores the vehicle's exact load before trying another vehicle.
 *     Q2: How is time-window compatibility checked?
 *     A2: Via O(1) lookup `vehicleAvail[v][locWindow[loc]]`.
 *     Q3: Why is `isSafe()` O(1) here instead of O(L)?
 *     A3: Because `currentLoad[v]` caches the sum of weights assigned to
 *         vehicle `v`, avoiding a loop over earlier locations.
 *     Q4: What problem class does capacity-constrained assignment resemble?
 *     A4: The Bin Packing / Generalized Assignment Problem (NP-hard).
 *     Q5: What happens if total package weight exceeds total vehicle capacity?
 *     A5: No valid assignment can exist and the solver returns false.
 *     Q6: Can Vehicle 2 (index 1) carry Afternoon packages?
 *     A6: No, because `vehicleAvail[1][1]` is false (Morning only).
 *     Q7: How could we reduce backtracking on tightly constrained instances?
 *     A7: Assign heaviest packages first (First-Fit Decreasing heuristic).
 *     Q8: What was the compiler warning fixed in `isSafe()`?
 *     A8: An unused `assignedVehicle` parameter was removed so `isSafe()` only
 *         takes the parameters it actually uses.
 *
 * 22. Key Takeaway:
 *     CSP Backtracking with incremental load tracking solves constrained
 *     fleet-to-delivery assignment cleanly while respecting capacities and
 *     time windows.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>

using namespace std;

const int NUM_LOCATIONS = 10;
const int NUM_VEHICLES = 5;

vector<int> locWeight = { 10, 15, 12, 8, 20, 14, 9, 16, 11, 13 };
vector<int> locWindow = { 0, 1, 0, 1, 0, 1, 0, 1, 0, 1 }; // 0=Morning, 1=Afternoon

vector<int> vehicleCapacity = { 35, 30, 40, 25, 35 };
vector<vector<bool>> vehicleAvail = {
    { true,  true  }, // Vehicle 1: Morning & Afternoon
    { true,  false }, // Vehicle 2: Morning only
    { false, true  }, // Vehicle 3: Afternoon only
    { true,  true  }, // Vehicle 4: Morning & Afternoon
    { true,  true  }  // Vehicle 5: Morning & Afternoon
};

bool isSafe(int loc, int v, const vector<int>& currentLoad) {
    if (!vehicleAvail[v][locWindow[loc]]) {
        return false;
    }
    if (currentLoad[v] + locWeight[loc] > vehicleCapacity[v]) {
        return false;
    }
    return true;
}

bool solveDeliveryCSP(int loc, vector<int>& assignedVehicle, vector<int>& currentLoad) {
    if (loc == NUM_LOCATIONS) {
        return true;
    }

    for (int v = 0; v < NUM_VEHICLES; v++) {
        if (isSafe(loc, v, currentLoad)) {
            assignedVehicle[loc] = v;
            currentLoad[v] += locWeight[loc];

            if (solveDeliveryCSP(loc + 1, assignedVehicle, currentLoad)) {
                return true;
            }

            currentLoad[v] -= locWeight[loc];
            assignedVehicle[loc] = -1;
        }
    }
    return false;
}

int main() {
    vector<int> assignedVehicle(NUM_LOCATIONS, -1);
    vector<int> currentLoad(NUM_VEHICLES, 0);

    cout << "=== Logistics Delivery Assignment (CSP) ===" << endl;
    if (solveDeliveryCSP(0, assignedVehicle, currentLoad)) {
        cout << "Valid Vehicle-to-Location Assignment:" << endl;
        for (int i = 0; i < NUM_LOCATIONS; i++) {
            string win = (locWindow[i] == 0) ? "Morning" : "Afternoon";
            cout << "  Location " << (i + 1) << " (Weight: " << locWeight[i]
                 << ", " << win << ") -> Vehicle " << (assignedVehicle[i] + 1) << endl;
        }
        cout << "\nVehicle Load Summary:" << endl;
        for (int v = 0; v < NUM_VEHICLES; v++) {
            cout << "  Vehicle " << (v + 1) << ": " << currentLoad[v]
                 << " / " << vehicleCapacity[v] << endl;
        }
    } else {
        cout << "No valid delivery assignment satisfies all constraints." << endl;
    }

    return 0;
}
