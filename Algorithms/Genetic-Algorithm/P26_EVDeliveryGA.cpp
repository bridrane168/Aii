/*
 * ============================================================================
 * 1. Program Title:
 *    Electric Vehicle Delivery Fleet Assignment using Genetic Algorithm
 *
 * 2. Problem Statement:
 *    A delivery fleet has 10 Electric Vehicles (EVs), each with a maximum
 *    battery capacity of 100 energy units, serving 30 customers with random
 *    energy demands between 10 and 24 units. Assign every customer to an EV
 *    to minimize total energy cost plus heavy penalties for any battery
 *    capacity overflow using a Genetic Algorithm.
 *
 * 3. Objective:
 *    To implement a penalty-guided integer Genetic Algorithm for constrained
 *    capacitated fleet assignment.
 *
 * 4. Algorithm Explanation:
 *    Each chromosome is a length-30 integer vector where `assign[c]` in `0..9`
 *    identifies the EV serving customer `c`. The evaluation function sums the
 *    customer energy costs and adds `50.0 * (load[e] - BATTERY_CAP)` whenever
 *    an EV exceeds its 100-unit battery cap. Over 100 generations of size 40,
 *    binary tournament selection, single-point crossover, random EV mutation
 *    (rate 0.1), and elitism evolve a balanced, capacity-feasible assignment.
 *
 * 5. AI Concepts:
 *    - Evolutionary Optimization (Genetic Algorithm): Population-based search
 *      for capacitated assignment.
 *    - Constraint Handling via Penalty Functions: Softening hard battery
 *      limits into steep objective penalties so GA naturally avoids overloads.
 *    - Elitism & Selection Pressure: Retaining the best solution and picking
 *      lower-cost parents via tournaments.
 *
 * 6. Searching Technique:
 *    Evolutionary Metaheuristic Search (Genetic Algorithm). It is appropriate
 *    because assigning 30 customers to 10 EVs has 10^30 combinations (an
 *    NP-hard bin-packing/assignment variant), where GA finds feasible balanced
 *    loads quickly.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and generate `energyCost[0..29]` in `[10, 24]`.
 *    2. Initialize `POP_SIZE = 40` random customer-to-EV assignments.
 *    3. Track `best` and `bestCost = evaluateCost(best)`.
 *    4. For `g = 1` to `100`:
 *       a. Place `best` into `next[0]` (elitism).
 *       b. For `i = 1..39`, select `p1`, `p2` via tournament (smaller cost
 *          wins), perform single-point crossover at random `pt`, mutate each
 *          gene with probability 0.1, and update `best`/`bestCost`.
 *       c. Set `pop = next`.
 *    5. Accumulate final `evLoad[0..9]` for `best` and print each EV's energy
 *       usage out of `BATTERY_CAP = 100` plus total fleet energy score.
 *
 * 8. Mathematical Formulas:
 *    - EV Load:
 *        load[e] = sum_{c : assign[c] == e} energyCost[c]
 *    - Penalized Objective Cost:
 *        Cost = sum_{c=0}^{29} energyCost[c] + sum_{e=0}^{9} max(0, load[e] - 100) * 50.0
 *
 * 9. Input Format:
 *    None (customer energy requirements are randomly generated in `[10, 24]`).
 *
 * 10. Output Format:
 *     Prints `EV 1` through `EV 10` with `Energy Used / 100` and the final
 *     `Total Fleet Energy Score`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies due to random seed):
 *     === Electric Vehicle Fleet Routing (Genetic Algorithm) ===
 *       EV 1 -> Energy Used: 49 / 100
 *       EV 2 -> Energy Used: 50 / 100
 *       EV 3 -> Energy Used: 56 / 100
 *       EV 4 -> Energy Used: 42 / 100
 *       EV 5 -> Energy Used: 60 / 100
 *       EV 6 -> Energy Used: 38 / 100
 *       EV 7 -> Energy Used: 65 / 100
 *       EV 8 -> Energy Used: 44 / 100
 *       EV 9 -> Energy Used: 53 / 100
 *       EV 10 -> Energy Used: 46 / 100
 *     Total Fleet Energy Score: 503
 *
 * 13. Sample Execution Explanation:
 *     Across 30 customers with average ~17 units each, total fleet demand is
 *     ~500 units against 10 * 100 = 1000 total capacity. Initial random
 *     assignments may overload some EVs (> 100) and incur 50x penalties, so
 *     GA quickly shifts customers to under-utilized EVs until every EV is
 *     <= 100 (zero penalty, score equals raw energy sum).
 *
 * 14. Important Variables:
 *     - EVS (10), CUSTOMERS (30), BATTERY_CAP (100), POP_SIZE (40), GENERATIONS (100).
 *     - energyCost[]: Energy required to deliver to each of 30 customers.
 *     - pop[][]     : 40 chromosomes, each mapping 30 customers to EVs 0..9.
 *     - best[]      : Lowest-cost assignment found across generations.
 *     - bestCost    : Minimum penalized energy score achieved.
 *
 * 15. Functions:
 *     - evaluateCost(assign): Sums energy costs and adds `50.0 * overload`
 *       penalty for each EV exceeding `BATTERY_CAP`.
 *     - main(): Generates customer demands, runs GA loop, prints EV loads.
 *
 * 16. Code Working:
 *     `evaluateCost()` computes per-EV loads in one linear pass over
 *     `CUSTOMERS` and checks capacity overloads across `EVS`. Fixed the earlier
 *     output bug `(e << 1)` to `(e + 1)` so EVs display as `EV 1 .. EV 10`.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(G * P * (C + E)), where G = 100,
 *       P = 40, C = 30 customers, and E = 10 EVs.
 *
 * 18. Space Complexity:
 *     - O(P * C + E) for the population matrix and load tracking arrays.
 *
 * 19. Applications:
 *     - Electric vehicle fleet dispatch and battery-aware load balancing.
 *     - Capacitated Vehicle Routing and parcel-to-van assignment.
 *     - Drone delivery battery allocation.
 *
 * 20. Limitations:
 *     - Customer energy cost is fixed per customer regardless of which EV or
 *       delivery sequence serves them (no inter-customer routing distances).
 *     - If all EVs are strictly below capacity, any feasible assignment has
 *       the same raw energy sum because energy per customer is constant.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: How does the GA handle the EV battery limit of 100 units?
 *     A1: Using a penalty function: any excess `(load[e] - 100)` adds `50.0`
 *         per unit to the cost, strongly favoring feasible allocations.
 *     Q2: Why is `rand() % EVS` used as gene values?
 *     A2: Each gene corresponds to a customer and stores an EV index `0..9`.
 *     Q3: What happens if total customer energy exceeds `10 * 100 = 1000`?
 *     A3: No zero-penalty solution exists, so GA minimizes total overload
 *         above 1000.
 *     Q4: Why is elitism (`next[0] = best`) used?
 *     A4: To guarantee the lowest-cost fleet assignment found so far is never
 *         lost by random crossover or mutation.
 *     Q5: What crossover operator is implemented here?
 *     A5: Single-point crossover at random customer index `pt`.
 *     Q6: What is the penalty multiplier `50.0`?
 *     A6: A weighting constant making 1 unit of battery overload 50x worse than
 *         1 unit of normal energy consumption.
 *     Q7: How does tournament selection pick parents?
 *     A7: Two random chromosomes compete, and the one with smaller
 *         `evaluateCost()` is chosen as parent.
 *     Q8: How could this model include travel routes between customers?
 *     A8: By representing each EV's ordered customer tour (Vehicle Routing
 *         Problem with distance matrix) instead of independent customer costs.
 *
 * 22. Key Takeaway:
 *     Penalty-based Genetic Algorithms convert hard capacity constraints into
 *     fitness penalties so evolution naturally discovers feasible EV loads.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>

using namespace std;

const int EVS = 10;
const int CUSTOMERS = 30;
const int BATTERY_CAP = 100;
const int POP_SIZE = 40;
const int GENERATIONS = 100;

vector<int> energyCost(CUSTOMERS);

double evaluateCost(const vector<int>& assign) {
    vector<int> load(EVS, 0);
    double total = 0.0;
    for (int c = 0; c < CUSTOMERS; c++) {
        int ev = assign[c];
        load[ev] += energyCost[c];
        total += energyCost[c];
    }
    for (int e = 0; e < EVS; e++) {
        if (load[e] > BATTERY_CAP) {
            total += (load[e] - BATTERY_CAP) * 50.0;
        }
    }
    return total;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    for (int c = 0; c < CUSTOMERS; c++) {
        energyCost[c] = 10 + (rand() % 15);
    }

    vector<vector<int>> pop(POP_SIZE, vector<int>(CUSTOMERS));
    for (int i = 0; i < POP_SIZE; i++) {
        for (int c = 0; c < CUSTOMERS; c++) {
            pop[i][c] = rand() % EVS;
        }
    }

    vector<int> best = pop[0];
    double bestCost = evaluateCost(best);

    for (int g = 1; g <= GENERATIONS; g++) {
        vector<vector<int>> next(POP_SIZE, vector<int>(CUSTOMERS));
        next[0] = best;
        for (int i = 1; i < POP_SIZE; i++) {
            int a = rand() % POP_SIZE, b = rand() % POP_SIZE;
            const vector<int>& p1 = (evaluateCost(pop[a]) <= evaluateCost(pop[b])) ? pop[a] : pop[b];
            a = rand() % POP_SIZE;
            b = rand() % POP_SIZE;
            const vector<int>& p2 = (evaluateCost(pop[a]) <= evaluateCost(pop[b])) ? pop[a] : pop[b];

            int pt = rand() % CUSTOMERS;
            vector<int> child(CUSTOMERS);
            for (int c = 0; c < CUSTOMERS; c++) {
                child[c] = (c < pt) ? p1[c] : p2[c];
                if ((static_cast<double>(rand()) / RAND_MAX) < 0.1) {
                    child[c] = rand() % EVS;
                }
            }
            next[i] = child;
            double cost = evaluateCost(child);
            if (cost < bestCost) {
                bestCost = cost;
                best = child;
            }
        }
        pop = next;
    }

    cout << "=== Electric Vehicle Fleet Routing (Genetic Algorithm) ===" << endl;
    vector<int> evLoad(EVS, 0);
    for (int c = 0; c < CUSTOMERS; c++) {
        evLoad[best[c]] += energyCost[c];
    }
    for (int e = 0; e < EVS; e++) {
        cout << "  EV " << (e + 1) << " -> Energy Used: " << evLoad[e]
             << " / " << BATTERY_CAP << endl;
    }
    cout << "Total Fleet Energy Score: " << bestCost << endl;

    return 0;
}
