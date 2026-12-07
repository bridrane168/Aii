/*
 * ============================================================================
 * 1. Program Title:
 *    Manufacturing Flow-Shop Production Scheduling using Genetic Algorithm
 *
 * 2. Problem Statement:
 *    A manufacturing plant produces 5 products (`P1..P5`) on 3 sequential
 *    machines (`M1 -> M2 -> M3`), where every product must pass through
 *    Machine 1, then Machine 2, then Machine 3 with known processing times
 *    `procTime[product][machine]`. Find the product processing order that
 *    minimizes total completion time (makespan) using a Genetic Algorithm.
 *
 * 3. Objective:
 *    To implement permutation-based Flow-Shop Scheduling using a Genetic
 *    Algorithm (Tournament Selection, Swap Mutation, and Elitism) to minimize
 *    the total makespan.
 *
 * 4. Algorithm Explanation:
 *    Each chromosome is a permutation of `{0..4}` representing the order in
 *    which the 5 products enter the 3-machine pipeline. `makespan()` simulates
 *    pipelined execution: product `p` on machine `m` starts at
 *    `max(machineFree[m], prevEnd)` and finishes at `start + procTime[p][m]`.
 *    Over 60 generations of 30 chromosomes, binary tournament selection picks
 *    low-makespan parents, applies swap mutation (probability 0.4), and keeps
 *    the best sequence via elitism (`next[0] = best`).
 *
 * 5. AI Concepts:
 *    - Flow-Shop Scheduling Optimization: Minimizing makespan across ordered
 *      multi-machine pipelines.
 *    - Evolutionary Search (GA): Permutation selection, swap mutation, and
 *      elitism over `5! = 120` schedules.
 *    - Pipelined Simulation Fitness: Evaluating schedule quality via machine
 *      idle/busy timeline tracking.
 *
 * 6. Searching Technique:
 *    Evolutionary Metaheuristic Search (Genetic Algorithm with tournament
 *    selection and swap mutation). It is appropriate for permutation flow-shop
 *    scheduling (NP-hard for >= 3 machines) because permutations scale rapidly
 *    as product count grows.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and generate 30 random permutations of `{0..4}`.
 *    2. Evaluate initial `best` and `bestSpan = makespan(best)`.
 *    3. For `g = 1` to `60`:
 *       a. Copy `best` to `next[0]` (elitism).
 *       b. For `i = 1..29`, pick `parent` via binary tournament (smaller
 *          makespan wins), copy to `child`, swap two random positions with
 *          probability 0.4, and update `best`/`bestSpan` if improved.
 *       c. Set `pop = next`.
 *    4. Print the optimal product sequence (`P1..P5`) and minimum makespan.
 *
 * 8. Mathematical Formulas:
 *    - Flow-Shop Recurrence (for product `p` at index `idx` on machine `m`):
 *        start(p, m) = max(machineFree[m], finish(p, m - 1))
 *        finish(p, m) = start(p, m) + procTime[p][m]
 *    - Makespan:
 *        C_max = finish(lastProduct, M - 1) = machineFree[MACHINES - 1]
 *
 * 9. Input Format:
 *    None (5 products x 3 machines processing-time table is predefined).
 *
 * 10. Output Format:
 *     Prints `Optimal Product Sequence: P...` and `Minimum Makespan: <N> units`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Production Scheduling (Genetic Algorithm) ===
 *     Optimal Product Sequence: P2 P3 P1 P5 P4 
 *     Minimum Makespan: 21 units
 *
 * 13. Sample Execution Explanation:
 *     Starting from random sequences (makespan ~23-27), tournament selection
 *     and swap mutations reorder products so fast Machine-1 jobs (`P2`, `P5`)
 *     feed downstream machines early while minimizing idle gaps on Machine 3,
 *     converging to the minimum makespan of 21 units.
 *
 * 14. Important Variables:
 *     - PRODUCTS (5), MACHINES (3), POP_SIZE (30), GENERATIONS (60).
 *     - procTime[5][3]: Processing duration of each product on each machine.
 *     - pop[][]       : Population of 30 product permutations.
 *     - best[]        : Sequence achieving minimum makespan.
 *     - bestSpan      : Minimum makespan value found.
 *
 * 15. Functions:
 *     - makespan(order): Simulates the 3-machine flow shop and returns total
 *       completion time `machineFree[MACHINES - 1]`.
 *     - randomOrder(): Generates a shuffled permutation of `{0..4}`.
 *     - main(): Executes the evolutionary loop and prints the best sequence.
 *
 * 16. Code Working:
 *     `makespan()` maintains `machineFree[m]` (when machine `m` finishes its
 *     previous product) and `prevEnd` (when the current product finishes
 *     machine `m - 1`), ensuring both machine exclusivity and sequential
 *     processing order. Fixed the earlier bug `(p << 1)` to `(p + 1)` so
 *     products print as `P1..P5` instead of `P0, P2, P4, P6, P8`.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(G * P * N * M), where G = 60, P = 30,
 *       N = 5 products, and M = 3 machines.
 *
 * 18. Space Complexity:
 *     - O(P * N + N * M) for population chromosomes and processing-time matrix.
 *
 * 19. Applications:
 *     - Manufacturing assembly lines and CNC batch sequencing.
 *     - Chemical/pharmaceutical batch processing plants.
 *     - MapReduce / multi-stage cloud pipeline scheduling.
 *
 * 20. Limitations:
 *     - Uses selection + swap mutation without a permutation crossover operator
 *       (like Order Crossover), which can slow exploration on much larger N.
 *     - Assumes identical machine sequence `M1 -> M2 -> M3` for all products
 *       (permutation flow shop) and zero setup/transfer times.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is "makespan" in production scheduling?
 *     A1: The total elapsed time from the start of the first product on the
 *         first machine until the last product finishes on the last machine.
 *     Q2: Why is `start = max(machineFree[m], prevEnd)` used in `makespan()`?
 *     A2: Because a product cannot start on machine `m` until BOTH machine `m`
 *         is free (`machineFree[m]`) AND the product has finished machine `m-1`
 *         (`prevEnd`).
 *     Q3: Why is `5!` (120) small here, yet GA is still taught for this problem?
 *     A3: Flow-shop scheduling with >= 3 machines is NP-hard; for 20 products,
 *         `20! ~ 2.4 * 10^18`, making exact enumeration impossible.
 *     Q4: Why does this GA mutate by swapping two positions instead of changing
 *         a single value?
 *     A4: Changing one value would duplicate a product and omit another;
 *         swapping preserves a valid permutation of all 5 products.
 *     Q5: What role does `next[0] = best` play?
 *     A5: Elitism, guaranteeing the shortest makespan found never regresses.
 *     Q6: What is the difference between a Flow Shop and a Job Shop?
 *     A6: In a Flow Shop, every job visits machines in the same fixed order
 *         (`M1->M2->M3`); in a Job Shop, different jobs can have different routes.
 *     Q7: How could we strengthen this GA for larger product counts (e.g., 50)?
 *     A7: Add Order Crossover (OX) or PMX crossover between two tournament parents.
 *     Q8: What is the theoretical lower bound for makespan in this data?
 *     A8: Machine 1 needs 4+2+3+5+2 = 16 units, plus minimum tail on M2+M3,
 *         so makespan must be >= 21.
 *
 * 22. Key Takeaway:
 *     Flow-shop scheduling simulates sequential machine bottlenecks to compute
 *     makespan, and evolutionary swap search finds near-optimal product orders.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>
#include <algorithm>

using namespace std;

const int PRODUCTS = 5;
const int MACHINES = 3;
const int POP_SIZE = 30;
const int GENERATIONS = 60;

vector<vector<int>> procTime = {
    { 4, 3, 2 },
    { 2, 5, 3 },
    { 3, 2, 4 },
    { 5, 3, 2 },
    { 2, 4, 3 }
};

int makespan(const vector<int>& order) {
    vector<int> machineFree(MACHINES, 0);
    for (int idx = 0; idx < PRODUCTS; idx++) {
        int p = order[idx];
        int prevEnd = 0;
        for (int m = 0; m < MACHINES; m++) {
            int start = max(machineFree[m], prevEnd);
            int end = start + procTime[p][m];
            machineFree[m] = end;
            prevEnd = end;
        }
    }
    return machineFree[MACHINES - 1];
}

vector<int> randomOrder() {
    vector<int> o(PRODUCTS);
    for (int i = 0; i < PRODUCTS; i++) o[i] = i;
    for (int i = PRODUCTS - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        swap(o[i], o[j]);
    }
    return o;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<int>> pop(POP_SIZE);
    for (int i = 0; i < POP_SIZE; i++) pop[i] = randomOrder();

    vector<int> best = pop[0];
    int bestSpan = makespan(best);

    for (int g = 1; g <= GENERATIONS; g++) {
        vector<vector<int>> next(POP_SIZE);
        next[0] = best;
        for (int i = 1; i < POP_SIZE; i++) {
            int a = rand() % POP_SIZE, b = rand() % POP_SIZE;
            const vector<int>& parent = (makespan(pop[a]) <= makespan(pop[b])) ? pop[a] : pop[b];
            vector<int> child = parent;
            if ((static_cast<double>(rand()) / RAND_MAX) < 0.4) {
                int x = rand() % PRODUCTS, y = rand() % PRODUCTS;
                swap(child[x], child[y]);
            }
            next[i] = child;
            int span = makespan(child);
            if (span < bestSpan) {
                bestSpan = span;
                best = child;
            }
        }
        pop = next;
    }

    cout << "=== Production Scheduling (Genetic Algorithm) ===" << endl;
    cout << "Optimal Product Sequence: ";
    for (int p : best) cout << "P" << (p + 1) << " ";
    cout << "\nMinimum Makespan: " << bestSpan << " units" << endl;

    return 0;
}
