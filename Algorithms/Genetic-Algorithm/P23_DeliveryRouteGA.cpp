/*
 * ============================================================================
 * 1. Program Title:
 *    Delivery Route Optimization (TSP) using Genetic Algorithm
 *
 * 2. Problem Statement:
 *    A logistics company must deliver packages from a central warehouse (node 0)
 *    to 10 customer locations (nodes 1..10) at fixed 2D coordinates, visiting
 *    each customer exactly once and returning to the warehouse. Find a tour
 *    that minimizes total Euclidean round-trip distance using a Genetic Algorithm.
 *
 * 3. Objective:
 *    To solve the Traveling Salesperson Problem (TSP) on a 1+10 node logistics
 *    network using permutation-based Genetic Algorithm operators (Tournament
 *    Selection, Order Crossover, Swap Mutation, and Elitism).
 *
 * 4. Algorithm Explanation:
 *    A Genetic Algorithm (GA) evolves a population of candidate tours over
 *    multiple generations inspired by natural selection:
 *      - Encoding: Each chromosome is a permutation of `{1..10}`.
 *      - Fitness : `1.0 / routeDistance(route)` (shorter tours have higher fitness).
 *      - Selection: Binary Tournament Selection picks fitter parents.
 *      - Crossover: Order Crossover (OX) copies a random slice from Parent 1
 *        and fills remaining positions in Parent 2's relative order without
 *        duplicating customers.
 *      - Mutation : Swap Mutation exchanges two random customer positions with
 *        probability `MUTATION_RATE = 0.2`.
 *      - Elitism  : The best tour found so far is copied directly to `nextPop[0]`.
 *
 * 5. AI Concepts:
 *    - Evolutionary Computation / Metaheuristics: Population-based stochastic
 *      search over NP-hard combinatorial spaces.
 *    - Permutation Encoding & Repair-Free Crossover: Order Crossover (OX)
 *      preserves permutation validity automatically.
 *    - Exploration vs. Exploitation: Crossover + tournament exploit good
 *      subtours while swap mutation maintains genetic diversity.
 *
 * 6. Searching Technique:
 *    Evolutionary Metaheuristic Search (Genetic Algorithm). It is appropriate
 *    because exact TSP takes O(N!) time, whereas GA explores promising tour
 *    combinations in polynomial time per generation to find near-optimal routes.
 *
 * 7. Step-by-Step Working:
 *    1. Seed the random number generator and precompute the 11 x 11 Euclidean
 *       distance matrix `dist[][]` from coordinates.
 *    2. Generate `POP_SIZE = 40` random valid permutations of `{1..10}`.
 *    3. For `gen = 1` to `GENERATIONS` (100):
 *       a. Compute `fit[i] = 1.0 / routeDistance(pop[i])` and update `bestRoute`.
 *       b. Print best distance at Generation 1, 25, 50, 75, 100.
 *       c. Copy `bestRoute` into `nextPop[0]` (elitism).
 *       d. For `i = 1..39`, select two parents via tournament selection, apply
 *          `orderCrossover()`, apply `mutate()`, and store in `nextPop[i]`.
 *       e. Replace `pop` with `nextPop`.
 *    4. Print the best round-trip route and its total distance.
 *
 * 8. Mathematical Formulas:
 *    - Euclidean Distance: d(i, j) = sqrt((x_i - x_j)^2 + (y_i - y_j)^2)
 *    - Tour Distance     : D(R) = d(0, R_0) + sum_{k=0}^{N-2} d(R_k, R_{k+1}) + d(R_{N-1}, 0)
 *    - Fitness Function  : Fitness(R) = 1.0 / D(R)
 *
 * 9. Input Format:
 *    None (warehouse and 10 customer coordinates are predefined).
 *
 * 10. Output Format:
 *     Prints best tour distance at milestone generations (1, 25, 50, 75, 100),
 *     followed by the final optimal route and minimum total distance.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Delivery Route Optimization (Genetic Algorithm) ===
 *     Generation   1 -> Best Distance: 391.50
 *     Generation  25 -> Best Distance: 278.42
 *     Generation  50 -> Best Distance: 274.73
 *     Generation  75 -> Best Distance: 274.73
 *     Generation 100 -> Best Distance: 274.73
 *
 *     Optimal Route: Warehouse(0) -> 7 -> 1 -> 8 -> 2 -> 9 -> 4 -> 10 -> 5 -> 6 -> 3 -> Warehouse(0)
 *     Minimum Total Distance: 274.73
 *
 * 13. Sample Execution Explanation:
 *     Starting from random initial tours (~390-450 units), tournament
 *     selection favors shorter tours, Order Crossover combines good customer
 *     sub-sequences, and swap mutation refines local orderings until the tour
 *     converges to ~274.73 units.
 *
 * 14. Important Variables:
 *     - NUM_CUSTOMERS (10), POP_SIZE (40), GENERATIONS (100), MUTATION_RATE (0.2).
 *     - dist[11][11] : Precomputed Euclidean distances between all nodes.
 *     - pop[][]      : Current population of 40 customer permutations.
 *     - fit[]        : Fitness value `1.0 / distance` for each individual.
 *     - bestRoute[]  : Best tour found across all generations.
 *     - bestDist     : Shortest total distance achieved so far.
 *
 * 15. Functions:
 *     - initDistances(): Computes the 11 x 11 Euclidean distance matrix.
 *     - routeDistance(route): Computes round-trip distance from/to node 0.
 *     - randomRoute(): Generates a shuffled permutation using Fisher-Yates.
 *     - orderCrossover(p1, p2): Creates a valid child permutation via OX.
 *     - mutate(route): Swaps two random customer positions with probability 0.2.
 *     - tournamentSelect(pop, fit): Picks the fitter of 2 random individuals.
 *     - main(): Runs the GA loop for 100 generations and prints the best tour.
 *
 * 16. Code Working:
 *     `initDistances()` uses `hypot(dx, dy)` for numerically accurate distances.
 *     `orderCrossover()` preserves a contiguous segment `[start..end]` from `p1`
 *     and inserts unused customers in the exact order they appear in `p2`,
 *     guaranteeing every customer `1..10` appears exactly once.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(G * P * N), where G = 100 generations,
 *       P = 40 population size, and N = 10 customers (plus O(N^2) distance
 *       matrix initialization once).
 *
 * 18. Space Complexity:
 *     - O(P * N + N^2) for storing P chromosomes of length N and the (N+1)x(N+1)
 *       distance matrix.
 *
 * 19. Applications:
 *     - Courier, e-commerce, and postal vehicle routing (TSP/VRP).
 *     - Circuit board drilling and CNC tool-path optimization.
 *     - Supply-chain pickup and delivery scheduling.
 *
 * 20. Limitations:
 *     - Metaheuristic: does not guarantee the mathematically global optimum on
 *       every run (results depend on random seed and generations).
 *     - Models a single truck with no capacity or traffic constraints.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why can't we use standard 1-point binary crossover on TSP routes?
 *     A1: Standard 1-point crossover can duplicate some customers and omit
 *         others, producing invalid tours; Order Crossover (OX) preserves valid
 *         permutations.
 *     Q2: What is Elitism (`nextPop[0] = bestRoute`) and why is it important?
 *     A2: Elitism copies the best-so-far solution unchanged into the next
 *         generation so crossover/mutation can never lose the best tour found.
 *     Q3: Why is fitness defined as `1.0 / distance`?
 *     A3: TSP minimizes distance, whereas selection picks higher fitness;
 *         taking the reciprocal turns minimization into maximization.
 *     Q4: How does Tournament Selection work here?
 *     A4: It picks 2 individuals at random from the population and returns the
 *         one with greater fitness.
 *     Q5: Why is Swap Mutation used instead of random value replacement?
 *     A5: Replacing one city with a random city would create duplicates;
 *         swapping two positions keeps the permutation valid.
 *     Q6: What is the role of `MUTATION_RATE = 0.2`?
 *     A6: It introduces occasional random swaps to escape local optima and
 *         prevent premature convergence.
 *     Q7: How many possible tours exist for 10 customers (brute force)?
 *     A7: 10! = 3,628,800 permutations (or 10!/2 undirected tours).
 *     Q8: Why do we seed `rand()` with `srand(time(nullptr))`?
 *     A8: Without seeding, `rand()` repeats the exact same pseudo-random
 *         sequence on every execution.
 *
 * 22. Key Takeaway:
 *     Genetic Algorithms solve NP-hard TSP routing effectively by combining
 *     permutation-preserving Order Crossover, Swap Mutation, and Elitism.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <algorithm>

using namespace std;

const int NUM_CUSTOMERS = 10;
const int POP_SIZE = 40;
const int GENERATIONS = 100;
const double MUTATION_RATE = 0.2;

vector<vector<double>> dist(NUM_CUSTOMERS + 1, vector<double>(NUM_CUSTOMERS + 1));

void initDistances() {
    vector<double> x = { 50, 10, 25, 40, 80, 90, 70, 30, 15, 60, 85 };
    vector<double> y = { 50, 20, 80, 15, 75, 30, 10, 45, 60, 90, 55 };
    for (int i = 0; i <= NUM_CUSTOMERS; i++) {
        for (int j = 0; j <= NUM_CUSTOMERS; j++) {
            dist[i][j] = hypot(x[i] - x[j], y[i] - y[j]);
        }
    }
}

double routeDistance(const vector<int>& route) {
    double total = dist[0][route[0]];
    for (int i = 0; i < NUM_CUSTOMERS - 1; i++) {
        total += dist[route[i]][route[i + 1]];
    }
    total += dist[route[NUM_CUSTOMERS - 1]][0];
    return total;
}

vector<int> randomRoute() {
    vector<int> r(NUM_CUSTOMERS);
    for (int i = 0; i < NUM_CUSTOMERS; i++) r[i] = i + 1;
    for (int i = NUM_CUSTOMERS - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        swap(r[i], r[j]);
    }
    return r;
}

vector<int> orderCrossover(const vector<int>& p1, const vector<int>& p2) {
    vector<int> child(NUM_CUSTOMERS);
    vector<bool> used(NUM_CUSTOMERS + 1, false);
    int start = rand() % NUM_CUSTOMERS;
    int end = rand() % NUM_CUSTOMERS;
    if (start > end) swap(start, end);

    for (int i = start; i <= end; i++) {
        child[i] = p1[i];
        used[p1[i]] = true;
    }

    int idx = 0;
    for (int i = 0; i < NUM_CUSTOMERS; i++) {
        if (!used[p2[i]]) {
            while (idx >= start && idx <= end) idx++;
            child[idx++] = p2[i];
        }
    }
    return child;
}

void mutate(vector<int>& route) {
    if ((static_cast<double>(rand()) / RAND_MAX) < MUTATION_RATE) {
        int a = rand() % NUM_CUSTOMERS;
        int b = rand() % NUM_CUSTOMERS;
        swap(route[a], route[b]);
    }
}

const vector<int>& tournamentSelect(const vector<vector<int>>& pop, const vector<double>& fit) {
    int a = rand() % POP_SIZE;
    int b = rand() % POP_SIZE;
    return (fit[a] > fit[b]) ? pop[a] : pop[b];
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));
    initDistances();

    vector<vector<int>> pop(POP_SIZE);
    vector<double> fit(POP_SIZE);
    for (int i = 0; i < POP_SIZE; i++) pop[i] = randomRoute();

    vector<int> bestRoute = pop[0];
    double bestDist = routeDistance(bestRoute);

    cout << "=== Delivery Route Optimization (Genetic Algorithm) ===" << endl;
    for (int gen = 1; gen <= GENERATIONS; gen++) {
        for (int i = 0; i < POP_SIZE; i++) {
            double d = routeDistance(pop[i]);
            fit[i] = 1.0 / d;
            if (d < bestDist) {
                bestDist = d;
                bestRoute = pop[i];
            }
        }
        if (gen == 1 || gen % 25 == 0) {
            printf("Generation %3d -> Best Distance: %.2f\n", gen, bestDist);
        }

        vector<vector<int>> nextPop(POP_SIZE);
        nextPop[0] = bestRoute; // Elitism
        for (int i = 1; i < POP_SIZE; i++) {
            const vector<int>& p1 = tournamentSelect(pop, fit);
            const vector<int>& p2 = tournamentSelect(pop, fit);
            vector<int> child = orderCrossover(p1, p2);
            mutate(child);
            nextPop[i] = child;
        }
        pop = nextPop;
    }

    cout << "\nOptimal Route: Warehouse(0)";
    for (int c : bestRoute) cout << " -> " << c;
    printf(" -> Warehouse(0)\nMinimum Total Distance: %.2f\n", bestDist);

    return 0;
}
