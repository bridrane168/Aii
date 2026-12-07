/*
 * ============================================================================
 * 1. Program Title:
 *    Traffic Signal Timing Optimization using Genetic Algorithm
 *
 * 2. Problem Statement:
 *    An intersection cluster has 4 interconnected traffic signals with known
 *    vehicle arrival volumes (`{45.0, 30.0, 60.0, 25.0}` vehicles/min). Each
 *    signal's green duration must lie between 15 and 60 seconds. Optimize the
 *    4 green signal timings to minimize average vehicle waiting score using a
 *    Genetic Algorithm.
 *
 * 3. Objective:
 *    To apply a Genetic Algorithm with uniform crossover, bounded integer
 *    mutation, and elitism to tune green phase durations proportionally to
 *    traffic demand.
 *
 * 4. Algorithm Explanation:
 *    Each chromosome is a 4-element integer vector `green[0..3]` in `[15, 60]`.
 *    `avgWaitTime()` sums total cycle time `cycle = sum(green[i])` and computes
 *    each phase's red-time fraction `(cycle - green[i]) / cycle` weighted by
 *    `trafficVolume[i]`, returning the average across all 4 signals. Over 60
 *    generations of size 30, tournament selection, uniform crossover (50/50 per
 *    gene), random reset mutation (0.2), and elitism minimize waiting score.
 *
 * 5. AI Concepts:
 *    - Intelligent Transportation Systems (ITS): Adaptive traffic light control.
 *    - Evolutionary Optimization (GA): Searching continuous/integer parameter
 *      combinations `[15..60]^4` to minimize congestion delay.
 *    - Uniform Crossover: Mixing independent timing genes from two parents.
 *
 * 6. Searching Technique:
 *    Evolutionary Metaheuristic Search (Genetic Algorithm). It is appropriate
 *    because exhaustive grid search over `46^4 = 4,477,456` timing vectors
 *    grows exponentially with more intersections, whereas GA converges rapidly.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and initialize 30 chromosomes with random green times in
 *       `[15, 60]`.
 *    2. Evaluate `best` and `bestWait`, and print `Initial Waiting Score`.
 *    3. For `g = 1` to `60`:
 *       a. Copy `best` into `next[0]` (elitism).
 *       b. For `i = 1..29`, pick `p1`, `p2` via tournament (smaller wait wins),
 *          apply uniform crossover per signal, mutate each gene to `[15, 60]`
 *          with probability 0.2, and update `best`/`bestWait`.
 *       c. Replace `pop` with `next`.
 *    4. Print optimal green duration for Signals 1..4 and final waiting score.
 *
 * 8. Mathematical Formulas:
 *    - Cycle Length     : cycle = sum_{i=0}^{3} green[i]
 *    - Red Ratio        : redRatio[i] = (cycle - green[i]) / cycle
 *    - Avg Waiting Score: W = (1 / 4) * sum_{i=0}^{3} (redRatio[i] * trafficVolume[i])
 *
 * 9. Input Format:
 *    None (4 signal traffic volumes and `[15, 60]` bounds are predefined).
 *
 * 10. Output Format:
 *     Prints `Initial Waiting Score`, optimized green duration in seconds for
 *     `Signal 1` through `Signal 4`, and `Optimized Average Waiting Score`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     Initial Waiting Score: 30.08
 *     === Traffic Signal Timing Optimization (GA) ===
 *       Signal 1 Green Duration: 15 sec
 *       Signal 2 Green Duration: 15 sec
 *       Signal 3 Green Duration: 60 sec
 *       Signal 4 Green Duration: 15 sec
 *     Optimized Average Waiting Score: 27.86
 *
 * 13. Sample Execution Explanation:
 *     Signal 3 has the highest arrival rate (60 veh/min), well above Signals
 *     1 (45), 2 (30), and 4 (25). Maximizing Signal 3 to `MAX_GREEN = 60`
 *     while shrinking Signals 1, 2, and 4 to `MIN_GREEN = 15` reduces total
 *     cycle length to 105s, giving Signal 3 57.1% green share and yielding
 *     the minimum average waiting score of `27.86`.
 *
 * 14. Important Variables:
 *     - SIGNALS (4), MIN_GREEN (15), MAX_GREEN (60), POP_SIZE (30), GENERATIONS (60).
 *     - trafficVolume[]: Arrival rates `{45.0, 30.0, 60.0, 25.0}` veh/min.
 *     - pop[][]        : Population of 30 green-time vectors.
 *     - best[]         : Green-duration vector with lowest waiting score.
 *     - bestWait       : Minimum average waiting score achieved.
 *
 * 15. Functions:
 *     - avgWaitTime(green): Computes red-time-weighted average waiting score.
 *     - main(): Runs the GA loop and prints the optimized signal timings.
 *
 * 16. Code Working:
 *     Uniform crossover flips a coin per signal (`rand() % 2 == 0`) to mix
 *     timings independently. Mutation clamps naturally by generating a fresh
 *     random integer in `[MIN_GREEN, MAX_GREEN]`. Fixed the earlier output bug
 *     `(s << 1)` to `(s + 1)` so signals print as `Signal 1..Signal 4`.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(G * P * S), where G = 60 generations,
 *       P = 30 individuals, and S = 4 signals.
 *
 * 18. Space Complexity:
 *     - O(P * S) for storing the population of 30 4-signal schedules.
 *
 * 19. Applications:
 *     - Smart city adaptive traffic signal timing (SCATS/SCOOT-like control).
 *     - Highway ramp metering and toll-booth lane green-time scheduling.
 *     - Queueing delay minimization at multi-way junctions.
 *
 * 20. Limitations:
 *     - Simplified red-ratio waiting formula ignores yellow/all-red clearance
 *       intervals and Webster's saturation overflow term when green is too short.
 *     - Because the formula rewards larger `(green / cycle)` for high-volume
 *       roads without penalizing long cycle lengths, high-volume signals hit 60s
 *       and low-volume signals hit 15s.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why does `Signal 3` get the maximum green duration (60s)?
 *     A1: Because Signal 3 has the highest arrival rate (60 vehicles/min), so
 *         maximizing its green share reduces the largest contributor to delay.
 *     Q2: Why are Signal 2 and Signal 4 pushed down to 15s?
 *     A2: Shortening low-volume green phases shrinks total `cycle`, which
 *         increases the green fraction `green[i]/cycle` for busy roads.
 *     Q3: What is Uniform Crossover?
 *     A3: Each gene `s` of the child is chosen independently with 50%
 *         probability from parent 1 or parent 2, rather than splitting at one cut.
 *     Q4: What bounds constrain each signal's green duration?
 *     A4: `MIN_GREEN = 15` seconds and `MAX_GREEN = 60` seconds.
 *     Q5: How does `avgWaitTime()` calculate `redRatio`?
 *     A5: `redRatio = (cycle - green[i]) / cycle`, representing the fraction of
 *         the cycle during which signal `i` is red.
 *     Q6: Why is `MIN_GREEN = 15` needed?
 *     A6: Without a minimum bound, low-volume roads could be starved at 0s
 *         (always red), which is unsafe and unrealistic.
 *     Q7: How does this GA compare to P35 (PSO for Traffic Signals)?
 *     A7: This GA optimizes integer seconds in `[15, 60]`, whereas P35 uses
 *         continuous floating-point velocities and positions.
 *     Q8: What happens if all 4 roads had equal traffic volume?
 *     A8: Any vector with equal green times `(g, g, g, g)` yields `redRatio = 0.75`
 *         and identical waiting score `0.75 * volume`.
 *
 * 22. Key Takeaway:
 *     Genetic Algorithms tune intersection green-phase durations to match
 *     traffic volumes, cutting overall vehicle waiting time within safe bounds.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <ctime>

using namespace std;

const int SIGNALS = 4;
const int MIN_GREEN = 15, MAX_GREEN = 60;
const int POP_SIZE = 30, GENERATIONS = 60;

vector<double> trafficVolume = { 45.0, 30.0, 60.0, 25.0 }; // vehicles/min

double avgWaitTime(const vector<int>& green) {
    int cycle = 0;
    for (int g : green) cycle += g;
    double wait = 0.0;
    for (int i = 0; i < SIGNALS; i++) {
        double redRatio = static_cast<double>(cycle - green[i]) / cycle;
        wait += redRatio * trafficVolume[i];
    }
    return wait / SIGNALS;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<int>> pop(POP_SIZE, vector<int>(SIGNALS));
    for (int i = 0; i < POP_SIZE; i++) {
        for (int s = 0; s < SIGNALS; s++) {
            pop[i][s] = MIN_GREEN + (rand() % (MAX_GREEN - MIN_GREEN + 1));
        }
    }

    vector<int> best = pop[0];
    double bestWait = avgWaitTime(best);
    printf("Initial Waiting Score: %.2f\n", bestWait);

    for (int g = 1; g <= GENERATIONS; g++) {
        vector<vector<int>> next(POP_SIZE, vector<int>(SIGNALS));
        next[0] = best;
        for (int i = 1; i < POP_SIZE; i++) {
            int a = rand() % POP_SIZE, b = rand() % POP_SIZE;
            const vector<int>& p1 = (avgWaitTime(pop[a]) <= avgWaitTime(pop[b])) ? pop[a] : pop[b];
            a = rand() % POP_SIZE;
            b = rand() % POP_SIZE;
            const vector<int>& p2 = (avgWaitTime(pop[a]) <= avgWaitTime(pop[b])) ? pop[a] : pop[b];

            vector<int> child(SIGNALS);
            for (int s = 0; s < SIGNALS; s++) {
                child[s] = (rand() % 2 == 0) ? p1[s] : p2[s];
                if ((static_cast<double>(rand()) / RAND_MAX) < 0.2) {
                    child[s] = MIN_GREEN + (rand() % (MAX_GREEN - MIN_GREEN + 1));
                }
            }
            next[i] = child;
            double w = avgWaitTime(child);
            if (w < bestWait) {
                bestWait = w;
                best = child;
            }
        }
        pop = next;
    }

    cout << "=== Traffic Signal Timing Optimization (GA) ===" << endl;
    for (int s = 0; s < SIGNALS; s++) {
        cout << "  Signal " << (s + 1) << " Green Duration: " << best[s] << " sec" << endl;
    }
    printf("Optimized Average Waiting Score: %.2f\n", bestWait);

    return 0;
}
