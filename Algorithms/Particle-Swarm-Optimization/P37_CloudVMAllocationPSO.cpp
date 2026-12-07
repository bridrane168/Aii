/*
 * ============================================================================
 * 1. Program Title:
 *    Cloud Virtual Machine (VM) Resource Allocation using PSO
 *
 * 2. Problem Statement:
 *    A cloud data center manages 10 Virtual Machines (VMs) each with CPU
 *    capacity 100 units and 20 incoming tasks with random CPU demands in
 *    `[15, 39]`. Assign every task to a VM to minimize CPU load imbalance
 *    across VMs while heavily penalizing VM CPU overloads using PSO.
 *
 * 3. Objective:
 *    To apply Particle Swarm Optimization (PSO) with nearest-integer VM
 *    decoding to balance cloud workloads evenly within capacity limits.
 *
 * 4. Algorithm Explanation:
 *    Each particle position is a 20D vector `pos[i][0..19]` in `[0.0, 9.0]`,
 *    where `llround(pos[t])` maps task `t` to a VM in `0..9`. `fitness()`
 *    computes total CPU used on each VM, sums absolute deviation from the
 *    mean load (`imbalance`), and adds `100.0 * (used[v] - 100)` for any
 *    overloaded VM. Over 60 iterations of 25 particles, PSO updates velocities
 *    and positions to discover well-balanced, overload-free allocations.
 *
 * 5. AI Concepts:
 *    - Swarm Intelligence (PSO): Decentralized swarm search over 20D space.
 *    - Load Balancing & Capacity Constraints: Minimizing Mean Absolute
 *      Deviation (MAD) plus steep overload penalties.
 *    - Continuous-to-Discrete Mapping: Rounding positions via `llround()`.
 *
 * 6. Searching Technique:
 *    Swarm Intelligence Metaheuristic Search (PSO with integer rounding).
 *    It is appropriate for large-scale cloud task allocation (`10^20` states)
 *    where exhaustive search is impossible.
 *
 * 7. Step-by-Step Working:
 *    1. Seed RNG and generate `taskCpu[0..19]` in `[15, 39]`.
 *    2. Initialize 25 particles (`pos` in `[0, 9]`, `vel` in `[-1, 1]`),
 *       `pBest`, and `gBest`.
 *    3. For `it = 1` to `60`:
 *       a. Update velocity and clamped position (`[0, 9]`) per dimension.
 *       b. Compute `val = fitness(pos[i])` using `llround()` decoding.
 *       c. Update `pBest[i]` and `gBest` whenever `val` improves.
 *    4. Decode `gBest`, print each VM's (`VM 1..VM 10`) CPU load out of 100,
 *       and print the `Optimized Imbalance Score`.
 *
 * 8. Mathematical Formulas:
 *    - VM Assignment  : vm(t) = clamp(llround(pos[t]), 0, VMS - 1)
 *    - Mean Load      : avg = (1 / 10) * sum_{v=0}^{9} used[v]
 *    - Imbalance Score: imb = sum_{v=0}^{9} |used[v] - avg|
 *    - Penalty        : penalty = sum_{v=0}^{9} max(0, used[v] - 100) * 100.0
 *    - Fitness        : F(pos) = imb + penalty
 *
 * 9. Input Format:
 *    None (20 task CPU loads are randomly generated in `[15, 39]`).
 *
 * 10. Output Format:
 *     Prints `VM 1..VM 10 -> CPU Load: <used> / 100` and `Optimized Imbalance Score`.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies due to random seed):
 *     === Cloud VM Resource Allocation (PSO) ===
 *       VM 1 -> CPU Load: 56 / 100
 *       VM 2 -> CPU Load: 52 / 100
 *       VM 3 -> CPU Load: 51 / 100
 *       VM 4 -> CPU Load: 55 / 100
 *       VM 5 -> CPU Load: 58 / 100
 *       VM 6 -> CPU Load: 51 / 100
 *       VM 7 -> CPU Load: 59 / 100
 *       VM 8 -> CPU Load: 56 / 100
 *       VM 9 -> CPU Load: 52 / 100
 *       VM 10 -> CPU Load: 50 / 100
 *     Optimized Imbalance Score: 24.00
 *
 * 13. Sample Execution Explanation:
 *     All 20 tasks total ~540 CPU units (average ~54 per VM). PSO pulls
 *     particle coordinates toward balanced assignments so no VM exceeds 100
 *     (penalty = 0) and all VMs sit tightly around ~50-59 CPU units.
 *
 * 14. Important Variables:
 *     - VMS (10), TASKS (20), CAP (100), SWARM (25), ITERS (60).
 *     - taskCpu[20]   : CPU demand of each task.
 *     - pos[][], vel[][]: Particle positions and velocities.
 *     - pBest[][], gBest[]: Personal best and global best vectors.
 *
 * 15. Functions:
 *     - fitness(pos): Decodes VM indices, computes MAD imbalance + overload penalty.
 *     - main(): Generates tasks, runs 60 PSO iterations, displays VM loads.
 *
 * 16. Code Working:
 *     `llround(pos[t])` maps continuous values cleanly to `0..9`, clamped to
 *     `[0, VMS - 1]`. Fixed the earlier output bug `(v << 1)` to `(v + 1)` so
 *     VMs print as `VM 1..VM 10`.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(T * S * (K + V)), where T = 60, S = 25,
 *       K = 20 tasks, and V = 10 VMs.
 *
 * 18. Space Complexity:
 *     - O(S * K + V) for swarm position/velocity/pBest matrices and VM loads.
 *
 * 19. Applications:
 *     - Cloud VM consolidation and container orchestration.
 *     - Distributed web/microservice load balancing.
 *     - Edge/fog computing task offloading.
 *
 * 20. Limitations:
 *     - Evaluates single-resource (CPU) capacity only.
 *     - Discrete VM IDs lack natural spatial ordering, which can slow fine-tuning
 *       compared to discrete GA (P28).
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: How is load imbalance measured in `fitness()`?
 *     A1: Using Mean Absolute Deviation sum: `sum_{v=0}^{9} |used[v] - avg|`.
 *     Q2: Why is `penalty` multiplied by `100.0`?
 *     A2: So exceeding `CAP = 100` dominates the objective, forcing PSO to
 *         eliminate VM overloads before balancing loads.
 *     Q3: Why is `llround()` used instead of `(int)` truncation?
 *     A3: Truncation `(int)` biases away from the upper endpoint `9` (only exact
 *         `9.0` maps to `9`), whereas `llround()` gives balanced intervals.
 *     Q4: What do `pBest` and `gBest` do in cloud allocation?
 *     A4: `pBest[i]` remembers particle `i`'s best allocation; `gBest` shares
 *         the whole swarm's least-imbalanced allocation.
 *     Q5: How does this differ from P28 (Cloud VM GA)?
 *     A5: P28 uses integer chromosomes with crossover/mutation; P37 uses
 *         continuous PSO velocities and rounding.
 *     Q6: What is the role of clamping `pos[i][t]` to `[0.0, 9.0]`?
 *     A6: Keeps coordinates inside the valid VM index range `[0, VMS - 1]`.
 *     Q7: If all 10 VMs have identical CPU load `54`, what is the score?
 *     A7: Imbalance = 0 and penalty = 0, so `fitness = 0.00`.
 *     Q8: Can PSO handle heterogeneous VM capacities?
 *     A8: Yes, by replacing constant `CAP` with an array `cap[v]`.
 *
 * 22. Key Takeaway:
 *     PSO balances cloud VM CPU workloads by combining continuous swarm search
 *     with nearest-integer VM decoding and overload penalties.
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

const int VMS = 10, TASKS = 20, CAP = 100, SWARM = 25, ITERS = 60;
vector<int> taskCpu(TASKS);

double fitness(const vector<double>& pos) {
    vector<int> used(VMS, 0);
    for (int t = 0; t < TASKS; t++) {
        int vm = max(0, min(VMS - 1, static_cast<int>(llround(pos[t]))));
        used[vm] += taskCpu[t];
    }
    double avg = 0.0, penalty = 0.0;
    for (int v = 0; v < VMS; v++) {
        avg += used[v];
        if (used[v] > CAP) {
            penalty += (used[v] - CAP) * 100.0;
        }
    }
    avg /= VMS;
    double imb = 0.0;
    for (int v = 0; v < VMS; v++) {
        imb += abs(used[v] - avg);
    }
    return imb + penalty;
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    for (int t = 0; t < TASKS; t++) {
        taskCpu[t] = 15 + (rand() % 25);
    }

    vector<vector<double>> pos(SWARM, vector<double>(TASKS));
    vector<vector<double>> vel(SWARM, vector<double>(TASKS));
    vector<vector<double>> pBest(SWARM, vector<double>(TASKS));
    vector<double> pBestVal(SWARM);
    vector<double> gBest(TASKS);
    double gBestVal = 1e9;

    for (int i = 0; i < SWARM; i++) {
        for (int t = 0; t < TASKS; t++) {
            pos[i][t] = (static_cast<double>(rand()) / RAND_MAX) * (VMS - 1);
            vel[i][t] = ((static_cast<double>(rand()) / RAND_MAX) - 0.5) * 2.0;
            pBest[i][t] = pos[i][t];
        }
        pBestVal[i] = fitness(pos[i]);
        if (pBestVal[i] < gBestVal) {
            gBestVal = pBestVal[i];
            gBest = pBest[i];
        }
    }

    for (int it = 1; it <= ITERS; it++) {
        for (int i = 0; i < SWARM; i++) {
            for (int t = 0; t < TASKS; t++) {
                double r1 = static_cast<double>(rand()) / RAND_MAX;
                double r2 = static_cast<double>(rand()) / RAND_MAX;
                vel[i][t] = 0.7 * vel[i][t]
                          + 1.5 * r1 * (pBest[i][t] - pos[i][t])
                          + 1.5 * r2 * (gBest[t] - pos[i][t]);
                pos[i][t] = max(0.0, min(static_cast<double>(VMS - 1), pos[i][t] + vel[i][t]));
            }
            double val = fitness(pos[i]);
            if (val < pBestVal[i]) {
                pBestVal[i] = val;
                pBest[i] = pos[i];
            }
            if (val < gBestVal) {
                gBestVal = val;
                gBest = pos[i];
            }
        }
    }

    cout << "=== Cloud VM Resource Allocation (PSO) ===" << endl;
    vector<int> used(VMS, 0);
    for (int t = 0; t < TASKS; t++) {
        used[max(0, min(VMS - 1, static_cast<int>(llround(gBest[t]))))] += taskCpu[t];
    }
    for (int v = 0; v < VMS; v++) {
        cout << "  VM " << (v + 1) << " -> CPU Load: " << used[v] << " / " << CAP << endl;
    }
    printf("Optimized Imbalance Score: %.2f\n", gBestVal);

    return 0;
}
