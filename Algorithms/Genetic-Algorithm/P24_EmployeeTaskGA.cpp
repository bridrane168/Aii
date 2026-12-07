/*
 * ============================================================================
 * 1. Program Title:
 *    Employee-Task Assignment Optimization using Genetic Algorithm
 *
 * 2. Problem Statement:
 *    An IT company has 8 employees and 8 software development tasks. A matrix
 *    `score[emp][task]` gives the productivity score of assigning `task` to
 *    `emp`. Assign exactly one unique task to each employee to maximize total
 *    team productivity using a Genetic Algorithm.
 *
 * 3. Objective:
 *    To solve the 1-to-1 Linear Assignment Problem using a permutation-based
 *    Genetic Algorithm with Tournament Selection, Order Crossover (OX), Swap
 *    Mutation, and Elitism.
 *
 * 4. Algorithm Explanation:
 *    Each chromosome is a permutation of `{0..7}`, where `chrom[emp]` is the
 *    task assigned to employee `emp` (ensuring every task is assigned once).
 *    Over `GENERATIONS = 80` iterations, a population of 30 permutations is
 *    evaluated via `fitness()`, ranked by binary tournament selection, crossed
 *    using Order Crossover (OX), mutated via Swap Mutation (rate 0.25), and
 *    preserved via elitism (`next[0] = best`).
 *
 * 5. AI Concepts:
 *    - Evolutionary Optimization (Genetic Algorithm): Searching 8! = 40,320
 *      permutations via selection, crossover, and mutation.
 *    - Permutation Chromosome Representation: Implicitly enforces the 1-to-1
 *      matching constraint.
 *    - Elitism: Guarantees monotonically non-decreasing best fitness.
 *
 * 6. Searching Technique:
 *    Evolutionary Metaheuristic Search (Genetic Algorithm). It is appropriate
 *    for combinatorial assignment problems as it scales smoothly to larger
 *    team sizes without exploring all N! permutations.
 *
 * 7. Step-by-Step Working:
 *    1. Seed the random generator and initialize 30 random permutations of 0..7.
 *    2. Track `best` and `bestFit`.
 *    3. For `g = 1` to `80`:
 *       a. Compute `fit[i] = fitness(pop[i])` for all 30 chromosomes and
 *          update `best`/`bestFit`.
 *       b. Place `best` into `next[0]` (elitism).
 *       c. For `i = 1..29`, pick two parents via binary tournament, generate a
 *          child via `orderCrossover()`, apply `mutate()`, and store in `next[i]`.
 *       d. Replace `pop` with `next`.
 *    4. Print each Employee (1..8) -> Task (1..8) and its score, plus the
 *       maximum total productivity score.
 *
 * 8. Mathematical Formulas:
 *    - Fitness Function:
 *        Fitness(chrom) = sum_{emp=0}^{N-1} score[emp][chrom[emp]]
 *    - Constraint: `chrom` is a bijection on `{0, 1, ..., N - 1}`.
 *
 * 9. Input Format:
 *    None (8x8 productivity matrix `score` is predefined).
 *
 * 10. Output Format:
 *     Prints each Employee (1..8) mapped to Task (1..8) with its individual
 *     score, followed by the Maximum Total Productivity Score.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output (representative run; varies slightly due to random seed):
 *     === Employee-Task Assignment (Genetic Algorithm) ===
 *       Employee 1 -> Task 1 (Score: 9)
 *       Employee 2 -> Task 6 (Score: 9)
 *       Employee 3 -> Task 3 (Score: 9)
 *       Employee 4 -> Task 4 (Score: 9)
 *       Employee 5 -> Task 5 (Score: 9)
 *       Employee 6 -> Task 2 (Score: 9)
 *       Employee 7 -> Task 7 (Score: 9)
 *       Employee 8 -> Task 8 (Score: 9)
 *     Maximum Total Productivity Score: 72
 *
 * 13. Sample Execution Explanation:
 *     Notice every employee has a task with maximum score 9 on distinct tasks:
 *     Emp1->T1(9), Emp2->T6(9), Emp3->T3(9), Emp4->T4(9), Emp5->T5(9),
 *     Emp6->T2(9), Emp7->T7(9), Emp8->T8(9), giving theoretical maximum 8*9=72.
 *     GA quickly combines high-scoring gene assignments to reach 72 (or near 72).
 *
 * 14. Important Variables:
 *     - N (8), POP_SIZE (30), GENERATIONS (80).
 *     - score[8][8]: Productivity score matrix.
 *     - pop[][]    : Population of 30 employee-task permutations.
 *     - best[]     : Highest-scoring permutation found.
 *     - bestFit    : Maximum total productivity score found.
 *
 * 15. Functions:
 *     - fitness(chrom): Sums `score[emp][chrom[emp]]` across all 8 employees.
 *     - randomPerm(): Generates a random valid permutation of 0..7.
 *     - orderCrossover(p1, p2): Combines two permutations via OX without duplicates.
 *     - mutate(c): Swaps two task assignments with probability 0.25.
 *     - main(): Executes the GA loop and prints the final assignment.
 *
 * 16. Code Working:
 *     Because `chrom` is a permutation, Order Crossover and Swap Mutation
 *     never assign the same task to two employees. Fixed the earlier output
 *     bug `(emp << 1)` and `(best[emp] << 1)` to `(emp + 1)` and
 *     `(best[emp] + 1)` so employees and tasks display 1..8 cleanly.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(G * P * N), where G = 80 generations,
 *       P = 30 individuals, and N = 8 employees/tasks.
 *
 * 18. Space Complexity:
 *     - O(P * N + N^2) for the population matrix and 8x8 score table.
 *
 * 19. Applications:
 *     - HR workforce-to-project and task allocation.
 *     - Machine-to-job assignment in manufacturing.
 *     - Taxi/driver-to-passenger dispatch matching.
 *
 * 20. Limitations:
 *     - Stochastic search: not guaranteed to reach the exact optimum on every
 *       run for massive N, whereas the deterministic Hungarian Algorithm solves
 *       exact 1-to-1 linear assignment in O(N^3).
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What does index `i` and value `chrom[i]` represent in a chromosome?
 *     A1: Index `i` is the employee (`0..7`), and `chrom[i]` is the task
 *         assigned to that employee.
 *     Q2: Why is permutation encoding ideal for 1-to-1 assignment?
 *     A2: It guarantees every employee gets a unique task and every task is
 *         assigned to exactly one employee.
 *     Q3: Why is Order Crossover used instead of single-point crossover?
 *     A3: Single-point crossover can assign the same task to two employees;
 *         Order Crossover preserves valid permutations.
 *     Q4: What is the theoretical maximum productivity score in this matrix?
 *     A4: 72 (8 employees x score 9 each, all on distinct tasks).
 *     Q5: What deterministic algorithm guarantees the exact optimum in O(N^3)?
 *     A5: The Hungarian (Kuhn-Munkres) Algorithm.
 *     Q6: Why use GA if the Hungarian Algorithm exists?
 *     A6: GA easily extends to non-linear team interactions or extra constraints
 *         where the Hungarian Algorithm no longer applies.
 *     Q7: How does Swap Mutation work?
 *     A7: With probability 0.25, two randomly chosen employees exchange tasks.
 *     Q8: What does `next[0] = best` achieve?
 *     A8: Elitism, ensuring the highest productivity assignment found so far is
 *         retained into the next generation.
 *
 * 22. Key Takeaway:
 *     Permutation-encoded Genetic Algorithms solve 1-to-1 assignment problems
 *     by evolving valid bijections toward maximum total compatibility score.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>
#include <algorithm>

using namespace std;

const int N = 8;
const int POP_SIZE = 30;
const int GENERATIONS = 80;

vector<vector<int>> score = {
    { 9, 4, 6, 3, 7, 5, 8, 2 },
    { 5, 8, 4, 7, 6, 9, 3, 5 },
    { 6, 5, 9, 4, 8, 3, 7, 6 },
    { 4, 7, 5, 9, 3, 6, 8, 4 },
    { 8, 3, 7, 5, 9, 4, 6, 7 },
    { 3, 9, 6, 8, 4, 7, 5, 8 },
    { 7, 6, 8, 4, 5, 8, 9, 3 },
    { 5, 4, 3, 6, 7, 5, 4, 9 }
};

int fitness(const vector<int>& chrom) {
    int total = 0;
    for (int emp = 0; emp < N; emp++) {
        total += score[emp][chrom[emp]];
    }
    return total;
}

vector<int> randomPerm() {
    vector<int> p(N);
    for (int i = 0; i < N; i++) p[i] = i;
    for (int i = N - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        swap(p[i], p[j]);
    }
    return p;
}

vector<int> orderCrossover(const vector<int>& p1, const vector<int>& p2) {
    vector<int> child(N);
    vector<bool> used(N, false);
    int s = rand() % N;
    int e = rand() % N;
    if (s > e) swap(s, e);

    for (int i = s; i <= e; i++) {
        child[i] = p1[i];
        used[p1[i]] = true;
    }

    int idx = 0;
    for (int i = 0; i < N; i++) {
        if (!used[p2[i]]) {
            while (idx >= s && idx <= e) idx++;
            child[idx++] = p2[i];
        }
    }
    return child;
}

void mutate(vector<int>& c) {
    if ((static_cast<double>(rand()) / RAND_MAX) < 0.25) {
        int a = rand() % N;
        int b = rand() % N;
        swap(c[a], c[b]);
    }
}

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<vector<int>> pop(POP_SIZE);
    for (int i = 0; i < POP_SIZE; i++) pop[i] = randomPerm();

    vector<int> best = pop[0];
    int bestFit = fitness(best);

    for (int g = 1; g <= GENERATIONS; g++) {
        vector<int> fit(POP_SIZE);
        for (int i = 0; i < POP_SIZE; i++) {
            fit[i] = fitness(pop[i]);
            if (fit[i] > bestFit) {
                bestFit = fit[i];
                best = pop[i];
            }
        }
        vector<vector<int>> next(POP_SIZE);
        next[0] = best;
        for (int i = 1; i < POP_SIZE; i++) {
            int a = rand() % POP_SIZE, b = rand() % POP_SIZE;
            const vector<int>& p1 = (fit[a] > fit[b]) ? pop[a] : pop[b];
            a = rand() % POP_SIZE;
            b = rand() % POP_SIZE;
            const vector<int>& p2 = (fit[a] > fit[b]) ? pop[a] : pop[b];
            vector<int> child = orderCrossover(p1, p2);
            mutate(child);
            next[i] = child;
        }
        pop = next;
    }

    cout << "=== Employee-Task Assignment (Genetic Algorithm) ===" << endl;
    for (int emp = 0; emp < N; emp++) {
        cout << "  Employee " << (emp + 1) << " -> Task " << (best[emp] + 1)
             << " (Score: " << score[emp][best[emp]] << ")" << endl;
    }
    cout << "Maximum Total Productivity Score: " << bestFit << endl;

    return 0;
}
