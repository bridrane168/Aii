/*
 * ============================================================================
 * 1. Program Title:
 *    Student Project Group Allocation using Constraint Satisfaction (CSP)
 *
 * 2. Problem Statement:
 *    A university must form 3 two-student project teams (P1: WebApp,
 *    P2: AIModel, P3: CloudInfra) from 6 students (Alice, Bob, Charlie, Diana,
 *    Evan, Fiona). Each project requires a specific subset of 4 skills (Web,
 *    AI, Cloud, Database), and each student possesses a subset of those skills.
 *    Allocate 2 unique students to each project such that:
 *      1. The combined skills of the pair cover all skills required by the project.
 *      2. No student participates in more than one project.
 *
 * 3. Objective:
 *    To model team formation with multi-skill coverage and disjoint membership
 *    constraints as a CSP and solve it via Backtracking Search.
 *
 * 4. Algorithm Explanation:
 *    Each of the 3 projects is a CSP variable whose domain consists of all
 *    unordered pairs `(s1, s2)` of unused students (`0 <= s1 < s2 < 6`).
 *    Backtracking iterates through available pairs for project `proj`, tests
 *    `pairCoversSkills(proj, s1, s2)` (logical OR of their skill vectors),
 *    marks both students as used, and recurses to `proj + 1`. If a later
 *    project lacks a valid pair, it unmarks the students and backtracks.
 *
 * 5. AI Concepts:
 *    - Constraint Satisfaction Problem (CSP): Variables (projects), Pairwise
 *      domains (student pairs), Set-cover skill constraints, All-different
 *      student uniqueness constraint.
 *    - Backtracking Search: Reversing earlier group assignments if remaining
 *      students cannot cover later project skills.
 *
 * 6. Searching Technique:
 *    CSP Backtracking Search. It is appropriate because greedily pairing two
 *    versatile students on Project 1 can starve Project 2 or 3 of a critical
 *    skill (such as Database or AI), requiring backtracking to rebalance teams.
 *
 * 7. Step-by-Step Working:
 *    1. Define `projectReqSkills[3][4]` and `studentSkills[6][4]`.
 *    2. Initialize `studentUsed[0..5] = false`, `groupS1[0..2]`, `groupS2[0..2]`.
 *    3. Call `solveAllocation(0, studentUsed, groupS1, groupS2)`:
 *       a. If `proj == 3`, all projects have valid teams -> return true.
 *       b. Loop `s1 = 0..5` (skip if `studentUsed[s1]`), `s2 = s1+1..5` (skip
 *          if `studentUsed[s2]`):
 *          - If `pairCoversSkills(proj, s1, s2)` is true:
 *            * Mark `s1` and `s2` used, record `groupS1[proj]=s1`, `groupS2[proj]=s2`.
 *            * Recurse on `proj + 1`; return true if succeeded.
 *            * Else unmark `s1` and `s2` (backtrack).
 *    4. Print each project and its allocated student pair.
 *
 * 8. Mathematical Formulas:
 *    - Skill Coverage Condition (Boolean OR across skills sk in {0..3}):
 *        For all sk: projectReqSkills[p][sk] == true
 *                    ==> (studentSkills[s1][sk] || studentSkills[s2][sk]) == true
 *    - Number of Candidate Pairs at depth 0: C(S, 2) = S * (S - 1) / 2 = 15
 *
 * 9. Input Format:
 *    None (3 projects, 6 students, and 4x6 / 4x3 skill tables are predefined).
 *
 * 10. Output Format:
 *     Prints each project mapped to its 2 assigned students, or a failure
 *     message if no valid grouping exists.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output:
 *     === Student Project Group Allocation (CSP) ===
 *     Valid Project Allocation Found:
 *       P1 (WebApp) -> Alice & Bob
 *       P2 (AIModel) -> Charlie & Diana
 *       P3 (CloudInfra) -> Evan & Fiona
 *
 * 13. Sample Execution Explanation:
 *     - P1 (Web + Database): Alice (Web) + Bob (Database) covers both ->
 *       assigned to P1.
 *     - P2 (AI + Database): Charlie (AI) + Diana (Database) covers both ->
 *       assigned to P2.
 *     - P3 (Cloud): Evan (Cloud) + Fiona (Web, AI) covers Cloud -> assigned to P3.
 *     - All 6 students are used once and every project's skills are satisfied!
 *
 * 14. Important Variables:
 *     - NUM_PROJECTS (3), NUM_STUDENTS (6).
 *     - projectReqSkills[][]: Boolean matrix of required skills per project.
 *     - studentSkills[][]   : Boolean matrix of skills held by each student.
 *     - studentUsed[]       : Tracks whether each student is already assigned.
 *     - groupS1[], groupS2[]: Stores the two student indices per project.
 *
 * 15. Functions:
 *     - pairCoversSkills(proj, s1, s2):
 *         Checks if `s1` and `s2` together possess every required skill.
 *     - solveAllocation(proj, studentUsed, groupS1, groupS2):
 *         Recursive backtracking CSP solver over disjoint student pairs.
 *     - main():
 *         Initializes tracking vectors, runs solver, and prints team roster.
 *
 * 16. Code Working:
 *     Iterating `s2` from `s1 + 1` avoids checking duplicate reversed pairs
 *     `(s2, s1)` and prevents pairing a student with themselves. `studentUsed`
 *     enforces disjointness across projects in O(1) per check.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(P * S^2) (constant O(1) for P=3, S=6) if first valid
 *                     pair at each project works.
 *     - Average Case: Heavily pruned by `studentUsed` and `pairCoversSkills`.
 *     - Worst Case  : O(S! / (2^P * (S - 2P)!)) combinations of disjoint pairs
 *                     (at most 15 * 6 * 1 = 90 states for S=6, P=3).
 *
 * 18. Space Complexity:
 *     - O(P + S) (constant O(1) for fixed P = 3, S = 6) for `studentUsed`,
 *       `groupS1`, `groupS2`, and recursion stack depth P.
 *
 * 19. Applications:
 *     - University capstone team formation and hackathon squad matching.
 *     - Agile sprint team staffing based on required skill matrices.
 *     - Crew/partner pairing in aviation, nursing, or emergency response.
 *
 * 20. Limitations:
 *     - Assumes fixed group size of exactly 2 students per project.
 *     - Does not optimize student preferences or load balance extra skills.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why does `s2` start at `s1 + 1` in `solveAllocation()`?
 *     A1: Because team pairs are unordered (`{Alice, Bob}` equals `{Bob, Alice}`)
 *         and a student cannot be paired with themselves.
 *     Q2: What happens if Alice were paired with Diana on P1 instead of Bob?
 *     A2: P2 (requiring AI + Database) could still pair Charlie + Bob, so
 *         multiple valid solutions exist; backtracking finds the lexicographically first.
 *     Q3: What if Bob were absent (`studentUsed[1] = true`)?
 *     A3: Only Diana has Database, so P1 and P2 could not both get Database
 *         and the solver would correctly report no valid allocation.
 *     Q4: What are the domains of the CSP variables here?
 *     A4: Pairs of distinct unused students `(s1, s2)`.
 *     Q5: How is skill coverage verified?
 *     A5: For every skill `sk` with `projectReqSkills[proj][sk] == true`, at
 *         least one of `s1` or `s2` must have `studentSkills[*][sk] == true`.
 *     Q6: Why is backtracking necessary in general team formation?
 *     A6: Assigning a multi-skilled student like Fiona too early could leave
 *         another project missing a rare skill.
 *     Q7: How could we represent student skills even faster?
 *     A7: Using a 4-bit integer bitmask per student/project so coverage is a
 *         single bitwise check: `((mask[s1] | mask[s2]) & req[proj]) == req[proj]`.
 *     Q8: What is the difference between `pairCoversSkills` and `studentUsed`?
 *     A8: `pairCoversSkills` enforces capability (unary over pair), while
 *         `studentUsed` enforces exclusivity across projects.
 *
 * 22. Key Takeaway:
 *     CSP Backtracking over candidate pairs enforces both complementary skill
 *     coverage and disjoint group membership automatically.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>

using namespace std;

const int NUM_PROJECTS = 3;
const int NUM_STUDENTS = 6;

// Skills: 0=Web, 1=AI, 2=Cloud, 3=Database
vector<string> projectNames = { "P1 (WebApp)", "P2 (AIModel)", "P3 (CloudInfra)" };
vector<vector<bool>> projectReqSkills = {
    { true,  false, false, true  }, // P1 requires Web + Database
    { false, true,  false, true  }, // P2 requires AI + Database
    { false, false, true,  false }  // P3 requires Cloud
};

vector<string> studentNames = { "Alice", "Bob", "Charlie", "Diana", "Evan", "Fiona" };
vector<vector<bool>> studentSkills = {
    { true,  false, false, false }, // Alice: Web
    { false, false, false, true  }, // Bob: Database
    { false, true,  false, false }, // Charlie: AI
    { false, false, false, true  }, // Diana: Database
    { false, false, true,  false }, // Evan: Cloud
    { true,  true,  false, false }  // Fiona: Web, AI
};

bool pairCoversSkills(int proj, int s1, int s2) {
    for (int sk = 0; sk < 4; sk++) {
        if (projectReqSkills[proj][sk]) {
            if (!studentSkills[s1][sk] && !studentSkills[s2][sk]) {
                return false;
            }
        }
    }
    return true;
}

bool solveAllocation(int proj, vector<bool>& studentUsed,
                     vector<int>& groupS1, vector<int>& groupS2) {
    if (proj == NUM_PROJECTS) {
        return true;
    }

    for (int s1 = 0; s1 < NUM_STUDENTS; s1++) {
        if (studentUsed[s1]) continue;

        for (int s2 = s1 + 1; s2 < NUM_STUDENTS; s2++) {
            if (studentUsed[s2]) continue;

            if (pairCoversSkills(proj, s1, s2)) {
                studentUsed[s1] = true;
                studentUsed[s2] = true;
                groupS1[proj] = s1;
                groupS2[proj] = s2;

                if (solveAllocation(proj + 1, studentUsed, groupS1, groupS2)) {
                    return true;
                }

                studentUsed[s1] = false;
                studentUsed[s2] = false;
            }
        }
    }
    return false;
}

int main() {
    vector<bool> studentUsed(NUM_STUDENTS, false);
    vector<int> groupS1(NUM_PROJECTS, -1);
    vector<int> groupS2(NUM_PROJECTS, -1);

    cout << "=== Student Project Group Allocation (CSP) ===" << endl;
    if (solveAllocation(0, studentUsed, groupS1, groupS2)) {
        cout << "Valid Project Allocation Found:" << endl;
        for (int p = 0; p < NUM_PROJECTS; p++) {
            cout << "  " << projectNames[p] << " -> "
                 << studentNames[groupS1[p]] << " & " << studentNames[groupS2[p]] << endl;
        }
    } else {
        cout << "No valid project allocation satisfies all skill constraints." << endl;
    }

    return 0;
}
