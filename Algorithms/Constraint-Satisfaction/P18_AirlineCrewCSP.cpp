/*
 * ============================================================================
 * 1. Program Title:
 *    Airline Crew Assignment System using Constraint Satisfaction (CSP)
 *
 * 2. Problem Statement:
 *    An airline must assign 3 available crew combinations (Crew A, Crew B,
 *    Crew C) to 4 scheduled flights (F1..F4) with specific time windows,
 *    flight durations, and domestic/international qualification needs.
 *    Satisfy all constraints:
 *      1. Crew must hold international qualification if the flight requires it.
 *      2. The same crew cannot be assigned to two time-overlapping flights.
 *      3. Total duty hours assigned to any crew must not exceed `maxDutyHours`.
 *
 * 3. Objective:
 *    To formulate airline crew rostering as a CSP with qualification, temporal
 *    non-overlap, and cumulative duty-hour constraints, and solve it via
 *    Backtracking Search.
 *
 * 4. Algorithm Explanation:
 *    Each flight `0..3` is a CSP variable with domain `{Crew A, Crew B, Crew C}`.
 *    Backtracking attempts to assign a crew `c` to flight `flightIdx`. Before
 *    recursing, `isValid()` checks: (a) international qualification match,
 *    (b) interval non-overlap against earlier flights assigned to `c`, and
 *    (c) cumulative flight duration <= `maxDutyHours[c]`. If a later flight
 *    cannot be staffed, the solver backtracks and tries another crew.
 *
 * 5. AI Concepts:
 *    - Constraint Satisfaction Problem (CSP): Heterogeneous constraints mixing
 *      unary qualifications, binary temporal intervals, and resource limits.
 *    - Interval Overlap Detection: `start1 < end2 && start2 < end1`.
 *    - Backtracking Search: Incremental validation and reversal on dead ends.
 *
 * 6. Searching Technique:
 *    CSP Backtracking Search. It is appropriate because temporal overlaps and
 *    duty-hour ceilings couple flights together, making greedy assignment prone
 *    to leaving international or long flights unstaffed.
 *
 * 7. Step-by-Step Working:
 *    1. Define flight schedules (`startHour`, `endHour`, `duration`, `intlRequired`)
 *       and crew attributes (`intlQualified`, `maxDutyHours`).
 *    2. Initialize `assignedCrew[0..3] = -1`.
 *    3. Call `solveCrewCSP(0, assignedCrew)`:
 *       a. If `flightIdx == 4`, all flights are assigned -> return true.
 *       b. For `c = 0` to `2`:
 *          - Validate `isValid(flightIdx, c, assignedCrew)`.
 *          - If valid, assign `assignedCrew[flightIdx] = c` and recurse.
 *          - On failure, reset `assignedCrew[flightIdx] = -1` (backtrack).
 *    4. Print each flight's schedule and its assigned crew.
 *
 * 8. Mathematical Formulas:
 *    - Interval Overlap Condition (half-open intervals `[start, end)`):
 *        Overlap(f1, f2) <==> (startHour[f1] < endHour[f2]) && (startHour[f2] < endHour[f1])
 *    - Duty Hour Limit:
 *        sum_{f : assignedCrew[f] == c} duration[f] <= maxDutyHours[c]
 *
 * 9. Input Format:
 *    None (4 flights and 3 crews with qualifications/limits are predefined).
 *
 * 10. Output Format:
 *     Lists each flight with its time window, duration, and assigned crew,
 *     or prints an unsatisfiability message.
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output:
 *     === Airline Crew Assignment (CSP) ===
 *     Valid Crew Assignment Found:
 *       F1 (DEL-BOM) [8:00-10:00, 2h] -> Crew A
 *       F2 (DEL-DXB) [9:00-13:00, 4h] -> Crew B
 *       F3 (BOM-BLR) [11:00-13:00, 2h] -> Crew A
 *       F4 (BLR-SIN) [14:00-18:00, 4h] -> Crew C
 *
 * 13. Sample Execution Explanation:
 *     - F1 (08-10, Domestic): Crew A is eligible (2h <= 6h).
 *     - F2 (09-13, Intl): Crew A lacks intl qualification -> Crew B takes it
 *       (4h <= 6h).
 *     - F3 (11-13, Domestic): Crew A has no overlap with F1 (10 <= 11) and
 *       total hours = 2+2 = 4h <= 6h -> Crew A.
 *     - F4 (14-18, Intl): Crew A is not intl-qualified; Crew B would reach
 *       4+4 = 8h > 6h; Crew C is intl-qualified with 4h <= 8h -> Crew C.
 *
 * 14. Important Variables:
 *     - NUM_FLIGHTS (4), NUM_CREWS (3).
 *     - startHour[], endHour[], duration[], intlRequired[]: Flight attributes.
 *     - crewNames[], intlQualified[], maxDutyHours[]      : Crew attributes.
 *     - assignedCrew[] : Crew index (0..2) assigned to each flight.
 *
 * 15. Functions:
 *     - flightsOverlap(f1, f2): Returns true if two flights overlap in time.
 *     - isValid(flightIdx, crewIdx, assignedCrew): Checks qualification,
 *       non-overlap, and duty-hour limit for assigning `crewIdx`.
 *     - solveCrewCSP(flightIdx, assignedCrew): Recursive backtracking solver.
 *     - main(): Calls solver and displays the valid crew roster.
 *
 * 16. Code Working:
 *     `flightsOverlap()` uses strict `<` comparisons so back-to-back flights
 *     ending at 10:00 and starting at 10:00 (or 11:00) do not overlap.
 *     `isValid()` accumulates hours across `prev < flightIdx` assigned to the
 *     same crew and rejects if `totalHours > maxDutyHours[crewIdx]`.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(F^2) (constant O(1) for F=4, C=3).
 *     - Average Case: Much less than O(C^F) due to qualification, overlap, and
 *                     duty-hour pruning.
 *     - Worst Case  : O(F * C^F), where F = 4 flights and C = 3 crews.
 *
 * 18. Space Complexity:
 *     - O(F + C) (constant O(1) for fixed F = 4, C = 3) for schedule vectors
 *       and recursion depth F.
 *
 * 19. Applications:
 *     - Commercial airline pilot and cabin crew pairing/rostering.
 *     - Railway, bus, and delivery driver shift scheduling.
 *     - Field service technician dispatch with certifications.
 *
 * 20. Limitations:
 *     - Does not model airport location continuity (whether a crew physically
 *       lands at BOM in time to depart from BOM, though F1->F3 happens to match
 *       DEL-BOM -> BOM-BLR!).
 *     - Does not include mandatory minimum rest buffers between flights.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: How does `flightsOverlap(f1, f2)` detect time conflicts?
 *     A1: Two intervals `[s1, e1)` and `[s2, e2)` overlap iff `s1 < e2 && s2 < e1`.
 *     Q2: Why can F1 (08:00-10:00) and F3 (11:00-13:00) share Crew A?
 *     A2: Because `11 < 10` is false, so they do not overlap, and `2 + 2 = 4 <= 6`.
 *     Q3: Why couldn't Crew B take both F2 (4h) and F4 (4h)?
 *     A3: Because Crew B's `maxDutyHours` is 6h, and `4 + 4 = 8h > 6h`.
 *     Q4: Why couldn't Crew A take F2 or F4?
 *     A4: Both F2 and F4 have `intlRequired = true`, while Crew A has
 *         `intlQualified = false`.
 *     Q5: What are the domains and constraints in this CSP?
 *     A5: Domain for each flight is `{Crew A, Crew B, Crew C}`; constraints are
 *         qualification (unary), non-overlap (binary), and duty hours (resource).
 *     Q6: What happens if a crew finishes a flight at 10:00 and starts another
 *         at 10:00?
 *     A6: Strict `<` (`10 < 10` is false) treats touching endpoints as non-overlapping.
 *     Q7: How does backtracking help if a crew's hours run out on flight 4?
 *     A7: The solver can undo earlier assignments and shift flights to Crew C.
 *     Q8: What if all crews had `maxDutyHours = 3`?
 *     A8: 4-hour flights F2 and F4 could not be assigned, and the solver would
 *         report no valid assignment exists.
 *
 * 22. Key Takeaway:
 *     CSP Backtracking cleanly handles multi-constraint rostering problems
 *     combining skills, time-interval conflicts, and cumulative resource caps.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>

using namespace std;

const int NUM_FLIGHTS = 4;
const int NUM_CREWS = 3;

vector<string> flightNames = { "F1 (DEL-BOM)", "F2 (DEL-DXB)", "F3 (BOM-BLR)", "F4 (BLR-SIN)" };
vector<int> startHour = { 8,  9, 11, 14 };
vector<int> endHour = { 10, 13, 13, 18 };
vector<int> duration = { 2,  4,  2,  4 };
vector<bool> intlRequired = { false, true, false, true };

vector<string> crewNames = { "Crew A", "Crew B", "Crew C" };
vector<bool> intlQualified = { false, true, true };
vector<int> maxDutyHours = { 6, 6, 8 };

bool flightsOverlap(int f1, int f2) {
    return startHour[f1] < endHour[f2] && startHour[f2] < endHour[f1];
}

bool isValid(int flightIdx, int crewIdx, const vector<int>& assignedCrew) {
    if (intlRequired[flightIdx] && !intlQualified[crewIdx]) {
        return false;
    }

    int totalHours = duration[flightIdx];
    for (int prev = 0; prev < flightIdx; prev++) {
        if (assignedCrew[prev] == crewIdx) {
            if (flightsOverlap(prev, flightIdx)) {
                return false;
            }
            totalHours += duration[prev];
        }
    }

    return totalHours <= maxDutyHours[crewIdx];
}

bool solveCrewCSP(int flightIdx, vector<int>& assignedCrew) {
    if (flightIdx == NUM_FLIGHTS) {
        return true;
    }

    for (int c = 0; c < NUM_CREWS; c++) {
        if (isValid(flightIdx, c, assignedCrew)) {
            assignedCrew[flightIdx] = c;
            if (solveCrewCSP(flightIdx + 1, assignedCrew)) {
                return true;
            }
            assignedCrew[flightIdx] = -1; // Backtrack
        }
    }
    return false;
}

int main() {
    vector<int> assignedCrew(NUM_FLIGHTS, -1);

    cout << "=== Airline Crew Assignment (CSP) ===" << endl;
    if (solveCrewCSP(0, assignedCrew)) {
        cout << "Valid Crew Assignment Found:" << endl;
        for (int f = 0; f < NUM_FLIGHTS; f++) {
            cout << "  " << flightNames[f] << " [" << startHour[f] << ":00-" << endHour[f]
                 << ":00, " << duration[f] << "h] -> " << crewNames[assignedCrew[f]] << endl;
        }
    } else {
        cout << "No valid crew assignment satisfies all constraints." << endl;
    }

    return 0;
}
