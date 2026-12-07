/*
 * ============================================================================
 * 1. Program Title:
 *    Hospital Patient Admission Workflow using Goal Stack Planning (GSP)
 *
 * 2. Problem Statement:
 *    A hospital must plan the admission process for an incoming patient.
 *    The admission lifecycle has strict sequential dependencies:
 *      - ConfirmAdmission() requires BedAllocated.
 *      - AllocateBed() requires Examined.
 *      - ConductMedicalExam() requires Registered.
 *      - RegisterPatient() has no preconditions.
 *    Implement Goal Stack Planning (GSP) to produce the valid step sequence.
 *
 * 3. Objective:
 *    To demonstrate backward-chaining STRIPS planning with a Goal Stack on
 *    a sequential dependency chain in a healthcare workflow.
 *
 * 4. Algorithm Explanation:
 *    Goal Stack Planning pushes the final goal `AdmissionConfirmed` onto a
 *    LIFO stack. Each time an unsatisfied predicate is popped, the planner
 *    pushes the operator that achieves it followed by that operator's
 *    precondition on top. This unwinds the dependency chain backward down to
 *    `RegisterPatient()`, then executes the operators forward in valid order.
 *
 * 5. AI Concepts:
 *    - Automated Planning (STRIPS Operators): Actions with preconditions and
 *      add-list effects.
 *    - Backward Chaining / Subgoal Decomposition: Working backward from the
 *      final goal (`AdmissionConfirmed`) to the initial state.
 *    - LIFO Stack Control: Ensuring preconditions resolve before actions run.
 *
 * 6. Searching Technique:
 *    No graph search algorithm is used; the planner performs deterministic
 *    Goal Stack backward chaining over the 4 hospital admission stages.
 *
 * 7. Step-by-Step Working:
 *    1. Initialize all 4 state flags (`registered`, `examined`, `bedAllocated`,
 *       `admissionConfirmed`) to false.
 *    2. Push `"AdmissionConfirmed"` onto `goalStack`.
 *    3. While `goalStack` is not empty:
 *       a. Pop top item `current`.
 *       b. If `current` starts with `"ACTION:"`, call `executeAction()` to
 *          set the corresponding state flag true and record the action in `plan`.
 *       c. If `isTrue(current)` is already true, skip it.
 *       d. Otherwise push the achieving action and its precondition.
 *    4. Print the numbered admission plan (`1.` to `4.`) and final status.
 *
 * 8. Mathematical Formulas:
 *    STRIPS State Transition:
 *      State_{k+1} = State_k U AddList(action_k)
 *    applicable when Precondition(action_k) holds in State_k.
 *
 * 9. Input Format:
 *    None (starts with a newly arrived, unregistered patient).
 *
 * 10. Output Format:
 *     Prints Initial State, Goal State, the 4 numbered hospital admission
 *     actions in execution order, and final confirmation status (`Yes`/`No`).
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output:
 *     === Hospital Patient Admission - Goal Stack Planning ===
 *     Initial State: Patient Arrived (Not Registered)
 *     Goal State   : AdmissionConfirmed
 *
 *     Generated Hospital Admission Plan:
 *     1. RegisterPatient()
 *     2. ConductMedicalExam()
 *     3. AllocateBed()
 *     4. ConfirmAdmission()
 *
 *     Admission Confirmed: Yes
 *
 * 13. Sample Execution Explanation:
 *     - Pushing `AdmissionConfirmed` places `ACTION:ConfirmAdmission()` and
 *       `BedAllocated` on stack.
 *     - `BedAllocated` pushes `ACTION:AllocateBed()` and `Examined`.
 *     - `Examined` pushes `ACTION:ConductMedicalExam()` and `Registered`.
 *     - `Registered` pushes `ACTION:RegisterPatient()`.
 *     - Unwinding the stack pops and executes all 4 actions in exact causal
 *       order: Register -> Exam -> Bed -> Confirm.
 *
 * 14. Important Variables:
 *     - goalStack          : vector<string> acting as the LIFO stack.
 *     - registered, examined, bedAllocated, admissionConfirmed: World flags.
 *     - plan               : vector<string> storing the ordered action list.
 *
 * 15. Functions:
 *     - pushItem(s) / popItem() / isStackEmpty(): Stack helpers for goalStack.
 *     - isTrue(pred): Checks whether predicate `pred` is currently true.
 *     - executeAction(action): Updates world state flag for `action`.
 *     - main(): Initializes Goal Stack, runs planning loop, prints plan.
 *
 * 16. Code Working:
 *     Because each action is pushed onto `goalStack` just below its own
 *     precondition, the stack naturally reverses the backward dependency chain
 *     into a valid forward execution order.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(n), where n is the number of stages
 *       (n = 4, so constant O(1) time). Each predicate and action is pushed and
 *       popped once.
 *
 * 18. Space Complexity:
 *     - O(n) (constant O(1) for n = 4) for `goalStack` and `plan`.
 *
 * 19. Applications:
 *     - Hospital workflow and patient onboarding automation.
 *     - Manufacturing assembly-line prerequisite sequencing.
 *     - Software deployment pipelines and dependency resolution.
 *
 * 20. Limitations:
 *     - Hardcoded single-patient linear workflow; does not handle branching
 *       alternatives (e.g., ICU vs. general ward) or resource contention.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why does Goal Stack Planning reverse the order of dependencies?
 *     A1: Because backward chaining pushes goals from end to start on a LIFO
 *         stack, so popping from the top executes prerequisites first.
 *     Q2: What happens if a patient is already registered before planning?
 *     A2: `isTrue("Registered")` would return true, skipping `RegisterPatient()`
 *         and starting directly from `ConductMedicalExam()`.
 *     Q3: What are preconditions and effects in this problem?
 *     A3: For example, `AllocateBed()` has precondition `Examined` and effect
 *         `BedAllocated = true`.
 *     Q4: Is there any backtracking in this implementation?
 *     A4: No, each predicate has a single unique operator, so planning is
 *         deterministic.
 *     Q5: How does `current.rfind("ACTION:", 0) == 0` work?
 *     A5: It checks whether the popped string starts with `"ACTION:"` at
 *         index 0, identifying an executable operator.
 *     Q6: Why is Goal Stack Planning considered a symbolic AI method?
 *     A6: It reasons over logical state predicates and symbolic operators
 *         rather than numeric weights or probabilities.
 *     Q7: What happens if an action's precondition has no achieving operator?
 *     A7: That precondition cannot be satisfied and the goal remains unachieved.
 *     Q8: Could this problem also be solved by Topological Sort?
 *     A8: Yes, for fixed prerequisite DAGs, topological sort gives the same
 *         valid ordering, while GSP dynamically adapts to initial state flags.
 *
 * 22. Key Takeaway:
 *     Goal Stack Planning cleanly converts backward dependency chains into
 *     forward executable workflows using a single LIFO stack.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>

using namespace std;

vector<string> goalStack;

void pushItem(const string& s) {
    goalStack.push_back(s);
}

string popItem() {
    string s = goalStack.back();
    goalStack.pop_back();
    return s;
}

bool isStackEmpty() {
    return goalStack.empty();
}

// World State Flags
bool registered = false;
bool examined = false;
bool bedAllocated = false;
bool admissionConfirmed = false;

bool isTrue(const string& pred) {
    if (pred == "Registered") return registered;
    if (pred == "Examined") return examined;
    if (pred == "BedAllocated") return bedAllocated;
    if (pred == "AdmissionConfirmed") return admissionConfirmed;
    return false;
}

void executeAction(const string& action) {
    if (action == "ACTION:RegisterPatient()") registered = true;
    else if (action == "ACTION:ConductMedicalExam()") examined = true;
    else if (action == "ACTION:AllocateBed()") bedAllocated = true;
    else if (action == "ACTION:ConfirmAdmission()") admissionConfirmed = true;
}

int main() {
    cout << "=== Hospital Patient Admission - Goal Stack Planning ===" << endl;
    cout << "Initial State: Patient Arrived (Not Registered)" << endl;
    cout << "Goal State   : AdmissionConfirmed\n" << endl;

    pushItem("AdmissionConfirmed");

    vector<string> plan;

    while (!isStackEmpty()) {
        string current = popItem();

        if (current.rfind("ACTION:", 0) == 0) {
            executeAction(current);
            plan.push_back(current.substr(7));
            continue;
        }

        if (isTrue(current)) {
            continue;
        }

        if (current == "AdmissionConfirmed") {
            pushItem("ACTION:ConfirmAdmission()");
            pushItem("BedAllocated");
        } else if (current == "BedAllocated") {
            pushItem("ACTION:AllocateBed()");
            pushItem("Examined");
        } else if (current == "Examined") {
            pushItem("ACTION:ConductMedicalExam()");
            pushItem("Registered");
        } else if (current == "Registered") {
            pushItem("ACTION:RegisterPatient()");
        }
    }

    cout << "Generated Hospital Admission Plan:" << endl;
    for (int i = 0; i < static_cast<int>(plan.size()); i++) {
        cout << (i + 1) << ". " << plan[i] << endl;
    }
    cout << "\nAdmission Confirmed: " << (admissionConfirmed ? "Yes" : "No") << endl;

    return 0;
}
