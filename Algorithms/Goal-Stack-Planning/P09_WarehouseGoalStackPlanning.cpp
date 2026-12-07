/*
 * ============================================================================
 * 1. Program Title:
 *    Warehouse Robot Action Planning using Goal Stack Planning (GSP)
 *
 * 2. Problem Statement:
 *    An automated warehouse robot starts at the Dock with empty hands while a
 *    package sits at StorageAreaA. The robot must collect the package, move it
 *    to the LoadingArea, and place it onto a DeliveryVehicle. Implement Goal
 *    Stack Planning (GSP) to generate the ordered sequence of STRIPS actions.
 *
 * 3. Objective:
 *    To demonstrate classical STRIPS-style AI planning via backward subgoal
 *    decomposition on an explicit Goal Stack, updating world-state predicates
 *    as actions are executed.
 *
 * 4. Algorithm Explanation:
 *    Goal Stack Planning (GSP) is a backward-chaining planning technique that
 *    uses a LIFO stack containing both goals (predicates) and operators
 *    (actions). Starting with the main goal on the stack, GSP pops items one
 *    at a time:
 *      - Satisfied predicates are skipped.
 *      - Unsatisfied predicates are replaced by an achieving action pushed
 *        first, followed by that action's preconditions pushed above it.
 *      - When an action reaches the top, all its preconditions are already
 *        satisfied, so it executes, updates the world state (Add/Delete lists),
 *        and gets appended to the final plan.
 *
 * 5. AI Concepts:
 *    - Automated Planning (STRIPS Representation): World states as predicates,
 *      actions with preconditions, add lists, and delete lists.
 *    - Means-Ends Analysis / Backward Chaining: Selecting actions whose
 *      effects match currently unsatisfied goal predicates.
 *    - Subgoal Decomposition: Breaking a high-level goal into ordered
 *      prerequisite subgoals using a stack.
 *
 * 6. Searching Technique:
 *    No graph search (BFS/DFS/A*) over arbitrary state spaces is used here;
 *    instead, the program uses deterministic Goal Stack backward chaining
 *    over a fixed STRIPS domain of predicates and actions.
 *
 * 7. Step-by-Step Working:
 *    1. Initialize world state: robotLocation = "Dock", holdingPackage = false,
 *       packageAtStorageA = true, packageOnVehicle = false.
 *    2. Push main goal "PackageOn(DeliveryVehicle)" onto goalStack.
 *    3. Pop top item while goalStack is non-empty:
 *       a. If item starts with "ACTION:", execute it via executeAction() and
 *          record it in plan[].
 *       b. Else if isTrue(item) is true, skip it.
 *       c. Else push the achieving action and then its preconditions:
 *          - PackageOn(DeliveryVehicle) -> PlaceOnVehicle, RobotAt(LoadingArea), Holding(Package).
 *          - Holding(Package) -> PickUp, PackageAt(StorageAreaA), RobotAt(StorageAreaA).
 *          - RobotAt(StorageAreaA) -> Move(Dock->StorageAreaA).
 *          - RobotAt(LoadingArea) -> Move(StorageAreaA->LoadingArea).
 *    4. Print the generated numbered action plan and final goal verification.
 *
 * 8. Mathematical Formulas:
 *    STRIPS State Transition Rule:
 *      NextState = (CurrentState \ DeleteList(a)) U AddList(a)
 *    applicable whenever Preconditions(a) subset of CurrentState.
 *
 * 9. Input Format:
 *    None (this program uses the predefined warehouse initial and goal state).
 *
 * 10. Output Format:
 *     Displays Initial State, Goal State, the numbered sequence of generated
 *     actions (1..4), and the final verification of PackageOn(DeliveryVehicle).
 *
 * 11. Sample Input:
 *     (No user input required)
 *
 * 12. Sample Output:
 *     === Warehouse Robot - Goal Stack Planning ===
 *     Initial State: Robot at Dock, Package at StorageAreaA
 *     Goal State   : PackageOn(DeliveryVehicle)
 *
 *     Generated Action Plan:
 *     1. Move(Dock->StorageAreaA)
 *     2. PickUp(Package,StorageAreaA)
 *     3. Move(StorageAreaA->LoadingArea)
 *     4. PlaceOnVehicle(Package,DeliveryVehicle)
 *
 *     Final Check - Package on DeliveryVehicle: Yes
 *
 * 13. Sample Execution Explanation:
 *     - Goal PackageOn(DeliveryVehicle) pushes PlaceOnVehicle, then
 *       RobotAt(LoadingArea), then Holding(Package) on top.
 *     - Holding(Package) pops first and pushes PickUp, PackageAt(StorageAreaA),
 *       and RobotAt(StorageAreaA) on top.
 *     - RobotAt(StorageAreaA) pushes Move(Dock->StorageAreaA), which executes
 *       immediately (step 1).
 *     - PackageAt(StorageAreaA) is already true (skipped), then PickUp executes
 *       (step 2).
 *     - Next RobotAt(LoadingArea) pops and pushes Move(StorageAreaA->LoadingArea)
 *       with precondition RobotAt(StorageAreaA) (already true, skipped), so
 *       Move executes (step 3).
 *     - Finally PlaceOnVehicle pops and executes (step 4).
 *
 * 14. Important Variables:
 *     - goalStack      : vector<string> acting as the LIFO Goal Stack.
 *     - robotLocation  : Current room of the robot ("Dock", "StorageAreaA", "LoadingArea").
 *     - holdingPackage : True when robot is carrying the package.
 *     - packageAtStorageA, packageAtLoadingArea, packageOnVehicle: World predicates.
 *     - plan           : vector<string> storing executed action names in order.
 *
 * 15. Functions:
 *     - pushItem(item) / popItem() / isStackEmpty(): Stack operations on goalStack.
 *     - isTrue(predicate): Evaluates whether predicate holds in current state.
 *     - executeAction(action): Updates world state predicates (Add/Delete lists).
 *     - main(): Runs the Goal Stack Planning loop and prints the final plan.
 *
 * 16. Code Working:
 *     The LIFO order of goalStack ensures preconditions pushed after an action
 *     are resolved before the action itself is popped. Checking isTrue() before
 *     expanding prevents redundant actions for predicates that are already true.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(G + A), where G is the number of
 *       predicates checked and A is the number of actions executed (constant
 *       O(1) for this fixed 4-action warehouse domain).
 *
 * 18. Space Complexity:
 *     - O(G + A) (constant O(1) here) for goalStack and plan vectors.
 *
 * 19. Applications:
 *     - Warehouse logistics and automated guided vehicle (AGV) task planning.
 *     - Robotics pick-and-place sequencing.
 *     - Blocks-world and classical AI planning systems.
 *
 * 20. Limitations:
 *     - Uses hardcoded rules for one specific warehouse task rather than a
 *       general PDDL/STRIPS parser.
 *     - Plain GSP without subgoal re-checking can suffer from Sussman Anomaly
 *       when compound goals clobber each other (not an issue in this linear task).
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is Goal Stack Planning (GSP)?
 *     A1: A classical STRIPS planning algorithm that uses a single stack to
 *         hold goals, subgoals, and actions, resolving preconditions top-down.
 *     Q2: Why is an action pushed BEFORE its preconditions onto the stack?
 *     A2: Because a stack is LIFO; preconditions must pop and become satisfied
 *         first so that when the action finally pops, it can execute validly.
 *     Q3: What are Add List and Delete List in STRIPS?
 *     A3: Add List contains predicates made true by an action (e.g.,
 *         holdingPackage = true), and Delete List contains predicates made
 *         false (e.g., packageAtStorageA = false).
 *     Q4: Why is PackageAt(StorageAreaA) skipped when popped?
 *     A4: Because it is already true in the initial state, so isTrue() returns
 *         true and no extra action is needed.
 *     Q5: What is the Sussman Anomaly in Goal Stack Planning?
 *     A5: A situation with interacting conjunctive goals where solving one
 *         subgoal temporarily undoes another, requiring backtracking or
 *         non-linear planning (POP).
 *     Q6: What is the difference between forward and backward planning?
 *     A6: Forward planning searches from initial state to goal; backward
 *         planning (like GSP) starts from goal predicates and works back to
 *         initial conditions.
 *     Q7: Why was RobotAt(StorageAreaA) checked twice in the stack trace?
 *     A7: Once for PickUp and again as a precondition for moving from
 *         StorageAreaA to LoadingArea; the second check sees it is already true.
 *     Q8: What does "ACTION:" prefix distinguish in goalStack?
 *     A8: It differentiates executable operators from state predicates on the
 *         same stack.
 *
 * 22. Key Takeaway:
 *     Goal Stack Planning uses a LIFO stack to decompose a high-level goal
 *     into ordered preconditions and STRIPS actions until the goal is achieved.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>

using namespace std;

vector<string> goalStack;

void pushItem(const string& item) {
    goalStack.push_back(item);
}

string popItem() {
    string item = goalStack.back();
    goalStack.pop_back();
    return item;
}

bool isStackEmpty() {
    return goalStack.empty();
}

// World State Predicates
string robotLocation = "Dock";
bool holdingPackage = false;
bool packageAtStorageA = true;
bool packageAtLoadingArea = false;
bool packageOnVehicle = false;

bool isTrue(const string& predicate) {
    if (predicate == "RobotAt(StorageAreaA)") return robotLocation == "StorageAreaA";
    if (predicate == "RobotAt(LoadingArea)") return robotLocation == "LoadingArea";
    if (predicate == "PackageAt(StorageAreaA)") return packageAtStorageA;
    if (predicate == "Holding(Package)") return holdingPackage;
    if (predicate == "PackageOn(DeliveryVehicle)") return packageOnVehicle;
    return false;
}

void executeAction(const string& action) {
    if (action == "ACTION:Move(Dock->StorageAreaA)") {
        robotLocation = "StorageAreaA";
    } else if (action == "ACTION:PickUp(Package,StorageAreaA)") {
        packageAtStorageA = false;
        holdingPackage = true;
    } else if (action == "ACTION:Move(StorageAreaA->LoadingArea)") {
        robotLocation = "LoadingArea";
        packageAtLoadingArea = true;
    } else if (action == "ACTION:PlaceOnVehicle(Package,DeliveryVehicle)") {
        holdingPackage = false;
        packageAtLoadingArea = false;
        packageOnVehicle = true;
    }
}

int main() {
    cout << "=== Warehouse Robot - Goal Stack Planning ===" << endl;
    cout << "Initial State: Robot at " << robotLocation << ", Package at StorageAreaA" << endl;
    cout << "Goal State   : PackageOn(DeliveryVehicle)\n" << endl;

    pushItem("PackageOn(DeliveryVehicle)");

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

        if (current == "PackageOn(DeliveryVehicle)") {
            pushItem("ACTION:PlaceOnVehicle(Package,DeliveryVehicle)");
            pushItem("RobotAt(LoadingArea)");
            pushItem("Holding(Package)");
        } else if (current == "RobotAt(LoadingArea)") {
            pushItem("ACTION:Move(StorageAreaA->LoadingArea)");
            pushItem("RobotAt(StorageAreaA)");
        } else if (current == "Holding(Package)") {
            pushItem("ACTION:PickUp(Package,StorageAreaA)");
            pushItem("PackageAt(StorageAreaA)");
            pushItem("RobotAt(StorageAreaA)");
        } else if (current == "RobotAt(StorageAreaA)") {
            pushItem("ACTION:Move(Dock->StorageAreaA)");
        }
    }

    cout << "Generated Action Plan:" << endl;
    for (int i = 0; i < static_cast<int>(plan.size()); i++) {
        cout << (i + 1) << ". " << plan[i] << endl;
    }
    cout << "\nFinal Check - Package on DeliveryVehicle: "
         << (packageOnVehicle ? "Yes" : "No") << endl;

    return 0;
}
