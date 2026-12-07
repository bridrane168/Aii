/*
 * ============================================================================
 * 1. Program Title:
 *    Smart Home Preparation Assistant using Goal Stack Planning (GSP)
 *
 * 2. Problem Statement:
 *    A smart home assistant must prepare a house before a resident arrives.
 *    The required goal conditions are:
 *      - Lights must be ON.
 *      - Air conditioning (AC) must be ON.
 *      - Main door must be unlocked.
 *      - Curtains must be open.
 *    Switching on Lights or AC requires the main power supply to be ON first.
 *    Given the current initial states (1=Yes, 0=No), generate a valid action
 *    plan using Goal Stack Planning.
 *
 * 3. Objective:
 *    To apply Goal Stack Planning to a multi-goal home automation problem with
 *    shared preconditions (PowerOn) and avoid redundant actions when states are
 *    already satisfied.
 *
 * 4. Algorithm Explanation:
 *    Goal Stack Planning pushes all 4 desired goal conditions onto a LIFO
 *    stack. As items pop:
 *      - Already-satisfied conditions are skipped immediately.
 *      - Unsatisfied conditions push their achieving action followed by any
 *        preconditions (such as PowerOn for LightsOn and ACOn).
 *      - When PowerOn is achieved once by TurnOnMainPower(), subsequent goals
 *        (ACOn) find PowerOn already true and skip turning power on again.
 *
 * 5. AI Concepts:
 *    - Automated Planning (STRIPS): State predicates and action preconditions.
 *    - Conjunctive Goal Handling: Pushing multiple independent and dependent
 *      goals onto a Goal Stack.
 *    - Precondition Sharing: PowerOn is needed by both LightsOn and ACOn, but
 *      executed at most once because world state is updated dynamically.
 *
 * 6. Searching Technique:
 *    No graph search is used; the planner uses deterministic Goal Stack
 *    backward chaining over the smart home predicates and actions.
 *
 * 7. Step-by-Step Working:
 *    1. Read and validate initial binary flags (1 or 0) for powerOn, lightsOn,
 *       acOn, doorUnlocked, and curtainsOpen.
 *    2. Push the 4 goals in reverse order (CurtainsOpen, DoorUnlocked, ACOn,
 *       LightsOn) so LightsOn is processed first.
 *    3. While goalStack is not empty, pop top item:
 *       a. If item starts with "ACTION:", execute it and append to plan.
 *       b. If isSatisfied(item) is true, skip it.
 *       c. Otherwise push the achieving action and its preconditions.
 *    4. Print the numbered preparation plan (or report no actions needed).
 *
 * 8. Mathematical Formulas:
 *    STRIPS State Update:
 *      S' = (S \ Delete(a)) U Add(a)
 *    Here actions only add true flags (monotonically enabling home devices).
 *
 * 9. Input Format:
 *    Five integers (each 0 or 1):
 *      powerOn, lightsOn, acOn, doorUnlocked, curtainsOpen.
 *
 * 10. Output Format:
 *     Lists the numbered sequence of smart home actions required, or prints a
 *     message if all conditions are already satisfied.
 *
 * 11. Sample Input:
 *     0
 *     0
 *     0
 *     0
 *     0
 *
 * 12. Sample Output:
 *     Generated Smart Home Preparation Plan:
 *     1. TurnOnMainPower()
 *     2. SwitchOnLights()
 *     3. SwitchOnAC()
 *     4. UnlockMainDoor()
 *     5. OpenCurtains()
 *
 * 13. Sample Execution Explanation:
 *     - LightsOn pops first -> pushes SwitchOnLights() and PowerOn.
 *     - PowerOn pops -> pushes TurnOnMainPower(), which executes (step 1) and
 *       sets powerOn = true.
 *     - SwitchOnLights() executes (step 2).
 *     - ACOn pops -> pushes SwitchOnAC() and PowerOn; PowerOn is now already
 *       true (skipped!), so SwitchOnAC() executes (step 3).
 *     - DoorUnlocked and CurtainsOpen then execute steps 4 and 5.
 *
 * 14. Important Variables:
 *     - goalStack    : vector<string> holding pending goals and actions.
 *     - powerOn, lightsOn, acOn, doorUnlocked, curtainsOpen: Home state flags.
 *     - plan         : vector<string> storing the generated action sequence.
 *
 * 15. Functions:
 *     - pushItem(s) / popItem() / isStackEmpty(): Stack helper functions.
 *     - isSatisfied(goal): Returns true if the given home condition holds.
 *     - executeAction(action): Updates home state flags when action runs.
 *     - readBinaryFlag(prompt): Validates 0/1 user input cleanly.
 *     - main(): Reads initial state, runs GSP loop, and prints the plan.
 *
 * 16. Code Working:
 *     readBinaryFlag() ensures only 0 or 1 is accepted, reprompting on invalid
 *     entries and exiting cleanly on EOF. The GSP loop resolves goals top-down
 *     and updates global boolean flags immediately upon action execution so
 *     shared preconditions (PowerOn) are never executed twice.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(G) when all 4 goals are already true (0 actions).
 *     - Average/Worst Case: O(G + A) where G <= 5 predicates and A <= 5
 *                           actions (constant O(1) for this 4-goal domain).
 *
 * 18. Space Complexity:
 *     - O(G + A) = O(1) for goalStack and plan vectors.
 *
 * 19. Applications:
 *     - IoT smart home automation and scene orchestration.
 *     - Building energy management and startup sequences.
 *     - Automated IT system boot dependency planners.
 *
 * 20. Limitations:
 *     - Fixed set of 4 home appliances and 1 shared precondition.
 *     - Does not model energy budgets, timing delays, or sensor failures.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Why is TurnOnMainPower() executed only once even though both Lights
 *         and AC need PowerOn?
 *     A1: Because executing TurnOnMainPower() sets powerOn = true in the world
 *         state, so when ACOn later pushes PowerOn, isSatisfied("PowerOn") is
 *         already true and it is skipped.
 *     Q2: Why were the 4 goals pushed in reverse order (CurtainsOpen first)?
 *     A2: Because a stack is LIFO; pushing CurtainsOpen first makes LightsOn
 *         sit on top and get processed first.
 *     Q3: What happens if all 5 inputs are 1?
 *     A3: Every goal passes isSatisfied(), plan remains empty, and the program
 *         prints "All conditions are already satisfied! No actions needed."
 *     Q4: What happens if main power is ON (1) and only AC is OFF (0)?
 *     A4: LightsOn is skipped, ACOn pushes SwitchOnAC() and PowerOn (skipped),
 *         so only SwitchOnAC() is executed.
 *     Q5: What is a precondition in STRIPS planning?
 *     A5: A condition that must be true in the current state before an action
 *         can be executed (e.g., PowerOn before SwitchOnLights()).
 *     Q6: Can Goal Stack Planning handle negative preconditions or deletes?
 *     A6: Yes, STRIPS actions include Delete Lists that set predicates false,
 *         though this smart home domain only adds true conditions.
 *     Q7: Why use a stack instead of a queue?
 *     A7: A stack naturally keeps an action waiting underneath its own
 *         subgoal preconditions so preconditions are solved first.
 *     Q8: What is the difference between a state predicate and an action?
 *     A8: A predicate describes a condition of the world (e.g., LightsOn),
 *         while an action is an operation that changes the world state.
 *
 * 22. Key Takeaway:
 *     Goal Stack Planning dynamically checks world state as actions execute,
 *     automatically reusing satisfied shared preconditions like PowerOn.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <string>
#include <limits>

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

// Smart Home State
bool powerOn = false;
bool lightsOn = false;
bool acOn = false;
bool doorUnlocked = false;
bool curtainsOpen = false;

bool isSatisfied(const string& goal) {
    if (goal == "PowerOn") return powerOn;
    if (goal == "LightsOn") return lightsOn;
    if (goal == "ACOn") return acOn;
    if (goal == "DoorUnlocked") return doorUnlocked;
    if (goal == "CurtainsOpen") return curtainsOpen;
    return false;
}

void executeAction(const string& action) {
    if (action == "ACTION:TurnOnMainPower()") {
        powerOn = true;
    } else if (action == "ACTION:SwitchOnLights()") {
        lightsOn = true;
    } else if (action == "ACTION:SwitchOnAC()") {
        acOn = true;
    } else if (action == "ACTION:UnlockMainDoor()") {
        doorUnlocked = true;
    } else if (action == "ACTION:OpenCurtains()") {
        curtainsOpen = true;
    }
}

bool readBinaryFlag(const string& prompt, bool& outFlag) {
    while (true) {
        cout << prompt << endl;
        int val;
        if (!(cin >> val)) {
            if (cin.eof()) return false;
            cin.clear();
            cin.ignore(numeric_limits<streamsize>::max(), '\n');
            cout << "Invalid input. Please enter 1 (Yes) or 0 (No)." << endl;
            continue;
        }
        if (val == 0 || val == 1) {
            outFlag = (val == 1);
            return true;
        }
        cout << "Please enter 1 (Yes) or 0 (No)." << endl;
    }
}

int main() {
    cout << "=== Smart Home Assistant - Goal Stack Planning ===" << endl;
    if (!readBinaryFlag("Is main power ON? (1=Yes, 0=No): ", powerOn) ||
        !readBinaryFlag("Are lights already ON? (1=Yes, 0=No): ", lightsOn) ||
        !readBinaryFlag("Is AC already ON? (1=Yes, 0=No): ", acOn) ||
        !readBinaryFlag("Is main door already unlocked? (1=Yes, 0=No): ", doorUnlocked) ||
        !readBinaryFlag("Are curtains already open? (1=Yes, 0=No): ", curtainsOpen)) {
        cout << "Input ended unexpectedly." << endl;
        return 1;
    }

    // Push in reverse order so LightsOn is processed first on the LIFO stack.
    pushItem("CurtainsOpen");
    pushItem("DoorUnlocked");
    pushItem("ACOn");
    pushItem("LightsOn");

    vector<string> plan;

    while (!isStackEmpty()) {
        string item = popItem();

        if (item.rfind("ACTION:", 0) == 0) {
            executeAction(item);
            plan.push_back(item.substr(7));
            continue;
        }

        if (isSatisfied(item)) {
            continue;
        }

        if (item == "LightsOn") {
            pushItem("ACTION:SwitchOnLights()");
            pushItem("PowerOn");
        } else if (item == "ACOn") {
            pushItem("ACTION:SwitchOnAC()");
            pushItem("PowerOn");
        } else if (item == "PowerOn") {
            pushItem("ACTION:TurnOnMainPower()");
        } else if (item == "DoorUnlocked") {
            pushItem("ACTION:UnlockMainDoor()");
        } else if (item == "CurtainsOpen") {
            pushItem("ACTION:OpenCurtains()");
        }
    }

    cout << "\nGenerated Smart Home Preparation Plan:" << endl;
    if (plan.empty()) {
        cout << "All conditions are already satisfied! No actions needed." << endl;
    } else {
        for (int i = 0; i < static_cast<int>(plan.size()); i++) {
            cout << (i + 1) << ". " << plan[i] << endl;
        }
    }

    return 0;
}
