/*
 * ============================================================================
 * 1. Program Title:
 *    Unbeatable Tic-Tac-Toe AI Game using Minimax Algorithm
 *
 * 2. Problem Statement:
 *    Develop an interactive 3x3 Tic-Tac-Toe game where a human player ('O')
 *    plays against an AI agent ('X'). The AI must evaluate all possible future
 *    game states using the Minimax algorithm so that it never loses.
 *
 * 3. Objective:
 *    To implement full-depth Minimax adversarial search on a 3x3 board with
 *    depth-weighted terminal scores so the AI plays optimally on every turn.
 *
 * 4. Algorithm Explanation:
 *    Minimax models two-player zero-sum games as an alternating tree of MAX
 *    (AI 'X') and MIN (Human 'O') turns. At terminal nodes, AI wins yield
 *    10 - depth, Human wins yield -10 + depth, and draws yield 0. Internal
 *    MAX nodes choose the maximum child score and internal MIN nodes choose
 *    the minimum child score, assuming an optimal opponent.
 *
 * 5. AI Concepts:
 *    - Adversarial Game Tree Search: Exploring alternating player moves.
 *    - Zero-Sum Utility: +10 for AI win, -10 for Human win, 0 for draw.
 *    - Depth Penalty / Bonus: Favoring faster wins (10 - depth) and slower
 *      losses (-10 + depth).
 *
 * 6. Searching Technique:
 *    Adversarial Depth-First Search (Minimax Algorithm). It is appropriate
 *    because 3x3 Tic-Tac-Toe has at most 9! = 362,880 move sequences, small
 *    enough to search completely to terminal states in milliseconds.
 *
 * 7. Step-by-Step Working:
 *    1. Initialize a 3x3 board with '.' (EMPTY) and print it.
 *    2. Loop alternating Human ('O') and AI ('X') turns:
 *       a. Prompt Human for valid (row col) in 0..2 on an empty cell; handle
 *          invalid tokens or out-of-range coordinates safely.
 *       b. Place 'O', print board, and check if Human won or board is full.
 *       c. Call findBestMove() for AI:
 *          - Try each empty cell, place 'X', run minimax(board, 0, false),
 *            undo move, and pick the cell with highest score.
 *       d. Place 'X', print board, and check if AI won or board is full.
 *
 * 8. Mathematical Formulas:
 *    - Terminal Score:
 *        * AI Win   : 10 - depth
 *        * Human Win: -10 + depth
 *        * Draw     : 0
 *    - Minimax Rule:
 *        * MAX turn: best = max(best, minimax(board, depth + 1, false))
 *        * MIN turn: best = min(best, minimax(board, depth + 1, true))
 *
 * 9. Input Format:
 *    On each human turn, enter two integers `row col` (each 0, 1, or 2)
 *    corresponding to an unoccupied board cell.
 *
 * 10. Output Format:
 *     Prints the 3x3 board after every move, AI's chosen `(row, col)`, and
 *     the final result ("Human (O) WINS!", "AI (X) WINS!", or "Game Draw!").
 *
 * 11. Sample Input:
 *     1 1
 *     0 1
 *     2 0
 *     1 2
 *     2 2
 *
 * 12. Sample Output:
 *     === Tic-Tac-Toe: Human (O) vs AI (X - Minimax) ===
 *     ...
 *     AI (X) plays at (0, 0):
 *     ...
 *     Game Draw!
 *
 * 13. Sample Execution Explanation:
 *     When Human plays center (1, 1), Minimax evaluates all corners and edges
 *     and chooses (0, 0), guaranteeing at least a draw against perfect play
 *     and winning immediately if the Human makes any mistake.
 *
 * 14. Important Variables:
 *     - AI ('X'), HUMAN ('O'), EMPTY ('.'): Board symbols.
 *     - board[3][3]: 2D vector storing the current Tic-Tac-Toe state.
 *     - depth      : Current recursion depth in the game tree.
 *     - isMax      : True during AI's turn, false during Human's turn.
 *
 * 15. Functions:
 *     - printBoard(board): Prints the 3x3 grid with row/column indices.
 *     - isMovesLeft(board): Returns true if any cell is EMPTY.
 *     - evaluate(board): Returns +10 if AI has 3-in-a-row, -10 if Human has
 *       3-in-a-row, or 0 otherwise.
 *     - minimax(board, depth, isMax): Recursive Minimax evaluation function.
 *     - findBestMove(board): Evaluates all empty cells and returns `{row, col}`
 *       with the highest Minimax score.
 *     - main(): Controls input validation and the alternating game loop.
 *
 * 16. Code Working:
 *     `evaluate()` checks all 3 rows, 3 columns, and 2 diagonals. `minimax()`
 *     modifies `board` in-place and restores `EMPTY` upon returning. Human
 *     input validation checks stream state (`!(cin >> hr >> hc)`), exits on
 *     EOF, clears invalid tokens, and verifies cell bounds and emptiness.
 *
 * 17. Time Complexity:
 *     - Best / Average / Worst Case: O(b!) where b <= 9 empty cells (at most
 *       9! = 362,880 leaf states; effectively O(1) on a fixed 3x3 board).
 *
 * 18. Space Complexity:
 *     - O(b) = O(1) for fixed 3x3 board: recursion depth is at most 9 and the
 *       board is mutated in-place.
 *
 * 19. Applications:
 *     - Classic board-game AI engines (Tic-Tac-Toe, Checkers, Chess).
 *     - Turn-based adversarial simulation and decision trees.
 *
 * 20. Limitations:
 *     - Without Alpha-Beta Pruning, Minimax visits all branches unnecessarily.
 *     - Does not scale to larger boards (e.g., Gomoku, Chess) without depth
 *       limits and heuristic board evaluation.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: Can the human player ever beat the Minimax AI in Tic-Tac-Toe?
 *     A1: No. Against optimal Minimax play, the human can at best force a draw.
 *     Q2: Why do we use `10 - depth` instead of a flat `10` for wins?
 *     A2: It ensures the AI picks an immediate win over a delayed win, and
 *         prolongs the game if losing.
 *     Q3: What is the branching factor of Tic-Tac-Toe at the start?
 *     A3: 9 on the first move, decreasing by 1 on each subsequent ply.
 *     Q4: Why does `findBestMove()` call `minimax(board, 0, false)`?
 *     A4: Because `findBestMove()` just placed AI's ('X') candidate move, so
 *         the next turn belongs to the minimizing Human player (`isMax = false`).
 *     Q5: What does `evaluate()` return for a non-terminal board?
 *     A5: 0, which `minimax()` uses to distinguish draws (when `!isMovesLeft`)
 *         from ongoing games.
 *     Q6: How could we speed up this Minimax implementation?
 *     A6: By adding Alpha-Beta Pruning or memoization (transposition tables).
 *     Q7: Why must `board[r][c] = EMPTY` be restored after recursion?
 *     A7: Because `board` is passed by reference; undoing simulated moves keeps
 *         the actual game board clean.
 *     Q8: What happens if the user enters non-numeric characters like `a b`?
 *     A8: The input loop clears the stream error flag, discards the bad line,
 *         and prompts the user again instead of looping infinitely.
 *
 * 22. Key Takeaway:
 *     Minimax explores all future alternating turns to select moves that
 *     guarantee the best worst-case outcome in deterministic 2-player games.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <limits>

using namespace std;

const char AI = 'X';
const char HUMAN = 'O';
const char EMPTY = '.';

void printBoard(const vector<vector<char>>& board) {
    cout << "\n  0 1 2" << endl;
    for (int r = 0; r < 3; r++) {
        cout << r << " ";
        for (int c = 0; c < 3; c++) {
            cout << board[r][c] << " ";
        }
        cout << endl;
    }
}

bool isMovesLeft(const vector<vector<char>>& board) {
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            if (board[r][c] == EMPTY) return true;
        }
    }
    return false;
}

int evaluate(const vector<vector<char>>& board) {
    for (int r = 0; r < 3; r++) {
        if (board[r][0] != EMPTY && board[r][0] == board[r][1] && board[r][1] == board[r][2]) {
            return (board[r][0] == AI) ? 10 : -10;
        }
    }
    for (int c = 0; c < 3; c++) {
        if (board[0][c] != EMPTY && board[0][c] == board[1][c] && board[1][c] == board[2][c]) {
            return (board[0][c] == AI) ? 10 : -10;
        }
    }
    if (board[0][0] != EMPTY && board[0][0] == board[1][1] && board[1][1] == board[2][2]) {
        return (board[0][0] == AI) ? 10 : -10;
    }
    if (board[0][2] != EMPTY && board[0][2] == board[1][1] && board[1][1] == board[2][0]) {
        return (board[0][2] == AI) ? 10 : -10;
    }
    return 0;
}

int minimax(vector<vector<char>>& board, int depth, bool isMax) {
    int score = evaluate(board);

    if (score == 10) return score - depth;
    if (score == -10) return score + depth;
    if (!isMovesLeft(board)) return 0;

    if (isMax) {
        int best = -1000;
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                if (board[r][c] == EMPTY) {
                    board[r][c] = AI;
                    int val = minimax(board, depth + 1, false);
                    board[r][c] = EMPTY;
                    if (val > best) best = val;
                }
            }
        }
        return best;
    } else {
        int best = 1000;
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                if (board[r][c] == EMPTY) {
                    board[r][c] = HUMAN;
                    int val = minimax(board, depth + 1, true);
                    board[r][c] = EMPTY;
                    if (val < best) best = val;
                }
            }
        }
        return best;
    }
}

vector<int> findBestMove(vector<vector<char>>& board) {
    int bestVal = -1000;
    int bestRow = -1, bestCol = -1;

    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            if (board[r][c] == EMPTY) {
                board[r][c] = AI;
                int moveVal = minimax(board, 0, false);
                board[r][c] = EMPTY;

                if (moveVal > bestVal) {
                    bestRow = r;
                    bestCol = c;
                    bestVal = moveVal;
                }
            }
        }
    }
    return { bestRow, bestCol };
}

int main() {
    vector<vector<char>> board = {
        { EMPTY, EMPTY, EMPTY },
        { EMPTY, EMPTY, EMPTY },
        { EMPTY, EMPTY, EMPTY }
    };

    cout << "=== Tic-Tac-Toe: Human (O) vs AI (X - Minimax) ===" << endl;
    printBoard(board);

    while (true) {
        int hr, hc;
        while (true) {
            cout << "Enter your move (row col, each 0 to 2): " << endl;
            if (!(cin >> hr >> hc)) {
                if (cin.eof()) {
                    cout << "Input ended. Exiting game." << endl;
                    return 0;
                }
                cin.clear();
                cin.ignore(numeric_limits<streamsize>::max(), '\n');
                cout << "Invalid input. Please enter two integers (0 to 2)." << endl;
                continue;
            }
            if (hr >= 0 && hr < 3 && hc >= 0 && hc < 3 && board[hr][hc] == EMPTY) {
                board[hr][hc] = HUMAN;
                break;
            }
            cout << "Invalid cell or cell already occupied. Try again." << endl;
        }
        printBoard(board);

        if (evaluate(board) == -10) {
            cout << "Human (O) WINS!" << endl;
            break;
        }
        if (!isMovesLeft(board)) {
            cout << "Game Draw!" << endl;
            break;
        }

        vector<int> aiMove = findBestMove(board);
        if (aiMove[0] == -1) {
            cout << "Game Draw!" << endl;
            break;
        }
        board[aiMove[0]][aiMove[1]] = AI;
        cout << "\nAI (X) plays at (" << aiMove[0] << ", " << aiMove[1] << "):" << endl;
        printBoard(board);

        if (evaluate(board) == 10) {
            cout << "AI (X) WINS!" << endl;
            break;
        }
        if (!isMovesLeft(board)) {
            cout << "Game Draw!" << endl;
            break;
        }
    }

    return 0;
}
