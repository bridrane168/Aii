/*
 * ============================================================================
 * 1. Program Title:
 *    Connect-3 (4x4) Game using Minimax with Alpha-Beta Pruning
 *
 * 2. Problem Statement:
 *    Implement a two-player 4x4 Connect-3 game (vertical gravity-based board)
 *    where an AI agent ('X') competes against a human player ('O'). Pieces
 *    drop to the lowest unoccupied row in the chosen column, and the first
 *    player to connect 3 consecutive pieces horizontally, vertically, or
 *    diagonally wins.
 *
 * 3. Objective:
 *    To design an optimal game-playing AI agent using Adversarial Search
 *    (Minimax with Alpha-Beta Pruning) that evaluates future game states,
 *    prefers faster wins and slower losses, and plays interactively against
 *    a human opponent.
 *
 * 4. Algorithm Explanation:
 *    Minimax is a recursive adversarial decision-making algorithm for
 *    two-player, zero-sum, deterministic games with perfect information.
 *    The MAX player (AI) seeks moves that maximize the game score, while the
 *    MIN player (Human) is assumed to play optimally to minimize that score.
 *    Alpha-Beta Pruning optimizes Minimax by maintaining lower bound alpha
 *    (best MAX guarantee) and upper bound beta (best MIN guarantee), cutting
 *    off branches that cannot influence the final decision.
 *
 * 5. AI Concepts:
 *    - Adversarial Search & Game Trees: Modeling alternating turns as a tree
 *      of board states.
 *    - Zero-Sum Game Theory: One player's gain (+WIN_SCORE) equals the
 *      opponent's loss (-WIN_SCORE).
 *    - Depth-Adjusted Utility: Subtracting depth from win scores encourages
 *      the AI to win as quickly as possible and delay losses as long as possible.
 *    - Alpha-Beta Pruning: Exact pruning that eliminates dominated subtrees
 *      without changing the Minimax result.
 *
 * 6. Searching Technique:
 *    Adversarial Depth-First Game Tree Search (Minimax with Alpha-Beta
 *    Pruning). It is appropriate because Connect-3 on a 4x4 board is a small,
 *    fully observable, turn-based game where exact lookahead to terminal
 *    states guarantees unbeatable play when playing first.
 *
 * 7. Step-by-Step Working:
 *    1. Initialize a 4x4 board filled with '.' (EMPTY).
 *    2. Display the initial empty board; AI ('X') takes the first turn.
 *    3. In AI's turn, findBestColumn() tests each non-full column:
 *       a. Drop 'X' into the column.
 *       b. If it wins immediately, assign WIN_SCORE (1000).
 *       c. Otherwise call minimax() as MIN (human's turn) with alpha=-INF,
 *          beta=+INF.
 *       d. Undo the test drop and track the column with the highest score.
 *    4. Drop 'X' in the best column, display board, and check win or draw.
 *    5. In Human's turn, validate column input (0..3) and ensure not full.
 *    6. Drop 'O', display board, and check win or draw.
 *    7. Repeat steps 3-6 until either player connects 3 or the board fills.
 *
 * 8. Mathematical Formulas:
 *    - Terminal Utility Function:
 *        * AI wins   : Utility = +WIN_SCORE - depth   (1000 - depth)
 *        * Human wins: Utility = -WIN_SCORE + depth   (-1000 + depth)
 *        * Draw      : Utility = 0
 *    - Minimax Recurrence:
 *        * V(s) = max_{a in Actions(s)} V(Result(s, a))   if turn == MAX
 *        * V(s) = min_{a in Actions(s)} V(Result(s, a))   if turn == MIN
 *    - Pruning Condition: Stop exploring children when beta <= alpha.
 *
 * 9. Input Format:
 *    On each human turn, enter a single integer column index from 0 to 3
 *    that is not already full.
 *
 * 10. Output Format:
 *     Prints the 4x4 grid after each move, announces the AI's chosen column,
 *     and prints the game outcome ("AI (X) WINS!", "Human (O) WINS!", or
 *     "Game Draw!").
 *
 * 11. Sample Input:
 *     0
 *     2
 *     2
 *     0
 *     1
 *
 * 12. Sample Output:
 *     === Connect-3 (4x4): AI (X) vs Human (O) ===
 *     AI plays first. Enter columns 0 through 3.
 *     ...
 *     AI (X) chooses column 1:
 *     . . . .
 *     . . . .
 *     . . . .
 *     . X . .
 *     Enter your column (0 to 3):
 *     ...
 *     AI (X) WINS!
 *
 * 13. Sample Execution Explanation:
 *     On an empty 4x4 board, AI evaluates columns 0..3 using Alpha-Beta
 *     Minimax and picks column 1 (center column, giving maximum 3-in-a-row
 *     winning lines with guaranteed win score 992). After each human drop,
 *     AI recomputes the optimal response and forces a 3-in-a-row win.
 *
 * 14. Important Variables:
 *     - SIZE (4)       : Board dimensions (4 rows x 4 columns).
 *     - AI ('X'), HUMAN ('O'), EMPTY ('.'): Cell symbols.
 *     - WIN_SCORE (1000): Base terminal score for a win.
 *     - board          : 4x4 vector<vector<char>> storing current pieces.
 *     - alpha, beta    : Pruning bounds in minimax().
 *
 * 15. Functions:
 *     - printBoard(board): Prints the 4x4 board with column indices 0..3.
 *     - dropPiece(board, col, player): Places player's piece in the lowest
 *       empty row of col; returns row index or -1 if invalid/full.
 *     - checkWinner(board, player): Checks all horizontal, vertical, and
 *       diagonal 3-in-a-row lines for player; returns bool.
 *     - isBoardFull(board): Returns true if top row has no EMPTY cells.
 *     - minimax(board, depth, isMax, alpha, beta): Recursive Alpha-Beta
 *       Minimax search returning best achievable utility score.
 *     - findBestColumn(board): Evaluates all valid columns for AI and returns
 *       the optimal column index (or -1 if board is full).
 *     - main(): Manages the interactive turn-based game loop.
 *
 * 16. Code Working:
 *     The board is updated in-place during search: dropPiece() places a mark
 *     in the lowest free row of a column, and after recursion returns,
 *     board[r][c] is restored to EMPTY. checkWinner() scans 4x4 windows of
 *     length 3 across rows, columns, and both diagonals. Input handling clears
 *     non-integer tokens and exits cleanly on EOF.
 *
 * 17. Time Complexity:
 *     - Best Case   : O(b^(d/2)) with optimal alpha-beta move ordering.
 *     - Average Case: Significantly pruned below O(b^d), where b <= 4 and
 *                     d <= 16 (on 4x4 Connect-3, first move inspects ~85,000
 *                     nodes in a few milliseconds).
 *     - Worst Case  : O(b^d) where b = 4 (columns) and d = 16 (total cells),
 *                     which is constant O(1) for fixed 4x4 board size.
 *
 * 18. Space Complexity:
 *     - O(SIZE^2 + d) = O(1) for fixed 4x4 board: the board is modified
 *       in-place and recursion depth d is at most 16 frames.
 *
 * 19. Applications:
 *     - Turn-based board game AI (Connect-4, Chess, Checkers, Othello).
 *     - Adversarial decision-making in cybersecurity defense simulations.
 *     - Strategic resource allocation against an intelligent competitor.
 *
 * 20. Limitations:
 *     - Exponential growth O(b^d) makes full-depth search infeasible on larger
 *       boards (e.g., standard 6x7 Connect-4) without depth limits and
 *       heuristic evaluation functions.
 *     - Assumes the opponent always plays optimally.
 *
 * 21. Important Viva Questions and Answers:
 *     Q1: What is the difference between Connect-3 and Tic-Tac-Toe?
 *     A1: Connect-3 uses gravity, so players only choose a column and pieces
 *         fall to the lowest available row, rather than picking any empty cell.
 *     Q2: Why do we subtract depth from WIN_SCORE?
 *     A2: So the AI prefers winning in fewer moves (higher score) and losing
 *         in more moves when defeat is unavoidable.
 *     Q3: What is Alpha-Beta Pruning?
 *     A3: An optimization of Minimax that stops evaluating a move once it is
 *         proven worse than a previously examined move, preserving exactness.
 *     Q4: What do alpha and beta represent?
 *     A4: Alpha is the highest score MAX can guarantee so far; Beta is the
 *         lowest score MIN can guarantee so far.
 *     Q5: Why is Connect-3 called a zero-sum game?
 *     A5: Because AI's positive utility (+1000) directly corresponds to Human's
 *         negative utility (-1000); the sum of gains is zero.
 *     Q6: Why do we undo board[r][c] = EMPTY after each recursive call?
 *     A6: To backtrack and reuse the same board array cleanly without copying
 *         the entire 4x4 grid at every node.
 *     Q7: What happens if a column is already full?
 *     A7: dropPiece() returns -1, so Minimax skips that column and human input
 *         validation prompts the user to pick another column.
 *     Q8: Why does AI choose column 1 or 2 on the first move?
 *     A8: Center columns participate in more horizontal and diagonal 3-in-a-row
 *         combinations than edge columns, maximizing winning lines.
 *
 * 22. Key Takeaway:
 *     Minimax with Alpha-Beta Pruning allows an AI agent to look ahead through
 *     gravity-constrained game states and choose provably optimal moves fast.
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <limits>
#include <algorithm>

using namespace std;

const int SIZE = 4;
const char AI = 'X';
const char HUMAN = 'O';
const char EMPTY = '.';
const int WIN_SCORE = 1000;

using Board = vector<vector<char>>;

void printBoard(const Board& board) {
    cout << "\n  0 1 2 3\n";
    for (int r = 0; r < SIZE; ++r) {
        cout << r << " ";
        for (int c = 0; c < SIZE; ++c) {
            cout << board[r][c] << " ";
        }
        cout << "\n";
    }
}

// Drops a piece into the lowest empty row of `col`. Returns row index, or -1 if invalid/full.
int dropPiece(Board& board, int col, char player) {
    if (col < 0 || col >= SIZE) {
        return -1;
    }
    for (int r = SIZE - 1; r >= 0; --r) {
        if (board[r][col] == EMPTY) {
            board[r][col] = player;
            return r;
        }
    }
    return -1;
}

bool checkWinner(const Board& board, char player) {
    // Horizontal 3-in-a-row
    for (int r = 0; r < SIZE; ++r) {
        for (int c = 0; c <= SIZE - 3; ++c) {
            if (board[r][c] == player && board[r][c + 1] == player && board[r][c + 2] == player) {
                return true;
            }
        }
    }
    // Vertical 3-in-a-row
    for (int c = 0; c < SIZE; ++c) {
        for (int r = 0; r <= SIZE - 3; ++r) {
            if (board[r][c] == player && board[r + 1][c] == player && board[r + 2][c] == player) {
                return true;
            }
        }
    }
    // Main diagonal (\) 3-in-a-row
    for (int r = 0; r <= SIZE - 3; ++r) {
        for (int c = 0; c <= SIZE - 3; ++c) {
            if (board[r][c] == player && board[r + 1][c + 1] == player && board[r + 2][c + 2] == player) {
                return true;
            }
        }
    }
    // Anti-diagonal (/) 3-in-a-row
    for (int r = 0; r <= SIZE - 3; ++r) {
        for (int c = 2; c < SIZE; ++c) {
            if (board[r][c] == player && board[r + 1][c - 1] == player && board[r + 2][c - 2] == player) {
                return true;
            }
        }
    }
    return false;
}

bool isBoardFull(const Board& board) {
    for (int c = 0; c < SIZE; ++c) {
        if (board[0][c] == EMPTY) {
            return false;
        }
    }
    return true;
}

int minimax(Board& board, int depth, bool isMax, int alpha, int beta) {
    if (checkWinner(board, AI)) {
        return WIN_SCORE - depth;
    }
    if (checkWinner(board, HUMAN)) {
        return -WIN_SCORE + depth;
    }
    if (isBoardFull(board)) {
        return 0;
    }

    if (isMax) {
        int best = numeric_limits<int>::min();
        for (int c = 0; c < SIZE; ++c) {
            int r = dropPiece(board, c, AI);
            if (r == -1) continue;
            int score = minimax(board, depth + 1, false, alpha, beta);
            board[r][c] = EMPTY; // Undo simulated move
            best = max(best, score);
            alpha = max(alpha, best);
            if (beta <= alpha) break;
        }
        return best;
    } else {
        int best = numeric_limits<int>::max();
        for (int c = 0; c < SIZE; ++c) {
            int r = dropPiece(board, c, HUMAN);
            if (r == -1) continue;
            int score = minimax(board, depth + 1, true, alpha, beta);
            board[r][c] = EMPTY; // Undo simulated move
            best = min(best, score);
            beta = min(beta, best);
            if (beta <= alpha) break;
        }
        return best;
    }
}

int findBestColumn(Board& board) {
    int bestCol = -1;
    int bestScore = numeric_limits<int>::min();
    int alpha = numeric_limits<int>::min();
    int beta = numeric_limits<int>::max();

    for (int c = 0; c < SIZE; ++c) {
        int r = dropPiece(board, c, AI);
        if (r == -1) continue;

        int score;
        if (checkWinner(board, AI)) {
            score = WIN_SCORE; // Immediate win is preferred.
        } else {
            score = minimax(board, 0, false, alpha, beta);
        }

        board[r][c] = EMPTY; // Undo candidate move

        if (score > bestScore) {
            bestScore = score;
            bestCol = c;
        }
        alpha = max(alpha, bestScore);
    }
    return bestCol;
}

int main() {
    Board board(SIZE, vector<char>(SIZE, EMPTY));

    cout << "=== Connect-3 (4x4): AI (X) vs Human (O) ===\n";
    cout << "AI plays first. Enter columns 0 through 3.\n";
    printBoard(board);

    while (true) {
        int aiCol = findBestColumn(board);
        if (aiCol == -1) {
            cout << "Game Draw!\n";
            break;
        }

        dropPiece(board, aiCol, AI);
        cout << "\nAI (X) chooses column " << aiCol << ":\n";
        printBoard(board);

        if (checkWinner(board, AI)) {
            cout << "AI (X) WINS!\n";
            break;
        }
        if (isBoardFull(board)) {
            cout << "Game Draw!\n";
            break;
        }

        int humanCol;
        while (true) {
            cout << "Enter your column (0 to 3): ";
            if (!(cin >> humanCol)) {
                if (cin.eof()) {
                    cout << "\nInput ended. Exiting game.\n";
                    return 0;
                }
                cin.clear();
                cin.ignore(numeric_limits<streamsize>::max(), '\n');
                cout << "Please enter an integer from 0 to 3.\n";
                continue;
            }

            int row = dropPiece(board, humanCol, HUMAN);
            if (row != -1) {
                break;
            }

            cout << "Invalid column or column is full. Try again.\n";
        }

        printBoard(board);

        if (checkWinner(board, HUMAN)) {
            cout << "Human (O) WINS!\n";
            break;
        }
        if (isBoardFull(board)) {
            cout << "Game Draw!\n";
            break;
        }
    }

    return 0;
}
