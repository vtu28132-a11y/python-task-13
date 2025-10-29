from functools import lru_cache
from typing import Tuple, List, Dict

def canonical(hand: Tuple[int, ...]) -> Tuple[int, ...]:
    """Return canonical tuple for memoization (sorted or stable order)"""
    # Keep order stable for reproducibility (we'll store as sorted ascending)
    return tuple(sorted(hand))

def best_outcome(hand1: Tuple[int, ...], hand2: Tuple[int, ...], turn: int=1):
    """
    Compute optimal score difference (player1 - player2) from the current state
    assuming perfect play.
    Returns (value, best_moves) where best_moves is list of cards the current player should play.
    - hand1, hand2: tuples of remaining cards for player1 and player2
    - turn: 1 if it's player1's turn to play next; 2 otherwise.
    """

    hand1 = canonical(hand1)
    hand2 = canonical(hand2)

    @lru_cache(maxsize=None)
    def dp(h1: Tuple[int, ...], h2: Tuple[int, ...], turn: int) -> Tuple[int, Tuple[int, ...]]:
        # If no cards left, score difference is 0.
        if not h1 and not h2:
            return 0, tuple()

        # If one side has no cards but other does — shouldn't happen in well-formed game
        # because hands are same length; but handle it:
        if not h1:
            return -0, tuple()
        if not h2:
            return 0, tuple()

        best_value = None
        best_moves: List[int] = []

        if turn == 1:
            # Player1 chooses a card c1, then player2 chooses c2 => trick resolves,
            # so player1 must assume player2 will respond to minimize player1's final score.
            for i, c1 in enumerate(h1):
                # construct new h1 without c1
                new_h1 = list(h1)
                new_h1.pop(i)
                new_h1 = canonical(tuple(new_h1))

                # Now it's player2's turn to play a card in response
                # Player2 will choose c2 to minimize player1's eventual score
                worst_for_p1 = None
                for j, c2 in enumerate(h2):
                    new_h2 = list(h2)
                    new_h2.pop(j)
                    new_h2 = canonical(tuple(new_h2))

                    # Resolve trick
                    trick_score = 1 if c1 > c2 else 0  # player1 gets 1 if higher, else 0
                    # Next turn: player1 starts the next trick (we'll keep turn=1 again)
                    val, _ = dp(new_h1, new_h2, 1)
                    total = trick_score + val

                    if worst_for_p1 is None or total < worst_for_p1:
                        worst_for_p1 = total

                # After player1 plays c1, assuming player2 responds optimally (worst_for_p1),
                # we check if this c1 is the best choice for player1.
                if best_value is None or worst_for_p1 > best_value:
                    best_value = worst_for_p1
                    best_moves = [c1]
                elif worst_for_p1 == best_value:
                    best_moves.append(c1)

        else:
            # turn == 2 (player2 chooses a card first, player1 responds)
            # Symmetric but player2 wants to minimize final (player1 - player2)
            for i, c2 in enumerate(h2):
                new_h2 = list(h2)
                new_h2.pop(i)
                new_h2 = canonical(tuple(new_h2))

                worst_for_p2 = None  # but we track best (smallest) final value from player2 perspective
                for j, c1 in enumerate(h1):
                    new_h1 = list(h1)
                    new_h1.pop(j)
                    new_h1 = canonical(tuple(new_h1))

                    # Resolve trick: player1 gets point if c1 > c2
                    trick_score = 1 if c1 > c2 else 0
                    # Next turn player2 starts next trick (turn=2)
                    val, _ = dp(new_h1, new_h2, 2)
                    # Because dp returns (player1 - player2) from the subsequent state,
                    # the total is trick_score + val
                    total = trick_score + val

                    if worst_for_p2 is None or total > worst_for_p2:
                        # player1 will choose the response that maximizes player1's score
                        worst_for_p2 = total

                # player2 picks the c2 that minimizes the final score (best for player2)
                if best_value is None or worst_for_p2 < best_value:
                    best_value = worst_for_p2
                    best_moves = [c2]
                elif worst_for_p2 == best_value:
                    best_moves.append(c2)

        return best_value, tuple(sorted(set(best_moves)))

    return dp(hand1, hand2, turn)


if __name__ == "__main__":
    # Example usage:
    # Cards 1..6. Player1 has [6,1,3], Player2 has [5,4,2]
    p1 = (6, 1, 3)
    p2 = (5, 4, 2)
    value, moves = best_outcome(p1, p2, turn=1)
    print("Optimal final score difference (Player1 - Player2):", value)
    print("Best first-move(s) for current player (Player1):", moves)

    # If you want full policy (what to play in every reachable state), you can
    # traverse dp cache or adapt function to return move mapping.
