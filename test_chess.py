"""Comprehensive TDD unit tests for Pawn (TPawn) and King (TKing) chess pieces.

Practical Work #4: TDD Chess (Python + pytest).
Selected pieces: Pawn (TPawn) and King (TKing) — avoids forbidden Bishop-Knight / Bishop-Queen pairs.
Covers:
  - Positive moves (standard moves, 2-square pawn opening, all 8 king directions)
  - Negative moves (out-of-board, unreachable squares, blocked path, friendly capture, moving into check)
  - All special situations: en passant, pawn promotion (including capture-promotion), kingside & queenside castling
  - Dedicated capture tests verifying TChessMove and standard algebraic notation via asString()
"""
from __future__ import annotations

import pytest

from chess_model import (
    EChessmanType,
    ESide,
    InvalidMoveError,
    OutOfBoardMoveError,
    TChessBoard,
    TChessField,
    TChessMove,
    TKing,
    TPawn,
    TQueen,
    TRook,
    iChessman,
)


# =============================================================================
# 1. Board & Interface Contract
# =============================================================================


class TestBoardAndInterface:
    def test_board_has_64_constant_fields(self):
        board = TChessBoard()
        assert len(board.fields) == 64
        f = board.getField("2", "e")
        assert f.getRow() == "2"
        assert f.getCol() == "e"
        assert f.isBusy() is None

    def test_pieces_implement_ichessman_interface(self):
        board = TChessBoard()
        pawn = TPawn(board.field("e2"), ESide.WHITE, board)
        king = TKing(board.field("e1"), ESide.WHITE, board)
        assert isinstance(pawn, iChessman)
        assert isinstance(king, iChessman)
        assert pawn.getPosition() == board.field("e2")
        assert board.field("e2").isBusy() is pawn
        assert king.getPosition() == board.field("e1")
        assert board.field("e1").isBusy() is king


# =============================================================================
# 2. Pawn (TPawn): Positive Moves
# =============================================================================


class TestPawnPositiveMoves:
    def test_white_pawn_single_step_forward(self):
        board = TChessBoard()
        pawn = TPawn(board.field("e2"), ESide.WHITE, board)
        move = pawn.goToPosition(board.field("e3"))
        assert isinstance(move, TChessMove)
        assert pawn.getPosition() == board.field("e3")
        assert board.field("e2").isBusy() is None
        assert board.field("e3").isBusy() is pawn
        assert move.asString() == "e3"

    def test_black_pawn_single_step_forward(self):
        board = TChessBoard()
        pawn = TPawn(board.field("d7"), ESide.BLACK, board)
        move = pawn.goToPosition(board.field("d6"))
        assert pawn.getPosition() == board.field("d6")
        assert move.asString() == "d6"

    def test_white_pawn_initial_double_step(self):
        board = TChessBoard()
        pawn = TPawn(board.field("e2"), ESide.WHITE, board)
        move = pawn.goToPosition(board.field("e4"))
        assert pawn.getPosition() == board.field("e4")
        assert move.asString() == "e4"

    def test_black_pawn_initial_double_step(self):
        board = TChessBoard()
        pawn = TPawn(board.field("c7"), ESide.BLACK, board)
        move = pawn.goToPosition(board.field("c5"))
        assert pawn.getPosition() == board.field("c5")
        assert move.asString() == "c5"


# =============================================================================
# 3. Pawn (TPawn): Special Situations (En Passant & Promotion)
# =============================================================================


class TestPawnSpecialSituations:
    def test_white_pawn_en_passant_capture(self):
        board = TChessBoard()
        white_pawn = TPawn(board.field("e5"), ESide.WHITE, board)
        black_pawn = TPawn(board.field("d7"), ESide.BLACK, board)

        # Black makes a double-step advance next to the white pawn
        black_pawn.goToPosition(board.field("d5"))
        assert board.field("d5").isBusy() is black_pawn

        # White captures en passant on d6
        move = white_pawn.goToPosition(board.field("d6"))
        assert white_pawn.getPosition() == board.field("d6")
        assert board.field("d5").isBusy() is None
        assert move.isCapture() is True
        assert move.isEnPassant is True
        assert move.capturedPiece is black_pawn
        assert move.asString() == "exd6 e.p."

    def test_black_pawn_en_passant_capture(self):
        board = TChessBoard()
        black_pawn = TPawn(board.field("d4"), ESide.BLACK, board)
        white_pawn = TPawn(board.field("c2"), ESide.WHITE, board)

        white_pawn.goToPosition(board.field("c4"))
        move = black_pawn.goToPosition(board.field("c3"))

        assert black_pawn.getPosition() == board.field("c3")
        assert board.field("c4").isBusy() is None
        assert move.isEnPassant is True
        assert move.capturedPiece is white_pawn
        assert move.asString() == "dxc3 e.p."

    def test_en_passant_forbidden_if_enemy_moved_one_square(self):
        board = TChessBoard()
        white_pawn = TPawn(board.field("e5"), ESide.WHITE, board)
        black_pawn = TPawn(board.field("d6"), ESide.BLACK, board)
        black_pawn.goToPosition(board.field("d5"))

        with pytest.raises(InvalidMoveError):
            white_pawn.goToPosition(board.field("d6"))

    def test_en_passant_forbidden_after_intervening_move(self):
        board = TChessBoard()
        white_pawn = TPawn(board.field("e5"), ESide.WHITE, board)
        white_other = TPawn(board.field("a2"), ESide.WHITE, board)
        black_pawn = TPawn(board.field("d7"), ESide.BLACK, board)

        black_pawn.goToPosition(board.field("d5"))
        # Intervening move forfeits en passant right
        white_other.goToPosition(board.field("a3"))

        with pytest.raises(InvalidMoveError):
            white_pawn.goToPosition(board.field("d6"))

    @pytest.mark.parametrize(
        "promo_type,expected_notation",
        [
            (EChessmanType.QUEEN, "e8=Q"),
            (EChessmanType.ROOK, "e8=R"),
            (EChessmanType.BISHOP, "e8=B"),
            (EChessmanType.KNIGHT, "e8=N"),
        ],
    )
    def test_white_pawn_promotion_on_8th_rank(self, promo_type, expected_notation):
        board = TChessBoard()
        pawn = TPawn(board.field("e7"), ESide.WHITE, board)
        move = pawn.goToPosition(board.field("e8"), promotionType=promo_type)

        assert move.promotionType is promo_type
        assert move.asString() == expected_notation
        promoted = board.field("e8").isBusy()
        assert promoted is not None
        assert promoted.getType() is promo_type
        assert promoted.getSide() is ESide.WHITE

    def test_black_pawn_default_promotion_to_queen_on_1st_rank(self):
        board = TChessBoard()
        pawn = TPawn(board.field("a2"), ESide.BLACK, board)
        move = pawn.goToPosition(board.field("a1"))
        assert move.promotionType is EChessmanType.QUEEN
        assert move.asString() == "a1=Q"
        assert board.field("a1").isBusy().getType() is EChessmanType.QUEEN

    def test_pawn_cannot_promote_to_king_or_pawn(self):
        board = TChessBoard()
        pawn = TPawn(board.field("b7"), ESide.WHITE, board)
        with pytest.raises(InvalidMoveError):
            pawn.goToPosition(board.field("b8"), promotionType=EChessmanType.KING)
        with pytest.raises(InvalidMoveError):
            pawn.goToPosition(board.field("b8"), promotionType=EChessmanType.PAWN)


# =============================================================================
# 4. Pawn (TPawn): Negative Moves
# =============================================================================


class TestPawnNegativeMoves:
    @pytest.mark.parametrize("row,col", [("9", "e"), ("0", "a"), ("4", "i"), ("1", "z")])
    def test_pawn_cannot_move_out_of_board(self, row, col):
        board = TChessBoard()
        pawn = TPawn(board.field("e7"), ESide.WHITE, board)
        with pytest.raises(OutOfBoardMoveError):
            pawn.goToPosition(TChessField(row, col))

    def test_pawn_cannot_move_backward(self):
        board = TChessBoard()
        white_pawn = TPawn(board.field("e4"), ESide.WHITE, board)
        black_pawn = TPawn(board.field("d5"), ESide.BLACK, board)
        with pytest.raises(InvalidMoveError):
            white_pawn.goToPosition(board.field("e3"))
        with pytest.raises(InvalidMoveError):
            black_pawn.goToPosition(board.field("d6"))

    def test_pawn_cannot_move_sideways_or_to_same_field(self):
        board = TChessBoard()
        pawn = TPawn(board.field("e4"), ESide.WHITE, board)
        with pytest.raises(InvalidMoveError):
            pawn.goToPosition(board.field("f4"))
        with pytest.raises(InvalidMoveError):
            pawn.goToPosition(board.field("e4"))

    def test_pawn_cannot_double_step_after_first_move(self):
        board = TChessBoard()
        pawn = TPawn(board.field("e2"), ESide.WHITE, board)
        pawn.goToPosition(board.field("e3"))
        with pytest.raises(InvalidMoveError):
            pawn.goToPosition(board.field("e5"))

    def test_pawn_cannot_jump_over_blocking_piece_on_double_step(self):
        board = TChessBoard()
        pawn = TPawn(board.field("e2"), ESide.WHITE, board)
        TRook(board.field("e3"), ESide.BLACK, board)
        with pytest.raises(InvalidMoveError):
            pawn.goToPosition(board.field("e4"))

    def test_pawn_cannot_capture_straight_ahead(self):
        board = TChessBoard()
        pawn = TPawn(board.field("e4"), ESide.WHITE, board)
        TPawn(board.field("e5"), ESide.BLACK, board)
        with pytest.raises(InvalidMoveError):
            pawn.goToPosition(board.field("e5"))

    def test_pawn_cannot_move_diagonally_without_target(self):
        board = TChessBoard()
        pawn = TPawn(board.field("e4"), ESide.WHITE, board)
        with pytest.raises(InvalidMoveError):
            pawn.goToPosition(board.field("d5"))

    def test_pawn_cannot_capture_allied_piece(self):
        board = TChessBoard()
        pawn = TPawn(board.field("e4"), ESide.WHITE, board)
        TPawn(board.field("f5"), ESide.WHITE, board)
        with pytest.raises(InvalidMoveError):
            pawn.goToPosition(board.field("f5"))


# =============================================================================
# 5. King (TKing): Positive Moves
# =============================================================================


class TestKingPositiveMoves:
    @pytest.mark.parametrize(
        "dest,expected_san",
        [
            ("d5", "Kd5"),
            ("e5", "Ke5"),
            ("f5", "Kf5"),
            ("d4", "Kd4"),
            ("f4", "Kf4"),
            ("d3", "Kd3"),
            ("e3", "Ke3"),
            ("f3", "Kf3"),
        ],
    )
    def test_king_moves_one_square_in_all_8_directions(self, dest, expected_san):
        board = TChessBoard()
        king = TKing(board.field("e4"), ESide.WHITE, board)
        move = king.goToPosition(board.field(dest))
        assert king.getPosition() == board.field(dest)
        assert board.field("e4").isBusy() is None
        assert board.field(dest).isBusy() is king
        assert move.asString() == expected_san


# =============================================================================
# 6. King (TKing): Special Situations (Kingside & Queenside Castling)
# =============================================================================


class TestKingCastling:
    def test_white_kingside_castling(self):
        board = TChessBoard()
        king = TKing(board.field("e1"), ESide.WHITE, board)
        rook = TRook(board.field("h1"), ESide.WHITE, board)

        move = king.goToPosition(board.field("g1"))
        assert king.getPosition() == board.field("g1")
        assert rook.getPosition() == board.field("f1")
        assert board.field("e1").isBusy() is None
        assert board.field("h1").isBusy() is None
        assert move.asString() == "O-O"

    def test_white_queenside_castling(self):
        board = TChessBoard()
        king = TKing(board.field("e1"), ESide.WHITE, board)
        rook = TRook(board.field("a1"), ESide.WHITE, board)

        move = king.goToPosition(board.field("c1"))
        assert king.getPosition() == board.field("c1")
        assert rook.getPosition() == board.field("d1")
        assert board.field("a1").isBusy() is None
        assert move.asString() == "O-O-O"

    def test_black_kingside_and_queenside_castling(self):
        # Kingside
        b1 = TChessBoard()
        k1 = TKing(b1.field("e8"), ESide.BLACK, b1)
        r1 = TRook(b1.field("h8"), ESide.BLACK, b1)
        m1 = k1.goToPosition(b1.field("g8"))
        assert k1.getPosition() == b1.field("g8")
        assert r1.getPosition() == b1.field("f8")
        assert m1.asString() == "O-O"

        # Queenside
        b2 = TChessBoard()
        k2 = TKing(b2.field("e8"), ESide.BLACK, b2)
        r2 = TRook(b2.field("a8"), ESide.BLACK, b2)
        m2 = k2.goToPosition(b2.field("c8"))
        assert k2.getPosition() == b2.field("c8")
        assert r2.getPosition() == b2.field("d8")
        assert m2.asString() == "O-O-O"

    def test_castling_forbidden_if_king_already_moved(self):
        board = TChessBoard()
        king = TKing(board.field("e1"), ESide.WHITE, board)
        TRook(board.field("h1"), ESide.WHITE, board)
        king.goToPosition(board.field("e2"))
        king.goToPosition(board.field("e1"))
        with pytest.raises(InvalidMoveError):
            king.goToPosition(board.field("g1"))

    def test_castling_forbidden_if_rook_already_moved(self):
        board = TChessBoard()
        king = TKing(board.field("e1"), ESide.WHITE, board)
        rook = TRook(board.field("h1"), ESide.WHITE, board)
        rook.goToPosition(board.field("h2"))
        rook.goToPosition(board.field("h1"))
        with pytest.raises(InvalidMoveError):
            king.goToPosition(board.field("g1"))

    def test_castling_forbidden_if_path_blocked(self):
        board = TChessBoard()
        king = TKing(board.field("e1"), ESide.WHITE, board)
        TRook(board.field("a1"), ESide.WHITE, board)
        # Even b1 blocks queenside castling
        TPawn(board.field("b1"), ESide.WHITE, board)
        with pytest.raises(InvalidMoveError):
            king.goToPosition(board.field("c1"))

    def test_castling_forbidden_when_king_in_check(self):
        board = TChessBoard()
        king = TKing(board.field("e1"), ESide.WHITE, board)
        TRook(board.field("h1"), ESide.WHITE, board)
        TRook(board.field("e8"), ESide.BLACK, board)
        with pytest.raises(InvalidMoveError):
            king.goToPosition(board.field("g1"))

    def test_castling_forbidden_through_attacked_square(self):
        board = TChessBoard()
        king = TKing(board.field("e1"), ESide.WHITE, board)
        TRook(board.field("h1"), ESide.WHITE, board)
        # Black rook attacks f1
        TRook(board.field("f8"), ESide.BLACK, board)
        with pytest.raises(InvalidMoveError):
            king.goToPosition(board.field("g1"))


# =============================================================================
# 7. King (TKing): Negative Moves
# =============================================================================


class TestKingNegativeMoves:
    @pytest.mark.parametrize("row,col", [("0", "a"), ("9", "h"), ("1", "`"), ("8", "i")])
    def test_king_cannot_move_out_of_board(self, row, col):
        board = TChessBoard()
        king = TKing(board.field("a1"), ESide.WHITE, board)
        with pytest.raises(OutOfBoardMoveError):
            king.goToPosition(TChessField(row, col))

    def test_king_cannot_move_two_squares_non_castling(self):
        board = TChessBoard()
        king = TKing(board.field("e4"), ESide.WHITE, board)
        with pytest.raises(InvalidMoveError):
            king.goToPosition(board.field("e6"))
        with pytest.raises(InvalidMoveError):
            king.goToPosition(board.field("g6"))
        with pytest.raises(InvalidMoveError):
            king.goToPosition(board.field("g4"))

    def test_king_cannot_stay_on_same_field_or_capture_ally(self):
        board = TChessBoard()
        king = TKing(board.field("e4"), ESide.WHITE, board)
        TPawn(board.field("e5"), ESide.WHITE, board)
        with pytest.raises(InvalidMoveError):
            king.goToPosition(board.field("e4"))
        with pytest.raises(InvalidMoveError):
            king.goToPosition(board.field("e5"))

    def test_king_cannot_move_into_check(self):
        board = TChessBoard()
        king = TKing(board.field("e4"), ESide.WHITE, board)
        TRook(board.field("f8"), ESide.BLACK, board)
        with pytest.raises(InvalidMoveError):
            king.goToPosition(board.field("f4"))

    def test_king_cannot_capture_defended_enemy_piece(self):
        board = TChessBoard()
        king = TKing(board.field("e4"), ESide.WHITE, board)
        TPawn(board.field("e5"), ESide.BLACK, board)
        # Black rook defends e5
        TRook(board.field("e8"), ESide.BLACK, board)
        with pytest.raises(InvalidMoveError):
            king.goToPosition(board.field("e5"))


# =============================================================================
# 8. Dedicated Capture & TChessMove.asString() Notation Tests (Task Item 4)
# =============================================================================


class TestCaptureAndChessNotation:
    def test_white_pawn_captures_black_rook_notation(self):
        board = TChessBoard()
        pawn = TPawn(board.field("e4"), ESide.WHITE, board)
        enemy_rook = TRook(board.field("d5"), ESide.BLACK, board)

        move = pawn.goToPosition(board.field("d5"))
        assert move.isCapture() is True
        assert move.capturedPiece is enemy_rook
        assert pawn.getPosition() == board.field("d5")
        assert board.field("d5").isBusy() is pawn
        assert enemy_rook not in board.getPieces()
        assert move.asString() == "exd5"

    def test_white_pawn_capture_with_promotion_notation(self):
        board = TChessBoard()
        pawn = TPawn(board.field("e7"), ESide.WHITE, board)
        enemy_rook = TRook(board.field("d8"), ESide.BLACK, board)

        move = pawn.goToPosition(board.field("d8"), promotionType=EChessmanType.QUEEN)
        assert move.isCapture() is True
        assert move.capturedPiece is enemy_rook
        assert move.promotionType is EChessmanType.QUEEN
        assert move.asString() == "exd8=Q"
        assert board.field("d8").isBusy().getType() is EChessmanType.QUEEN

    def test_king_captures_undefended_enemy_piece_notation(self):
        board = TChessBoard()
        king = TKing(board.field("e4"), ESide.WHITE, board)
        enemy_pawn = TPawn(board.field("f5"), ESide.BLACK, board)

        move = king.goToPosition(board.field("f5"))
        assert move.isCapture() is True
        assert move.capturedPiece is enemy_pawn
        assert king.getPosition() == board.field("f5")
        assert board.field("e4").isBusy() is None
        assert board.field("f5").isBusy() is king
        assert enemy_pawn not in board.getPieces()
        assert move.asString() == "Kxf5"

    def test_black_pawn_captures_white_queen_notation(self):
        board = TChessBoard()
        black_pawn = TPawn(board.field("c5"), ESide.BLACK, board)
        white_queen = TQueen(board.field("d4"), ESide.WHITE, board)

        move = black_pawn.goToPosition(board.field("d4"))
        assert move.isCapture() is True
        assert move.capturedPiece is white_queen
        assert move.asString() == "cxd4"
