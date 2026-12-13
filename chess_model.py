"""Minimal chess domain model developed via TDD (Practical Work #4).

Implements interfaces and classes specified in the assignment:
- EChessmanType, ESide
- TChessField (64 constant-coordinate fields on TChessBoard)
- TChessMove with algebraic chess notation via asString()
- iChessman (ABC), TChessman
- TPawn, TKing (target figures), plus supporting TRook and TQueen
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, List, Optional, Tuple


class ChessError(Exception):
    """Base exception for chess rule violations."""


class InvalidMoveError(ChessError):
    """Raised when a chess piece attempts an illegal move."""


class OutOfBoardMoveError(InvalidMoveError):
    """Raised when a target field lies outside the 8x8 chess board."""


class EChessmanType(Enum):
    PAWN = "PAWN"
    ROOK = "ROOK"
    KNIGHT = "KNIGHT"
    BISHOP = "BISHOP"
    QUEEN = "QUEEN"
    KING = "KING"

    def notation_letter(self) -> str:
        mapping = {
            EChessmanType.PAWN: "",
            EChessmanType.ROOK: "R",
            EChessmanType.KNIGHT: "N",
            EChessmanType.BISHOP: "B",
            EChessmanType.QUEEN: "Q",
            EChessmanType.KING: "K",
        }
        return mapping[self]


class ESide(Enum):
    WHITE = "WHITE"
    BLACK = "BLACK"

    def opposite(self) -> "ESide":
        return ESide.BLACK if self is ESide.WHITE else ESide.WHITE


VALID_ROWS = "12345678"
VALID_COLS = "abcdefgh"


class TChessField:
    """Represents a chess board square addressed by (row, col)."""

    def __init__(self, row: str, col: str) -> None:
        if not isinstance(row, str) or not isinstance(col, str) or len(row) != 1 or len(col) != 1:
            raise ValueError(f"row and col must be single characters, got row={row!r}, col={col!r}")
        self._row = row
        self._col = col.lower()
        self._occupant: Optional[TChessman] = None

    def getRow(self) -> str:
        return self._row

    def getCol(self) -> str:
        return self._col

    def isOnBoard(self) -> bool:
        return self._row in VALID_ROWS and self._col in VALID_COLS

    def rowIndex(self) -> int:
        return VALID_ROWS.index(self._row)

    def colIndex(self) -> int:
        return VALID_COLS.index(self._col)

    def isBusy(self) -> Optional["TChessman"]:
        """Returns the piece currently occupying this field, or None if empty."""
        return self._occupant

    def _setOccupant(self, piece: Optional["TChessman"]) -> None:
        self._occupant = piece

    def algebraic(self) -> str:
        return f"{self._col}{self._row}"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TChessField):
            return NotImplemented
        return self._row == other._row and self._col == other._col

    def __hash__(self) -> int:
        return hash((self._row, self._col))

    def __repr__(self) -> str:
        return f"TChessField({self._row!r}, {self._col!r})"


class TChessMove:
    """Represents a completed chess move and renders standard algebraic notation."""

    def __init__(
        self,
        piece: "TChessman",
        fromField: TChessField,
        toField: TChessField,
        capturedPiece: Optional["TChessman"] = None,
        isEnPassant: bool = False,
        promotionType: Optional[EChessmanType] = None,
        castling: Optional[str] = None,
        isCheck: bool = False,
    ) -> None:
        self.piece = piece
        self.fromField = fromField
        self.toField = toField
        self.capturedPiece = capturedPiece
        self.isEnPassant = isEnPassant
        self.promotionType = promotionType
        self.castling = castling
        self.isCheck = isCheck

    def isCapture(self) -> bool:
        return self.capturedPiece is not None

    def asString(self) -> str:
        """Returns the move in standard algebraic chess notation (SAN)."""
        suffix = "+" if self.isCheck else ""
        if self.castling in ("O-O", "O-O-O"):
            return f"{self.castling}{suffix}"

        piece_type = self.piece.getType()
        dest = self.toField.algebraic()
        capture_mark = "x" if self.isCapture() else ""

        if piece_type is EChessmanType.PAWN:
            prefix = f"{self.fromField.getCol()}{capture_mark}" if self.isCapture() else ""
            promo = f"={self.promotionType.notation_letter()}" if self.promotionType else ""
            ep = " e.p." if self.isEnPassant else ""
            return f"{prefix}{dest}{promo}{ep}{suffix}"

        letter = piece_type.notation_letter()
        return f"{letter}{capture_mark}{dest}{suffix}"

    def __repr__(self) -> str:
        return f"TChessMove({self.asString()!r})"


class TChessBoard:
    """Array of 64 constant TChessField objects with occupancy and attack helpers."""

    def __init__(self) -> None:
        self._fields: List[TChessField] = [
            TChessField(r, c) for r in VALID_ROWS for c in VALID_COLS
        ]
        self._byCoord: Dict[Tuple[str, str], TChessField] = {
            (f.getRow(), f.getCol()): f for f in self._fields
        }
        self._pieces: List[TChessman] = []
        self.lastMove: Optional[TChessMove] = None

    @property
    def fields(self) -> Tuple[TChessField, ...]:
        return tuple(self._fields)

    def getField(self, row: str, col: str) -> TChessField:
        key = (row, col.lower())
        if key not in self._byCoord:
            raise OutOfBoardMoveError(f"Field ({row!r}, {col!r}) is outside the 8x8 board.")
        return self._byCoord[key]

    def field(self, algebraic: str) -> TChessField:
        """Convenience lookup by algebraic coordinate, e.g. board.field('e2')."""
        if len(algebraic) != 2:
            raise OutOfBoardMoveError(f"Invalid algebraic coordinate: {algebraic!r}")
        col, row = algebraic[0].lower(), algebraic[1]
        return self.getField(row, col)

    def resolveField(self, candidate: TChessField) -> TChessField:
        if not candidate.isOnBoard():
            raise OutOfBoardMoveError(
                f"Target field {candidate.algebraic()!r} is outside the chess board."
            )
        return self.getField(candidate.getRow(), candidate.getCol())

    def registerPiece(self, piece: "TChessman") -> None:
        pos = self.resolveField(piece.getPosition())
        if pos.isBusy() is not None and pos.isBusy() is not piece:
            raise ChessError(f"Field {pos.algebraic()} is already occupied by {pos.isBusy()}.")
        pos._setOccupant(piece)
        piece._position = pos
        if piece not in self._pieces:
            self._pieces.append(piece)

    def removePiece(self, piece: "TChessman") -> None:
        if piece.getPosition().isBusy() is piece:
            piece.getPosition()._setOccupant(None)
        if piece in self._pieces:
            self._pieces.remove(piece)

    def getPieces(self, side: Optional[ESide] = None) -> List["TChessman"]:
        if side is None:
            return list(self._pieces)
        return [p for p in self._pieces if p.getSide() is side]

    def isFieldUnderAttack(self, target: TChessField, bySide: ESide) -> bool:
        resolved = self.resolveField(target)
        for attacker in self.getPieces(bySide):
            if attacker.attacksField(resolved):
                return True
        return False


class iChessman(ABC):
    """Abstract interface for all chess pieces."""

    @abstractmethod
    def getPosition(self) -> TChessField:
        raise NotImplementedError

    @abstractmethod
    def goToPosition(self, target: TChessField) -> TChessMove:
        raise NotImplementedError


class TChessman(iChessman):
    """Base concrete class for chess pieces."""

    def __init__(
        self,
        chessmanType: EChessmanType,
        position: TChessField,
        side: ESide,
        board: Optional[TChessBoard] = None,
    ) -> None:
        if not position.isOnBoard():
            raise OutOfBoardMoveError(
                f"Initial position {position.algebraic()!r} is outside the chess board."
            )
        self._type = chessmanType
        self._side = side
        self._board = board if board is not None else TChessBoard()
        self._position = self._board.resolveField(position)
        self._hasMoved = False
        self._board.registerPiece(self)

    def getType(self) -> EChessmanType:
        return self._type

    def getSide(self) -> ESide:
        return self._side

    def getBoard(self) -> TChessBoard:
        return self._board

    def hasMoved(self) -> bool:
        return self._hasMoved

    def getPosition(self) -> TChessField:
        return self._position

    def attacksField(self, target: TChessField) -> bool:
        """Whether this piece controls/attacks the given board square."""
        return False

    def goToPosition(self, target: TChessField) -> TChessMove:
        raise NotImplementedError("Subclasses must implement goToPosition().")

    def _validateTargetField(self, target: TChessField) -> TChessField:
        if not isinstance(target, TChessField):
            raise InvalidMoveError("Target must be a TChessField instance.")
        resolved = self._board.resolveField(target)
        if resolved == self._position:
            raise InvalidMoveError("Cannot move to the same field.")
        occupant = resolved.isBusy()
        if occupant is not None and occupant.getSide() is self._side:
            raise InvalidMoveError(
                f"Cannot capture allied piece at {resolved.algebraic()}."
            )
        return resolved

    def _applyStandardMove(
        self,
        resolvedTarget: TChessField,
        captured: Optional["TChessman"] = None,
        isEnPassant: bool = False,
        promotionType: Optional[EChessmanType] = None,
        castling: Optional[str] = None,
    ) -> TChessMove:
        origin = self._position
        if captured is not None:
            self._board.removePiece(captured)
        origin._setOccupant(None)
        resolvedTarget._setOccupant(self)
        self._position = resolvedTarget
        self._hasMoved = True

        move = TChessMove(
            piece=self,
            fromField=origin,
            toField=resolvedTarget,
            capturedPiece=captured,
            isEnPassant=isEnPassant,
            promotionType=promotionType,
            castling=castling,
        )
        self._board.lastMove = move
        return move

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self._side.value}, {self._position.algebraic()})"


class TPawn(TChessman):
    """Chess Pawn supporting single/double push, diagonal capture, en passant, and promotion."""

    VALID_PROMOTIONS = {
        EChessmanType.QUEEN,
        EChessmanType.ROOK,
        EChessmanType.BISHOP,
        EChessmanType.KNIGHT,
    }

    def __init__(
        self,
        position: TChessField,
        side: ESide,
        board: Optional[TChessBoard] = None,
    ) -> None:
        super().__init__(EChessmanType.PAWN, position, side, board)

    @property
    def _direction(self) -> int:
        return 1 if self._side is ESide.WHITE else -1

    @property
    def _startRow(self) -> str:
        return "2" if self._side is ESide.WHITE else "7"

    @property
    def _promotionRow(self) -> str:
        return "8" if self._side is ESide.WHITE else "1"

    def attacksField(self, target: TChessField) -> bool:
        d_row = target.rowIndex() - self._position.rowIndex()
        d_col = abs(target.colIndex() - self._position.colIndex())
        return d_row == self._direction and d_col == 1

    def goToPosition(
        self,
        target: TChessField,
        promotionType: Optional[EChessmanType] = None,
    ) -> TChessMove:
        resolved = self._validateTargetField(target)
        from_r, from_c = self._position.rowIndex(), self._position.colIndex()
        to_r, to_c = resolved.rowIndex(), resolved.colIndex()
        d_row = to_r - from_r
        d_col = to_c - from_c

        occupant = resolved.isBusy()
        captured: Optional[TChessman] = None
        is_en_passant = False

        # 1. Straight single-step advance (must be empty)
        if d_col == 0 and d_row == self._direction:
            if occupant is not None:
                raise InvalidMoveError(
                    f"Pawn cannot advance onto occupied square {resolved.algebraic()}."
                )

        # 2. Straight two-step advance from starting rank (both squares must be empty)
        elif d_col == 0 and d_row == 2 * self._direction:
            if self._position.getRow() != self._startRow or self._hasMoved:
                raise InvalidMoveError("Pawn can advance two squares only on its initial move.")
            mid_row = VALID_ROWS[from_r + self._direction]
            mid_field = self._board.getField(mid_row, self._position.getCol())
            if mid_field.isBusy() is not None or occupant is not None:
                raise InvalidMoveError("Path is blocked for two-square pawn advance.")

        # 3. Diagonal capture or en passant
        elif abs(d_col) == 1 and d_row == self._direction:
            if occupant is not None:
                captured = occupant
            else:
                # Check en passant eligibility
                last = self._board.lastMove
                if (
                    last is not None
                    and last.piece.getType() is EChessmanType.PAWN
                    and last.piece.getSide() is self._side.opposite()
                    and abs(last.toField.rowIndex() - last.fromField.rowIndex()) == 2
                    and last.toField.rowIndex() == from_r
                    and last.toField.colIndex() == to_c
                ):
                    adjacent_field = self._board.getField(self._position.getRow(), resolved.getCol())
                    ep_target = adjacent_field.isBusy()
                    if ep_target is last.piece:
                        captured = ep_target
                        is_en_passant = True
                if not is_en_passant:
                    raise InvalidMoveError(
                        f"Pawn cannot move diagonally to empty square {resolved.algebraic()}."
                    )
        else:
            raise InvalidMoveError(
                f"Illegal pawn move from {self._position.algebraic()} to {resolved.algebraic()}."
            )

        # 4. Handle promotion on last rank
        applied_promo: Optional[EChessmanType] = None
        if resolved.getRow() == self._promotionRow:
            applied_promo = promotionType if promotionType is not None else EChessmanType.QUEEN
            if applied_promo not in self.VALID_PROMOTIONS:
                raise InvalidMoveError(f"Cannot promote pawn to {applied_promo.value}.")
        elif promotionType is not None:
            raise InvalidMoveError("Promotion is only allowed on the final rank.")

        move = self._applyStandardMove(
            resolved,
            captured=captured,
            isEnPassant=is_en_passant,
            promotionType=applied_promo,
        )

        # Replace pawn on board with promoted piece type if promoted
        if applied_promo is not None:
            self._promoteOnBoard(resolved, applied_promo)

        return move

    def _promoteOnBoard(self, field: TChessField, newType: EChessmanType) -> None:
        self._board.removePiece(self)
        if newType is EChessmanType.ROOK:
            promoted: TChessman = TRook(field, self._side, self._board)
        elif newType is EChessmanType.QUEEN:
            promoted = TQueen(field, self._side, self._board)
        else:
            promoted = TChessman(newType, field, self._side, self._board)
        promoted._hasMoved = True


class TRook(TChessman):
    """Supporting Rook class used for castling, attack checks, and captures."""

    def __init__(
        self,
        position: TChessField,
        side: ESide,
        board: Optional[TChessBoard] = None,
    ) -> None:
        super().__init__(EChessmanType.ROOK, position, side, board)

    def _pathClear(self, target: TChessField) -> bool:
        r1, c1 = self._position.rowIndex(), self._position.colIndex()
        r2, c2 = target.rowIndex(), target.colIndex()
        if r1 != r2 and c1 != c2:
            return False
        if r1 == r2 and c1 == c2:
            return False
        step_r = 0 if r1 == r2 else (1 if r2 > r1 else -1)
        step_c = 0 if c1 == c2 else (1 if c2 > c1 else -1)
        cr, cc = r1 + step_r, c1 + step_c
        while (cr, cc) != (r2, c2):
            if self._board.getField(VALID_ROWS[cr], VALID_COLS[cc]).isBusy() is not None:
                return False
            cr += step_r
            cc += step_c
        return True

    def attacksField(self, target: TChessField) -> bool:
        return self._pathClear(target)

    def goToPosition(self, target: TChessField) -> TChessMove:
        resolved = self._validateTargetField(target)
        if not self._pathClear(resolved):
            raise InvalidMoveError(
                f"Illegal rook move from {self._position.algebraic()} to {resolved.algebraic()}."
            )
        return self._applyStandardMove(resolved, captured=resolved.isBusy())


class TQueen(TChessman):
    """Supporting Queen class (used for pawn promotion and king check tests)."""

    def __init__(
        self,
        position: TChessField,
        side: ESide,
        board: Optional[TChessBoard] = None,
    ) -> None:
        super().__init__(EChessmanType.QUEEN, position, side, board)

    def attacksField(self, target: TChessField) -> bool:
        r1, c1 = self._position.rowIndex(), self._position.colIndex()
        r2, c2 = target.rowIndex(), target.colIndex()
        dr, dc = r2 - r1, c2 - c1
        if dr == 0 and dc == 0:
            return False
        if not (dr == 0 or dc == 0 or abs(dr) == abs(dc)):
            return False
        step_r = 0 if dr == 0 else (1 if dr > 0 else -1)
        step_c = 0 if dc == 0 else (1 if dc > 0 else -1)
        cr, cc = r1 + step_r, c1 + step_c
        while (cr, cc) != (r2, c2):
            if self._board.getField(VALID_ROWS[cr], VALID_COLS[cc]).isBusy() is not None:
                return False
            cr += step_r
            cc += step_c
        return True

    def goToPosition(self, target: TChessField) -> TChessMove:
        resolved = self._validateTargetField(target)
        if not self.attacksField(resolved):
            raise InvalidMoveError(
                f"Illegal queen move from {self._position.algebraic()} to {resolved.algebraic()}."
            )
        return self._applyStandardMove(resolved, captured=resolved.isBusy())


class TKing(TChessman):
    """Chess King supporting 1-square moves in all 8 directions, captures, check safety, and castling."""

    def __init__(
        self,
        position: TChessField,
        side: ESide,
        board: Optional[TChessBoard] = None,
    ) -> None:
        super().__init__(EChessmanType.KING, position, side, board)

    def attacksField(self, target: TChessField) -> bool:
        d_row = abs(target.rowIndex() - self._position.rowIndex())
        d_col = abs(target.colIndex() - self._position.colIndex())
        return max(d_row, d_col) == 1

    def _wouldBeInCheckAt(self, candidate: TChessField) -> bool:
        """Simulates moving the king to candidate square and checks enemy attacks."""
        origin = self._position
        saved_occupant = candidate.isBusy()
        removed = False
        try:
            if saved_occupant is not None and saved_occupant is not self:
                self._board.removePiece(saved_occupant)
                removed = True
            origin._setOccupant(None)
            candidate._setOccupant(self)
            self._position = candidate
            return self._board.isFieldUnderAttack(candidate, self._side.opposite())
        finally:
            candidate._setOccupant(None)
            origin._setOccupant(self)
            self._position = origin
            if removed and saved_occupant is not None:
                self._board.registerPiece(saved_occupant)

    def _tryCastling(self, resolved: TChessField) -> TChessMove:
        home_row = "1" if self._side is ESide.WHITE else "8"
        if self._hasMoved or self._position != self._board.getField(home_row, "e"):
            raise InvalidMoveError("King has already moved or is not on its starting square.")

        is_kingside = resolved.getCol() == "g"
        is_queenside = resolved.getCol() == "c"
        if resolved.getRow() != home_row or not (is_kingside or is_queenside):
            raise InvalidMoveError("Illegal king move.")

        rook_col = "h" if is_kingside else "a"
        rook_dest_col = "f" if is_kingside else "d"
        between_cols = ("f", "g") if is_kingside else ("b", "c", "d")
        transit_cols = ("f", "g") if is_kingside else ("d", "c")

        rook_field = self._board.getField(home_row, rook_col)
        rook = rook_field.isBusy()
        if (
            rook is None
            or rook.getType() is not EChessmanType.ROOK
            or rook.getSide() is not self._side
            or rook.hasMoved()
        ):
            raise InvalidMoveError("Castling rook is missing or has already moved.")

        # All squares between king and rook must be empty
        for col in between_cols:
            if self._board.getField(home_row, col).isBusy() is not None:
                raise InvalidMoveError(f"Castling path is blocked on {col}{home_row}.")

        # King cannot castle out of check, through check, or into check
        enemy = self._side.opposite()
        if self._board.isFieldUnderAttack(self._position, enemy):
            raise InvalidMoveError("Cannot castle while in check.")
        for col in transit_cols:
            if self._board.isFieldUnderAttack(self._board.getField(home_row, col), enemy):
                raise InvalidMoveError(f"Cannot castle through or into attacked square {col}{home_row}.")

        # Move rook to its castled square
        rook_dest = self._board.getField(home_row, rook_dest_col)
        rook_field._setOccupant(None)
        rook_dest._setOccupant(rook)
        rook._position = rook_dest
        rook._hasMoved = True

        notation = "O-O" if is_kingside else "O-O-O"
        return self._applyStandardMove(resolved, castling=notation)

    def goToPosition(self, target: TChessField) -> TChessMove:
        resolved = self._validateTargetField(target)
        d_row = abs(resolved.rowIndex() - self._position.rowIndex())
        d_col = abs(resolved.colIndex() - self._position.colIndex())

        # Castling attempt (2 squares horizontally on home rank)
        if d_row == 0 and d_col == 2:
            return self._tryCastling(resolved)

        # Standard 1-square king move
        if max(d_row, d_col) != 1:
            raise InvalidMoveError(
                f"King can only move one square, attempted {self._position.algebraic()} -> {resolved.algebraic()}."
            )

        if self._wouldBeInCheckAt(resolved):
            raise InvalidMoveError(
                f"King cannot move into check at {resolved.algebraic()}."
            )

        return self._applyStandardMove(resolved, captured=resolved.isBusy())
