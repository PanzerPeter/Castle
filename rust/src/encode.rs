//! Board features for the network, from the side to move's perspective.
//!
//! Port of the original python-chess encoder. Every rule mirrors python-chess
//! (attack masks, pin detection, pseudo-legal move generation for the opponent)
//! so features are identical; `tests/test_encode.py` checks them against
//! python-chess on random games. Arrays are indexed by real squares and flipped
//! vertically on output when black is to move.

use shakmaty::{
    Bitboard, CastlingSide, Chess, Color, EnPassantMode, File, Move, Piece, Position, Rank, Role,
    Square, attacks,
};

pub const N_SQ: usize = 16;
pub const N_GLOB: usize = 29;

// Piece values by role index (pawn = 1 .. king = 6), as in the Python encoder.
const VALUE: [i32; 7] = [0, 1, 3, 3, 5, 9, 100];
// Game-phase weights by role index: minor 1, rook 2, queen 4 (capped at 24 in total).
const PHASE: [i32; 7] = [0, 0, 1, 1, 2, 4, 0];
const NO_ATTACKER: i32 = 7;

pub struct Features {
    pub sq: [[u8; N_SQ]; 64],
    pub glob: [u8; N_GLOB],
}

pub struct Encoded {
    pub features: Features,
    pub moves: Vec<Move>,
    pub idx: Vec<u16>,
}

fn flip(sq: Square, us: Color) -> usize {
    let s = usize::from(sq);
    if us == Color::White { s } else { s ^ 56 }
}

/// Destination square as python-chess reports it: castling is the king's two-square move.
pub fn king_target(m: &Move) -> Square {
    match *m {
        Move::Castle { king, rook } => {
            let file = if rook.file() > king.file() {
                File::G
            } else {
                File::C
            };
            Square::from_coords(file, king.rank())
        }
        _ => m.to(),
    }
}

/// Policy index of a move with from/to already in the mover's frame.
fn policy_index(from: usize, to: usize, promotion: Option<Role>) -> u16 {
    let under = match promotion {
        Some(Role::Knight) => Some(0),
        Some(Role::Bishop) => Some(1),
        Some(Role::Rook) => Some(2),
        _ => None,
    };
    match under {
        Some(piece) => {
            let (ff, tf) = ((from & 7) as i32, (to & 7) as i32);
            (4096 + (ff * 3 + (tf - ff + 1)) * 3 + piece) as u16
        }
        None => (from * 64 + to) as u16,
    }
}

pub fn move_index(m: &Move, us: Color) -> u16 {
    let from = m.from().expect("standard chess has no drops");
    policy_index(flip(from, us), flip(king_target(m), us), m.promotion())
}

/// UCI in real coordinates, castling as the king's two-square move.
pub fn uci(m: &Move) -> String {
    let from = m.from().expect("standard chess has no drops");
    let mut s = format!("{}{}", from, king_target(m));
    if let Some(r) = m.promotion() {
        s.push(r.char());
    }
    s
}

/// python-chess `attackers_mask`: board piece sets, slider rays through `occupied`.
fn attackers(board: &shakmaty::Board, by: Color, sq: Square, occupied: Bitboard) -> Bitboard {
    let rq = board.rooks_and_queens();
    let bq = board.bishops_and_queens();
    ((attacks::king_attacks(sq) & board.kings())
        | (attacks::knight_attacks(sq) & board.knights())
        | (attacks::rook_attacks(sq, occupied) & rq)
        | (attacks::bishop_attacks(sq, occupied) & bq)
        | (attacks::pawn_attacks(!by, sq) & board.pawns()))
        & board.by_color(by)
}

/// python-chess `is_pinned`: an enemy slider on the king's line with only `sq` between.
fn is_pinned(board: &shakmaty::Board, color: Color, sq: Square) -> bool {
    let Some(king) = board.king_of(color) else {
        return false;
    };
    let sq_bb = Bitboard::from(sq);
    let enemy = board.by_color(!color);
    let (rays, sliders) = if king.file() == sq.file() || king.rank() == sq.rank() {
        (
            attacks::rook_attacks(king, Bitboard::EMPTY),
            board.rooks_and_queens(),
        )
    } else {
        (
            attacks::bishop_attacks(king, Bitboard::EMPTY),
            board.bishops_and_queens(),
        )
    };
    if !rays.contains(sq) {
        return false;
    }
    let occ = board.occupied() | sq_bb;
    (rays & sliders & enemy)
        .into_iter()
        .any(|sniper| attacks::between(sniper, king) & occ == sq_bb)
}

/// python-chess castling generation for `color` (path empty, king path not attacked).
fn can_castle(pos: &Chess, color: Color, side: CastlingSide) -> bool {
    let board = pos.board();
    let Some(rook) = pos.castles().rook(color, side) else {
        return false;
    };
    let backrank = if color == Color::White {
        Rank::First
    } else {
        Rank::Eighth
    };
    let Some(king) = board.king_of(color) else {
        return false;
    };
    if king.rank() != backrank {
        return false;
    }
    let a_side = rook < king;
    let king_to = Square::from_coords(if a_side { File::C } else { File::G }, backrank);
    let rook_to = Square::from_coords(if a_side { File::D } else { File::F }, backrank);
    let (king_bb, rook_bb, rook_to_bb) = (
        Bitboard::from(king),
        Bitboard::from(rook),
        Bitboard::from(rook_to),
    );
    let king_path = attacks::between(king, king_to);
    let rook_path = attacks::between(rook, rook_to);
    let occ = board.occupied();
    let blocked = !((occ ^ king_bb ^ rook_bb)
        & (king_path | rook_path | Bitboard::from(king_to) | rook_to_bb))
        .is_empty();
    let attacked = |path: Bitboard, occupied: Bitboard| {
        path.into_iter()
            .any(|s| attackers(board, !color, s, occupied).any())
    };
    !(blocked
        || attacked(king_path | king_bb, occ ^ king_bb)
        || attacked(
            Bitboard::from(king_to),
            occ ^ king_bb ^ rook_bb ^ rook_to_bb,
        ))
}

/// Pseudo-legal moves of the side not to move (python-chess with the turn swapped
/// and en passant cleared): counts per from-square and the total.
fn opponent_mobility(pos: &Chess, them: Color, from_counts: &mut [i32; 64]) -> i32 {
    let board = pos.board();
    let occ = board.occupied();
    let theirs = board.by_color(them);
    let ours = board.by_color(!them);
    let backranks = Bitboard::from_rank(Rank::First) | Bitboard::from_rank(Rank::Eighth);
    let mut total = 0;
    let mut add = |s: Square, n: i32| {
        from_counts[usize::from(s)] += n;
        total += n;
    };
    for s in theirs & !board.pawns() {
        let piece = board.piece_at(s).expect("occupied");
        add(
            s,
            (attacks::attacks(s, piece, occ) & !theirs).count() as i32,
        );
    }
    for side in [CastlingSide::KingSide, CastlingSide::QueenSide] {
        if can_castle(pos, them, side) {
            add(board.king_of(them).expect("both kings"), 1);
        }
    }
    let promo = |t: Square| if backranks.contains(t) { 4 } else { 1 };
    let (step, start): (i32, Rank) = if them == Color::White {
        (8, Rank::Second)
    } else {
        (-8, Rank::Seventh)
    };
    for s in theirs & board.pawns() {
        for t in attacks::pawn_attacks(them, s) & ours {
            add(s, promo(t));
        }
        let Some(one) = s.offset(step) else { continue };
        if occ.contains(one) {
            continue;
        }
        add(s, promo(one));
        if s.rank() == start
            && let Some(two) = one.offset(step)
            && !occ.contains(two)
        {
            add(s, 1);
        }
    }
    total
}

fn shelter(board: &shakmaty::Board, king: Square, color: Color) -> i32 {
    let (kf, kr) = (i32::from(king.file()), i32::from(king.rank()));
    let step = if color == Color::White { 1 } else { -1 };
    let pawns = board.pawns() & board.by_color(color);
    let mut n = 0;
    for f in (kf - 1).max(0)..=(kf + 1).min(7) {
        for dr in [1, 2] {
            let r = kr + step * dr;
            if (0..8).contains(&r)
                && pawns.contains(Square::from_coords(
                    File::new(f as u32),
                    Rank::new(r as u32),
                ))
            {
                n += 1;
            }
        }
    }
    n
}

fn open_files(pawn_files: &[i32; 8], king: Square) -> i32 {
    let kf = i32::from(king.file());
    ((kf - 1).max(0)..=(kf + 1).min(7))
        .filter(|&f| pawn_files[f as usize] == 0)
        .count() as i32
}

/// `reps`: earlier occurrences of this position (0, 1 or 2 for "two or more").
pub fn encode(pos: &Chess, reps: u8) -> Encoded {
    let us = pos.turn();
    let them = !us;
    let board = pos.board();
    let occ = board.occupied();
    let side = |c: Color| usize::from(c != us); // 0 = us, 1 = them

    let mut sq = [[0i32; N_SQ]; 64];
    let mut glob = [0i32; N_GLOB];
    let mut att = [[0i32; 64]; 2];
    let mut lva = [[NO_ATTACKER; 64]; 2];

    for s in occ {
        let p: Piece = board.piece_at(s).expect("occupied");
        let (sd, role) = (side(p.color), p.role as i32);
        sq[usize::from(s)][0] = role + 6 * sd as i32;
        for t in attacks::attacks(s, p, occ) {
            let t = usize::from(t);
            att[sd][t] += 1;
            lva[sd][t] = lva[sd][t].min(role);
        }
    }
    let lva_of = |sd: usize, s: usize| {
        if lva[sd][s] == NO_ATTACKER {
            0
        } else {
            lva[sd][s]
        }
    };
    for s in 0..64 {
        sq[s][1] = att[0][s];
        sq[s][2] = att[1][s];
        sq[s][3] = lva_of(0, s);
        sq[s][4] = lva_of(1, s);
    }

    let mut hanging_count = [0i32; 2];
    for s in occ {
        let p = board.piece_at(s).expect("occupied");
        let (sd, role, i) = (side(p.color), p.role as i32, usize::from(s));
        let not_king = p.role != Role::King;
        let (defenders, attackers_n, enemy_lva) = (att[sd][i], att[1 - sd][i], lva_of(1 - sd, i));
        let hanging = not_king && attackers_n > 0 && defenders == 0;
        sq[i][5] = i32::from(not_king && is_pinned(board, p.color, s));
        sq[i][6] = i32::from(hanging);
        sq[i][7] = i32::from(enemy_lva > 0 && VALUE[enemy_lva as usize] < VALUE[role as usize]);
        hanging_count[sd] += i32::from(hanging);
    }

    let own_k = board.king_of(us).expect("both kings");
    let opp_k = board.king_of(them).expect("both kings");
    for (col, k) in [(8, own_k), (9, opp_k)] {
        for s in attacks::king_attacks(k) | Bitboard::from(k) {
            sq[usize::from(s)][col] = 1;
        }
    }

    let mut pawn_files = [[0i32; 8]; 2];
    for s in board.pawns() {
        let c = board.color_at(s).expect("occupied");
        pawn_files[side(c)][usize::from(s.file())] += 1;
    }
    for s in board.pawns() {
        let c = board.color_at(s).expect("occupied");
        let (f, r, sd) = (usize::from(s.file()), s.rank(), side(c));
        let lo = f.saturating_sub(1);
        let hi = (f + 1).min(7);
        let adj: i32 = pawn_files[sd][lo..=hi].iter().sum::<i32>() - pawn_files[sd][f];
        let i = usize::from(s);
        sq[i][11] = i32::from(adj == 0);
        sq[i][12] = i32::from(pawn_files[sd][f] > 1);
        let passed = !(board.pawns() & board.by_color(!c)).into_iter().any(|s2| {
            (i32::from(s2.file()) - f as i32).abs() <= 1
                && if c == Color::White {
                    s2.rank() > r
                } else {
                    s2.rank() < r
                }
        });
        sq[i][10] = i32::from(passed);
    }

    if let Some(ep) = pos.ep_square(EnPassantMode::Legal) {
        sq[usize::from(ep)][13] = 1;
        glob[4] = 1;
    }

    let legal = pos.legal_moves();
    let mut moves = Vec::with_capacity(legal.len());
    let mut idx = Vec::with_capacity(legal.len());
    for m in legal {
        sq[usize::from(king_target(&m))][14] += 1;
        sq[usize::from(m.from().expect("no drops"))][15] += 1;
        idx.push(move_index(&m, us));
        moves.push(m);
    }
    let mut opp_from = [0i32; 64];
    let opp_mob = opponent_mobility(pos, them, &mut opp_from);
    for s in 0..64 {
        sq[s][15] += opp_from[s];
    }

    let castles = pos.castles();
    glob[0] = i32::from(castles.has(us, CastlingSide::KingSide));
    glob[1] = i32::from(castles.has(us, CastlingSide::QueenSide));
    glob[2] = i32::from(castles.has(them, CastlingSide::KingSide));
    glob[3] = i32::from(castles.has(them, CastlingSide::QueenSide));
    glob[5] = pos.halfmoves() as i32;
    glob[6] = i32::from(reps);
    glob[7] = i32::from(pos.is_check());
    let mut phase = 0;
    for (i, role) in [
        Role::Pawn,
        Role::Knight,
        Role::Bishop,
        Role::Rook,
        Role::Queen,
    ]
    .into_iter()
    .enumerate()
    {
        let n_own = (board.by_role(role) & board.by_color(us)).count() as i32;
        let n_opp = (board.by_role(role) & board.by_color(them)).count() as i32;
        glob[8 + i] = n_own;
        glob[13 + i] = n_opp;
        phase += PHASE[role as usize] * (n_own + n_opp);
    }
    glob[18] = i32::from(glob[10] >= 2);
    glob[19] = i32::from(glob[15] >= 2);
    glob[20] = moves.len() as i32;
    glob[21] = opp_mob;
    glob[22] = phase.min(24);
    glob[23] = shelter(board, own_k, us);
    glob[24] = shelter(board, opp_k, them);
    glob[25] = hanging_count[0];
    glob[26] = hanging_count[1];
    glob[27] = open_files(&pawn_files[0], own_k);
    glob[28] = open_files(&pawn_files[1], opp_k);

    let clip = |v: i32| v.clamp(0, 255) as u8;
    let mut features = Features {
        sq: [[0; N_SQ]; 64],
        glob: [0; N_GLOB],
    };
    for s in Square::ALL {
        let row = &sq[usize::from(s)];
        let out = &mut features.sq[flip(s, us)];
        for c in 0..N_SQ {
            out[c] = clip(row[c]);
        }
    }
    for c in 0..N_GLOB {
        features.glob[c] = clip(glob[c]);
    }
    Encoded {
        features,
        moves,
        idx,
    }
}
