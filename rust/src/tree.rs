//! Batched PUCT tree (port of the original pure-Python MCTS).
//!
//! Values are stored from the perspective of the side to move at each node:
//! node.w / node.n is that node's own Q; edge arrays w[a] / n[a] are from the
//! parent's perspective. Nodes live in an arena that is compacted to the kept
//! subtree whenever the root advances.

use shakmaty::{
    CastlingMode, Chess, EnPassantMode, Move, Position, PositionError, fen::Fen, uci::UciMove,
    zobrist::Zobrist64,
};

use crate::encode::{Encoded, encode, uci};

#[derive(Clone)]
pub struct Config {
    pub cpuct_init: f64,
    pub cpuct_base: f64,
    pub cpuct_factor: f64,
    pub fpu_reduction: f64,
    pub policy_temp: f64,
    pub virtual_loss: f64,
    pub leaves_per_step: usize,
    pub mlh_slope: f64,
    pub mlh_cap: f64,
    pub mlh_threshold: f64,
}

const NONE: u32 = u32::MAX;
const MAX_REPS_FEATURE: usize = 2;
const FIFTY_MOVE_PLIES: u32 = 100;

#[derive(Default)]
struct Node {
    moves: Vec<Move>,
    idx: Vec<u16>,
    p: Vec<f64>,
    n_edge: Vec<f64>,
    w_edge: Vec<f64>,
    d_edge: Vec<f64>,
    children: Vec<u32>,
    n: u32,
    w: f64,
    d: f64,
    ml: f64,
    terminal: Option<f64>,
    pending: bool,
    expanded: bool,
}

pub struct Pending {
    path: Vec<(u32, usize)>,
    node: u32,
    pub enc: Encoded,
    pub key: u64,
}

pub struct Tree {
    pub cfg: Config,
    nodes: Vec<Node>,
    root: u32,
    pos: Chess,
    history: Vec<u64>, // Zobrist hashes from the game start to the root, inclusive
    pub root_prepared: bool,
    pub pending: Vec<Pending>,
}

fn zobrist(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

/// Earlier occurrences of the last position in `hist`. Positions before the last
/// capture or pawn move can never repeat, so the scan stops at the halfmove clock.
fn repetitions(hist: &[u64], halfmoves: u32) -> usize {
    let Some((&cur, earlier)) = hist.split_last() else {
        return 0;
    };
    let depth = (halfmoves as usize).min(earlier.len());
    earlier[earlier.len() - depth..]
        .iter()
        .filter(|&&h| h == cur)
        .count()
}

/// Cache key for network outputs: features depend on the position, the
/// halfmove clock and the repetition count, so all three enter the key.
fn feature_key(hash: u64, halfmoves: u32, reps: usize) -> u64 {
    // splitmix64 finaliser, so small counters spread over all bits
    let mut z = (u64::from(halfmoves) << 2 | reps as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    hash ^ z ^ (z >> 31)
}

pub fn parse_position(fen: &str, moves: &[String]) -> Result<(Chess, Vec<u64>), String> {
    let setup = Fen::from_ascii(fen.as_bytes()).map_err(|e| format!("bad fen {fen:?}: {e}"))?;
    let mut pos: Chess = setup
        .into_position(CastlingMode::Standard)
        .or_else(PositionError::ignore_invalid_castling_rights)
        .or_else(PositionError::ignore_invalid_ep_square)
        .map_err(|e| format!("illegal position {fen:?}: {e}"))?;
    let mut history = vec![zobrist(&pos)];
    for u in moves {
        let m = parse_move(&pos, u)?;
        pos.play_unchecked(m);
        history.push(zobrist(&pos));
    }
    Ok((pos, history))
}

fn parse_move(pos: &Chess, u: &str) -> Result<Move, String> {
    UciMove::from_ascii(u.as_bytes())
        .map_err(|e| format!("bad uci {u:?}: {e}"))?
        .to_move(pos)
        .map_err(|e| format!("illegal move {u:?}: {e}"))
}

pub fn encode_with_history(pos: &Chess, history: &[u64]) -> Encoded {
    let reps = repetitions(history, pos.halfmoves()).min(MAX_REPS_FEATURE);
    encode(pos, reps as u8)
}

fn softmax(logits: &[f32], temp: f64) -> Vec<f64> {
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    let e: Vec<f64> = logits
        .iter()
        .map(|&x| ((x as f64 - max) / temp).exp())
        .collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|x| x / s).collect()
}

impl Tree {
    pub fn new(pos: Chess, history: Vec<u64>, cfg: Config) -> Tree {
        Tree {
            cfg,
            nodes: vec![Node::default()],
            root: 0,
            pos,
            history,
            root_prepared: false,
            pending: Vec::new(),
        }
    }

    fn root_node(&self) -> &Node {
        &self.nodes[self.root as usize]
    }

    pub fn n(&self) -> u32 {
        self.root_node().n
    }

    pub fn terminal(&self) -> Option<f64> {
        self.root_node().terminal
    }

    pub fn expanded(&self) -> bool {
        self.root_node().expanded
    }

    pub fn moves(&self) -> Vec<String> {
        self.root_node().moves.iter().map(uci).collect()
    }

    pub fn idx(&self) -> Vec<u16> {
        self.root_node().idx.clone()
    }

    pub fn edges(&self) -> (Vec<f64>, Vec<f64>) {
        let r = self.root_node();
        (r.n_edge.clone(), r.w_edge.clone())
    }

    pub fn root_features(&self) -> Encoded {
        encode_with_history(&self.pos, &self.history)
    }

    pub fn root_wdl(&self) -> [f64; 3] {
        let r = self.root_node();
        if r.n == 0 {
            return [0.0, 1.0, 0.0];
        }
        let (q, d) = (r.w / r.n as f64, r.d / r.n as f64);
        [
            ((1.0 + q - d) / 2.0).clamp(0.0, 1.0),
            d.clamp(0.0, 1.0),
            ((1.0 - q - d) / 2.0).clamp(0.0, 1.0),
        ]
    }

    pub fn mix_root_prior(&mut self, mix: &[f64], eps: f64) {
        let root = self.root as usize;
        for (p, m) in self.nodes[root].p.iter_mut().zip(mix) {
            *p = (1.0 - eps) * *p + eps * m;
        }
    }

    fn select(&self, node: &Node) -> usize {
        let cfg = &self.cfg;
        let n_tot: f64 = node.n_edge.iter().sum();
        let c =
            cfg.cpuct_init + cfg.cpuct_factor * ((n_tot + cfg.cpuct_base) / cfg.cpuct_base).ln();
        let q_parent = if node.n > 0 {
            node.w / node.n as f64
        } else {
            0.0
        };
        let visited_p: f64 = node
            .p
            .iter()
            .zip(&node.n_edge)
            .filter(|(_, n)| **n > 0.0)
            .map(|(p, _)| p)
            .sum();
        let fpu = q_parent - cfg.fpu_reduction * visited_p.sqrt();
        let sqrt_n = n_tot.max(1.0).sqrt();
        let mlh = cfg.mlh_slope != 0.0 && q_parent.abs() > cfg.mlh_threshold;
        let mlh_scale = (q_parent.abs() - cfg.mlh_threshold) / (1.0 - cfg.mlh_threshold);
        let mut best = (f64::NEG_INFINITY, 0);
        for a in 0..node.p.len() {
            let n = node.n_edge[a];
            let q = if n > 0.0 {
                node.w_edge[a] / n.max(1.0)
            } else {
                fpu
            };
            let mut score = q + c * node.p[a] * sqrt_n / (1.0 + n);
            if mlh {
                let ch = node.children[a];
                let m = if ch != NONE && self.nodes[ch as usize].expanded {
                    self.nodes[ch as usize].ml
                } else {
                    node.ml - 1.0
                };
                let effect = (cfg.mlh_slope * (m - node.ml)).clamp(-cfg.mlh_cap, cfg.mlh_cap);
                score -= q_parent.signum() * effect * mlh_scale;
            }
            if score > best.0 {
                best = (score, a);
            }
        }
        best.1
    }

    /// Draw by rule inside the tree (twofold repetition counts as a draw).
    /// `reps`: earlier occurrences of `pos`. Mate on the 100th ply still counts as mate.
    fn draw_by_rule(pos: &Chess, reps: usize) -> bool {
        reps >= 1
            || pos.is_insufficient_material()
            || (pos.halfmoves() >= FIFTY_MOVE_PLIES && !pos.is_checkmate())
    }

    /// Selects up to `max_leaves` leaves for the network; terminal leaves are
    /// backed up immediately. Returns the number of new pending leaves.
    pub fn gather(&mut self, max_leaves: usize) -> usize {
        let vl = self.cfg.virtual_loss;
        let mut added = 0;
        // Positions before the root's last capture or pawn move can never repeat,
        // so the leaf history starts at the root's halfmove window, not the game start.
        let keep = (self.pos.halfmoves() as usize + 1).min(self.history.len());
        let start = self.history.len() - keep;
        for _ in 0..max_leaves {
            let mut node = self.root;
            let mut path: Vec<(u32, usize)> = Vec::new();
            let mut pos = self.pos.clone();
            let mut hist = self.history[start..].to_vec();
            loop {
                let nd = &self.nodes[node as usize];
                if nd.terminal.is_some() || !nd.expanded {
                    break;
                }
                let a = self.select(nd);
                path.push((node, a));
                let m = nd.moves[a];
                let child = nd.children[a];
                let nd = &mut self.nodes[node as usize];
                nd.n_edge[a] += vl;
                nd.w_edge[a] -= vl;
                pos.play_unchecked(m);
                hist.push(zobrist(&pos));
                node = if child == NONE {
                    let id = self.nodes.len() as u32;
                    self.nodes[node as usize].children[a] = id;
                    self.nodes.push(Node::default());
                    id
                } else {
                    child
                };
            }
            let leaf = &self.nodes[node as usize];
            if leaf.pending {
                // Collision with a leaf already waiting for the network.
                self.undo_virtual_loss(&path);
                break;
            }
            if leaf.terminal.is_none() && !leaf.expanded {
                let reps = repetitions(&hist, pos.halfmoves());
                let mut term = (!path.is_empty() && Tree::draw_by_rule(&pos, reps)).then_some(0.0);
                if term.is_none() {
                    let reps = reps.min(MAX_REPS_FEATURE);
                    let enc = encode(&pos, reps as u8);
                    if enc.moves.is_empty() {
                        term = Some(if pos.is_check() { -1.0 } else { 0.0 });
                    } else {
                        let key =
                            feature_key(*hist.last().expect("non-empty"), pos.halfmoves(), reps);
                        self.nodes[node as usize].pending = true;
                        self.pending.push(Pending {
                            path,
                            node,
                            enc,
                            key,
                        });
                        added += 1;
                        continue;
                    }
                }
                self.nodes[node as usize].terminal = term;
            }
            let v = self.nodes[node as usize].terminal.expect("terminal");
            self.backup(&path, node, v, if v == 0.0 { 1.0 } else { 0.0 });
        }
        added
    }

    /// Expands pending leaf `i` with the network's legal logits, WDL and moves-left.
    pub fn apply(&mut self, p: Pending, logits: &[f32], wdl: [f32; 3], ml: f32) {
        let k = p.enc.moves.len();
        let prior = softmax(&logits[..k], self.cfg.policy_temp);
        let node = &mut self.nodes[p.node as usize];
        node.moves = p.enc.moves;
        node.idx = p.enc.idx;
        node.p = prior;
        node.n_edge = vec![0.0; k];
        node.w_edge = vec![0.0; k];
        node.d_edge = vec![0.0; k];
        node.children = vec![NONE; k];
        node.ml = ml as f64;
        node.pending = false;
        node.expanded = true;
        self.backup(&p.path, p.node, (wdl[0] - wdl[2]) as f64, wdl[1] as f64);
    }

    fn undo_virtual_loss(&mut self, path: &[(u32, usize)]) {
        let vl = self.cfg.virtual_loss;
        for &(n, a) in path {
            let nd = &mut self.nodes[n as usize];
            nd.n_edge[a] -= vl;
            nd.w_edge[a] += vl;
        }
    }

    fn backup(&mut self, path: &[(u32, usize)], leaf: u32, v: f64, d: f64) {
        let vl = self.cfg.virtual_loss;
        let lf = &mut self.nodes[leaf as usize];
        lf.n += 1;
        lf.w += v;
        lf.d += d;
        let mut v = v;
        for &(n, a) in path.iter().rev() {
            v = -v;
            let nd = &mut self.nodes[n as usize];
            nd.n_edge[a] += 1.0 - vl;
            nd.w_edge[a] += v + vl;
            nd.d_edge[a] += d;
            nd.n += 1;
            nd.w += v;
            nd.d += d;
        }
    }

    /// Most visits, ties broken by Q (unvisited edges rank below any visited one).
    fn most_visited(node: &Node) -> usize {
        let key = |a: usize| {
            let n = node.n_edge[a];
            let q = if n > 0.0 { node.w_edge[a] / n } else { -2.0 };
            (n, q)
        };
        (0..node.p.len())
            .max_by(|&a, &b| {
                let ((na, qa), (nb, qb)) = (key(a), key(b));
                na.total_cmp(&nb).then(qa.total_cmp(&qb))
            })
            .expect("expanded node has moves")
    }

    pub fn principal_variation(&self, max_len: usize) -> Vec<String> {
        let mut pv = Vec::new();
        let mut node = self.root_node();
        while node.expanded && node.n_edge.iter().sum::<f64>() > 0.0 && pv.len() < max_len {
            let a = Tree::most_visited(node);
            pv.push(uci(&node.moves[a]));
            match node.children[a] {
                NONE => break,
                ch => node = &self.nodes[ch as usize],
            }
        }
        pv
    }

    /// Plays `u`, keeping its subtree if it was expanded.
    pub fn advance(&mut self, u: &str) -> Result<(), String> {
        if !self.pending.is_empty() {
            return Err("cannot advance while leaves wait for the network (apply first)".into());
        }
        let m = parse_move(&self.pos, u)?;
        let root = self.root_node();
        let kept = root
            .moves
            .iter()
            .position(|x| *x == m)
            .map(|a| root.children[a])
            .filter(|&ch| ch != NONE && self.nodes[ch as usize].expanded);
        self.pos.play_unchecked(m);
        self.history.push(zobrist(&self.pos));
        self.nodes = match kept {
            Some(ch) => self.compact(ch),
            None => vec![Node::default()],
        };
        self.root = 0;
        self.root_prepared = false;
        Ok(())
    }

    /// The subtree under `start` in a fresh arena, `start` at index 0.
    fn compact(&mut self, start: u32) -> Vec<Node> {
        let mut out: Vec<Node> = Vec::new();
        let mut stack = vec![(start, NONE, 0usize)];
        while let Some((old, parent, slot)) = stack.pop() {
            let id = out.len() as u32;
            let mut node = std::mem::take(&mut self.nodes[old as usize]);
            for (a, ch) in node.children.iter_mut().enumerate() {
                if *ch != NONE {
                    stack.push((*ch, id, a));
                    *ch = NONE;
                }
            }
            out.push(node);
            if parent != NONE {
                out[parent as usize].children[slot] = id;
            }
        }
        out
    }
}
