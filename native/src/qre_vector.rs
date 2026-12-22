//! Alternating magnetic mirror descent for agent logit QRE.
//!
//! Each private hand has its own posterior over opponent hands. Divide the
//! counterfactual values by the compatible opponent mass before applying
//! softmax. A certification sweep evaluates both players without updating.
//!
//! The river walk is single threaded. A context owns one scratch row block per
//! public decision and records the log scale discarded by reach rescaling.

use crate::arena::BumpArena;
use crate::dcfr_vector::{allocate, walk, EvalContext, Strategy, VectorInfosetData};
use crate::terminal::TerminalCache;
use crate::tree::{hole_bits, BettingTree, FlatNode, Game};
use serde::Serialize;
use std::cell::{Cell, RefCell};

pub const QRE_ANNEAL_START_FACTOR: f64 = 16.0;
pub const QRE_ANNEAL_STAGES: u32 = 5;
pub const QRE_AUTO_ANNEAL_BELOW_TAU: f64 = 0.005;
pub fn qre_default_beta(tau: f64) -> f64 {
    let b = 3.0 * tau;
    if b < 0.5 {
        b
    } else {
        0.5
    }
}

struct QreParams {
    tau: f64,
    tol: f64,
    max_iterations: u32,
    consecutive: u32,
}
impl QreParams {
    fn step(&self) -> f64 {
        qre_default_beta(self.tau)
    }
}
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct QreCertificate {
    pub worst_residual: f64,
    pub mean_residual: f64,
    pub rows_excluded: usize,
    pub rows: usize,
    pub rows_locked: usize,
    pub worst_log_residual: f64,
}

#[derive(Serialize, PartialEq)]
pub struct QreVecCertificate {
    pub base: QreCertificate,
    pub rows_underflow: usize,
    pub rows_dead: usize,
    pub worst_at: Option<(usize, usize)>,
    pub worst_log_at: Option<(usize, usize)>,
}

pub struct Output {
    pub strategy: Strategy,
    pub log_strategy: Strategy,
    pub action_values: Strategy,
    pub certificate: QreVecCertificate,
    pub iterations: u32,
}

pub(crate) const QRE_MASS_SWITCH_SHARE: f64 = 0.25;
pub(crate) const QRE_VEC_MAX_ACTIONS: usize = 32;
const NO_HAND: u32 = u32::MAX;
pub(crate) const ROW_LIVE: u8 = 0;
pub(crate) const ROW_EXCLUDED: u8 = 1;
pub(crate) const ROW_UNDERFLOW: u8 = 2;
pub(crate) const ROW_DEAD: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum WalkMode {
    Update = 0,
    Certify = 1,
    Capture = 2,
}

fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}
fn log_softmax_row(x: &[f64], out: &mut [f64]) {
    let m = x.iter().copied().fold(f64::NEG_INFINITY, nan_max);
    let mut s = 0.0_f64;
    for &v in x {
        s += (v - m).exp();
    }
    let lse = m + s.ln();
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v - lse;
    }
}

fn log_softmax_rows(z: &[f64], rows: usize, actions: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows * actions);
    for h in 0..rows {
        let x = &z[h * actions..(h + 1) * actions];
        let m = x.iter().copied().fold(f64::NEG_INFINITY, nan_max);
        let mut s = 0.0_f64;
        for &v in x {
            s += (v - m).exp();
        }
        let lse = m + s.ln();
        out.extend(x.iter().map(|&v| v - lse));
    }
    out
}

#[derive(Default)]
pub(crate) struct NodeRows {
    pub(crate) res: Vec<f64>,
    pub(crate) log_res: Vec<f64>,
    pub(crate) log_w: Vec<f64>,
    pub(crate) status: Vec<u8>,
    pub(crate) q: Vec<f64>,
}

pub(crate) struct QreVecCtx {
    tau: Cell<f64>,
    beta: Cell<f64>,
    mode: Cell<WalkMode>,
    pot_bb: Vec<f64>,
    rows: Vec<RefCell<NodeRows>>,
    scale: Vec<Cell<f64>>,
    nodes_by_player: [Vec<usize>; 2],
    same_hand: [Vec<u32>; 2],
}

impl QreVecCtx {
    pub(crate) fn new(game: &Game, tau: f64) -> Self {
        let holes = &game.hands;
        let n = game.tree.nodes.len();
        let mut nodes_by_player = [Vec::new(), Vec::new()];
        let mut pot_bb = vec![0.0; n];
        for (i, node) in game.tree.nodes.iter().enumerate() {
            if let FlatNode::Decision {
                player,
                pot_bb: pot,
                ..
            } = node
            {
                nodes_by_player[*player].push(i);
                pot_bb[i] = *pot;
            }
        }
        let norm = |h: [u8; 2]| if h[0] <= h[1] { h } else { [h[1], h[0]] };
        let same_hand = [0usize, 1].map(|p| {
            let other: std::collections::HashMap<[u8; 2], u32> = holes[1 - p]
                .iter()
                .enumerate()
                .map(|(i, &h)| (norm(h), i as u32))
                .collect();
            holes[p]
                .iter()
                .map(|&h| *other.get(&norm(h)).unwrap_or(&NO_HAND))
                .collect()
        });

        Self {
            tau: Cell::new(tau),
            beta: Cell::new(qre_default_beta(tau)),
            mode: Cell::new(WalkMode::Update),
            pot_bb,
            rows: (0..n).map(|_| RefCell::default()).collect(),
            scale: vec![Cell::new(0.0); n],
            nodes_by_player,
            same_hand,
        }
    }
    fn set_tau(&self, tau: f64, beta: Option<f64>) {
        self.tau.set(tau);
        self.beta.set(beta.unwrap_or_else(|| qre_default_beta(tau)));
    }
    fn set_mode(&self, m: WalkMode) {
        self.mode.set(m);
    }
    fn set_scale(&self, i: usize, s: f64) {
        self.scale[i].set(s);
    }
    pub(crate) fn masses(
        &self,
        holes: &[Vec<[u8; 2]>; 2],
        update_player: usize,
        reach_opp: &[f64],
    ) -> Vec<f64> {
        masses_impl(
            holes,
            &self.same_hand[update_player],
            update_player,
            reach_opp,
        )
    }
}

// Inclusion-exclusion handles most rows. If the subtraction would remove
// over three quarters of the mass, sum the compatible hands directly.
pub(crate) fn masses_impl(
    holes: &[Vec<[u8; 2]>; 2],
    same_hand: &[u32],
    update_player: usize,
    reach_opp: &[f64],
) -> Vec<f64> {
    let opp = 1 - update_player;
    let mut total = 0.0_f64;
    let mut card_sum = [0.0_f64; 64];
    for (v, &r) in reach_opp.iter().enumerate() {
        total += r;
        let h = holes[opp][v];
        card_sum[h[0] as usize] += r;
        card_sum[h[1] as usize] += r;
    }
    let nu = holes[update_player].len();
    let mut out = vec![0.0_f64; nu];
    if total.is_nan() || total <= 0.0 {
        return out;
    }
    for (hi, slot) in out.iter_mut().enumerate() {
        let h = holes[update_player][hi];
        let mut m = total - card_sum[h[0] as usize] - card_sum[h[1] as usize];
        let s = same_hand[hi];
        if s != NO_HAND {
            m += reach_opp[s as usize];
        }
        if m.is_nan() || m < QRE_MASS_SWITCH_SHARE * total {
            m = direct_mass(holes, opp, h, reach_opp);
        }
        *slot = m;
    }
    out
}

pub(crate) fn direct_mass(
    holes: &[Vec<[u8; 2]>; 2],
    opp: usize,
    h: [u8; 2],
    reach_opp: &[f64],
) -> f64 {
    direct_mass_slice(&holes[opp], h, reach_opp)
}

pub(crate) fn direct_mass_slice(opp_holes: &[[u8; 2]], h: [u8; 2], reach_opp: &[f64]) -> f64 {
    let hb = hole_bits(h);
    let mut m = 0.0_f64;
    for (v, &r) in reach_opp.iter().enumerate() {
        if hole_bits(opp_holes[v]) & hb == 0 {
            m += r;
        }
    }
    m
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decision_arm(
    tree: &BettingTree,
    eval_ctx: &EvalContext,
    terminal_cache: &TerminalCache,
    arena: &mut BumpArena,
    node_idx: usize,
    update_player: usize,
    reach_p: &[f64],
    reach_opp: &[f64],
    infosets: &mut [Option<VectorInfosetData>],
) -> Vec<f64> {
    let q = eval_ctx.qre.as_ref().expect("missing QRE context");
    let (player, children) = match &tree.nodes[node_idx] {
        FlatNode::Decision {
            player, children, ..
        } => (*player, children.as_slice()),
        _ => unreachable!("qre decision arm on a non-decision node"),
    };
    let a_n = children.len();
    let np = eval_ctx.hand_count[player];
    let nu = eval_ctx.hand_count[update_player];
    let local = node_idx;
    let ls = {
        let info = infosets[local]
            .as_ref()
            .expect("decision node must have an infoset slot");
        log_softmax_rows(&info.regret, np, a_n)
    };
    let my_scale = q.scale[node_idx].get();
    if player != update_player {
        let mut values = vec![0.0_f64; nu];
        let mut next = vec![0.0_f64; np];
        let mut lbuf = vec![0.0_f64; np];
        // Factor out the largest log reach independently for each action.
        let ln_reach: Vec<f64> = reach_opp
            .iter()
            .map(|&r| if r > 0.0 { r.ln() } else { f64::NEG_INFINITY })
            .collect();
        for (a, &child) in children.iter().enumerate() {
            let mut m = f64::NEG_INFINITY;
            for v in 0..np {
                let l = ln_reach[v] + ls[v * a_n + a];
                lbuf[v] = l;
                if l > m {
                    m = l;
                }
            }
            let finite = m.is_finite();
            for v in 0..np {
                next[v] = if finite { (lbuf[v] - m).exp() } else { 0.0 };
            }
            q.set_scale(
                child,
                if finite {
                    my_scale + m
                } else {
                    f64::NEG_INFINITY
                },
            );
            let cv = walk(
                tree,
                eval_ctx,
                terminal_cache,
                arena,
                child,
                update_player,
                0,
                reach_p,
                &next,
                infosets,
            );
            if finite {
                let f = m.exp();
                for h in 0..nu {
                    values[h] += f * cv[h];
                }
            }
        }
        return values;
    }
    let sigma: Vec<f64> = ls.iter().map(|&x| x.exp()).collect();
    let mut action_values: Vec<f64> = Vec::with_capacity(a_n * nu);
    let mut next_rp = vec![0.0_f64; nu];
    for (a, &child) in children.iter().enumerate() {
        for h in 0..nu {
            let s = sigma[h * a_n + a];
            next_rp[h] = reach_p[h] * s;
        }
        q.set_scale(child, my_scale);
        let cv = walk(
            tree,
            eval_ctx,
            terminal_cache,
            arena,
            child,
            update_player,
            0,
            &next_rp,
            reach_opp,
            infosets,
        );
        assert_eq!(cv.len(), nu, "child value width");
        debug_assert_eq!(action_values.len(), a * nu);
        action_values.extend_from_slice(&cv);
    }
    let mut node_values = vec![0.0_f64; nu];
    let holes = eval_ctx.hole;
    let mass = q.masses(holes, update_player, reach_opp);
    let t_n = q.tau.get() * q.pot_bb[node_idx];
    let beta_s = q.beta.get();
    let mode = q.mode.get();
    let mut guard = q.rows[node_idx].borrow_mut();
    let rows = &mut *guard;
    if rows.status.len() != nu {
        rows.res = vec![0.0; nu];
        rows.log_res = vec![0.0; nu];
        rows.log_w = vec![f64::NEG_INFINITY; nu];
        rows.status = vec![ROW_DEAD; nu];
    }
    if mode == WalkMode::Capture {
        rows.q = vec![0.0; nu * a_n];
    }
    let info = infosets[local]
        .as_mut()
        .expect("decision node must have an infoset slot");
    let mut qrow = [0.0_f64; QRE_VEC_MAX_ACTIONS];
    let mut resp = [0.0_f64; QRE_VEC_MAX_ACTIONS];
    let mut br = [0.0_f64; QRE_VEC_MAX_ACTIONS];
    let mut played = [0.0_f64; QRE_VEC_MAX_ACTIONS];
    for (h, nv) in node_values.iter_mut().enumerate() {
        let o = h * a_n;
        let mut value = 0.0;
        for a in 0..a_n {
            played[a] = sigma[o + a];
            value += played[a] * action_values[a * nu + h];
        }
        *nv = value;
        let mh = mass[h];
        if mh >= f64::MIN_POSITIVE || mh.is_nan() {
            for a in 0..a_n {
                qrow[a] = action_values[a * nu + h] / mh;
                resp[a] = qrow[a] / t_n;
            }
            log_softmax_row(&resp[..a_n], &mut br[..a_n]);
            let mut worst = f64::NEG_INFINITY;
            let mut worst_log = f64::NEG_INFINITY;
            for a in 0..a_n {
                worst = nan_max(worst, (played[a] - br[a].exp()).abs());
                worst_log = nan_max(worst_log, (ls[o + a] - br[a]).abs());
            }
            rows.status[h] = ROW_LIVE;
            rows.res[h] = worst;
            rows.log_res[h] = worst_log;
            if mode == WalkMode::Update {
                for (z, &qa) in info.regret[o..o + a_n].iter_mut().zip(&qrow[..a_n]) {
                    *z = (1.0 - beta_s) * *z + beta_s * qa / t_n;
                }
            }
            if mode == WalkMode::Capture {
                rows.q[o..o + a_n].copy_from_slice(&qrow[..a_n]);
            }
        } else {
            // Parsing already ruled out structural zero-mass hands.
            rows.res[h] = 0.0;
            rows.log_res[h] = 0.0;
            rows.status[h] = ROW_UNDERFLOW;
        }
        if mode != WalkMode::Update {
            let lr = if reach_p[h] > 0.0 && mh > 0.0 {
                reach_p[h].ln() + my_scale + mh.ln()
            } else {
                f64::NEG_INFINITY
            };
            rows.log_w[h] = lr;
        }
    }
    node_values
}
fn weighted_mean_log(log_w: &[f64], x: &[f64]) -> f64 {
    let mx = log_w.iter().copied().fold(f64::NEG_INFINITY, nan_max);
    if log_w.is_empty() || !mx.is_finite() {
        return 0.0;
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&l, &v) in log_w.iter().zip(x) {
        let w = (l - mx).exp();
        num += w * v;
        den += w;
    }
    num / den
}
pub(crate) type Walk<'a> = dyn FnMut(&mut [Option<VectorInfosetData>], usize) -> Vec<f64> + 'a;

struct Driver<'a, 'w> {
    q: &'a QreVecCtx,
    walk: &'a mut Walk<'w>,
    iterations: u32,
}
impl Driver<'_, '_> {
    fn one_walk(&mut self, infosets: &mut [Option<VectorInfosetData>], player: usize) -> Vec<f64> {
        self.q.set_scale(0, 0.0);
        (self.walk)(infosets, player)
    }

    fn reduce_walk(&self, player: usize) -> (f64, f64) {
        let mut worst: Option<f64> = None;
        let mut worst_log: Option<f64> = None;
        for &n in &self.q.nodes_by_player[player] {
            let rows = self.q.rows[n].borrow();
            for (h, &st) in rows.status.iter().enumerate() {
                if st == ROW_LIVE {
                    worst = Some(worst.map_or(rows.res[h], |w| nan_max(w, rows.res[h])));
                    worst_log =
                        Some(worst_log.map_or(rows.log_res[h], |w| nan_max(w, rows.log_res[h])));
                }
            }
        }
        (worst.unwrap_or(0.0), worst_log.unwrap_or(0.0))
    }

    fn sweep(&mut self, infosets: &mut [Option<VectorInfosetData>]) -> f64 {
        self.q.set_mode(WalkMode::Update);
        self.one_walk(infosets, 0);
        let (r0, _) = self.reduce_walk(0);
        self.one_walk(infosets, 1);
        let (r1, _) = self.reduce_walk(1);
        self.iterations += 1;
        let r = nan_max(r0, r1);
        r
    }

    fn certificate_mode(
        &mut self,
        infosets: &mut [Option<VectorInfosetData>],
        mode: WalkMode,
    ) -> (QreVecCertificate, [Vec<f64>; 2]) {
        self.q.set_mode(mode);
        let v0 = self.one_walk(infosets, 0);
        let v1 = self.one_walk(infosets, 1);
        (self.reduce_certificate(), [v0, v1])
    }

    fn certificate(&mut self, infosets: &mut [Option<VectorInfosetData>]) -> QreVecCertificate {
        self.certificate_mode(infosets, WalkMode::Certify).0
    }

    fn reduce_certificate(&self) -> QreVecCertificate {
        let mut worst: Option<f64> = None;
        let mut worst_log: Option<f64> = None;
        let mut worst_at = None;
        let mut worst_log_at = None;
        let mut lw = Vec::new();
        let mut rs = Vec::new();
        let (mut rows_n, mut excl, mut under, mut dead) = (0usize, 0usize, 0usize, 0usize);
        let mut all_nodes: Vec<usize> = self.q.nodes_by_player.iter().flatten().copied().collect();
        all_nodes.sort_unstable();
        for n in all_nodes {
            let rows = self.q.rows[n].borrow();
            for (h, &st) in rows.status.iter().enumerate() {
                match st {
                    ROW_DEAD => {
                        dead += 1;
                        continue;
                    }
                    ROW_EXCLUDED => excl += 1,
                    ROW_UNDERFLOW => under += 1,
                    _ => {
                        let r = rows.res[h];
                        let lr = rows.log_res[h];
                        if worst.is_none_or(|w| r > w || r.is_nan()) {
                            worst_at = Some((n, h));
                        }
                        if worst_log.is_none_or(|w| lr > w || lr.is_nan()) {
                            worst_log_at = Some((n, h));
                        }
                        worst = Some(worst.map_or(r, |w| nan_max(w, r)));
                        worst_log = Some(worst_log.map_or(lr, |w| nan_max(w, lr)));
                        lw.push(rows.log_w[h]);
                        rs.push(r);
                    }
                }
                rows_n += 1;
            }
        }
        QreVecCertificate {
            base: QreCertificate {
                worst_residual: worst.unwrap_or(0.0),
                mean_residual: weighted_mean_log(&lw, &rs),
                rows_excluded: excl,
                rows: rows_n,
                rows_locked: 0,
                worst_log_residual: worst_log.unwrap_or(0.0),
            },
            rows_underflow: under,
            rows_dead: dead,
            worst_at,
            worst_log_at,
        }
    }
    fn solve_plain(
        &mut self,
        infosets: &mut [Option<VectorInfosetData>],
        p: &QreParams,
    ) -> (bool, QreVecCertificate) {
        self.q.set_tau(p.tau, Some(p.step()));
        let mut streak = 0u32;
        let mut done: Option<QreVecCertificate> = None;
        while self.iterations < p.max_iterations {
            let r = self.sweep(infosets);
            streak = if r <= p.tol { streak + 1 } else { 0 };
            if streak >= p.consecutive {
                let c = self.certificate(infosets);
                if c.base.worst_residual <= p.tol {
                    done = Some(c);
                    break;
                }
                streak = 0;
            }
        }
        let converged = done.is_some();
        let cert = match done {
            Some(c) => c,
            None => self.certificate(infosets),
        };
        (converged, cert)
    }

    fn solve_anneal(
        &mut self,
        infosets: &mut [Option<VectorInfosetData>],
        p: &QreParams,
    ) -> (bool, QreVecCertificate, Vec<(f64, u32)>) {
        let mut stages: Vec<(f64, u32)> = Vec::new();
        let mut converged = false;
        for k in 0..QRE_ANNEAL_STAGES {
            let tau_k = p.tau * QRE_ANNEAL_START_FACTOR / f64::from(1u32 << k);
            self.q.set_tau(tau_k, None);
            let start = self.iterations;
            let need = if k == QRE_ANNEAL_STAGES - 1 {
                p.consecutive
            } else {
                1
            };
            let mut streak = 0u32;
            let mut reached = false;
            while self.iterations < p.max_iterations {
                self.sweep(infosets);
                if self.certificate(infosets).base.worst_residual <= p.tol {
                    streak += 1;
                    if streak >= need {
                        reached = true;
                        break;
                    }
                } else {
                    streak = 0;
                }
            }
            stages.push((tau_k, self.iterations - start));
            if !reached {
                break;
            }
            converged = k == QRE_ANNEAL_STAGES - 1;
        }
        self.q.set_tau(p.tau, None);
        let cert = self.certificate(infosets);
        let converged = converged && cert.base.worst_residual <= p.tol;
        (converged, cert, stages)
    }
}

pub(crate) fn solve(
    game: &Game,
    ctx: &EvalContext,
    cache: &TerminalCache,
) -> Result<Output, String> {
    let q = ctx.qre.as_ref().ok_or("missing QRE context")?;
    let p = QreParams {
        tau: q.tau.get(),
        tol: 1e-10,
        max_iterations: 200_000,
        consecutive: 2,
    };
    let mut arena = BumpArena::new();
    let mut infosets = allocate(&game.tree, ctx);
    let mut sweep = |rows: &mut [Option<VectorInfosetData>], s: usize| {
        walk(
            &game.tree,
            ctx,
            cache,
            &mut arena,
            0,
            s,
            0,
            &game.weights[s],
            &game.weights[1 - s],
            rows,
        )
    };
    let mut driver = Driver {
        q,
        walk: &mut sweep,
        iterations: 0,
    };
    let (ok, check) = if p.tau < QRE_AUTO_ANNEAL_BELOW_TAU {
        let (converged, cert, _stages) = driver.solve_anneal(&mut infosets, &p);
        (converged, cert)
    } else {
        driver.solve_plain(&mut infosets, &p)
    };
    if !ok {
        return Err(format!(
            "QRE did not converge after {} sweeps (residual {:e})",
            driver.iterations, check.base.worst_residual
        ));
    }
    let (cert, _) = driver.certificate_mode(&mut infosets, WalkMode::Capture);
    if cert != check
        || cert.base.rows == 0
        || cert.rows_underflow != 0
        || cert.base.rows_excluded != 0
        || !cert.base.worst_log_residual.is_finite()
        || !cert.base.mean_residual.is_finite()
    {
        return Err("QRE certificate did not reproduce on every hand".into());
    }
    let mut log_strategy = Vec::with_capacity(infosets.len());
    let mut strategy = Vec::with_capacity(infosets.len());
    let mut action_values = Vec::with_capacity(infosets.len());
    for (i, node) in infosets.into_iter().enumerate() {
        let logs = node
            .map(|info| log_softmax_rows(&info.regret, info.hand_count, info.action_count))
            .unwrap_or_default();
        let values = std::mem::take(&mut q.rows[i].borrow_mut().q);
        if values.len() != logs.len() || !logs.iter().chain(&values).all(|x| x.is_finite()) {
            return Err(format!("invalid QRE output at node {i}"));
        }
        strategy.push(logs.iter().map(|x| x.exp()).collect());
        log_strategy.push(logs);
        action_values.push(values);
    }
    Ok(Output {
        iterations: driver.iterations,
        strategy,
        log_strategy,
        action_values,
        certificate: cert,
    })
}
