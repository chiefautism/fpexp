// Native Rust u64 Meet-in-the-Middle EML-tree synthesizer over dual 8-level Cunningham chains.
// Compile: rustc -O -C target-cpu=native algorithms/eml_synth_fast.rs -o /tmp/eml_synth_fast
//
// Zero external crates. Evaluates nested exp/ln trees up to depth 7 completely inside u64/u128
// with zero NaNs and zero overflows, and searches up to size 2*max_dp + 3 via O(N) MITM:
//   eml(A, eml(W, 1)) == T  <=>  W == exp(A) - T   (mod p_k)

use std::collections::HashMap;
use std::time::Instant;

const LEVELS: usize = 8;

// Dual 8-level u64 Cunningham prime chains (all p_k < 2^55, all p_k ≡ 1 mod 4, p_{k-1} | p_k - 1).
const P: [[u64; LEVELS]; 2] = [
    [
        1000033,
        4000133,
        224007449,
        5376178777,
        408589587053,
        13074866785697,
        732192539999033,
        17572620959976793,
    ],
    [
        2000029,
        8000117,
        160002341,
        14720215373,
        471046891937,
        26378625948473,
        316543511381677,
        34186699229221117,
    ],
];

const G: [[u64; LEVELS]; 2] = [
    [
        0,
        16,
        120927426,
        16777216,
        142995920449,
        4294967296,
        302725118022702,
        16777216,
    ],
    [
        0,
        16,
        1048576,
        11939119435,
        4294967296,
        17566572648173,
        4096,
        7692662979282644,
    ],
];

#[inline(always)]
fn add_mod(a: u64, b: u64, m: u64) -> u64 {
    let s = a + b;
    if s >= m { s - m } else { s }
}

#[inline(always)]
fn sub_mod(a: u64, b: u64, m: u64) -> u64 {
    if a >= b { a - b } else { a + m - b }
}

#[inline(always)]
fn mul_mod(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % m as u128) as u64
}

#[inline(always)]
fn pow_mod(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res: u64 = 1;
    base %= m;
    while exp > 0 {
        if (exp & 1) != 0 {
            res = mul_mod(res, base, m);
        }
        base = mul_mod(base, base, m);
        exp >>= 1;
    }
    res
}

#[inline(always)]
fn inv_mod(a: u64, m: u64) -> u64 {
    pow_mod(a, m - 2, m)
}

fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn var_res(kind: u64, tag: u64, ci: usize, lvl: usize) -> u64 {
    let m = P[ci][lvl];
    let z = ((tag + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((kind + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ (((ci as u64) + 3).wrapping_mul(0x94D0_49BB_1331_11EB))
        ^ (((lvl as u64) + 7).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    (splitmix64(z) % (m - 5)) + 3
}

struct Env {
    x: [[u64; LEVELS]; 2],
    y: [[u64; LEVELS]; 2],
    x_inv: [[u64; LEVELS]; 2],
    y_inv: [[u64; LEVELS]; 2],
    lx: [[u64; LEVELS]; 2],
    ly: [[u64; LEVELS]; 2],
}

impl Env {
    fn new() -> Self {
        let mut e = Env {
            x: [[0; LEVELS]; 2],
            y: [[0; LEVELS]; 2],
            x_inv: [[0; LEVELS]; 2],
            y_inv: [[0; LEVELS]; 2],
            lx: [[0; LEVELS]; 2],
            ly: [[0; LEVELS]; 2],
        };
        for ci in 0..2 {
            for lvl in 0..LEVELS {
                let m = P[ci][lvl];
                e.x[ci][lvl] = var_res(1, 1, ci, lvl);
                e.y[ci][lvl] = var_res(1, 2, ci, lvl);
                e.x_inv[ci][lvl] = inv_mod(e.x[ci][lvl], m);
                e.y_inv[ci][lvl] = inv_mod(e.y[ci][lvl], m);
                e.lx[ci][lvl] = var_res(3, 1, ci, lvl);
                e.ly[ci][lvl] = var_res(3, 2, ci, lvl);
            }
        }
        e
    }
}

// Each node represents:  val = r + cx * ln(x) + cy * ln(y)  (valid at levels `min_lvl..LEVELS`).
// If `log_known` is true, ln(node) = (log_r, log_cx, log_cy) is also known cleanly.
#[derive(Clone)]
struct Node {
    size: u8,
    min_lvl: u8,
    left: i32,  // -1..-4 for leaves ("0","1","x","y")
    right: i32,
    r: [[u64; LEVELS]; 2],
    cx: i8,
    cy: i8,
    log_min_lvl: u8,
    log_r: [[u64; LEVELS]; 2],
    log_cx: i8,
    log_cy: i8,
    full_val: [[u64; LEVELS]; 2], // r + cx*lx + cy*ly mod P[ci][lvl]
}

impl Node {
    fn compute_full(r: &[[u64; LEVELS]; 2], cx: i8, cy: i8, min_lvl: u8, env: &Env) -> [[u64; LEVELS]; 2] {
        let mut fv = [[0u64; LEVELS]; 2];
        for ci in 0..2 {
            for lvl in (min_lvl as usize)..LEVELS {
                let m = P[ci][lvl];
                let mut v = r[ci][lvl];
                if cx != 0 {
                    let t = mul_mod(cx.unsigned_abs() as u64, env.lx[ci][lvl], m);
                    v = if cx > 0 { add_mod(v, t, m) } else { sub_mod(v, t, m) };
                }
                if cy != 0 {
                    let t = mul_mod(cy.unsigned_abs() as u64, env.ly[ci][lvl], m);
                    v = if cy > 0 { add_mod(v, t, m) } else { sub_mod(v, t, m) };
                }
                fv[ci][lvl] = v;
            }
        }
        fv
    }

    fn key_at(&self, lvl: usize) -> (u64, u64) {
        (self.full_val[0][lvl], self.full_val[1][lvl])
    }
}

fn eval_exp_of(a: &Node, env: &Env) -> Option<(u8, [[u64; LEVELS]; 2])> {
    // exp(a.r + a.cx*ln(x) + a.cy*ln(y)) = x^{a.cx} * y^{a.cy} * exp(a.r)
    let new_min = a.min_lvl + 1;
    if new_min as usize >= LEVELS {
        return None;
    }
    let mut out = [[0u64; LEVELS]; 2];
    for ci in 0..2 {
        for lvl in (new_min as usize)..LEVELS {
            let m = P[ci][lvl];
            let mut v = pow_mod(G[ci][lvl], a.r[ci][lvl - 1], m);
            if a.cx != 0 {
                let base = if a.cx > 0 { env.x[ci][lvl] } else { env.x_inv[ci][lvl] };
                v = mul_mod(v, pow_mod(base, a.cx.unsigned_abs() as u64, m), m);
            }
            if a.cy != 0 {
                let base = if a.cy > 0 { env.y[ci][lvl] } else { env.y_inv[ci][lvl] };
                v = mul_mod(v, pow_mod(base, a.cy.unsigned_abs() as u64, m), m);
            }
            out[ci][lvl] = v;
        }
    }
    Some((new_min, out))
}

fn format_node(idx: usize, nodes: &[Node]) -> String {
    let n = &nodes[idx];
    if n.size == 0 {
        return match n.left {
            -1 => "0".to_string(),
            -2 => "1".to_string(),
            -3 => "x".to_string(),
            -4 => "y".to_string(),
            _ => unreachable!(),
        };
    }
    format!(
        "eml({}, {})",
        format_node(n.left as usize, nodes),
        format_node(n.right as usize, nodes)
    )
}

fn make_target_vals(name: &str, env: &Env) -> ([[u64; LEVELS]; 2], Option<[[u64; LEVELS]; 2]>) {
    // Returns (T_val at levels 0..7, optional ln(T) at levels 0..7 for pure-Exp targets)
    let mut tv = [[0u64; LEVELS]; 2];
    let mut ln_tv: Option<[[u64; LEVELS]; 2]> = None;
    let mut lt = [[0u64; LEVELS]; 2];

    for ci in 0..2 {
        for lvl in 0..LEVELS {
            let m = P[ci][lvl];
            let x = env.x[ci][lvl];
            let y = env.y[ci][lvl];
            let xi = env.x_inv[ci][lvl];
            let yi = env.y_inv[ci][lvl];
            let lx = env.lx[ci][lvl];
            let ly = env.ly[ci][lvl];
            let e1 = if lvl >= 1 { pow_mod(G[ci][lvl], 1, m) } else { 0 };
            let ex = if lvl >= 1 { pow_mod(G[ci][lvl], env.x[ci][lvl - 1], m) } else { 0 };
            let emx = if lvl >= 1 { inv_mod(ex, m) } else { 0 };
            let ey = if lvl >= 1 { pow_mod(G[ci][lvl], env.y[ci][lvl - 1], m) } else { 0 };
            tv[ci][lvl] = match name {
                "0" => 0,
                "-1" => m - 1,
                "2" => 2,
                "-x" => sub_mod(0, x, m),
                "1 - x" => sub_mod(1, x, m),
                "x - 1" => sub_mod(x, 1, m),
                "x + 1" => add_mod(x, 1, m),
                "2 * x" => add_mod(x, x, m),
                "x^2" => { lt[ci][lvl] = add_mod(lx, lx, m); mul_mod(x, x, m) }
                "1 / x" => { lt[ci][lvl] = sub_mod(0, lx, m); xi }
                "-ln(x)" => sub_mod(0, lx, m),
                "ln(x)" => lx,
                "1 - ln(x)" => sub_mod(1, lx, m),
                "exp(-x)" => { lt[ci][lvl] = sub_mod(0, x, m); emx }
                "x - y" => sub_mod(x, y, m),
                "y - x" => sub_mod(y, x, m),
                "x + y" => add_mod(x, y, m),
                "x * y" => { lt[ci][lvl] = add_mod(lx, ly, m); mul_mod(x, y, m) }
                "x / y" => { lt[ci][lvl] = sub_mod(lx, ly, m); mul_mod(x, yi, m) }
                "ln(x) + ln(y)" => add_mod(lx, ly, m),
                "ln(x) - ln(y)" => sub_mod(lx, ly, m),
                "exp(x - y)" => { lt[ci][lvl] = sub_mod(x, y, m); if lvl >= 1 { mul_mod(ex, inv_mod(ey, m), m) } else { 0 } }
                "exp(x + y)" => { lt[ci][lvl] = add_mod(x, y, m); if lvl >= 1 { mul_mod(ex, ey, m) } else { 0 } }
                "sigmoid(x)" => if lvl >= 1 { inv_mod(add_mod(1, emx, m), m) } else { 0 },
                "tanh(x)" => if lvl >= 1 {
                    let e2x = mul_mod(ex, ex, m);
                    mul_mod(sub_mod(e2x, 1, m), inv_mod(add_mod(e2x, 1, m), m), m)
                } else { 0 },
                "e" => e1,
                _ => 0,
            };
        }
    }
    if matches!(name, "x^2" | "1 / x" | "exp(-x)" | "x * y" | "x / y" | "exp(x - y)" | "exp(x + y)") {
        ln_tv = Some(lt);
    }
    (tv, ln_tv)
}

fn run_suite(title: &str, leaves: &[&str], targets: &[&str], max_dp: usize, env: &Env) {
    let t0 = Instant::now();
    let mut nodes: Vec<Node> = Vec::with_capacity(200_000);
    let mut by_size: Vec<Vec<usize>> = vec![Vec::new(); max_dp + 1];
    let mut by_size_log: Vec<Vec<usize>> = vec![Vec::new(); max_dp + 1];
    let mut seen_l7: HashMap<(u64, u64), usize> = HashMap::with_capacity(200_000);
    let mut seen_l6: HashMap<(u64, u64), usize> = HashMap::with_capacity(200_000);
    let mut seen_log_l7: HashMap<(u64, u64), usize> = HashMap::with_capacity(100_000);

    // Precompute targets
    let mut target_data: Vec<(&str, [[u64; LEVELS]; 2], Option<[[u64; LEVELS]; 2]>)> = Vec::new();
    let mut target_by_l7: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
    let mut found: Vec<Option<(usize, String)>> = vec![None; targets.len()];

    for (ti, &tname) in targets.iter().enumerate() {
        let (tv, ltv) = make_target_vals(tname, env);
        target_by_l7.entry((tv[0][7], tv[1][7])).or_default().push(ti);
        target_data.push((tname, tv, ltv));
    }

    // Add leaves
    for &leaf in leaves {
        let (code, r_val, lk, lr, lcx, lcy) = match leaf {
            "0" => (-1, [[0; LEVELS]; 2], false, [[0; LEVELS]; 2], 0, 0),
            "1" => (-2, [[1; LEVELS]; 2], true, [[0; LEVELS]; 2], 0, 0),
            "x" => (-3, env.x, true, [[0; LEVELS]; 2], 1, 0),
            "y" => (-4, env.y, true, [[0; LEVELS]; 2], 0, 1),
            _ => unreachable!(),
        };
        let n = Node {
            size: 0,
            min_lvl: 0,
            left: code,
            right: code,
            r: r_val,
            cx: 0,
            cy: 0,
            log_min_lvl: 0,
            log_r: lr,
            log_cx: lcx,
            log_cy: lcy,
            full_val: r_val,
        };
        let idx = nodes.len();
        let k7 = n.key_at(7);
        let k6 = n.key_at(6);
        seen_l7.insert(k7, idx);
        seen_l6.insert(k6, idx);
        if lk {
            seen_log_l7.insert(k7, idx);
            by_size_log[0].push(idx);
        }
        by_size[0].push(idx);
        nodes.push(n);
    }

    let mut enumerated: u64 = leaves.len() as u64;
    let mut pruned: u64 = 0;

    for sz in 1..=max_dp {
        for left_sz in 0..sz {
            let right_sz = sz - 1 - left_sz;
            let left_list = by_size[left_sz].clone();
            let right_list = by_size_log[right_sz].clone();
            for &ai in &left_list {
                let Some((exp_min, exp_r)) = eval_exp_of(&nodes[ai], env) else {
                    continue;
                };
                let a_r = nodes[ai].r;
                let a_cx = nodes[ai].cx;
                let a_cy = nodes[ai].cy;
                let a_min = nodes[ai].min_lvl;

                for &bi in &right_list {
                    enumerated += 1;
                    let b = &nodes[bi];
                    let is_b_one = b.size == 0 && b.left == -2;
                    let new_min = if is_b_one { exp_min } else { exp_min.max(b.log_min_lvl) };
                    if new_min as usize >= LEVELS {
                        continue;
                    }
                    let mut nr = [[0u64; LEVELS]; 2];
                    if is_b_one {
                        nr = exp_r;
                    } else {
                        for ci in 0..2 {
                            for lvl in (new_min as usize)..LEVELS {
                                nr[ci][lvl] = sub_mod(exp_r[ci][lvl], b.log_r[ci][lvl], P[ci][lvl]);
                            }
                        }
                    }
                    let ncx = if is_b_one { 0 } else { -b.log_cx };
                    let ncy = if is_b_one { 0 } else { -b.log_cy };
                    let fv = Node::compute_full(&nr, ncx, ncy, new_min, env);
                    let k7 = (fv[0][7], fv[1][7]);
                    if seen_l7.contains_key(&k7) {
                        pruned += 1;
                        continue;
                    }
                    let idx = nodes.len();
                    seen_l7.insert(k7, idx);
                    if new_min <= 6 {
                        seen_l6.entry((fv[0][6], fv[1][6])).or_insert(idx);
                    }
                    if is_b_one {
                        seen_log_l7.insert(k7, idx);
                        by_size_log[sz].push(idx);
                    }
                    if let Some(tlist) = target_by_l7.get(&k7) {
                        for &ti in tlist {
                            if found[ti].is_none() {
                                found[ti] = Some((sz, format!(
                                    "eml({}, {})",
                                    format_node(ai, &nodes),
                                    format_node(bi, &nodes)
                                )));
                            }
                        }
                    }
                    let node = Node {
                        size: sz as u8,
                        min_lvl: new_min,
                        left: ai as i32,
                        right: bi as i32,
                        r: nr,
                        cx: ncx,
                        cy: ncy,
                        log_min_lvl: if is_b_one { a_min } else { 0 },
                        log_r: if is_b_one { a_r } else { [[0; LEVELS]; 2] },
                        log_cx: if is_b_one { a_cx } else { 0 },
                        log_cy: if is_b_one { a_cy } else { 0 },
                        full_val: fv,
                    };
                    by_size[sz].push(idx);
                    nodes.push(node);
                }
            }
        }
    }

    // Precompute exp(A) at level 6 for all DP nodes A with min_lvl <= 5
    let mut exp_a_l6: Vec<(usize, u64, u64)> = Vec::with_capacity(nodes.len());
    for (ai, a) in nodes.iter().enumerate() {
        if a.min_lvl <= 5 {
            if let Some((emin, er)) = eval_exp_of(a, env) {
                if emin <= 6 {
                    exp_a_l6.push((ai, er[0][6], er[1][6]));
                }
            }
        }
    }

    // O(N) Meet-in-the-Middle pass:
    //   1) eml(A, B) == T               <=>  B == exp(exp(A) - T)   (up to size 2*max_dp + 1)
    //   2) eml(A, eml(W, 1)) == T       <=>  W == exp(A) - T        (up to size 2*max_dp + 2)
    //   3) eml(eml(A, eml(W, 1)), 1) == T (when T = exp(U)) <=> W == exp(A) - U (up to size 2*max_dp + 3!)
    let mut mitm_probes: u64 = 0;
    let mut mitm_hits: u64 = 0;

    for (ti, &(_, tv, ltv)) in target_data.iter().enumerate() {
        if found[ti].is_some() {
            continue;
        }
        let mut best: Option<(usize, String)> = None;
        let t0 = tv[0][6];
        let t1 = tv[1][6];

        for &(ai, ea0, ea1) in &exp_a_l6 {
            mitm_probes += 1;
            let sz_a = nodes[ai].size as usize;
            let w0 = sub_mod(ea0, t0, P[0][6]);
            let w1 = sub_mod(ea1, t1, P[1][6]);

            // Pattern 1: eml(A, B) where B has known log
            let nb0 = pow_mod(G[0][7], w0, P[0][7]);
            let nb1 = pow_mod(G[1][7], w1, P[1][7]);
            if let Some(&bi) = seen_log_l7.get(&(nb0, nb1)) {
                let csz = sz_a + nodes[bi].size as usize + 1;
                if best.as_ref().map_or(true, |b| csz < b.0) {
                    best = Some((csz, format!("eml({}, {})", format_node(ai, &nodes), format_node(bi, &nodes))));
                    mitm_hits += 1;
                }
            }

            // Pattern 2: eml(A, eml(W, 1)) == exp(A) - W == T
            if let Some(&wi) = seen_l6.get(&(w0, w1)) {
                let csz = sz_a + nodes[wi].size as usize + 2;
                if best.as_ref().map_or(true, |b| csz < b.0) {
                    best = Some((csz, format!("eml({}, eml({}, 1))", format_node(ai, &nodes), format_node(wi, &nodes))));
                    mitm_hits += 1;
                }
            }

            // Pattern 3: for pure-Exp targets T = exp(U), eml(eml(A, eml(W, 1)), 1) == T
            if let Some(u) = ltv {
                let uw0 = sub_mod(ea0, u[0][6], P[0][6]);
                let uw1 = sub_mod(ea1, u[1][6], P[1][6]);
                if let Some(&wi) = seen_l6.get(&(uw0, uw1)) {
                    let csz = sz_a + nodes[wi].size as usize + 3;
                    if best.as_ref().map_or(true, |b| csz < b.0) {
                        best = Some((csz, format!("eml(eml({}, eml({}, 1)), 1)", format_node(ai, &nodes), format_node(wi, &nodes))));
                        mitm_hits += 1;
                    }
                }
                // Also eml(eml(A, B), 1) == exp(U)
                let unb0 = pow_mod(G[0][7], uw0, P[0][7]);
                let unb1 = pow_mod(G[1][7], uw1, P[1][7]);
                if let Some(&bi) = seen_log_l7.get(&(unb0, unb1)) {
                    let csz = sz_a + nodes[bi].size as usize + 2;
                    if best.as_ref().map_or(true, |b| csz < b.0) {
                        best = Some((csz, format!("eml(eml({}, {}), 1)", format_node(ai, &nodes), format_node(bi, &nodes))));
                        mitm_hits += 1;
                    }
                }
            }
        }
        if let Some(b) = best {
            found[ti] = Some(b);
        }
    }

    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("=== {} (DP<={}, MITM<={}, depth-7 u64 chains) ===", title, max_dp, 2 * max_dp + 3);
    println!(
        "Enumerated: {} | Unique: {} | Pruned: {} | MITM probes: {} (hits: {}) | Time: {:.1} ms",
        enumerated,
        nodes.len(),
        pruned,
        mitm_probes,
        mitm_hits,
        dt_ms
    );
    let mut results: Vec<(usize, &str, &str)> = Vec::new();
    for (ti, item) in found.iter().enumerate() {
        if let Some((sz, expr)) = item {
            results.push((*sz, targets[ti], expr.as_str()));
        }
    }
    results.sort_by_key(|r| (r.0, r.1));
    for (sz, name, expr) in results {
        println!("  [{:2} eml]  {:14} = {}", sz, name, expr);
    }
    println!();
}

fn main() {
    let env = Env::new();

    run_suite(
        "Suite A: Pure Odrzywolek {1, x}",
        &["1", "x"],
        &[
            "0", "-1", "2", "e", "ln(x)", "-ln(x)", "1 - ln(x)",
            "1 - x", "x - 1", "x + 1", "-x", "2 * x", "x^2", "1 / x", "exp(-x)",
        ],
        6,
        &env,
    );

    run_suite(
        "Suite B: Hardware {0, 1, x}",
        &["0", "1", "x"],
        &[
            "-1", "2", "ln(x)", "-ln(x)", "1 - ln(x)",
            "1 - x", "x - 1", "x + 1", "-x", "2 * x", "x^2", "1 / x", "exp(-x)",
        ],
        6,
        &env,
    );

    run_suite(
        "Suite C: 2-Var {0, 1, x, y}",
        &["0", "1", "x", "y"],
        &[
            "x - y", "y - x", "x + y", "x * y", "x / y",
            "ln(x) + ln(y)", "ln(x) - ln(y)", "exp(x - y)", "exp(x + y)",
        ],
        5,
        &env,
    );
}
