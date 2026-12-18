// Native Rust u64 Meet-in-the-Middle EML-tree synthesizer with forward-mode AD mod p
// and exact ±ln(b) cancellation across `exp(eml(a, b)) = exp(exp(a)) / b`.
//
// Compile: rustc -O -C target-cpu=native algorithms/eml_synth_fast.rs -o /tmp/eml_synth_fast

use std::collections::HashMap;
use std::time::Instant;

const LEVELS: usize = 8;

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

// Each node represents:
//   val = r + cx*ln(x) + cy*ln(y) + log_sign * ln(nodes[log_arg])
// When `log_sign == 0`, `has_val == true` and `full_val` is exact mod P[ci][lvl].
// When `log_sign != 0`, `has_val == false` (due to ±ln(A - B)), but:
//   1) `dx`, `dy` are EXACT forward-mode AD derivatives mod P[ci][lvl]!
//   2) `exp(node) = exp(r) * x^cx * y^cy * nodes[log_arg]^{log_sign}` is EXACT (`has_val = true`)!
#[derive(Clone)]
struct Node {
    size: u8,
    min_lvl: u8,
    left: i32,
    right: i32,
    r: [[u64; LEVELS]; 2],
    cx: i8,
    cy: i8,
    log_arg: i32,  // node index with has_val == true, or -1
    log_sign: i8,  // -1, 0, or +1
    full_val: [[u64; LEVELS]; 2],
    dx: [[u64; LEVELS]; 2],
    dy: [[u64; LEVELS]; 2],
    // If this node is a pure Exp(w) = eml(w, 1), store `w_idx` so ln(node) = nodes[w_idx]!
    exp_arg: i32,  // >= 0 if node == eml(nodes[exp_arg], 1), else -1
}

fn compute_full_val(r: &[[u64; LEVELS]; 2], cx: i8, cy: i8, min_lvl: u8, env: &Env) -> [[u64; LEVELS]; 2] {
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

// Compute exp(a) and its exact derivatives (exp(a)*a.dx, exp(a)*a.dy).
// Works EVEN when a.log_sign != 0, because exp(±ln(b)) = b^{±1}!
fn eval_exp_node(
    a: &Node,
    nodes: &[Node],
    env: &Env,
) -> Option<(u8, [[u64; LEVELS]; 2], [[u64; LEVELS]; 2], [[u64; LEVELS]; 2])> {
    let mut new_min = a.min_lvl + 1;
    if a.log_sign != 0 {
        let b = &nodes[a.log_arg as usize];
        new_min = new_min.max(b.min_lvl);
    }
    if new_min as usize >= LEVELS {
        return None;
    }
    let mut ev = [[0u64; LEVELS]; 2];
    let mut edx = [[0u64; LEVELS]; 2];
    let mut edy = [[0u64; LEVELS]; 2];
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
            if a.log_sign != 0 {
                let bv = nodes[a.log_arg as usize].full_val[ci][lvl];
                if bv == 0 {
                    return None;
                }
                v = mul_mod(v, if a.log_sign > 0 { bv } else { inv_mod(bv, m) }, m);
            }
            ev[ci][lvl] = v;
            edx[ci][lvl] = mul_mod(v, a.dx[ci][lvl], m);
            edy[ci][lvl] = mul_mod(v, a.dy[ci][lvl], m);
        }
    }
    Some((new_min, ev, edx, edy))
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
    let mut tv = [[0u64; LEVELS]; 2];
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
                "e" => e1,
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
                "1 / (1 - x)" => inv_mod(sub_mod(1, x, m), m),
                "e / (1 - x)" => if lvl >= 1 { mul_mod(e1, inv_mod(sub_mod(1, x, m), m), m) } else { 0 },
                "x - y" => sub_mod(x, y, m),
                "y - x" => sub_mod(y, x, m),
                "x + y" => add_mod(x, y, m),
                "x * y" => { lt[ci][lvl] = add_mod(lx, ly, m); mul_mod(x, y, m) }
                "x / y" => { lt[ci][lvl] = sub_mod(lx, ly, m); mul_mod(x, yi, m) }
                "exp(x - y)" => { lt[ci][lvl] = sub_mod(x, y, m); if lvl >= 1 { mul_mod(ex, inv_mod(ey, m), m) } else { 0 } }
                "exp(x + y)" => { lt[ci][lvl] = add_mod(x, y, m); if lvl >= 1 { mul_mod(ex, ey, m) } else { 0 } }
                "sigmoid(x)" => if lvl >= 1 { inv_mod(add_mod(1, emx, m), m) } else { 0 },
                "tanh(x)" => if lvl >= 1 {
                    let e2x = mul_mod(ex, ex, m);
                    mul_mod(sub_mod(e2x, 1, m), inv_mod(add_mod(e2x, 1, m), m), m)
                } else { 0 },
                _ => 0,
            };
        }
    }
    let ln_tv = if matches!(name, "x^2" | "1 / x" | "exp(-x)" | "x * y" | "x / y" | "exp(x - y)" | "exp(x + y)") {
        Some(lt)
    } else {
        None
    };
    (tv, ln_tv)
}

fn run_suite(title: &str, leaves: &[&str], targets: &[&str], max_dp: usize, max_nodes: usize, env: &Env) {
    let t0 = Instant::now();
    let mut nodes: Vec<Node> = Vec::with_capacity(max_nodes.min(100_000));
    let mut by_size: Vec<Vec<usize>> = vec![Vec::new(); max_dp + 1];
    let mut by_size_val: Vec<Vec<usize>> = vec![Vec::new(); max_dp + 1];
    let mut seen_val_l7: HashMap<(u64, u64), usize> = HashMap::with_capacity(100_000);
    let mut seen_val_l6: HashMap<(u64, u64), usize> = HashMap::with_capacity(100_000);
    // Dedup non-val nodes by (dx_c0, dy_c0, dx_c1, dy_c1, log_sign, log_arg_val_c0)
    let mut seen_dual: HashMap<(u64, u64, u64, u64, i8, u64), usize> = HashMap::with_capacity(100_000);

    let mut target_data: Vec<(&str, [[u64; LEVELS]; 2], Option<[[u64; LEVELS]; 2]>)> = Vec::new();
    let mut target_by_l7: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
    let mut found: Vec<Option<(usize, String)>> = vec![None; targets.len()];

    for (ti, &tname) in targets.iter().enumerate() {
        let (tv, ltv) = make_target_vals(tname, env);
        target_by_l7.entry((tv[0][7], tv[1][7])).or_default().push(ti);
        target_data.push((tname, tv, ltv));
    }

    for &leaf in leaves {
        let (code, r_val, dx_v, dy_v) = match leaf {
            "0" => (-1, [[0; LEVELS]; 2], [[0; LEVELS]; 2], [[0; LEVELS]; 2]),
            "1" => (-2, [[1; LEVELS]; 2], [[0; LEVELS]; 2], [[0; LEVELS]; 2]),
            "x" => (-3, env.x, [[1; LEVELS]; 2], [[0; LEVELS]; 2]),
            "y" => (-4, env.y, [[0; LEVELS]; 2], [[1; LEVELS]; 2]),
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
            log_arg: -1,
            log_sign: 0,
            full_val: r_val,
            dx: dx_v,
            dy: dy_v,
            exp_arg: -1,
        };
        let idx = nodes.len();
        seen_val_l7.insert((r_val[0][7], r_val[1][7]), idx);
        seen_val_l6.insert((r_val[0][6], r_val[1][6]), idx);
        by_size[0].push(idx);
        by_size_val[0].push(idx);
        nodes.push(n);
    }

    let mut enumerated: u64 = leaves.len() as u64;
    let mut pruned: u64 = 0;

    'outer: for sz in 1..=max_dp {
        for left_sz in 0..sz {
            let right_sz = sz - 1 - left_sz;
            let left_list = by_size[left_sz].clone();
            let right_list = by_size_val[right_sz].clone();

            for &ai in &left_list {
                let Some((exp_min, exp_v, exp_dx, exp_dy)) = eval_exp_node(&nodes[ai], &nodes, env) else {
                    continue;
                };

                for &bi in &right_list {
                    if nodes.len() >= max_nodes {
                        break 'outer;
                    }
                    enumerated += 1;
                    let b = &nodes[bi];
                    // Skip ln(0)
                    if b.size == 0 && b.left == -1 {
                        continue;
                    }
                    let is_b_one = b.size == 0 && b.left == -2;
                    let is_b_x = b.size == 0 && b.left == -3;
                    let is_b_y = b.size == 0 && b.left == -4;

                    let (new_min, nr, ncx, ncy, n_log_arg, n_log_sign, ndx, ndy, n_exp_arg) = if is_b_one {
                        (exp_min, exp_v, 0i8, 0i8, -1i32, 0i8, exp_dx, exp_dy, ai as i32)
                    } else if is_b_x {
                        let mut dx = [[0u64; LEVELS]; 2];
                        for ci in 0..2 {
                            for lvl in (exp_min as usize)..LEVELS {
                                dx[ci][lvl] = sub_mod(exp_dx[ci][lvl], env.x_inv[ci][lvl], P[ci][lvl]);
                            }
                        }
                        (exp_min, exp_v, -1, 0, -1, 0, dx, exp_dy, -1)
                    } else if is_b_y {
                        let mut dy = [[0u64; LEVELS]; 2];
                        for ci in 0..2 {
                            for lvl in (exp_min as usize)..LEVELS {
                                dy[ci][lvl] = sub_mod(exp_dy[ci][lvl], env.y_inv[ci][lvl], P[ci][lvl]);
                            }
                        }
                        (exp_min, exp_v, 0, -1, -1, 0, exp_dx, dy, -1)
                    } else if b.exp_arg >= 0 {
                        // b == eml(w, 1) = exp(w) => ln(b) == w!
                        let w = &nodes[b.exp_arg as usize];
                        let nm = exp_min.max(w.min_lvl);
                        if nm as usize >= LEVELS {
                            continue;
                        }
                        let mut r = [[0u64; LEVELS]; 2];
                        let mut dx = [[0u64; LEVELS]; 2];
                        let mut dy = [[0u64; LEVELS]; 2];
                        for ci in 0..2 {
                            for lvl in (nm as usize)..LEVELS {
                                let m = P[ci][lvl];
                                r[ci][lvl] = sub_mod(exp_v[ci][lvl], w.r[ci][lvl], m);
                                dx[ci][lvl] = sub_mod(exp_dx[ci][lvl], w.dx[ci][lvl], m);
                                dy[ci][lvl] = sub_mod(exp_dy[ci][lvl], w.dy[ci][lvl], m);
                            }
                        }
                        (nm, r, -w.cx, -w.cy, w.log_arg, -w.log_sign, dx, dy, -1)
                    } else {
                        // General b with has_val == true: eml(a, b) = exp(a) - ln(b)!
                        // Value is unknown (log_sign = -1, log_arg = bi), but AD derivatives are EXACT,
                        // and later exp(node) = exp(exp(a)) / b cancels ln(b) cleanly!
                        let nm = exp_min.max(b.min_lvl);
                        if nm as usize >= LEVELS {
                            continue;
                        }
                        let mut dx = [[0u64; LEVELS]; 2];
                        let mut dy = [[0u64; LEVELS]; 2];
                        let mut zero_b = false;
                        for ci in 0..2 {
                            for lvl in (nm as usize)..LEVELS {
                                let m = P[ci][lvl];
                                let bv = b.full_val[ci][lvl];
                                if bv == 0 {
                                    zero_b = true;
                                    break;
                                }
                                let bi_mod = inv_mod(bv, m);
                                dx[ci][lvl] = sub_mod(exp_dx[ci][lvl], mul_mod(b.dx[ci][lvl], bi_mod, m), m);
                                dy[ci][lvl] = sub_mod(exp_dy[ci][lvl], mul_mod(b.dy[ci][lvl], bi_mod, m), m);
                            }
                            if zero_b { break; }
                        }
                        if zero_b {
                            continue;
                        }
                        (nm, exp_v, 0, 0, bi as i32, -1, dx, dy, -1)
                    };

                    let has_val = n_log_sign == 0;
                    if has_val {
                        let fv = compute_full_val(&nr, ncx, ncy, new_min, env);
                        let k7 = (fv[0][7], fv[1][7]);
                        if seen_val_l7.contains_key(&k7) {
                            pruned += 1;
                            continue;
                        }
                        let idx = nodes.len();
                        seen_val_l7.insert(k7, idx);
                        if new_min <= 6 {
                            seen_val_l6.entry((fv[0][6], fv[1][6])).or_insert(idx);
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
                        by_size[sz].push(idx);
                        by_size_val[sz].push(idx);
                        nodes.push(Node {
                            size: sz as u8,
                            min_lvl: new_min,
                            left: ai as i32,
                            right: bi as i32,
                            r: nr,
                            cx: ncx,
                            cy: ncy,
                            log_arg: -1,
                            log_sign: 0,
                            full_val: fv,
                            dx: ndx,
                            dy: ndy,
                            exp_arg: n_exp_arg,
                        });
                    } else {
                        let dk = (
                            ndx[0][7],
                            ndy[0][7],
                            ndx[1][7],
                            ndy[1][7],
                            n_log_sign,
                            nodes[n_log_arg as usize].full_val[0][7],
                        );
                        if seen_dual.contains_key(&dk) {
                            pruned += 1;
                            continue;
                        }
                        let idx = nodes.len();
                        seen_dual.insert(dk, idx);
                        by_size[sz].push(idx);
                        nodes.push(Node {
                            size: sz as u8,
                            min_lvl: new_min,
                            left: ai as i32,
                            right: bi as i32,
                            r: nr,
                            cx: ncx,
                            cy: ncy,
                            log_arg: n_log_arg,
                            log_sign: n_log_sign,
                            full_val: [[0; LEVELS]; 2],
                            dx: ndx,
                            dy: ndy,
                            exp_arg: -1,
                        });
                    }
                }
            }
        }
    }

    // Precompute exp(A) at level 6 for ALL nodes A (including has_val == false with ±ln(b)!)
    let mut exp_a_l6: Vec<(usize, u64, u64)> = Vec::with_capacity(nodes.len());
    for (ai, a) in nodes.iter().enumerate() {
        if let Some((emin, ev, _, _)) = eval_exp_node(a, &nodes, env) {
            if emin <= 6 {
                exp_a_l6.push((ai, ev[0][6], ev[1][6]));
            }
        }
    }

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

            // Pattern 1: eml(A, eml(W, 1)) == exp(A) - W == T
            if let Some(&wi) = seen_val_l6.get(&(w0, w1)) {
                let csz = sz_a + nodes[wi].size as usize + 2;
                if best.as_ref().map_or(true, |b| csz < b.0) {
                    best = Some((csz, format!("eml({}, eml({}, 1))", format_node(ai, &nodes), format_node(wi, &nodes))));
                    mitm_hits += 1;
                }
            }

            // Pattern 2: eml(A, 1) == exp(A) == T (covers exp(±ln(b)) cancellations at size sz_a + 1!)
            if ea0 == t0 && ea1 == t1 {
                let csz = sz_a + 1;
                if best.as_ref().map_or(true, |b| csz < b.0) {
                    best = Some((csz, format!("eml({}, 1)", format_node(ai, &nodes))));
                    mitm_hits += 1;
                }
            }

            // Pattern 3: pure-Exp targets T = exp(U) => eml(eml(A, eml(W, 1)), 1) == T
            if let Some(u) = ltv {
                let uw0 = sub_mod(ea0, u[0][6], P[0][6]);
                let uw1 = sub_mod(ea1, u[1][6], P[1][6]);
                if let Some(&wi) = seen_val_l6.get(&(uw0, uw1)) {
                    let csz = sz_a + nodes[wi].size as usize + 3;
                    if best.as_ref().map_or(true, |b| csz < b.0) {
                        best = Some((csz, format!("eml(eml({}, eml({}, 1)), 1)", format_node(ai, &nodes), format_node(wi, &nodes))));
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
    println!("=== {} (DP<={}, MITM<={}, AD+ln(A-B) enabled) ===", title, max_dp, 2 * max_dp + 3);
    println!(
        "Enumerated: {} | Unique: {} (val: {}, dual: {}) | Pruned: {} | MITM: {} (hits: {}) | Time: {:.1} ms",
        enumerated,
        nodes.len(),
        seen_val_l7.len(),
        seen_dual.len(),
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
        "Suite B: Hardware {0, 1, x}",
        &["0", "1", "x"],
        &[
            "-1", "2", "ln(x)", "-ln(x)", "1 - ln(x)",
            "1 - x", "x - 1", "x + 1", "-x", "2 * x", "x^2",
            "1 / x", "exp(-x)", "1 / (1 - x)", "e / (1 - x)",
            "sigmoid(x)", "tanh(x)",
        ],
        6,
        250_000,
        &env,
    );

    run_suite(
        "Suite C: 2-Var {0, 1, x, y}",
        &["0", "1", "x", "y"],
        &[
            "-x", "x - y", "y - x", "x + y", "x * y", "x / y",
            "exp(x - y)", "exp(x + y)",
        ],
        5,
        250_000,
        &env,
    );
}
