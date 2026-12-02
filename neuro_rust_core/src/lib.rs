use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

const RAYON_EDGE_THRESHOLD: usize = 32_768;
const RAYON_NEURON_THRESHOLD: usize = 2_048;
/// Neuron chunk size for parallel LIF integration (one independent RNG stream per chunk).
const LIF_CHUNK: usize = 1_024;
/// Renormalize the lazily-decayed eligibility store before the global scale underflows precision.
const ELIG_RENORM_MIN: f32 = 1e-6;

/// Raw pointer wrapper for provably disjoint parallel writes (each synapse belongs to exactly one CSR row).
#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline]
    fn get(self) -> *mut T {
        self.0
    }
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn xorshift64_next(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline]
fn sample_normal_pair(state: &mut u64) -> (f32, f32) {
    // Marsaglia polar method in f32: exact N(0, 1) without sin/cos (fast on x86 and ARM64)
    const INV_24: f32 = 1.0 / ((1u32 << 23) as f32);
    loop {
        let r = xorshift64_next(state);
        let u = ((r >> 40) as u32 as f32) * INV_24 - 1.0;
        let v = (((r >> 16) & 0x00FF_FFFF) as u32 as f32) * INV_24 - 1.0;
        let s = u * u + v * v;
        if s > 1e-12 && s < 1.0 {
            let scale = (-2.0 * s.ln() / s).sqrt();
            return (u * scale, v * scale);
        }
    }
}

#[pyclass]
pub struct RustSNNEngine {
    num_neurons: usize,
    num_synapses: usize,

    // Graph topology (edge arrays aligned 1:1 with PyTorch edge order)
    pre_idx: Vec<u32>,
    post_idx: Vec<u32>,
    weights: Vec<f32>,
    is_plastic: Vec<u8>,
    edge_is_inhib: Vec<u8>,

    // CSC by presynaptic neuron -> event-driven spike propagation & pre_fired STDP
    col_ptr: Vec<usize>,
    col_edges: Vec<u32>,
    // Postsynaptic target per CSC slot (removes one random indirection in the spike-driven hot loop)
    col_post: Vec<u32>,
    // CSR by postsynaptic neuron -> post_fired STDP & parallel row-wise homeostatic scaling
    row_ptr: Vec<usize>,
    row_edges: Vec<u32>,

    // LIF neuron state & parameters (core/physics.py)
    v: Vec<f32>,
    i_syn: Vec<f32>,
    refrac_ms: Vec<f32>,
    theta_adapt: Vec<f32>,
    rate_hz: Vec<f32>,
    spikes: Vec<u8>,

    dt_ms: f32,
    tau_ref_ms: f32,
    v_rest: f32,
    v_reset: f32,
    v_thresh_base: f32,
    target_rate_hz: f32,
    homeo_lr: f32,
    theta_min: f32,
    theta_max: f32,
    noise_std: f32,
    noise_std_vec: Vec<f32>,
    has_noise: bool,
    alpha_m: f32,
    alpha_syn: f32,
    alpha_rate: f32,

    // GABA safety circuit (core/safety_gaba.py)
    gaba_start: usize,
    gaba_stop: usize,
    safe_rate_hz: f32,
    burst_damp_hz: f32,
    max_spike_fraction: f32,
    drive_gain: f32,
    shunt_gain: f32,
    alpha_attack: f32,
    alpha_release: f32,
    max_shunt: f32,
    gaba_shunt: f32,
    global_rate_hz: f32,
    seizure_risk: f32,
    gaba_pool_rate_hz: f32,

    // 3-Factor R-STDP state & parameters (core/plasticity.py)
    x_pre: Vec<f32>,
    x_post: Vec<f32>,
    eligibility: Vec<f32>,
    pending_spikes: Vec<u8>,
    ltd_scale: Vec<f32>,
    lr_scale: Vec<f32>,
    min_weight_floor: Vec<f32>,

    a_plus: f32,
    a_minus: f32,
    learning_rate: f32,
    w_max: f32,
    max_incoming_exc: f32,
    max_incoming_inhib: f32,
    da_baseline: f32,
    ach_baseline: f32,
    ach_max: f32,
    alpha_plus: f32,
    alpha_minus: f32,
    alpha_elig: f32,
    alpha_da: f32,
    alpha_ach: f32,
    amortize_steps: usize,
    dopamine: f32,
    acetylcholine: f32,
    step_counter: u64,

    // Scratch buffers to avoid per-step allocations
    i_syn_in_buf: Vec<f32>,
    i_ext_buf: Vec<f32>,
    touched_edges: Vec<u32>,
    touched_marks: Vec<u32>,
    touched_epoch: u32,
    row_exc_scale: Vec<f32>,
    row_inh_scale: Vec<f32>,
    rng_state: u64,

    // Optional soft k-WTA lateral inhibition over target region (e.g. Broca)
    kwta_indices: Vec<usize>,
    kwta_trace: Vec<f32>,
    kwta_scores: Vec<f32>,
    kwta_k_frac: f32,
    kwta_window_ms: f32,
    kwta_inhib_gain: f32,
    kwta_num_groups: usize,
    kwta_active: Vec<u8>,

    // Lazy R-STDP: eligibility stored as raw * elig_scale (O(1) global decay per tick, exact)
    elig_scale: f32,
    // Lazy third factor: DA modulation integrated over `da_window` ticks before one fused CSR pass
    da_window: usize,
    da_pending: usize,
    da_acc_pos: f32,
    da_acc_neg: f32,
    // Eligibility traces with |e| below this are zeroed during renormalization (0 = exact)
    elig_prune: f32,
}

impl RustSNNEngine {
    fn build_csc_csr(
        num_neurons: usize,
        pre_idx: &[u32],
        post_idx: &[u32],
    ) -> (Vec<usize>, Vec<u32>, Vec<usize>, Vec<u32>) {
        let num_edges = pre_idx.len();

        // Build CSC by pre_idx
        let mut col_counts = vec![0usize; num_neurons];
        for &p in pre_idx {
            col_counts[p as usize] += 1;
        }
        let mut col_ptr = vec![0usize; num_neurons + 1];
        for i in 0..num_neurons {
            col_ptr[i + 1] = col_ptr[i] + col_counts[i];
        }
        let mut col_cursor = col_ptr[..num_neurons].to_vec();
        let mut col_edges = vec![0u32; num_edges];
        for (e_idx, &p) in pre_idx.iter().enumerate() {
            let slot = &mut col_cursor[p as usize];
            col_edges[*slot] = e_idx as u32;
            *slot += 1;
        }

        // Build CSR by post_idx
        let mut row_counts = vec![0usize; num_neurons];
        for &q in post_idx {
            row_counts[q as usize] += 1;
        }
        let mut row_ptr = vec![0usize; num_neurons + 1];
        for i in 0..num_neurons {
            row_ptr[i + 1] = row_ptr[i] + row_counts[i];
        }
        let mut row_cursor = row_ptr[..num_neurons].to_vec();
        let mut row_edges = vec![0u32; num_edges];
        for (e_idx, &q) in post_idx.iter().enumerate() {
            let slot = &mut row_cursor[q as usize];
            row_edges[*slot] = e_idx as u32;
            *slot += 1;
        }

        (col_ptr, col_edges, row_ptr, row_edges)
    }

    fn propagate_spikes(&mut self) {
        self.i_syn_in_buf.fill(0.0);
        let col_ptr = &self.col_ptr;
        let col_edges = &self.col_edges;
        let col_post = &self.col_post;
        let weights = &self.weights;
        let buf = &mut self.i_syn_in_buf;
        // Strictly spike-driven: only outgoing columns of neurons that fired this tick are visited.
        for (pre, &spiked) in self.spikes.iter().enumerate() {
            if spiked == 0 {
                continue;
            }
            let start = col_ptr[pre];
            let end = col_ptr[pre + 1];
            for k in start..end {
                let e = col_edges[k] as usize;
                buf[col_post[k] as usize] += weights[e];
            }
        }
    }

    /// Fold the global eligibility scale back into the stored traces (optionally pruning tiny traces).
    fn renorm_elig(&mut self) {
        if self.da_pending > 0 {
            // The fused flush renormalizes as a side effect and keeps the DA integral consistent.
            self.flush_da_window();
            return;
        }
        let s = self.elig_scale;
        let prune = self.elig_prune;
        if s == 1.0 && prune <= 0.0 {
            return;
        }
        let body = |el: &mut f32| {
            let v = *el * s;
            *el = if v.abs() < prune { 0.0 } else { v };
        };
        if self.num_synapses >= RAYON_EDGE_THRESHOLD {
            self.eligibility.par_iter_mut().for_each(body);
        } else {
            self.eligibility.iter_mut().for_each(body);
        }
        self.elig_scale = 1.0;
    }

    /// One fused, row-parallel CSR pass: integrated third-factor update + homeostatic scaling
    /// + eligibility renormalization. Equivalent to the former 3 full-edge passes when da_window == 1.
    fn flush_da_window(&mut self) {
        if self.da_pending == 0 {
            return;
        }
        let a_pos = self.da_acc_pos;
        let a_neg = self.da_acc_neg;
        self.da_pending = 0;
        self.da_acc_pos = 0.0;
        self.da_acc_neg = 0.0;

        let s = self.elig_scale;
        let prune = self.elig_prune;
        let w_max = self.w_max;
        let max_exc = self.max_incoming_exc;
        let max_inh = self.max_incoming_inhib;
        let row_ptr = &self.row_ptr;
        let row_edges = &self.row_edges;
        let is_plastic = &self.is_plastic;
        let edge_is_inhib = &self.edge_is_inhib;
        let ltd_scale = &self.ltd_scale;
        let lr_scale = &self.lr_scale;
        let min_floor = &self.min_weight_floor;
        let w_ptr = SyncPtr(self.weights.as_mut_ptr());
        let el_ptr = SyncPtr(self.eligibility.as_mut_ptr());

        let row_fn = |post: usize| {
            let wp = w_ptr.get();
            let ep = el_ptr.get();
            let st = row_ptr[post];
            let en = row_ptr[post + 1];
            let mut exc_sum = 0.0f32;
            let mut inh_sum = 0.0f32;
            // SAFETY: CSR rows partition the edge set, so every index `e` is written by exactly one row.
            unsafe {
                for &eu in &row_edges[st..en] {
                    let e = eu as usize;
                    let raw = *ep.add(e);
                    let actual = raw * s;
                    *ep.add(e) = if actual.abs() < prune { 0.0 } else { actual };
                    let mut w = *wp.add(e);
                    if is_plastic[e] != 0 && raw != 0.0 {
                        let ltd = ltd_scale[e];
                        let dw = if raw >= 0.0 {
                            lr_scale[e] * raw * (a_pos + ltd * a_neg)
                        } else {
                            lr_scale[e] * raw * (ltd * a_pos + a_neg)
                        };
                        w = if edge_is_inhib[e] != 0 {
                            (w - dw).clamp(-w_max, 0.0)
                        } else {
                            (w + dw).clamp(min_floor[e], w_max)
                        };
                        *wp.add(e) = w;
                    }
                    if edge_is_inhib[e] != 0 {
                        inh_sum += w.abs();
                    } else if w > 0.0 {
                        exc_sum += w;
                    }
                }
                let exc_sc = if exc_sum > max_exc { max_exc / exc_sum.max(1e-6) } else { 1.0 };
                let inh_sc = if inh_sum > max_inh { max_inh / inh_sum.max(1e-6) } else { 1.0 };
                for &eu in &row_edges[st..en] {
                    let e = eu as usize;
                    let w = *wp.add(e);
                    if edge_is_inhib[e] != 0 {
                        if inh_sc != 1.0 {
                            *wp.add(e) = -(w.abs() * inh_sc);
                        }
                    } else {
                        let fl = min_floor[e];
                        let scaled = if exc_sc != 1.0 { w.max(0.0) * exc_sc } else { w };
                        if exc_sc != 1.0 || scaled < fl {
                            *wp.add(e) = scaled.max(fl);
                        }
                    }
                }
            }
        };

        let n = self.num_neurons;
        if self.num_synapses >= RAYON_EDGE_THRESHOLD && n >= RAYON_NEURON_THRESHOLD {
            (0..n).into_par_iter().with_min_len(64).for_each(row_fn);
        } else {
            (0..n).for_each(row_fn);
        }
        self.elig_scale = 1.0;
    }

    /// Materialize every lazy accumulator so external readers/writers see exact state.
    fn sync_lazy(&mut self) {
        self.flush_da_window();
        self.renorm_elig();
    }

    fn gaba_compute_feedback(&mut self) -> f32 {
        let n_total = self.num_neurons;
        let g_start = self.gaba_start.min(n_total);
        let g_stop = self.gaba_stop.min(n_total).max(g_start);
        let gaba_count = g_stop - g_start;
        let non_gaba_count = (n_total - gaba_count).max(1) as f32;

        let mut total_spikes: u32 = 0;
        let mut gaba_spikes: u32 = 0;
        for (i, &sp) in self.spikes.iter().enumerate() {
            if sp != 0 {
                total_spikes += 1;
                if i >= g_start && i < g_stop {
                    gaba_spikes += 1;
                }
            }
        }
        let exc_spikes = (total_spikes - gaba_spikes) as f32;
        let inst_frac = exc_spikes / non_gaba_count;

        let sum_rate: f64 = self.rate_hz.iter().map(|&r| r as f64).sum();
        self.global_rate_hz = (sum_rate / (n_total.max(1) as f64)) as f32;

        self.gaba_pool_rate_hz = if gaba_count > 0 {
            let g_sum: f64 = self.rate_hz[g_start..g_stop].iter().map(|&r| r as f64).sum();
            (g_sum / (gaba_count as f64)) as f32
        } else {
            0.0
        };

        let excess_hz = (self.global_rate_hz - self.safe_rate_hz).max(0.0);
        let burst_hz = (self.global_rate_hz - self.burst_damp_hz).max(0.0);
        let burst_excess = (inst_frac - self.max_spike_fraction).max(0.0);

        let gaba_drive = excess_hz * self.drive_gain + burst_excess * 6.0;
        if gaba_drive > 0.0 {
            for ext in &mut self.i_ext_buf[g_start..g_stop] {
                *ext += gaba_drive;
            }
        }

        let target_shunt =
            (self.gaba_pool_rate_hz / 60.0) * self.shunt_gain + burst_hz * 0.12 + burst_excess * 14.0;
        let alpha = if target_shunt > self.gaba_shunt {
            self.alpha_attack
        } else {
            self.alpha_release
        };
        self.gaba_shunt = (self.gaba_shunt * alpha + target_shunt * (1.0 - alpha)).min(self.max_shunt);

        self.seizure_risk = (burst_hz / 80.0).max(burst_excess / 0.15).clamp(0.0, 1.0);
        self.gaba_shunt
    }

    fn lif_step(&mut self, gaba_shunt: f32, ach_gain: f32) {
        let dt = self.dt_ms;
        let shunt_div = 1.0 + gaba_shunt.max(0.0);
        let effective_alpha = self.alpha_m / shunt_div;
        let inst_scale = 1000.0 / dt;
        let rate_dt = dt / 1000.0;
        let one_minus_alpha_rate = 1.0 - self.alpha_rate;
        let n = self.num_neurons;
        let add_noise = self.has_noise;
        let parallel = n >= RAYON_NEURON_THRESHOLD;

        // 1. Membrane integration: embarrassingly parallel, one deterministic RNG stream per chunk.
        let step_seed = if add_noise { xorshift64_next(&mut self.rng_state) } else { 0 };
        {
            let alpha_syn = self.alpha_syn;
            let v_rest = self.v_rest;
            let v_reset = self.v_reset;
            let i_syn_in = &self.i_syn_in_buf;
            let i_ext = &self.i_ext_buf;
            let nstd = &self.noise_std_vec;
            let body = |ci: usize, v_c: &mut [f32], is_c: &mut [f32], rf_c: &mut [f32], ka_c: &mut [u8]| {
                let base = ci * LIF_CHUNK;
                let mut rng = if add_noise {
                    let mut s = step_seed ^ (ci as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    splitmix64_next(&mut s) | 1
                } else {
                    1
                };
                let len = v_c.len();
                let mut j = 0usize;
                while j < len {
                    let (n0, n1) = if add_noise { sample_normal_pair(&mut rng) } else { (0.0, 0.0) };
                    let end = (j + 2).min(len);
                    for jj in j..end {
                        let g = base + jj;
                        let raw_n = if jj == j { n0 } else { n1 };
                        let noise = raw_n * nstd[g];
                        let isyn = is_c[jj] * alpha_syn + i_syn_in[g];
                        is_c[jj] = isyn;
                        let total_current = (isyn * ach_gain) / shunt_div + i_ext[g] + noise;
                        let active = rf_c[jj] <= 0.0;
                        rf_c[jj] = (rf_c[jj] - dt).max(0.0);
                        ka_c[jj] = u8::from(active);
                        v_c[jj] = if active {
                            v_rest + (v_c[jj] - v_rest) * effective_alpha + total_current
                        } else {
                            v_reset
                        };
                    }
                    j += 2;
                }
            };
            if parallel {
                self.v
                    .par_chunks_mut(LIF_CHUNK)
                    .zip(self.i_syn.par_chunks_mut(LIF_CHUNK))
                    .zip(self.refrac_ms.par_chunks_mut(LIF_CHUNK))
                    .zip(self.kwta_active.par_chunks_mut(LIF_CHUNK))
                    .enumerate()
                    .for_each(|(ci, (((a, b), c), d))| body(ci, a, b, c, d));
            } else {
                self.v
                    .chunks_mut(LIF_CHUNK)
                    .zip(self.i_syn.chunks_mut(LIF_CHUNK))
                    .zip(self.refrac_ms.chunks_mut(LIF_CHUNK))
                    .zip(self.kwta_active.chunks_mut(LIF_CHUNK))
                    .enumerate()
                    .for_each(|(ci, (((a, b), c), d))| body(ci, a, b, c, d));
            }
        }

        // Optional soft k-Winner-Take-All (top-k% active over ~20ms sliding window)
        let m = self.kwta_indices.len();
        if m > 1 && self.kwta_inhib_gain > 0.0 {
            let alpha_kwta = (-dt / self.kwta_window_ms.max(1.0)).exp();
            let one_minus_kwta = 1.0 - alpha_kwta;
            for idx_m in 0..m {
                let j = self.kwta_indices[idx_m];
                let v_pos = self.v[j].max(0.0);
                let tr = self.kwta_trace[idx_m] * alpha_kwta + v_pos * one_minus_kwta;
                self.kwta_trace[idx_m] = tr;
                self.kwta_scores[idx_m] = self.v[j] + 0.5 * tr;
            }
            let gain = self.kwta_inhib_gain;
            if self.kwta_num_groups > 1 {
                let g = self.kwta_num_groups.min(m);
                let base = m / g;
                let rem = m % g;
                let mut start = 0usize;
                for gi in 0..g {
                    let len_g = base + usize::from(gi < rem);
                    let end = start + len_g;
                    if len_g > 1 {
                        let k = ((self.kwta_k_frac * (len_g as f32)).round() as usize).clamp(1, len_g);
                        let mut grp_scores = self.kwta_scores[start..end].to_vec();
                        let kth = k - 1;
                        grp_scores.select_nth_unstable_by(kth, |a, b| b.total_cmp(a));
                        let thresh_k = grp_scores[kth];
                        let mut r_sum = 0.0f32;
                        for idx_m in start..end {
                            r_sum += self.rate_hz[self.kwta_indices[idx_m]];
                        }
                        let stage_rate = r_sum / (len_g as f32);
                        let target_stage_hz = 25.0 * self.kwta_k_frac;
                        let pv_sub = 0.09 * (stage_rate - target_stage_hz).max(0.0);
                        for idx_m in start..end {
                            let j = self.kwta_indices[idx_m];
                            let mut vj = self.v[j] - pv_sub;
                            let sc = self.kwta_scores[idx_m];
                            if sc < thresh_k {
                                let deficit = (thresh_k - sc).max(0.0);
                                vj = (vj - gain * (5.0 + 3.0 * deficit)).max(-0.25);
                            }
                            self.v[j] = vj;
                        }
                    }
                    start = end;
                }
            } else {
                let k = ((self.kwta_k_frac * (m as f32)).round() as usize).clamp(1, m);
                let mut sorted_scores = self.kwta_scores.clone();
                let kth = k - 1;
                sorted_scores.select_nth_unstable_by(kth, |a, b| b.total_cmp(a));
                let thresh_k = sorted_scores[kth];
                for idx_m in 0..m {
                    let sc = self.kwta_scores[idx_m];
                    if sc < thresh_k {
                        let j = self.kwta_indices[idx_m];
                        let deficit = (thresh_k - sc).max(0.0);
                        self.v[j] -= gain * (0.35 + deficit);
                    }
                }
            }
        }

        // 3. Threshold crossing, rate filter & homeostatic threshold adaptation (parallel, elementwise).
        {
            let v_thresh_base = self.v_thresh_base;
            let v_reset = self.v_reset;
            let tau_ref = self.tau_ref_ms;
            let alpha_rate = self.alpha_rate;
            let target = self.target_rate_hz;
            let homeo_lr = self.homeo_lr;
            let th_min = self.theta_min;
            let th_max = self.theta_max;
            let ka = &self.kwta_active;
            let body = |ci: usize,
                        v_c: &mut [f32],
                        rf_c: &mut [f32],
                        sp_c: &mut [u8],
                        rt_c: &mut [f32],
                        th_c: &mut [f32]| {
                let base = ci * LIF_CHUNK;
                for jj in 0..v_c.len() {
                    let active = ka[base + jj] != 0;
                    let fired = active && (v_c[jj] >= v_thresh_base + th_c[jj]);
                    if fired {
                        v_c[jj] = v_reset;
                        rf_c[jj] = tau_ref;
                        sp_c[jj] = 1;
                    } else {
                        sp_c[jj] = 0;
                    }
                    let inst_hz = if fired { inst_scale } else { 0.0 };
                    let r = rt_c[jj] * alpha_rate + inst_hz * one_minus_alpha_rate;
                    rt_c[jj] = r;
                    th_c[jj] = (th_c[jj] + (r - target) * rate_dt * homeo_lr).clamp(th_min, th_max);
                }
            };
            if parallel {
                self.v
                    .par_chunks_mut(LIF_CHUNK)
                    .zip(self.refrac_ms.par_chunks_mut(LIF_CHUNK))
                    .zip(self.spikes.par_chunks_mut(LIF_CHUNK))
                    .zip(self.rate_hz.par_chunks_mut(LIF_CHUNK))
                    .zip(self.theta_adapt.par_chunks_mut(LIF_CHUNK))
                    .enumerate()
                    .for_each(|(ci, ((((a, b), c), d), e))| body(ci, a, b, c, d, e));
            } else {
                self.v
                    .chunks_mut(LIF_CHUNK)
                    .zip(self.refrac_ms.chunks_mut(LIF_CHUNK))
                    .zip(self.spikes.chunks_mut(LIF_CHUNK))
                    .zip(self.rate_hz.chunks_mut(LIF_CHUNK))
                    .zip(self.theta_adapt.chunks_mut(LIF_CHUNK))
                    .enumerate()
                    .for_each(|(ci, ((((a, b), c), d), e))| body(ci, a, b, c, d, e));
            }
        }

        if m > 1 {
            for idx_m in 0..m {
                let j = self.kwta_indices[idx_m];
                if self.spikes[j] != 0 {
                    self.kwta_trace[idx_m] = (self.kwta_trace[idx_m] + 0.35).min(4.0);
                }
            }
        }
    }

    fn apply_homeostatic_scaling(&mut self) {
        let n = self.num_neurons;
        let row_ptr = &self.row_ptr;
        let row_edges = &self.row_edges;
        let weights = &self.weights;
        let edge_is_inhib = &self.edge_is_inhib;
        let max_exc = self.max_incoming_exc;
        let max_inh = self.max_incoming_inhib;

        if n >= RAYON_NEURON_THRESHOLD {
            self.row_exc_scale
                .par_iter_mut()
                .zip(self.row_inh_scale.par_iter_mut())
                .enumerate()
                .for_each(|(post, (exc_sc, inh_sc))| {
                    let s = row_ptr[post];
                    let e = row_ptr[post + 1];
                    let mut exc_sum = 0.0f32;
                    let mut inh_sum = 0.0f32;
                    for &edge_u32 in &row_edges[s..e] {
                        let idx = edge_u32 as usize;
                        let w = weights[idx];
                        if edge_is_inhib[idx] != 0 {
                            inh_sum += w.abs();
                        } else if w > 0.0 {
                            exc_sum += w;
                        }
                    }
                    *exc_sc = if exc_sum > max_exc {
                        max_exc / exc_sum.max(1e-6)
                    } else {
                        1.0
                    };
                    *inh_sc = if inh_sum > max_inh {
                        max_inh / inh_sum.max(1e-6)
                    } else {
                        1.0
                    };
                });
        } else {
            for post in 0..n {
                let s = row_ptr[post];
                let e = row_ptr[post + 1];
                let mut exc_sum = 0.0f32;
                let mut inh_sum = 0.0f32;
                for &edge_u32 in &row_edges[s..e] {
                    let idx = edge_u32 as usize;
                    let w = weights[idx];
                    if edge_is_inhib[idx] != 0 {
                        inh_sum += w.abs();
                    } else if w > 0.0 {
                        exc_sum += w;
                    }
                }
                self.row_exc_scale[post] = if exc_sum > max_exc {
                    max_exc / exc_sum.max(1e-6)
                } else {
                    1.0
                };
                self.row_inh_scale[post] = if inh_sum > max_inh {
                    max_inh / inh_sum.max(1e-6)
                } else {
                    1.0
                };
            }
        }

        let exc_scales = &self.row_exc_scale;
        let inh_scales = &self.row_inh_scale;
        let post_idx = &self.post_idx;
        let min_floor = &self.min_weight_floor;
        if self.num_synapses >= RAYON_EDGE_THRESHOLD {
            self.weights
                .par_iter_mut()
                .zip(edge_is_inhib.par_iter())
                .zip(post_idx.par_iter().zip(min_floor.par_iter()))
                .for_each(|((w, &is_inh), (&post, &fl))| {
                    let p = post as usize;
                    if is_inh != 0 {
                        let sc = inh_scales[p];
                        if sc != 1.0 {
                            *w = -(w.abs() * sc);
                        }
                    } else {
                        let sc = exc_scales[p];
                        let scaled = if sc != 1.0 { w.max(0.0) * sc } else { *w };
                        if sc != 1.0 || scaled < fl {
                            *w = scaled.max(fl);
                        }
                    }
                });
        } else {
            for idx in 0..self.num_synapses {
                let p = post_idx[idx] as usize;
                if edge_is_inhib[idx] != 0 {
                    let sc = inh_scales[p];
                    if sc != 1.0 {
                        self.weights[idx] = -(self.weights[idx].abs() * sc);
                    }
                } else {
                    let sc = exc_scales[p];
                    let fl = min_floor[idx];
                    let scaled = if sc != 1.0 {
                        self.weights[idx].max(0.0) * sc
                    } else {
                        self.weights[idx]
                    };
                    if sc != 1.0 || scaled < fl {
                        self.weights[idx] = scaled.max(fl);
                    }
                }
            }
        }
    }

    fn rstdp_step(&mut self) {
        self.step_counter += 1;
        for (pend, &sp) in self.pending_spikes.iter_mut().zip(self.spikes.iter()) {
            *pend |= sp;
        }

        let da_signal = self.dopamine - self.da_baseline;
        let k = self.amortize_steps.max(1);

        if k > 1 && (self.step_counter % (k as u64) != 0) && da_signal.abs() <= 1e-4 {
            if self.da_pending > 0 {
                self.flush_da_window();
            }
            self.dopamine = self.da_baseline + (self.dopamine - self.da_baseline) * self.alpha_da;
            self.acetylcholine =
                self.ach_baseline + (self.acetylcholine - self.ach_baseline) * self.alpha_ach;
            return;
        }

        let k_i32 = k as i32;
        let decay_pre = self.alpha_plus.powi(k_i32);
        let decay_post = self.alpha_minus.powi(k_i32);
        let decay_elig = self.alpha_elig.powi(k_i32);

        for x in &mut self.x_pre {
            *x *= decay_pre;
        }
        for x in &mut self.x_post {
            *x *= decay_post;
        }
        // Lazy eligibility decay: O(1) global scale instead of an O(E) sweep every tick.
        self.elig_scale *= decay_elig;
        if self.elig_scale < ELIG_RENORM_MIN {
            self.renorm_elig();
        }

        let any_active = self.pending_spikes.iter().any(|&b| b != 0);
        if any_active {
            self.touched_epoch = self.touched_epoch.wrapping_add(1);
            if self.touched_epoch == 0 {
                self.touched_marks.fill(0);
                self.touched_epoch = 1;
            }
            let epoch = self.touched_epoch;
            self.touched_edges.clear();
            let s = self.elig_scale;
            let inv_s = 1.0 / s;

            // 1. post_fired (potentiation): iterate edges whose post neuron spiked
            let a_plus_raw = self.a_plus * inv_s;
            for (post, &pend) in self.pending_spikes.iter().enumerate() {
                if pend == 0 {
                    continue;
                }
                let start = self.row_ptr[post];
                let end = self.row_ptr[post + 1];
                for &edge_u32 in &self.row_edges[start..end] {
                    let e = edge_u32 as usize;
                    if self.is_plastic[e] != 0 {
                        let pre = self.pre_idx[e] as usize;
                        self.eligibility[e] += a_plus_raw * self.x_pre[pre];
                        if self.touched_marks[e] != epoch {
                            self.touched_marks[e] = epoch;
                            self.touched_edges.push(edge_u32);
                        }
                    }
                }
            }

            // 2. pre_fired (depression): iterate edges whose pre neuron spiked
            let a_minus_raw = self.a_minus * inv_s;
            for (pre, &pend) in self.pending_spikes.iter().enumerate() {
                if pend == 0 {
                    continue;
                }
                let start = self.col_ptr[pre];
                let end = self.col_ptr[pre + 1];
                for k_slot in start..end {
                    let e = self.col_edges[k_slot] as usize;
                    if self.is_plastic[e] != 0 {
                        let post = self.col_post[k_slot] as usize;
                        self.eligibility[e] -= a_minus_raw * self.x_post[post];
                        if self.touched_marks[e] != epoch {
                            self.touched_marks[e] = epoch;
                            self.touched_edges.push(e as u32);
                        }
                    }
                }
            }

            // Clamp modified eligibility entries to [-1.0, 1.0] in true (scaled) units
            for &edge_u32 in &self.touched_edges {
                let e = edge_u32 as usize;
                self.eligibility[e] = (self.eligibility[e] * s).clamp(-1.0, 1.0) * inv_s;
            }

            // Update x_pre & x_post after STDP delta
            for (i, &pend) in self.pending_spikes.iter().enumerate() {
                if pend != 0 {
                    self.x_pre[i] += 1.0;
                    self.x_post[i] += 1.0;
                }
            }
            self.pending_spikes.fill(0);
        }

        // 3. Third-factor dopamine modulation: integrated lazily, applied in one fused CSR pass
        if da_signal.abs() > 1e-4 {
            let ms = self.learning_rate * da_signal * self.acetylcholine * self.elig_scale;
            if ms >= 0.0 {
                self.da_acc_pos += ms;
            } else {
                self.da_acc_neg += ms;
            }
            self.da_pending += 1;
            if self.da_pending >= self.da_window.max(1) {
                self.flush_da_window();
            }
        } else if self.da_pending > 0 {
            self.flush_da_window();
        }

        // 4. Decay neuromodulators toward baseline
        self.dopamine = self.da_baseline + (self.dopamine - self.da_baseline) * self.alpha_da;
        self.acetylcholine =
            self.ach_baseline + (self.acetylcholine - self.ach_baseline) * self.alpha_ach;
    }
}

#[pymethods]
impl RustSNNEngine {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_neurons: usize,
        pre_idx: PyReadonlyArray1<i64>,
        post_idx: PyReadonlyArray1<i64>,
        weights: PyReadonlyArray1<f32>,
        is_plastic: PyReadonlyArray1<bool>,
        is_inhibitory: PyReadonlyArray1<bool>,
        v: PyReadonlyArray1<f32>,
        i_syn: PyReadonlyArray1<f32>,
        refrac_ms: PyReadonlyArray1<f32>,
        theta_adapt: PyReadonlyArray1<f32>,
        rate_hz: PyReadonlyArray1<f32>,
        spikes: PyReadonlyArray1<bool>,
        dt_ms: f32,
        tau_m_ms: f32,
        tau_syn_ms: f32,
        tau_ref_ms: f32,
        v_rest: f32,
        v_reset: f32,
        v_thresh_base: f32,
        tau_rate_ms: f32,
        target_rate_hz: f32,
        homeo_lr: f32,
        theta_min: f32,
        theta_max: f32,
        noise_std: f32,
        gaba_start: usize,
        gaba_stop: usize,
        safe_rate_hz: f32,
        burst_damp_hz: f32,
        max_spike_fraction: f32,
        drive_gain: f32,
        shunt_gain: f32,
        tau_attack_ms: f32,
        tau_release_ms: f32,
        max_shunt: f32,
        gaba_shunt: f32,
        global_rate_hz: f32,
        seizure_risk: f32,
        gaba_pool_rate_hz: f32,
        x_pre: PyReadonlyArray1<f32>,
        x_post: PyReadonlyArray1<f32>,
        eligibility: PyReadonlyArray1<f32>,
        pending_spikes: PyReadonlyArray1<bool>,
        tau_plus_ms: f32,
        tau_minus_ms: f32,
        tau_elig_ms: f32,
        a_plus: f32,
        a_minus: f32,
        learning_rate: f32,
        w_max: f32,
        max_incoming_exc: f32,
        max_incoming_inhib: f32,
        da_baseline: f32,
        tau_da_ms: f32,
        ach_baseline: f32,
        tau_ach_ms: f32,
        ach_max: f32,
        amortize_steps: usize,
        dopamine: f32,
        acetylcholine: f32,
        step_counter: u64,
        seed: u64,
    ) -> PyResult<Self> {
        let pre_slice = pre_idx.as_slice()?;
        let post_slice = post_idx.as_slice()?;
        let w_slice = weights.as_slice()?;
        let plastic_slice = is_plastic.as_slice()?;
        let inhib_slice = is_inhibitory.as_slice()?;
        let elig_slice = eligibility.as_slice()?;

        let num_edges = w_slice.len();
        if pre_slice.len() != num_edges
            || post_slice.len() != num_edges
            || plastic_slice.len() != num_edges
            || elig_slice.len() != num_edges
        {
            return Err(PyValueError::new_err("Edge tensor lengths do not match weights length"));
        }

        let v_s = v.as_slice()?;
        let isyn_s = i_syn.as_slice()?;
        let ref_s = refrac_ms.as_slice()?;
        let th_s = theta_adapt.as_slice()?;
        let rate_s = rate_hz.as_slice()?;
        let sp_s = spikes.as_slice()?;
        let xp_s = x_pre.as_slice()?;
        let xq_s = x_post.as_slice()?;
        let pend_s = pending_spikes.as_slice()?;

        if inhib_slice.len() != num_neurons
            || v_s.len() != num_neurons
            || isyn_s.len() != num_neurons
            || ref_s.len() != num_neurons
            || th_s.len() != num_neurons
            || rate_s.len() != num_neurons
            || sp_s.len() != num_neurons
            || xp_s.len() != num_neurons
            || xq_s.len() != num_neurons
            || pend_s.len() != num_neurons
        {
            return Err(PyValueError::new_err("Neuron state tensor lengths do not match num_neurons"));
        }

        let mut pre_u32 = Vec::with_capacity(num_edges);
        let mut post_u32 = Vec::with_capacity(num_edges);
        let mut edge_is_inhib = Vec::with_capacity(num_edges);
        for (&p, &q) in pre_slice.iter().zip(post_slice.iter()) {
            let pu = p as usize;
            let qu = q as usize;
            if pu >= num_neurons || qu >= num_neurons {
                return Err(PyValueError::new_err("Synapse index out of bounds"));
            }
            pre_u32.push(pu as u32);
            post_u32.push(qu as u32);
            edge_is_inhib.push(u8::from(inhib_slice[pu]));
        }

        let (col_ptr, col_edges, row_ptr, row_edges) =
            Self::build_csc_csr(num_neurons, &pre_u32, &post_u32);
        let col_post: Vec<u32> = col_edges.iter().map(|&e| post_u32[e as usize]).collect();

        let mut rng_seed = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        for _ in 0..4 {
            rng_seed = splitmix64_next(&mut rng_seed);
        }
        if rng_seed == 0 {
            rng_seed = 0x9E37_79B9_7F4A_7C15;
        }

        Ok(Self {
            num_neurons,
            num_synapses: num_edges,
            pre_idx: pre_u32,
            post_idx: post_u32,
            weights: w_slice.to_vec(),
            is_plastic: plastic_slice.iter().map(|&b| u8::from(b)).collect(),
            edge_is_inhib,
            col_ptr,
            col_edges,
            col_post,
            row_ptr,
            row_edges,
            v: v_s.to_vec(),
            i_syn: isyn_s.to_vec(),
            refrac_ms: ref_s.to_vec(),
            theta_adapt: th_s.to_vec(),
            rate_hz: rate_s.to_vec(),
            spikes: sp_s.iter().map(|&b| u8::from(b)).collect(),
            dt_ms,
            tau_ref_ms,
            v_rest,
            v_reset,
            v_thresh_base,
            target_rate_hz,
            homeo_lr,
            theta_min,
            theta_max,
            noise_std,
            noise_std_vec: vec![noise_std.max(0.0); num_neurons],
            has_noise: noise_std > 0.0,
            alpha_m: (-dt_ms / tau_m_ms).exp(),
            alpha_syn: (-dt_ms / tau_syn_ms).exp(),
            alpha_rate: (-dt_ms / tau_rate_ms).exp(),
            gaba_start,
            gaba_stop,
            safe_rate_hz,
            burst_damp_hz,
            max_spike_fraction,
            drive_gain,
            shunt_gain,
            alpha_attack: (-dt_ms / tau_attack_ms).exp(),
            alpha_release: (-dt_ms / tau_release_ms).exp(),
            max_shunt,
            gaba_shunt,
            global_rate_hz,
            seizure_risk,
            gaba_pool_rate_hz,
            x_pre: xp_s.to_vec(),
            x_post: xq_s.to_vec(),
            eligibility: elig_slice.to_vec(),
            pending_spikes: pend_s.iter().map(|&b| u8::from(b)).collect(),
            ltd_scale: vec![1.0; num_edges],
            lr_scale: vec![1.0; num_edges],
            min_weight_floor: vec![0.0; num_edges],
            a_plus,
            a_minus,
            learning_rate,
            w_max,
            max_incoming_exc,
            max_incoming_inhib,
            da_baseline,
            ach_baseline,
            ach_max,
            alpha_plus: (-dt_ms / tau_plus_ms).exp(),
            alpha_minus: (-dt_ms / tau_minus_ms).exp(),
            alpha_elig: (-dt_ms / tau_elig_ms).exp(),
            alpha_da: (-dt_ms / tau_da_ms).exp(),
            alpha_ach: (-dt_ms / tau_ach_ms).exp(),
            amortize_steps: amortize_steps.max(1),
            dopamine,
            acetylcholine,
            step_counter,
            i_syn_in_buf: vec![0.0; num_neurons],
            i_ext_buf: vec![0.0; num_neurons],
            touched_edges: Vec::with_capacity(4096),
            touched_marks: vec![0; num_edges],
            touched_epoch: 0,
            row_exc_scale: vec![1.0; num_neurons],
            row_inh_scale: vec![1.0; num_neurons],
            rng_state: rng_seed,
            kwta_indices: Vec::new(),
            kwta_trace: Vec::new(),
            kwta_scores: Vec::new(),
            kwta_k_frac: 0.20,
            kwta_window_ms: 20.0,
            kwta_inhib_gain: 0.85,
            kwta_num_groups: 1,
            kwta_active: vec![0u8; num_neurons],
            elig_scale: 1.0,
            da_window: 1,
            da_pending: 0,
            da_acc_pos: 0.0,
            da_acc_neg: 0.0,
            elig_prune: 0.0,
        })
    }

    fn step_substeps<'py>(
        &mut self,
        py: Python<'py>,
        num_substeps: usize,
        i_ext: PyReadonlyArray1<'py, f32>,
        apply_plasticity: bool,
    ) -> PyResult<(
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        f32,
        f32,
        f32,
    )> {
        let i_ext_slice = i_ext.as_slice()?;
        if i_ext_slice.len() != self.num_neurons {
            return Err(PyValueError::new_err("i_ext length does not match num_neurons"));
        }
        self.i_ext_buf.copy_from_slice(i_ext_slice);

        let mut spike_counts = vec![0.0f32; self.num_neurons];
        py.allow_threads(|| {
            for _ in 0..num_substeps {
                self.propagate_spikes();
                let shunt = self.gaba_compute_feedback();
                let ach = if apply_plasticity {
                    self.acetylcholine
                } else {
                    1.0
                };
                self.lif_step(shunt, ach);
                if apply_plasticity {
                    self.rstdp_step();
                }
                for (cnt, &sp) in spike_counts.iter_mut().zip(self.spikes.iter()) {
                    if sp != 0 {
                        *cnt += 1.0;
                    }
                }
            }
        });

        let counts_arr = PyArray1::from_vec_bound(py, spike_counts);
        let last_sp_bool: Vec<bool> = self.spikes.iter().map(|&b| b != 0).collect();
        let last_arr = PyArray1::from_vec_bound(py, last_sp_bool);
        let sim_delta_ms = (num_substeps as f32) * self.dt_ms;
        Ok((
            counts_arr,
            last_arr,
            self.gaba_shunt,
            self.seizure_risk,
            sim_delta_ms,
        ))
    }

    fn inject_reward(&mut self, delta: f32) {
        self.dopamine = (self.dopamine + delta).clamp(-1.5, 2.5);
    }

    fn boost_acetylcholine(&mut self, sensory_salience: f32) {
        let target = (self.ach_baseline + sensory_salience).min(self.ach_max);
        if target > self.acetylcholine {
            self.acetylcholine = 0.85 * self.acetylcholine + 0.15 * target;
        }
    }

    fn set_noise_std(&mut self, noise_std: f32) {
        self.noise_std = noise_std.max(0.0);
        self.noise_std_vec.fill(self.noise_std);
        self.has_noise = self.noise_std > 0.0;
    }

    fn set_region_noise_std(
        &mut self,
        indices: PyReadonlyArray1<i64>,
        noise_std: f32,
    ) -> PyResult<()> {
        let s = indices.as_slice()?;
        let val = noise_std.max(0.0);
        for &v in s {
            if v >= 0 && (v as usize) < self.num_neurons {
                self.noise_std_vec[v as usize] = val;
            }
        }
        self.has_noise = self.noise_std_vec.iter().any(|&x| x > 0.0);
        Ok(())
    }

    fn relax_region_adaptation(&mut self, start: usize, stop: usize, scale: f32, max_theta: f32) {
        let s = start.min(self.num_neurons);
        let e = stop.min(self.num_neurons).max(s);
        for th in &mut self.theta_adapt[s..e] {
            *th = (*th * scale).clamp(self.theta_min, max_theta);
        }
    }

    #[pyo3(signature = (indices, k_frac=0.20, window_ms=20.0, inhib_gain=0.85, num_groups=1))]
    fn configure_region_kwta(
        &mut self,
        indices: PyReadonlyArray1<i64>,
        k_frac: f32,
        window_ms: f32,
        inhib_gain: f32,
        num_groups: usize,
    ) -> PyResult<()> {
        let s = indices.as_slice()?;
        let mut clean: Vec<usize> = s
            .iter()
            .filter_map(|&v| {
                if v >= 0 && (v as usize) < self.num_neurons {
                    Some(v as usize)
                } else {
                    None
                }
            })
            .collect();
        clean.sort_unstable();
        clean.dedup();
        let m = clean.len();
        self.kwta_indices = clean;
        self.kwta_trace = vec![0.0; m];
        self.kwta_scores = vec![0.0; m];
        self.kwta_k_frac = k_frac.clamp(0.02, 1.0);
        self.kwta_window_ms = window_ms.max(1.0);
        self.kwta_inhib_gain = inhib_gain.max(0.0);
        self.kwta_num_groups = num_groups.max(1);
        Ok(())
    }

    fn set_amortize_steps(&mut self, amortize_steps: usize) {
        self.sync_lazy();
        self.amortize_steps = amortize_steps.max(1);
    }

    /// Event-driven lazy plasticity knobs (defaults reproduce the exact per-tick reference semantics):
    /// - `da_window`: ticks of DA modulation integrated before one fused CSR weight/homeostasis pass.
    /// - `elig_prune`: traces with |e| below this are zeroed on renormalization (0.0 = exact).
    #[pyo3(signature = (da_window=1, elig_prune=0.0))]
    fn set_lazy_plasticity(&mut self, da_window: usize, elig_prune: f32) {
        self.sync_lazy();
        self.da_window = da_window.max(1);
        self.elig_prune = elig_prune.max(0.0);
    }

    fn get_lazy_plasticity(&self) -> (usize, f32, usize, f32) {
        (self.da_window, self.elig_prune, self.da_pending, self.elig_scale)
    }

    /// Flush pending DA integral + fold eligibility scale (call before reading weights/traces externally).
    fn sync_lazy_state(&mut self) {
        self.sync_lazy();
    }

    fn set_learning_rate(&mut self, learning_rate: f32) {
        self.sync_lazy();
        self.learning_rate = learning_rate;
    }

    fn set_ltd_scale(&mut self, ltd_scale: PyReadonlyArray1<f32>) -> PyResult<()> {
        self.sync_lazy();
        let s = ltd_scale.as_slice()?;
        if s.len() != self.num_synapses {
            return Err(PyValueError::new_err("ltd_scale length does not match num_synapses"));
        }
        self.ltd_scale.copy_from_slice(s);
        Ok(())
    }

    fn set_lr_scale(&mut self, lr_scale: PyReadonlyArray1<f32>) -> PyResult<()> {
        self.sync_lazy();
        let s = lr_scale.as_slice()?;
        if s.len() != self.num_synapses {
            return Err(PyValueError::new_err("lr_scale length does not match num_synapses"));
        }
        self.lr_scale.copy_from_slice(s);
        Ok(())
    }

    fn decay_young_lr_scale(&mut self, step_delta: f32) -> f32 {
        self.sync_lazy();
        let mut max_scale = 1.0f32;
        for s in &mut self.lr_scale {
            if step_delta > 0.0 && *s > 1.0 {
                *s = (*s - step_delta).max(1.0);
            }
            if *s > max_scale {
                max_scale = *s;
            }
        }
        max_scale
    }

    fn set_min_weight_floor(&mut self, floor: PyReadonlyArray1<f32>) -> PyResult<()> {
        self.sync_lazy();
        let s = floor.as_slice()?;
        if s.len() != self.num_synapses {
            return Err(PyValueError::new_err("min_weight_floor length does not match num_synapses"));
        }
        self.min_weight_floor.copy_from_slice(s);
        for e in 0..self.num_synapses {
            if self.edge_is_inhib[e] == 0 {
                let fl = self.min_weight_floor[e];
                if fl > 0.0 && self.weights[e] < fl {
                    self.weights[e] = fl;
                }
            }
        }
        Ok(())
    }

    fn apply_tract_motor_reward(
        &mut self,
        tract_mask: PyReadonlyArray1<bool>,
        pre_activity: PyReadonlyArray1<f32>,
        da_motor: f32,
        effective_steps: f32,
    ) -> PyResult<usize> {
        self.sync_lazy();
        let tract_s = tract_mask.as_slice()?;
        let pre_s = pre_activity.as_slice()?;
        if tract_s.len() != self.num_synapses {
            return Err(PyValueError::new_err("tract_mask length does not match num_synapses"));
        }
        if pre_s.len() != self.num_neurons {
            return Err(PyValueError::new_err("pre_activity length does not match num_neurons"));
        }
        if da_motor <= 0.0 {
            return Ok(0);
        }
        let mut updated = 0usize;
        for e in 0..self.num_synapses {
            if tract_s[e] && self.is_plastic[e] != 0 && self.edge_is_inhib[e] == 0 {
                let pre = self.pre_idx[e] as usize;
                let pre_act = pre_s[pre].clamp(0.0, 1.0);
                let eff_elig = self.eligibility[e].max(0.0).max(pre_act);
                if eff_elig > 1e-5 {
                    let dw = self.learning_rate
                        * self.lr_scale[e]
                        * da_motor
                        * self.acetylcholine
                        * eff_elig
                        * effective_steps;
                    self.weights[e] = (self.weights[e] + dw).clamp(self.min_weight_floor[e], self.w_max);
                    updated += 1;
                }
            }
        }
        if updated > 0 {
            self.apply_homeostatic_scaling();
        }
        Ok(updated)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_motor_pool_vector_reward(
        &mut self,
        tract_mask: PyReadonlyArray1<bool>,
        pool_rewards: PyReadonlyArray1<f32>,
        pre_activity: PyReadonlyArray1<f32>,
        motor_start: usize,
        motor_stop: usize,
        effective_steps: f32,
        fric_locus_reward: f32,
    ) -> PyResult<usize> {
        self.sync_lazy();
        let tract_s = tract_mask.as_slice()?;
        let pr_s = pool_rewards.as_slice()?;
        let pre_s = pre_activity.as_slice()?;
        if tract_s.len() != self.num_synapses {
            return Err(PyValueError::new_err("tract_mask length does not match num_synapses"));
        }
        if pr_s.len() != 6 {
            return Err(PyValueError::new_err("pool_rewards length must be 6"));
        }
        if pre_s.len() != self.num_neurons {
            return Err(PyValueError::new_err("pre_activity length does not match num_neurons"));
        }
        if motor_stop <= motor_start {
            return Ok(0);
        }

        let num_motor = (motor_stop - motor_start).max(1);
        let pool_size = (num_motor / 6).max(1);
        let mut updated = 0usize;

        for e in 0..self.num_synapses {
            if !tract_s[e] || self.is_plastic[e] == 0 {
                continue;
            }
            let post = self.post_idx[e] as usize;
            if post < motor_start || post >= motor_stop {
                continue;
            }
            let pre = self.pre_idx[e] as usize;
            let pre_act = pre_s[pre].clamp(0.0, 1.0);
            if pre_act <= 1e-4 {
                continue;
            }

            let rel = post - motor_start;
            let p = (rel / pool_size).min(5);
            let p_start = p * pool_size;
            let p_end = if p == 5 {
                num_motor
            } else {
                ((p + 1) * pool_size).min(num_motor)
            };
            let p_mid = (p_start + p_end) / 2;

            let mut da_e = pr_s[p];
            if p == 1 {
                if rel < p_mid {
                    da_e = -da_e;
                }
            } else if p == 2 || p == 3 || p == 4 {
                if rel >= p_mid {
                    da_e = -da_e;
                }
            } else if p == 5 && fric_locus_reward.abs() > 1e-6 {
                da_e += if rel >= p_mid {
                    fric_locus_reward
                } else {
                    -fric_locus_reward
                };
            }

            if da_e.abs() <= 1e-5 {
                continue;
            }

            let mut dw = self.learning_rate
                * self.lr_scale[e]
                * da_e
                * self.acetylcholine
                * pre_act
                * effective_steps;
            let is_inh = self.edge_is_inhib[e] != 0;
            if (!is_inh && dw < 0.0) || (is_inh && dw > 0.0) {
                dw *= self.ltd_scale[e];
            }

            let w_new = self.weights[e] + dw;
            if is_inh {
                self.weights[e] = w_new.clamp(-self.w_max, 0.0);
            } else {
                self.weights[e] = w_new.clamp(self.min_weight_floor[e], self.w_max);
            }
            updated += 1;
        }

        if updated > 0 {
            self.apply_homeostatic_scaling();
        }
        Ok(updated)
    }

    fn apply_eprop_motor_delta<'py>(
        &mut self,
        tract_mask: PyReadonlyArray1<'py, bool>,
        target_rates_12: PyReadonlyArray1<'py, f32>,
        actual_rates_12: PyReadonlyArray1<'py, f32>,
        pre_elig: PyReadonlyArray1<'py, f32>,
        motor_start: usize,
        motor_stop: usize,
        eta: f32,
    ) -> PyResult<usize> {
        self.sync_lazy();
        let tract_s = tract_mask.as_slice()?;
        let tgt_s = target_rates_12.as_slice()?;
        let act_s = actual_rates_12.as_slice()?;
        let pre_s = pre_elig.as_slice()?;
        if tract_s.len() != self.num_synapses {
            return Err(PyValueError::new_err(format!(
                "tract_mask length mismatch: got {}, expected {}",
                tract_s.len(),
                self.num_synapses
            )));
        }
        if tgt_s.len() != 12 || act_s.len() != 12 {
            return Err(PyValueError::new_err(format!(
                "expected 12 target/actual subpool rates, got {} and {}",
                tgt_s.len(),
                act_s.len()
            )));
        }
        if pre_s.len() != self.num_neurons {
            return Err(PyValueError::new_err(format!(
                "pre_elig length mismatch: got {}, expected {}",
                pre_s.len(),
                self.num_neurons
            )));
        }
        if eta.abs() <= 1e-12 || motor_stop <= motor_start {
            return Ok(0);
        }

        let mut err_12 = [0.0f32; 12];
        for i in 0..12 {
            err_12[i] = tgt_s[i] - act_s[i];
        }

        let num_motor = (motor_stop - motor_start).max(1);
        let pool_size = (num_motor / 6).max(1);
        let mut updated = 0usize;

        for e in 0..self.num_synapses {
            if !tract_s[e] || self.is_plastic[e] == 0 {
                continue;
            }
            let post = self.post_idx[e] as usize;
            if post < motor_start || post >= motor_stop {
                continue;
            }
            let pre = self.pre_idx[e] as usize;
            let pre_e = pre_s[pre];
            if pre_e <= 1e-6 {
                continue;
            }

            let rel = post - motor_start;
            let p = (rel / pool_size).min(5);
            let p_start = p * pool_size;
            let p_end = if p == 5 {
                num_motor
            } else {
                ((p + 1) * pool_size).min(num_motor)
            };
            let p_mid = (p_start + p_end) / 2;
            let sub_idx = p * 2 + if rel >= p_mid { 1 } else { 0 };
            let err_e = err_12[sub_idx];
            if err_e.abs() <= 1e-6 {
                continue;
            }

            let dw = eta * err_e * pre_e;
            let w_new = self.weights[e] + dw;
            if self.edge_is_inhib[e] != 0 {
                self.weights[e] = w_new.clamp(-self.w_max, 0.0);
            } else {
                self.weights[e] = w_new.clamp(0.0, self.w_max);
            }
            updated += 1;
        }
        Ok(updated)
    }

    fn isolate_motor_inputs<'py>(
        &mut self,
        motor_start: usize,
        motor_stop: usize,
        allowed_pre_mask: PyReadonlyArray1<'py, bool>,
    ) -> PyResult<usize> {
        self.sync_lazy();
        let allowed = allowed_pre_mask.as_slice()?;
        if allowed.len() != self.num_neurons {
            return Err(PyValueError::new_err(format!(
                "allowed_pre_mask length mismatch: got {}, expected {}",
                allowed.len(),
                self.num_neurons
            )));
        }
        let mut blocked = 0usize;
        for e in 0..self.num_synapses {
            let post = self.post_idx[e] as usize;
            if post >= motor_start && post < motor_stop {
                let pre = self.pre_idx[e] as usize;
                if !allowed[pre] {
                    if self.weights[e] != 0.0 || self.is_plastic[e] != 0 {
                        blocked += 1;
                    }
                    self.weights[e] = 0.0;
                    self.is_plastic[e] = 0;
                }
            }
        }
        Ok(blocked)
    }

    fn apply_eprop_pool_delta<'py>(
        &mut self,
        tract_mask: PyReadonlyArray1<'py, bool>,
        post_pool_ids: PyReadonlyArray1<'py, i32>,
        target_rates: PyReadonlyArray1<'py, f32>,
        actual_rates: PyReadonlyArray1<'py, f32>,
        pre_elig: PyReadonlyArray1<'py, f32>,
        eta: f32,
    ) -> PyResult<usize> {
        self.sync_lazy();
        let tract_s = tract_mask.as_slice()?;
        let pid_s = post_pool_ids.as_slice()?;
        let tgt_s = target_rates.as_slice()?;
        let act_s = actual_rates.as_slice()?;
        let pre_s = pre_elig.as_slice()?;
        if tract_s.len() != self.num_synapses {
            return Err(PyValueError::new_err("tract_mask length mismatch"));
        }
        if pid_s.len() != self.num_neurons || pre_s.len() != self.num_neurons {
            return Err(PyValueError::new_err("neuron array length mismatch"));
        }
        if tgt_s.len() != act_s.len() || tgt_s.is_empty() {
            return Err(PyValueError::new_err("target_rates and actual_rates length mismatch"));
        }
        if eta.abs() <= 1e-12 {
            return Ok(0);
        }
        let n_pools = tgt_s.len();
        let mut updated = 0usize;
        for e in 0..self.num_synapses {
            if !tract_s[e] || self.is_plastic[e] == 0 {
                continue;
            }
            let post = self.post_idx[e] as usize;
            let pid = pid_s[post];
            if pid < 0 || (pid as usize) >= n_pools {
                continue;
            }
            let pre = self.pre_idx[e] as usize;
            let pre_e = pre_s[pre];
            if pre_e <= 1e-6 {
                continue;
            }
            let p = pid as usize;
            let err_p = tgt_s[p] - act_s[p];
            if err_p.abs() <= 1e-6 {
                continue;
            }
            let w_new = self.weights[e] + eta * err_p * pre_e;
            if self.edge_is_inhib[e] != 0 {
                self.weights[e] = w_new.clamp(-self.w_max, 0.0);
            } else {
                self.weights[e] = w_new.clamp(0.0, self.w_max);
            }
            updated += 1;
        }
        Ok(updated)
    }

    fn apply_audiovisual_hebbian(
        &mut self,
        edge_mask: PyReadonlyArray1<bool>,
        pre_act: PyReadonlyArray1<f32>,
        post_act: PyReadonlyArray1<f32>,
        da_mod: f32,
        eta: f32,
    ) -> PyResult<(usize, f32)> {
        self.sync_lazy();
        let mask_s = edge_mask.as_slice()?;
        let pre_s = pre_act.as_slice()?;
        let post_s = post_act.as_slice()?;
        if mask_s.len() != self.num_synapses {
            return Err(PyValueError::new_err("edge_mask length mismatch"));
        }
        if pre_s.len() != self.num_neurons || post_s.len() != self.num_neurons {
            return Err(PyValueError::new_err("pre_act / post_act length mismatch"));
        }
        if eta.abs() <= 1e-12 || da_mod.abs() <= 1e-9 {
            return Ok((0, 0.0));
        }
        let mut updated: usize = 0;
        let mut sum_abs_dw: f64 = 0.0;
        for e in 0..self.num_synapses {
            if !mask_s[e] || self.is_plastic[e] == 0 {
                continue;
            }
            let pre = self.pre_idx[e] as usize;
            let post = self.post_idx[e] as usize;
            let pa = pre_s[pre];
            let qa = post_s[post];
            if pa <= 1e-6 || qa <= 1e-6 {
                continue;
            }
            let raw_dw = eta * da_mod * pa * qa;
            let w_old = self.weights[e];
            let w_new = if self.edge_is_inhib[e] != 0 {
                (w_old - raw_dw).clamp(-self.w_max, 0.0)
            } else {
                (w_old + raw_dw).clamp(0.0, self.w_max)
            };
            let abs_diff = (w_new - w_old).abs();
            self.weights[e] = w_new;
            sum_abs_dw += abs_diff as f64;
            updated += 1;
        }
        let mean_dw = if updated > 0 {
            (sum_abs_dw / (updated as f64)) as f32
        } else {
            0.0
        };
        Ok((updated, mean_dw))
    }

    fn get_capacity_info(&self) -> (usize, usize) {
        (self.num_neurons, self.num_synapses)
    }

    fn protect_active_synapses_ltd(&mut self, elig_thresh: f32, scale: f32) -> usize {
        self.sync_lazy();
        let mut count = 0usize;
        for e in 0..self.num_synapses {
            if self.is_plastic[e] != 0 && self.eligibility[e].abs() > elig_thresh {
                if scale < self.ltd_scale[e] {
                    self.ltd_scale[e] = scale;
                }
                count += 1;
            }
        }
        count
    }

    fn rstdp_step_now(&mut self) {
        self.rstdp_step();
    }

    fn get_rate_hz<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice_bound(py, &self.rate_hz)
    }

    fn get_weights<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.sync_lazy();
        PyArray1::from_slice_bound(py, &self.weights)
    }

    fn get_dopamine(&self) -> f32 {
        self.dopamine
    }

    fn get_acetylcholine(&self) -> f32 {
        self.acetylcholine
    }

    #[pyo3(signature = (v, i_syn, refrac_ms, spikes, gaba_shunt, seizure_risk, rate_hz=None, theta_adapt=None, reset_kwta=true))]
    fn set_transient_state(
        &mut self,
        v: PyReadonlyArray1<f32>,
        i_syn: PyReadonlyArray1<f32>,
        refrac_ms: PyReadonlyArray1<f32>,
        spikes: PyReadonlyArray1<bool>,
        gaba_shunt: f32,
        seizure_risk: f32,
        rate_hz: Option<PyReadonlyArray1<f32>>,
        theta_adapt: Option<PyReadonlyArray1<f32>>,
        reset_kwta: bool,
    ) -> PyResult<()> {
        let v_s = v.as_slice()?;
        let isyn_s = i_syn.as_slice()?;
        let ref_s = refrac_ms.as_slice()?;
        let sp_s = spikes.as_slice()?;
        if v_s.len() != self.num_neurons
            || isyn_s.len() != self.num_neurons
            || ref_s.len() != self.num_neurons
            || sp_s.len() != self.num_neurons
        {
            return Err(PyValueError::new_err("State length mismatch"));
        }
        self.v.copy_from_slice(v_s);
        self.i_syn.copy_from_slice(isyn_s);
        self.refrac_ms.copy_from_slice(ref_s);
        for (dst, &src) in self.spikes.iter_mut().zip(sp_s.iter()) {
            *dst = u8::from(src);
        }
        if let Some(r_arr) = rate_hz {
            let rs = r_arr.as_slice()?;
            if rs.len() != self.num_neurons {
                return Err(PyValueError::new_err("rate_hz length mismatch"));
            }
            self.rate_hz.copy_from_slice(rs);
            let sum_rate: f64 = self.rate_hz.iter().map(|&r| r as f64).sum();
            self.global_rate_hz = (sum_rate / (self.num_neurons.max(1) as f64)) as f32;
            let gs = self.gaba_start.min(self.num_neurons);
            let ge = self.gaba_stop.min(self.num_neurons).max(gs);
            self.gaba_pool_rate_hz = if ge > gs {
                let g_sum: f64 = self.rate_hz[gs..ge].iter().map(|&r| r as f64).sum();
                (g_sum / ((ge - gs) as f64)) as f32
            } else {
                0.0
            };
        }
        if let Some(th_arr) = theta_adapt {
            let ts = th_arr.as_slice()?;
            if ts.len() != self.num_neurons {
                return Err(PyValueError::new_err("theta_adapt length mismatch"));
            }
            self.theta_adapt.copy_from_slice(ts);
        }
        self.gaba_shunt = gaba_shunt;
        self.seizure_risk = seizure_risk;
        if reset_kwta {
            self.kwta_trace.fill(0.0);
        }
        Ok(())
    }

    fn export_state<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.sync_lazy();
        let d = PyDict::new_bound(py);
        d.set_item("weights", PyArray1::from_slice_bound(py, &self.weights))?;
        d.set_item("v", PyArray1::from_slice_bound(py, &self.v))?;
        d.set_item("i_syn", PyArray1::from_slice_bound(py, &self.i_syn))?;
        d.set_item("refrac_ms", PyArray1::from_slice_bound(py, &self.refrac_ms))?;
        d.set_item("theta_adapt", PyArray1::from_slice_bound(py, &self.theta_adapt))?;
        d.set_item("rate_hz", PyArray1::from_slice_bound(py, &self.rate_hz))?;
        let sp_bool: Vec<bool> = self.spikes.iter().map(|&b| b != 0).collect();
        d.set_item("spikes", PyArray1::from_vec_bound(py, sp_bool))?;
        d.set_item("x_pre", PyArray1::from_slice_bound(py, &self.x_pre))?;
        d.set_item("x_post", PyArray1::from_slice_bound(py, &self.x_post))?;
        d.set_item("eligibility", PyArray1::from_slice_bound(py, &self.eligibility))?;
        d.set_item("ltd_scale", PyArray1::from_slice_bound(py, &self.ltd_scale))?;
        d.set_item("lr_scale", PyArray1::from_slice_bound(py, &self.lr_scale))?;
        d.set_item("min_weight_floor", PyArray1::from_slice_bound(py, &self.min_weight_floor))?;
        let pend_bool: Vec<bool> = self.pending_spikes.iter().map(|&b| b != 0).collect();
        d.set_item("pending_spikes", PyArray1::from_vec_bound(py, pend_bool))?;
        d.set_item("dopamine", self.dopamine)?;
        d.set_item("acetylcholine", self.acetylcholine)?;
        d.set_item("gaba_shunt", self.gaba_shunt)?;
        d.set_item("seizure_risk", self.seizure_risk)?;
        d.set_item("global_rate_hz", self.global_rate_hz)?;
        d.set_item("gaba_pool_rate_hz", self.gaba_pool_rate_hz)?;
        d.set_item("step_counter", self.step_counter)?;
        Ok(d)
    }
}

#[pymodule]
fn neuro_rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustSNNEngine>()?;
    Ok(())
}
