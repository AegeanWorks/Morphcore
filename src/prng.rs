//! Zero-dependency deterministic SplitMix64 PRNG.

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Deterministic seed derivation from `(scenario_id, seed_idx)`.
    #[inline]
    pub const fn from_scenario(scenario_id: u64, seed_idx: u64) -> Self {
        let mixed = scenario_id
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(seed_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9))
            .wrapping_add(0x94D0_49BB_1331_11EB);
        Self { state: mixed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Uniform float in `[-1.0, 1.0]`.
    #[inline]
    pub fn next_f32_signed(&mut self) -> f32 {
        self.next_f32_unit() * 2.0 - 1.0
    }

    /// Approximate standard normal sample via Box-Muller transform.
    #[inline]
    pub fn next_normal(&mut self, std: f32) -> f32 {
        let u1 = self.next_f32_unit().max(1e-7);
        let u2 = self.next_f32_unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = core::f32::consts::TAU * u2;
        r * theta.cos() * std
    }
}
