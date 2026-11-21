//! Display encode of a linear RGB buffer: an exposure gain in stops, then a lookup into fluor's `g2t` buffer code as an α + darkness pixel (`0xFF` ‖ `255 − code`). The library twin of the viewer's own encode.

use rayon::prelude::*;

/// Linear i32 RGB (0 = black, 65535 = the profile's white) → packed pixels at `ev` stops of exposure. `clip_show` paints a blown channel black and a crushed one white, the raw-inversion convention.
pub fn encode_pixels(lin: &[i32], ev: f32, clip_show: bool) -> Vec<u32> {
    const GAIN_SHIFT: u32 = 1 << 4;
    static LUT: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    // Display-linear 0..65535 → fluor's buffer code, `g2t` (white at 194), as darkness. Not γ2: fluor decodes every buffer code as `g2t` since 2026-10-20, and γ2 bytes here crushed the top 0.8 stop to white (see `view::display_tone`, the viewer's twin).
    let lut = LUT.get_or_init(|| (0..65536u32).map(|v| 255 - fluor::theme::g2t_code(((v as u64 * 65536 + 65535 / 2) / 65535) as u32)).collect());
    let gain = (2f64.powf(ev as f64) * (1u64 << GAIN_SHIFT) as f64).round() as i64;
    lin.par_chunks_exact(3)
        .map(|px| {
            let ch = |v: i32| {
                let g = (v as i64 * gain) >> GAIN_SHIFT;
                let idx = if clip_show {
                    if g >= 65535 { 0 } else if g < 0 { 65535 } else { g }
                } else {
                    // WHY/PROOF: g is file light times the exposure gain, below 0 for noise under black and past 65535 for anything brighter than display white — it indexes the 64Ki LUT, so an unclamped value panics out of bounds.
                    g.clamp(0, 65535)
                };
                lut[idx as usize]
            };
            // The surface's byte order (fluor's `fmt`: R↔B on Android, identity elsewhere) — see `view::argb`.
            fluor::theme::fmt(0xFF000000 | (ch(px[0]) << 16) | (ch(px[1]) << 8) | ch(px[2]))
        })
        .collect()
}
