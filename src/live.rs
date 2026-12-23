//! Live: a V4L2 camera as opsin's frame source, behind the `live` feature. What `chameleon live` does, hosted by the viewer instead of a terminal + egui window: the capture thread pulls MJPEG frames from the camera, decodes, turns them 180° when the camera is mounted upside down (the Flip pill, persisted), linearizes (the camera's gamma-2), applies the live colour matrix (3×3 with a per-row gain, from the panel's sliders), and emits two things per frame — the corrected stream to ffmpeg → a v4l2loopback device (`/dev/video10`, tagged BT.2020 gamma 2.2) for the call app, and the full-resolution linear frame to the UI thread (gated so a slow UI drops frames rather than queueing them), which lands in the viewer exactly like a decoded file: histogram, chart, EV, clip, HDR, HUD, and `E` (save a JPEG) all work on it. No loopback device ⇒ viewfinder only, and the HUD says so.
//!
//! With `calibrate` too, `C` requests a scan of the next frame: chameleon solves the matrix from a held-up target, the sliders jump to it, and the solved overlay is composited into both outputs for a few seconds so the fit is visible on the call. The matrix persists to `~/.config/Verichrome/live_colour.vsf` in chameleon's own section format, so the two tools share it.

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

pub const WIDTH: usize = 3840;
pub const HEIGHT: usize = 2160;
pub const LOOPBACK: &str = "/dev/video10";

/// The live colour matrix as the sliders hold it: three output rows of [r, g, b, gain]; the applied matrix is row × gain.
pub type Sliders = [[f32; 4]; 3];
pub const IDENTITY: Sliders = [[1., 0., 0., 1.], [0., 1., 0., 1.], [0., 0., 1., 1.]];

/// The starting matrix when none is saved: chameleon's own default with the `calibrate` feature (the same one `chameleon live` starts from), identity without it.
pub fn default_matrix() -> Sliders {
    #[cfg(feature = "calibrate")]
    {
        chameleon::DEFAULT_MATRIX
    }
    #[cfg(not(feature = "calibrate"))]
    {
        IDENTITY
    }
}

/// State shared between the UI and the capture thread.
pub struct Shared {
    pub matrix: Mutex<Sliders>,
    pub stop: AtomicBool,
    /// UI has consumed the last viewfinder frame — the thread only sends another when this is clear, so a slow UI drops frames instead of queueing them.
    pub frame_pending: AtomicBool,
    /// Viewfinder wanted at all. Off while opsin isn't the focused window (you're in the call app): the stream keeps going at its own cost and the UI does nothing — measured, the preview roughly doubles the CPU bill. Headless `--live` never sets it.
    pub viewfinder: AtomicBool,
    /// Mirrors of the viewer's encode-boundary state, applied to the loopback stream identically so the viewfinder IS the call feed: the clip indicator (chameleon's highlight/shadow clip), the EV gain (f32 bits, 2^ev — a global gain after the matrix, on top of the sliders' row gains), and the HDR rail.
    pub clip: AtomicBool,
    pub ev_gain: AtomicU32,
    pub hdr: AtomicBool,
    /// `calibrate`: scan the next frame.
    pub scan_requested: AtomicBool,
    /// A/V alignment. `pipe_ms`: opsin's measured share — V4L2 capture timestamp → the frame handed to ffmpeg, EMA over frames (ms ×10 for a decimal). `extra_ms`: the parts we can't measure, set by the operator — the Sigma's sensor→USB delay plus ffmpeg→loopback→call-app capture; persisted. The aligned mic is delayed by the sum.
    pub pipe_ms10: AtomicU32,
    pub extra_ms: AtomicU32,
    /// Recording: the UI sets a path to start and clears it to stop; the thread owns the encoder. `rec_frames` counts frames written (the HUD's clock).
    pub record: Mutex<Option<PathBuf>>,
    pub rec_frames: AtomicU32,
    /// The two audio taps: the microphone (mono — what the aligned mic delays, and the meter) and the system audio (stereo, the default sink's monitor: what you hear on the call). Each is its own pw-record thread, ring and recording feed; a recording takes both as separate tracks.
    pub mic: AudioTap,
    pub sys: AudioTap,
    /// Frames the solved overlay stays composited for (counts down).
    pub overlay_frames: AtomicU32,
    /// The camera is mounted upside down: every frame is turned 180° before the stream, the viewfinder and a recording see it. The Flip pill; persisted in `live_colour.vsf`, read per frame.
    pub turn: AtomicBool,
}

impl Shared {
    pub fn new(matrix: Sliders) -> Arc<Shared> {
        Arc::new(Shared { matrix: Mutex::new(matrix), stop: AtomicBool::new(false), frame_pending: AtomicBool::new(false), viewfinder: AtomicBool::new(true), clip: AtomicBool::new(false), ev_gain: AtomicU32::new(1f32.to_bits()), hdr: AtomicBool::new(false), scan_requested: AtomicBool::new(false), overlay_frames: AtomicU32::new(0), pipe_ms10: AtomicU32::new(0), extra_ms: AtomicU32::new(load_extra_ms()), record: Mutex::new(None), rec_frames: AtomicU32::new(0), mic: AudioTap::new(1), sys: AudioTap::new(2), turn: AtomicBool::new(load_turn()) })
    }
    /// Total audio delay to apply, in ms: measured pipe + operator's constant.
    pub fn av_delay_ms(&self) -> f32 {
        self.pipe_ms10.load(Ordering::Relaxed) as f32 / 10. + self.extra_ms.load(Ordering::Relaxed) as f32
    }
    pub fn applied(&self) -> [f32; 9] {
        let s = *self.matrix.lock().unwrap();
        let mut m = [0f32; 9];
        for r in 0..3 {
            for c in 0..3 {
                m[r * 3 + c] = s[r][c] * s[r][3];
            }
        }
        m
    }
}

/// One captured audio source: 48 kHz s16, `channels` interleaved. `peak` is the last 20 ms block's peak (0..1 as f32 bits; 0 while nothing is read); `ring` the last two seconds with the wall time (ms since the epoch) of its newest sample — a recording starts from the sample that matches its first frame; `feed` is a recording's request: (FIFO path, wall ms of the first sample wanted), `None` ends it (EOF to the encoder).
pub struct AudioTap {
    pub channels: usize,
    pub peak: AtomicU32,
    pub ring: Mutex<(std::collections::VecDeque<i16>, f64)>,
    pub feed: Mutex<Option<(PathBuf, f64)>>,
}

impl AudioTap {
    fn new(channels: usize) -> AudioTap {
        AudioTap { channels, peak: AtomicU32::new(0), ring: Mutex::new((std::collections::VecDeque::new(), 0.)), feed: Mutex::new(None) }
    }
}

/// One viewfinder frame for the UI at full camera resolution: signed linear Rec.2020 (white = 65535) after the matrix — the viewer's `lin` contract — plus the camera's own 8-bit codes for the histogram.
pub struct Frame {
    pub w: usize,
    pub h: usize,
    pub lin: Vec<i32>,
    pub codes: Vec<u16>,
    /// Display light for the viewer to add at the last step of its encode (the calibration logo while the solved overlay shows), in this frame's grid.
    pub emissive: Option<Arc<crate::view::Emissive>>,
}

/// What a live scan produced (calibrate): the HUD readout and chameleon's report.
pub struct ScanReport {
    pub readout: String,
    pub report: String,
}

pub enum LiveMsg {
    Frame(Frame),
    Status(String),
    /// Meter tick — a repaint request while no frames are flowing to the UI (unfocused), so the meter still moves.
    Level,
    #[cfg(feature = "calibrate")]
    Scan(Result<ScanReport, String>),
}

/// Byte → linear 0..65535 (gamma 2), the frame's own decode: the composite, the matrix and the viewfinder all work in these units.
fn frame_lin_lut() -> Vec<u16> {
    (0..256u32).map(|v| ((v as f32 / 255.).powi(2) * 65535.).round() as u16).collect()
}

/// The frame as chameleon scans it: the same gamma-2 decode as [`frame_lin_lut`], in 0..1. chameleon hands the overlay back in THESE units (scaled to the scanned white patch), so `× 65535` puts it on the frame's scale.
#[cfg(feature = "calibrate")]
fn scan_input(px: &[u8]) -> Vec<f32> {
    px.iter().map(|&v| (v as f32 / 255.).powi(2)).collect()
}

/// What chameleon is told about a webcam frame: 8-bit RGB, black 0, white 1 (the scan input is already 0..1).
#[cfg(feature = "calibrate")]
fn webcam_raw_info(w: usize, h: usize) -> chameleon::RawInfo {
    chameleon::RawInfo {
        width: w, height: h, rgb: true, bitdepth: 8, bitdepthold: 8, black: 0., white: 1., make: "Webcam".into(), model: "Live Capture".into(),
        makeoffset: 0, makelen: 0, modeloffset: 0, modellen: 0, cfa: Vec::new(), cfaw: 0, cfah: 0, blackoffset: 0, blackcount: 0, blacktype: 0, orientation: 9, compression: false,
        cam2terminal9: [-0.5, 0., 3.5, -0.25, 5., -1.5, 1.5, -0.5, 0.], magic9inv: [0; 72], magicoffset: 0, profileoffset: 0, curveoffset: 0, imagedataoffset: 0, ifdoffset: 0, duck: false, save_scan: false,
    }
}

/// The solved overlay as live composites it, in SOURCE (pre-rotation) frame pixels: `rgba` is scene-referred (camera-linear, composited BEFORE the matrix, so it exposes like the target), `light` is the logo's display light beside it (added AFTER everything — [`stream_byte`]). `vf` is that same light in the viewfinder's grid, indexed by the mount: `[upright, turned]`.
struct LiveOverlay {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    rgba: Vec<f32>,
    light: Vec<[u16; 3]>,
    vf: [Arc<crate::view::Emissive>; 2],
}

/// The stream's encode boundary, the viewer's rules in the viewer's order: EV gain → clip indicator (pre-rail) → clamp → HDR rail → + emissive light → transfer. `light` is display-linear 0..65535 and lands at exactly its own value whatever the exposure; a lit channel skips the clip indicator.
#[inline]
fn stream_byte(v: f32, light: u16, ev_gain: f32, clip: bool, hdr: bool, enc_lut: &[u8]) -> u8 {
    let v = v * ev_gain;
    if clip && light == 0 {
        if v >= 65535. {
            return enc_lut[0];
        }
        if v < 0. {
            return enc_lut[65535];
        }
    }
    // WHY/PROOF: v is the camera's light thru the operator's matrix and gain, outside 0..65535 both ways — a float → i64 cast does not saturate, and the value indexes the 64Ki LUT and feeds `hdr_rail`.
    let i = v.clamp(0., 65535.) as i64;
    let t = if hdr { crate::convert::hdr_rail(i) } else { i };
    // WHY/PROOF: scene light at white plus logo light sums past 65535 — one past the LUT.
    enc_lut[(t + light as i64).min(65535) as usize]
}

/// Display linear 0..65535 → the loopback's byte: BT.2020 with a 2.4 transfer.
fn stream_lut() -> Vec<u8> {
    (0..65536u32).map(|v| ((v as f32 / 65535.).powf(1. / 2.4) * 255.) as u8).collect()
}

/// The logo light (source grid, origin x0,y0, w×h) re-gridded for a viewfinder that shows the frame turned 180°: source (sx, sy) → (fw−1−sx, fh−1−sy) in a frame fw×fh. Upright, the source grid IS the viewfinder's ([`viewfinder_light_upright`]).
#[cfg(feature = "calibrate")]
fn viewfinder_light(fw: usize, fh: usize, x0: usize, y0: usize, w: usize, h: usize, light: &[[u16; 3]]) -> crate::view::Emissive {
    // WHY/PROOF: the logo rect is where chameleon found it in the camera frame, and it can reach past the frame's edge — fw − (x0 + w) would underflow.
    let ox0 = fw.saturating_sub(x0 + w);
    let oy0 = fh.saturating_sub(y0 + h);
    let mut rgb = vec![[0u16; 3]; w * h];
    for j in 0..h {
        for i in 0..w {
            let (ox, oy) = (ox0 + i, oy0 + j);
            if ox >= fw || oy >= fh {
                continue;
            }
            let (sx, sy) = (fw - 1 - ox, fh - 1 - oy);
            if sx >= x0 && sy >= y0 && sx < x0 + w && sy < y0 + h {
                rgb[j * w + i] = light[(sy - y0) * w + (sx - x0)];
            }
        }
    }
    crate::view::Emissive { frame_w: fw, x0: ox0, y0: oy0, w, h, rgb }
}

/// The logo light for an upright viewfinder: the source grid unchanged.
#[cfg(feature = "calibrate")]
fn viewfinder_light_upright(fw: usize, x0: usize, y0: usize, w: usize, h: usize, light: &[[u16; 3]]) -> crate::view::Emissive {
    crate::view::Emissive { frame_w: fw, x0, y0, w, h, rgb: light.to_vec() }
}

/// A scan's overlay, ready to composite: both rasters warped thru chameleon's 8×7 mesh ([`crate::calibrate::mesh_warp`]) and binned from its 2× space to frame pixels; the logo coverage turned into display light (white wordmark, illuminant-E rail in the destination space, each normalized on its own).
#[cfg(feature = "calibrate")]
fn live_overlay(lo: &chameleon::LiveOverlay, settings: &chameleon::CurrentSettings, fw: usize, fh: usize) -> LiveOverlay {
    let (x0, y0, w, h) = (lo.min_x, lo.min_y, lo.width, lo.height);
    let (rgba, cov) = rayon::join(|| crate::calibrate::mesh_warp(lo, &lo.flat, lo.cross_colour), || crate::calibrate::mesh_warp(lo, &lo.logo, [0.; 3]));
    // RGB input: the overlay comes back at 2× — bin it to frame scale.
    let rgba = bin2_rgba(&rgba, w, h);
    let cov = bin2_rgba(&cov, w, h);
    let rail = chameleon::logo::rail_display(settings);
    // Normalized over the frame-pixel raster the stream actually shows: text and rail each to their own white.
    let light: Vec<[u16; 3]> = chameleon::logo::light_layer(&cov, &rail).into_iter().map(crate::calibrate::to_light).collect();
    let (x0, y0, w, h) = (x0 / 2, y0 / 2, w / 2, h / 2);
    let vf = [Arc::new(viewfinder_light_upright(fw, x0, y0, w, h, &light)), Arc::new(viewfinder_light(fw, fh, x0, y0, w, h, &light))];
    LiveOverlay { x0, y0, w, h, rgba, light, vf }
}

/// 2×2 box-bin an RGBA f32 raster (chameleon's `bin_rectangular` for 4 channels, bins = 2).
#[cfg(feature = "calibrate")]
fn bin2_rgba(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let (bw, bh) = (w / 2, h / 2);
    let mut out = vec![0f32; bw * bh * 4];
    for y in 0..bh {
        for x in 0..bw {
            for c in 0..4 {
                let s = |dx: usize, dy: usize| src[((y * 2 + dy) * w + x * 2 + dx) * 4 + c];
                out[(y * bw + x) * 4 + c] = (s(0, 0) + s(1, 0) + s(0, 1) + s(1, 1)) * 0.25;
            }
        }
    }
    out
}

fn config_path() -> PathBuf {
    let base = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".config"));
    base.join("Verichrome").join("live_colour.vsf")
}

/// chameleon's `live_colour.vsf`: one section `colour_matrix`, field `matrix` = a 3×3 f32 tensor with the gains folded in.
pub fn load_matrix() -> Option<Sliders> {
    let d = load_matrix_flat()?;
    Some([[d[0], d[1], d[2], 1.], [d[3], d[4], d[5], 1.], [d[6], d[7], d[8], 1.]])
}

fn load_config() -> Option<vsf::VsfSection> {
    let data = std::fs::read(config_path()).ok()?;
    let mut ptr = 0;
    vsf::VsfSection::parse(&data, &mut ptr).ok()
}

/// The stored matrix as written, gains folded in.
fn load_matrix_flat() -> Option<Vec<f32>> {
    match load_config()?.get_field("matrix")?.values.first() {
        Some(vsf::VsfType::t_f5(t)) if t.data.len() == 9 => Some(t.data.clone()),
        _ => None,
    }
}

/// Is the camera mounted upside down? `live_colour.vsf` field `turn_180` (chameleon's reader ignores it); absent means turned, the mount live was written for.
pub fn load_turn() -> bool {
    turn_of(load_config().as_ref())
}

fn turn_of(config: Option<&vsf::VsfSection>) -> bool {
    match config.and_then(|c| c.get_field("turn_180")).and_then(|f| f.values.first()) {
        Some(vsf::VsfType::u0(t)) => *t,
        _ => true,
    }
}

/// Persist the Flip pill, the rest of the file as it stands: a stored matrix stays the stored matrix (the sliders are saved only by Save), the A/V constant stays.
pub fn save_turn(turn: bool) -> Result<PathBuf, String> {
    write_config(load_matrix_flat(), load_extra_ms(), turn)
}

fn config_section(matrix: Option<Vec<f32>>, extra_ms: u32, turn: bool) -> vsf::VsfSection {
    let mut section = vsf::VsfSection::new("colour_matrix");
    if let Some(flat) = matrix {
        section.add_field("matrix", vsf::VsfType::t_f5(vsf::Tensor::new(vec![3, 3], flat)));
    }
    section.add_field("av_extra_ms", vsf::VsfType::u5(extra_ms));
    section.add_field("turn_180", vsf::VsfType::u0(turn));
    section
}

/// The one writer of `live_colour.vsf`: the matrix when there is one (chameleon reads it; with none it keeps its own default), the A/V constant, the mount.
fn write_config(matrix: Option<Vec<f32>>, extra_ms: u32, turn: bool) -> Result<PathBuf, String> {
    let section = config_section(matrix, extra_ms, turn);
    let path = config_path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    std::fs::write(&path, section.encode()).map_err(|e| e.to_string())?;
    Ok(path)
}

/// The part of the operator's constant that is downstream of opsin (ffmpeg → loopback → the call app's capture) and so does NOT apply to a recorded file: the file's video is opsin's own output. What's left of the constant is the camera's sensor→USB time, which does.
pub const DOWNSTREAM_MS: u32 = 60;

/// Default for the unmeasurable part of the A/V delay: a UVC camera's sensor→USB (~1–2 frames at 15 fps) plus ffmpeg→loopback→app capture. Tune by ear with , and . — a clap on the call is the calibration.
pub const DEFAULT_EXTRA_MS: u32 = 150;

/// The operator's A/V constant, from `live_colour.vsf` (field `av_extra_ms`, which chameleon's reader ignores), else the default.
pub fn load_extra_ms() -> u32 {
    let Ok(data) = std::fs::read(config_path()) else { return DEFAULT_EXTRA_MS };
    let mut ptr = 0;
    let Ok(section) = vsf::VsfSection::parse(&data, &mut ptr) else { return DEFAULT_EXTRA_MS };
    match section.get_field("av_extra_ms").and_then(|f| f.values.first()) {
        Some(vsf::VsfType::u5(v)) => *v,
        _ => DEFAULT_EXTRA_MS,
    }
}

pub fn save_matrix(s: &Sliders) -> Result<PathBuf, String> {
    save_matrix_and_extra(s, load_extra_ms())
}

pub fn save_matrix_and_extra(s: &Sliders, extra_ms: u32) -> Result<PathBuf, String> {
    let mut flat = Vec::with_capacity(9);
    for r in 0..3 {
        for c in 0..3 {
            flat.push(s[r][c] * s[r][3]);
        }
    }
    write_config(Some(flat), extra_ms, load_turn())
}

/// rgb24 (full-range gamma-encoded bytes) → yuv420p, limited range, BT.2020 NCL (Kr 0.2627, Kb 0.0593): Y per pixel, Cb/Cr averaged over each 2×2. Parallel over row pairs; integer Q16 arithmetic.
fn rgb_to_yuv420(rgb: &[u8], yuv: &mut [u8], w: usize, h: usize) {
    use rayon::prelude::*;
    let (yp, cp) = yuv.split_at_mut(w * h);
    let (up, vp) = cp.split_at_mut(w * h / 4);
    // Y = 16 + 219·(Kr R + Kg G + Kb B)/255 ; Cb = 128 + 224·((B − Y')/(2(1−Kb)))/255 ; Cr likewise with R. Coefficients ×65536.
    const KR: i32 = (0.2627 * 65536.) as i32;
    const KB: i32 = (0.0593 * 65536.) as i32;
    const KG: i32 = 65536 - KR - KB;
    let y_scale = (219 * 65536) / 255;
    let cb_den = 2. * (1. - 0.0593);
    let cr_den = 2. * (1. - 0.2627);
    let cb_scale = ((224. / 255.) / cb_den * 65536.) as i64;
    let cr_scale = ((224. / 255.) / cr_den * 65536.) as i64;
    yp.par_chunks_mut(w * 2).zip(up.par_chunks_mut(w / 2)).zip(vp.par_chunks_mut(w / 2)).enumerate().for_each(|(py, ((yrows, urow), vrow))| {
        let (y0, y1) = yrows.split_at_mut(w);
        for x in 0..w / 2 {
            let (mut sb, mut sr) = (0i64, 0i64);
            for (dy, yrow) in [y0.as_mut(), y1.as_mut()].into_iter().enumerate() {
                for dx in 0..2 {
                    let i = ((py * 2 + dy) * w + x * 2 + dx) * 3;
                    let (r, g, b) = (rgb[i] as i32, rgb[i + 1] as i32, rgb[i + 2] as i32);
                    let yl = (KR * r + KG * g + KB * b) >> 16; // 0..255 luma, full range
                    yrow[x * 2 + dx] = (16 + ((yl * y_scale) >> 16)) as u8;
                    sb += (b - yl) as i64;
                    sr += (r - yl) as i64;
                }
            }
            // WHY/PROOF: chroma from the corrected camera frame leaves the 16..240 video range on saturated colours, and an i64 → u8 cast wraps instead of saturating.
            urow[x] = (128 + ((sb * cb_scale) >> 18)).clamp(16, 240) as u8;
            vrow[x] = (128 + ((sr * cr_scale) >> 18)).clamp(16, 240) as u8;
        }
    });
}

/// Every child opsin spawns dies with it: `PR_SET_PDEATHSIG` in the child before exec, so a window close (fluor exits the process from inside its loop — no thread ever reaches its cleanup) or a crash can't leave a pipewire host — and its "opsin aligned mic" — running orphaned (four of them in the picker, 2026-09-20). ffmpeg and pw-record already died with their pipes; this covers the one that had no pipe. libc-free.
fn die_with_parent(cmd: &mut std::process::Command) -> &mut std::process::Command {
    use std::os::unix::process::CommandExt;
    unsafe extern "C" {
        fn prctl(option: i32, arg2: u64, arg3: u64, arg4: u64, arg5: u64) -> i32;
    }
    unsafe {
        cmd.pre_exec(|| {
            prctl(1, 15, 0, 0, 0); // PR_SET_PDEATHSIG, SIGTERM
            Ok(())
        });
    }
    cmd
}

/// Wall clock in milliseconds since the epoch — the clock the recorder aligns audio and video on.
fn wall_ms() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64() * 1e3).unwrap_or(0.)
}

/// CLOCK_MONOTONIC in milliseconds — the clock V4L2 stamps UVC buffers with, so a capture timestamp and "now" are comparable. libc-free.
fn monotonic_ms() -> f64 {
    #[repr(C)]
    struct Timespec {
        sec: i64,
        nsec: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clk: i32, ts: *mut Timespec) -> i32;
    }
    let mut ts = Timespec { sec: 0, nsec: 0 };
    unsafe {
        clock_gettime(1, &mut ts);
    }
    ts.sec as f64 * 1e3 + ts.nsec as f64 / 1e6
}

/// The aligned microphone: a `pipewire` process hosting a filter-chain (the default mic → a delay line → a virtual source named "opsin aligned mic"), the delay set at runtime with `pw-cli`. Dropping it ends the process and the source with it. Absent PipeWire ⇒ `None`, and the video runs without it.
pub struct AlignedMic {
    child: std::process::Child,
    node_id: Option<u32>,
    last_set_ms: f32,
}

impl AlignedMic {
    pub fn start(delay_ms: f32) -> Option<AlignedMic> {
        let dir = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let conf = dir.join("opsin-mic.conf");
        let text = format!(
            r#"context.properties = {{ log.level = 0 }}
context.spa-libs = {{ audio.convert.* = audioconvert/libspa-audioconvert support.* = support/libspa-support }}
context.modules = [
    {{ name = libpipewire-module-rt args = {{ nice.level = -11 }} flags = [ ifexists nofail ] }}
    {{ name = libpipewire-module-protocol-native }}
    {{ name = libpipewire-module-client-node }}
    {{ name = libpipewire-module-adapter }}
    {{ name = libpipewire-module-filter-chain
        args = {{
            node.description = "opsin aligned mic"
            media.name       = "opsin aligned mic"
            filter.graph = {{ nodes = [ {{ type = builtin name = delay label = delay config = {{ "max-delay" = 2.0 }} control = {{ "Delay (s)" = {:.3} }} }} ] }}
            capture.props  = {{ node.name = "opsin_mic_capture" node.passive = true audio.position = [ MONO ] }}
            playback.props = {{ node.name = "opsin_mic" media.class = Audio/Source audio.position = [ MONO ] }}
        }}
    }}
]
"#,
            delay_ms / 1000.
        );
        std::fs::write(&conf, text).ok()?;
        let child = die_with_parent(std::process::Command::new("pipewire").arg("-c").arg(&conf).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null())).spawn().ok()?;
        let mut mic = AlignedMic { child, node_id: None, last_set_ms: delay_ms };
        // The node appears a moment after launch; find it by name (pw-dump is JSON — a line scan for our node.name then the nearest preceding "id" is enough here).
        for _ in 0..20 {
            std::thread::sleep(std::time::Duration::from_millis(100));
            if let Some(id) = Self::find_node() {
                mic.node_id = Some(id);
                break;
            }
        }
        Some(mic)
    }

    fn find_node() -> Option<u32> {
        let out = std::process::Command::new("pw-dump").output().ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        let at = text.find("\"node.name\": \"opsin_mic_capture\"")?;
        let head = &text[..at];
        let id_at = head.rfind("\"id\": ")?;
        head[id_at + 6..].split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
    }

    /// Push a new delay when it moved by more than 5 ms since the last push.
    pub fn set_delay(&mut self, delay_ms: f32) {
        if (delay_ms - self.last_set_ms).abs() < 5. {
            return;
        }
        let Some(id) = self.node_id else { return };
        let _ = std::process::Command::new("pw-cli").args(["set-param", &id.to_string(), "Props", &format!("{{ params = [ \"delay:Delay (s)\" {:.3} ] }}", delay_ms / 1000.)]).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status();
        self.last_set_ms = delay_ms;
    }

    pub fn active(&self) -> bool {
        self.node_id.is_some()
    }
}

impl Drop for AlignedMic {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The recording's frame rate: the camera's native 15, CFR. (30 with doubled frames was tried for Resolve's benefit and costs nothing to encode — Nick 2026-09-20: Resolve is irritating either way, keep it honest at 15.)
pub const REC_FPS: u32 = 15;

/// The recorder's encode settings (after the two inputs and the codec): H.264 8-bit, x264 ultrafast — measured on real 4K frames from this camera: ultrafast 27 fps, superfast 20, ProRes LT 22, DNxHR 11, x265 ~5; only ultrafast has real headroom over 15 while the stream runs beside it (the synthetic pattern it was first timed on compresses trivially). No -tune zerolatency: it turns off frame threading, which at 4K is the speed. BT.2020-tagged like the stream, PCM audio. QuickTime and Resolve Studio both decode it.
const REC_ENCODE: &[&str] = &[
    "-preset", "ultrafast", "-crf", "17", "-pix_fmt", "yuv420p",
    "-color_primaries", "bt2020", "-color_trc", "bt709", "-colorspace", "bt2020nc",
    "-c:a", "pcm_s16le", "-ar", "48000",
];

/// A recording in progress: ffmpeg encoding the corrected frames (H.264 8-bit 4:2:0 at REC_FPS, see REC_ENCODE) with the aligned mic as PCM and a time-of-day timecode track from the clock at start, into a MOV, BT.2020-tagged like the stream.
pub struct Recorder {
    child: std::process::Child,
    /// Frames go to a writer thread thru a bounded channel, so the encoder's back-pressure can never stall the capture loop (and the loopback with it). A full queue drops the frame — with wall-clock stamps that's a duplicated frame in the file, not drift.
    tx: Option<std::sync::mpsc::SyncSender<Vec<u8>>>,
    writer: Option<std::thread::JoinHandle<()>>,
    pub path: PathBuf,
    pub dropped: Arc<AtomicU32>,
}

impl Recorder {
    pub fn start(path: &std::path::Path, mic_fifo: &std::path::Path, sys_fifo: &std::path::Path, fw: usize, fh: usize) -> Result<Recorder, String> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        // Time-of-day timecode at the camera's rate: HH:MM:SS:FF, frames from the sub-second part.
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?;
        let (h, m, sec, ff) = local_hms(now.as_secs(), now.subsec_millis() as u32 * REC_FPS / 1000);
        let timecode = format!("{h:02}:{m:02}:{sec:02}:{ff:02}");
        let size = format!("{fw}x{fh}");
        // A fresh FIFO for the audio: opsin's mic thread writes s16 mono into it from the sample that matches the first frame. Both inputs are plain count-based streams that start at 0 together — opsin owns the clock (CFR-conformed video, contiguous audio), ffmpeg does no timestamp arithmetic at all.
        for fifo in [mic_fifo, sys_fifo] {
            let _ = std::fs::remove_file(fifo);
            let status = std::process::Command::new("mkfifo").arg(fifo).status().map_err(|e| format!("mkfifo: {e}"))?;
            if !status.success() {
                return Err("mkfifo failed".to_string());
            }
        }
        let mut cmd = std::process::Command::new("ffmpeg");
        cmd.args([
                "-loglevel", "error",
                // Raw inputs need no probing: without this ffmpeg's find_stream_info sat on the audio FIFO waiting for its default 5 s of data, reading no video meanwhile — four seconds of dropped frames at the start of every recording.
                "-probesize", "32", "-analyzeduration", "0",
                "-thread_queue_size", "64", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", &size, "-framerate", &REC_FPS.to_string(), "-color_range", "tv", "-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "bt709", "-i", "pipe:0",
                "-probesize", "32", "-analyzeduration", "0",
                "-thread_queue_size", "1024", "-f", "s16le", "-ar", "48000", "-ac", "1", "-i",
            ])
            .arg(mic_fifo)
            .args(["-probesize", "32", "-analyzeduration", "0", "-thread_queue_size", "1024", "-f", "s16le", "-ar", "48000", "-ac", "2", "-i"])
            .arg(sys_fifo)
            // Two audio tracks, titled: 0 = the mic, 1 = the system audio (the call's far end, and anything else the machine played). Audio track 1 is the CALL as you'd want to hear it: them left, me right. Nearly every player — QuickTime, a browser, a casual drag into anything — plays only the first audio track, so with the bare mic there you hear yourself and not them; that is exactly why a recording had to be hand-downmixed after the fact (the .downmix-L-mic-R-system.flac of 2026-09-23). The system side is a call's far end, mono in all but name, so folding its two channels loses nothing. The separate mic and system tracks ride along after it, so surgical work (de-noise one side, ride one level) still has them untouched.
            .args([
                "-filter_complex",
                "[2:a]pan=mono|c0=0.5*c0+0.5*c1[them];[them][1:a]join=inputs=2:channel_layout=stereo[call]",
                "-map", "0:v", "-map", "[call]", "-map", "1:a", "-map", "2:a",
                "-metadata:s:a:0", "handler_name=call (L them, R me)", "-metadata:s:a:0", "title=call (L them, R me)",
                "-metadata:s:a:1", "handler_name=mic", "-metadata:s:a:1", "title=mic",
                "-metadata:s:a:2", "handler_name=system", "-metadata:s:a:2", "title=system",
                "-c:v", "libx264",
            ])
            .args(REC_ENCODE)
            // Fragmented MOV, not `+faststart`. A plain MOV writes its index (moov) only when the recording stops, and faststart then rewrites the whole file to move it to the front — so a killed or crashed ffmpeg (disk full, power, SIGKILL) leaves gigabytes of media with no map, and the raw PCM tracks cannot be re-indexed afterwards. With empty_moov the header is written first and the media follows in self-describing fragments, so the file stays playable up to the last completed fragment whatever happens to the process. -g 30 + frag_duration bound each fragment to ~2 s at 15 fps, so that is the most a hard kill can lose. default_base_moof keeps the fragment offsets player-friendly.
            .args(["-timecode", &timecode, "-metadata", "encoder=opsin live", "-g", "30",
                   "-movflags", "+frag_keyframe+empty_moov+default_base_moof", "-frag_duration", "2000000", "-y"])
            .arg(path)
            .stdin(std::process::Stdio::piped())
            .stderr(std::process::Stdio::inherit());
        let mut child = die_with_parent(&mut cmd).spawn().map_err(|e| format!("ffmpeg: {e}"))?;
        let mut stdin = child.stdin.take().ok_or("ffmpeg: no stdin")?;
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(8);
        let writer = std::thread::Builder::new()
            .name("opsin-rec-writer".into())
            .spawn(move || {
                while let Ok(frame) = rx.recv() {
                    if stdin.write_all(&frame).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Recorder { child, tx: Some(tx), writer: Some(writer), path: path.to_path_buf(), dropped: Arc::new(AtomicU32::new(0)) })
    }
    /// Queue one rgb24 frame for the writer. `false` once the writer is gone (encoder closed) — the recording is over; a full queue just drops this frame and counts it.
    pub fn write(&mut self, frame: &[u8]) -> bool {
        let Some(tx) = self.tx.as_ref() else { return false };
        match tx.try_send(frame.to_vec()) {
            Ok(()) => true,
            Err(std::sync::mpsc::TrySendError::Full(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => false,
        }
    }
    /// End the recording: EOF on the video pipe (the mic thread EOFs the audio FIFO when its feed is cleared) and ffmpeg finishes the file on its own. A SIGINT after a grace period covers a FIFO that never got a reader.
    pub fn finish(mut self) {
        drop(self.tx.take());
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
        // Drain: the writer queued at most a handful of frames, so this is short — but leave room for a slow flush.
        for _ in 0..300 {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        unsafe extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        unsafe {
            kill(self.child.id() as i32, 2);
        }
        let _ = self.child.wait();
    }
}

/// Unix seconds → local (h, m, s) plus the frame number given, via `localtime_r` — libc-free declaration, no chrono.
fn local_hms(secs: u64, frame: u32) -> (u32, u32, u32, u32) {
    #[repr(C)]
    struct Tm {
        sec: i32,
        min: i32,
        hour: i32,
        mday: i32,
        mon: i32,
        year: i32,
        wday: i32,
        yday: i32,
        isdst: i32,
        gmtoff: i64,
        zone: *const u8,
    }
    unsafe extern "C" {
        fn localtime_r(t: *const i64, out: *mut Tm) -> *mut Tm;
    }
    let t = secs as i64;
    let mut tm = Tm { sec: 0, min: 0, hour: 0, mday: 0, mon: 0, year: 0, wday: 0, yday: 0, isdst: 0, gmtoff: 0, zone: std::ptr::null() };
    unsafe {
        localtime_r(&t, &mut tm);
    }
    (tm.hour as u32, tm.min as u32, tm.sec as u32, frame)
}

/// Local date-time for a file name: `YYYYmmdd-HHMMSS`.
pub fn local_stamp() -> String {
    #[repr(C)]
    struct Tm {
        sec: i32,
        min: i32,
        hour: i32,
        mday: i32,
        mon: i32,
        year: i32,
        wday: i32,
        yday: i32,
        isdst: i32,
        gmtoff: i64,
        zone: *const u8,
    }
    unsafe extern "C" {
        fn localtime_r(t: *const i64, out: *mut Tm) -> *mut Tm;
    }
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let mut tm = Tm { sec: 0, min: 0, hour: 0, mday: 0, mon: 0, year: 0, wday: 0, yday: 0, isdst: 0, gmtoff: 0, zone: std::ptr::null() };
    unsafe {
        localtime_r(&t, &mut tm);
    }
    format!("{:04}{:02}{:02}-{:02}{:02}{:02}", tm.year + 1900, tm.mon + 1, tm.mday, tm.hour, tm.min, tm.sec)
}

/// An audio tap thread: `pw-record` streams a source as s16 48 kHz (`tap.channels` interleaved) in 20 ms blocks. Each block updates the tap's peak and its 2 s ring; while a recording has asked for audio, blocks also go to its FIFO — starting with the ring's backlog from the wall time it named, so the audio lines up with the first frame — through an unbounded queue drained by its own thread, so a stalled FIFO (ffmpeg throttles audio to the video timeline) never stalls the capture: a stall here overflows pw-record's pipe and drops real samples, and dropped samples are a shorter audio timeline than the video's. `extra_args` picks the source: the default input, or the default sink's monitor. Ends with the stream.
fn start_audio_tap(shared: Arc<Shared>, which: fn(&Shared) -> &AudioTap, extra_args: &[&str], name: &'static str, send: Arc<dyn Fn(LiveMsg) + Send + Sync>) -> Option<std::thread::JoinHandle<()>> {
    let channels = which(&shared).channels;
    let mut cmd = std::process::Command::new("pw-record");
    cmd.args(extra_args)
        // 10 ms latency, not pw-record's 100 ms default: the recorder places audio by treating the ring's newest sample as "now", so the capture latency is an audio-EARLY bias in the file — and the meter's lag.
        .args(["--latency", "10ms", "--format", "s16", "--rate", "48000", "--channels", &channels.to_string(), "-"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    let mut child = die_with_parent(&mut cmd).spawn().ok()?;
    let mut out = child.stdout.take()?;
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            use std::io::Read;
            const RATE: usize = 48000;
            let block = RATE / 50 * channels; // 20 ms of samples
            let mut buf = vec![0u8; block * 2];
            let mut ticks = 0u32;
            let mut feed: Option<(PathBuf, std::sync::mpsc::Sender<Vec<u8>>, std::thread::JoinHandle<()>)> = None;
            let tap = which(&shared);
            while !shared.stop.load(Ordering::Relaxed) {
                if out.read_exact(&mut buf).is_err() {
                    break;
                }
                let now_ms = wall_ms();
                let samples: Vec<i16> = buf.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
                let peak = samples.iter().map(|v| (*v as i32).unsigned_abs()).max().unwrap_or(0) as f32 / 32768.;
                tap.peak.store(peak.to_bits(), Ordering::Relaxed);
                {
                    let mut ring = tap.ring.lock().unwrap();
                    ring.0.extend(samples.iter().copied());
                    while ring.0.len() > RATE * 2 * channels {
                        ring.0.pop_front();
                    }
                    ring.1 = now_ms;
                }
                let want = tap.feed.lock().unwrap().clone();
                match (&want, &mut feed) {
                    (Some((path, from_ms)), None) => {
                        // Backlog from the moment the first frame was captured (the ring's newest sample is "now"), whole frames of channels, then every block as it comes.
                        let backlog: Vec<u8> = {
                            let ring = tap.ring.lock().unwrap();
                            // WHY/PROOF: the requested start can predate the 2 s the ring holds (a slow encoder start, a wall-clock step) — n past the ring's length would underflow the skip.
                            let frames = (((ring.1 - from_ms) / 1000. * RATE as f64).round() as usize).min(ring.0.len() / channels);
                            let n = frames * channels;
                            ring.0.iter().skip(ring.0.len() - n).flat_map(|v| v.to_le_bytes()).collect()
                        };
                        let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
                        let fifo = path.clone();
                        let handle = std::thread::Builder::new()
                            .name(format!("{name}-feed"))
                            .spawn(move || {
                                // Blocking open: pairs with ffmpeg's read side. Then drain until the sender is dropped; closing the file is the encoder's EOF.
                                let Ok(mut f) = std::fs::OpenOptions::new().write(true).open(&fifo) else { return };
                                while let Ok(block) = rx.recv() {
                                    if f.write_all(&block).is_err() {
                                        break;
                                    }
                                }
                            })
                            .ok();
                        if let Some(h) = handle {
                            let _ = tx.send(backlog);
                            feed = Some((path.clone(), tx, h));
                        }
                    }
                    (Some(_), Some((_, tx, _))) => {
                        let _ = tx.send(buf.clone());
                    }
                    (None, Some(_)) => {
                        // Dropping the sender lets the feeder flush its queue and close the FIFO (EOF); don't wait on it here.
                        if let Some((_, tx, h)) = feed.take() {
                            drop(tx);
                            std::thread::spawn(move || {
                                let _ = h.join();
                            });
                        }
                    }
                    (None, None) => {}
                }
                // Frames drive repaints while the viewfinder runs; otherwise tick the UI at 5 Hz so the meters keep moving (the mic tap does the ticking).
                if channels == 1 && !shared.viewfinder.load(Ordering::Relaxed) {
                    ticks += 1;
                    if ticks % 10 == 0 {
                        send(LiveMsg::Level);
                    }
                }
            }
            if let Some((_, tx, h)) = feed.take() {
                drop(tx);
                let _ = h.join();
            }
            let _ = child.kill();
            let _ = child.wait();
            tap.peak.store(0, Ordering::Relaxed);
        })
        .ok()
}

/// The first MJPEG capture device, preferring one already at 3840×2160 (chameleon's rule); loopback devices are skipped.
pub fn find_device() -> Result<String, String> {
    use v4l::video::Capture;
    let mut paths: Vec<String> = std::fs::read_dir("/dev").map_err(|e| e.to_string())?.flatten().map(|e| e.path().to_string_lossy().into_owned()).filter(|p| p.starts_with("/dev/video")).collect();
    paths.sort();
    let mut fallback = None;
    for p in &paths {
        if p == LOOPBACK || p == "/dev/video11" {
            continue;
        }
        let Ok(dev) = v4l::Device::with_path(p) else { continue };
        let Ok(f) = Capture::format(&dev) else { continue };
        if f.fourcc == v4l::FourCC::new(b"MJPG") {
            if f.width as usize == WIDTH && f.height as usize == HEIGHT {
                return Ok(p.clone());
            }
            fallback.get_or_insert(p.clone());
        }
    }
    fallback.ok_or_else(|| "no MJPEG camera found under /dev/video*".to_string())
}

/// Find the camera, open it close-on-exec, set WIDTH×HEIGHT MJPG and map its buffers — [`start`]'s open, and the capture thread's reopen after the camera drops off the bus.
fn open_camera() -> Result<(String, v4l::io::mmap::Stream<'static>), String> {
    use v4l::video::Capture;
    let path = find_device()?;
    let mut dev = v4l::Device::with_path(&path).map_err(|e| format!("{path}: {e} (another process has the camera? `fuser {path}`)"))?;
    // Close-on-exec on the camera fd: every child we spawn (ffmpeg, pipewire, pw-record) would otherwise inherit it and keep the camera busy after we're gone — an orphaned pipewire from a killed session did exactly that (2026-09-17).
    {
        unsafe extern "C" {
            fn fcntl(fd: i32, cmd: i32, arg: i32) -> i32;
        }
        unsafe {
            fcntl(dev.handle().fd(), 2, 1); // F_SETFD, FD_CLOEXEC
        }
    }
    let mut fmt = Capture::format(&dev).map_err(|e| e.to_string())?;
    fmt.width = WIDTH as u32;
    fmt.height = HEIGHT as u32;
    fmt.fourcc = v4l::FourCC::new(b"MJPG");
    let fmt = Capture::set_format(&dev, &fmt).map_err(|e| e.to_string())?;
    if fmt.width as usize != WIDTH || fmt.height as usize != HEIGHT || fmt.fourcc != v4l::FourCC::new(b"MJPG") {
        return Err(format!("{path}: wanted {WIDTH}×{HEIGHT} MJPG, got {}×{} {}", fmt.width, fmt.height, String::from_utf8_lossy(&fmt.fourcc.repr)));
    }
    // Two buffers: the driver fills one while we process the other. One (chameleon's choice) drops every frame whose successor arrives mid-processing — measured ~10 of 15 fps kept with the recorder running.
    let stream = v4l::io::mmap::Stream::with_buffers(&mut dev, v4l::buffer::Type::VideoCapture, 2).map_err(|e| e.to_string())?;
    Ok((path, stream))
}

/// Start the capture thread. Returns once the device is open (errors here are immediate: no camera, wrong format); everything after is reported thru `send`.
pub fn start(shared: Arc<Shared>, send: impl Fn(LiveMsg) + Send + Sync + 'static) -> Result<std::thread::JoinHandle<()>, String> {
    let send: Arc<dyn Fn(LiveMsg) + Send + Sync> = Arc::new(send);
    use v4l::io::traits::CaptureStream;
    let (mut path, mut stream) = open_camera()?;

    // ffmpeg → loopback, exactly chameleon's invocation, at the size the camera's frames turn out to be (started on the first frame, restarted if the size changes). Absent loopback ⇒ viewfinder only.
    let loopback = |w: usize, h: usize| -> Option<std::process::Child> {
        if !std::path::Path::new(LOOPBACK).exists() {
            return None;
        }
        let size = format!("{w}x{h}");
        let mut cmd = std::process::Command::new("ffmpeg");
        cmd.args(["-loglevel", "error", "-fflags", "nobuffer", "-flags", "low_delay", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", &size, "-framerate", "15", "-color_range", "tv", "-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "gamma22", "-i", "pipe:0", "-f", "v4l2", "-pix_fmt", "yuv420p", "-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "gamma22", "-color_range", "tv", "-vsync", "0", LOOPBACK])
            .stdin(std::process::Stdio::piped())
            .stderr(std::process::Stdio::inherit());
        die_with_parent(&mut cmd).spawn().ok()
    };
    send(LiveMsg::Status(format!("live: {path} opened, waiting for its first frame")));

    std::thread::Builder::new()
        .name("opsin-live".into())
        .spawn(move || {
            // LUTs: camera code → linear u16 (gamma 2), and linear → loopback byte (gamma 1/2.4), as chameleon builds them.
            let lin_lut = frame_lin_lut();
            let enc_lut = stream_lut();
            // The frame's size is the camera's to say, frame by frame (Nick 2026-12-23: the SIGMA fp offers one mode over USB, "3840×2160 MJPG", and sends 1620×1080 3:2 inside it, with no way to change it from the computer): nothing here is sized until a frame has been decoded, and everything sized to it is rebuilt when it changes.
            let (mut fw, mut fh, mut n) = (0usize, 0usize, 0usize);
            let mut out: Vec<u8> = Vec::new();
            let mut ffmpeg: Option<std::process::Child> = None;
            let mut lin_buf: Vec<i32> = Vec::new();
            let mut codes_buf: Vec<u16> = Vec::new();
            let mut stdin: Option<std::process::ChildStdin> = None;
            // (x0, y0, w, h, rgba) in un-rotated frame coordinates, display-linear white=1.
            let mut overlay: Option<LiveOverlay> = None;
            #[cfg(feature = "calibrate")]
            let mut cal_settings: Option<chameleon::CurrentSettings> = None;
            #[cfg(feature = "calibrate")]
            let mut cal_info = webcam_raw_info(0, 0);
            let mut mic = AlignedMic::start(shared.av_delay_ms());
            send(LiveMsg::Status(match &mic {
                Some(m) if m.active() => format!("live: {path} → {LOOPBACK}; mic → \"opsin aligned mic\" (delayed to match)"),
                Some(_) => format!("live: {path} → {LOOPBACK}; aligned mic started but not found in the graph"),
                None => format!("live: {path} → {LOOPBACK}; no PipeWire — no aligned mic"),
            }));
            // Two taps: the RAW default input (the meter shows the level the aligned mic carries — it is that signal, delayed — and a recording wants the undelayed samples to place by wall time itself), and the default sink's monitor (the system audio).
            let _mic_tap = start_audio_tap(shared.clone(), |s| &s.mic, &["--target", "@DEFAULT_SOURCE@"], "opsin-mic", send.clone());
            let _sys_tap = start_audio_tap(shared.clone(), |s| &s.sys, &["-P", "{ stream.capture.sink = true }"], "opsin-sys", send.clone());
            let mut recorder: Option<Recorder> = None;
            // Recording clock: the wall time the next output frame is due; frames are duplicated or dropped to hold exactly 15 fps, so the file's frame index IS time.
            let mut rec_next_due = 0f64;
            const FRAME_MS: f64 = 1000. / REC_FPS as f64;
            let runtime = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
            let (mic_fifo, sys_fifo) = (runtime.join("opsin-rec-mic.fifo"), runtime.join("opsin-rec-sys.fifo"));
            // The per-frame pass on its own pool, sized to leave the encoders room (see REC_ENCODE).
            let pool = rayon::ThreadPoolBuilder::new().num_threads(12).thread_name(|i| format!("opsin-live-{i}")).build().expect("live pool");
            // yuv420p planes for both ffmpegs (limited range, BT.2020 non-constant luminance): half the bytes of rgb24, and no swscale on the far side — ffmpeg's rgb→yuv conversion is single-threaded and at 4K it was the bottleneck of both the loopback and the recorder.
            let mut yuv: Vec<u8> = Vec::new();
            let mut frame_no = 0u64;
            // The last unusable frame size reported, so a camera sending one says so once rather than every frame.
            let mut bad_size: Option<(usize, usize)> = None;
            'capture: while !shared.stop.load(Ordering::Relaxed) {
                // Recording requests from the UI: a new path starts (or replaces) a recording, None ends it.
                {
                    let want = shared.record.lock().unwrap().clone();
                    match (want, recorder.as_ref().map(|r| r.path.clone())) {
                        (Some(p), cur) if cur.as_ref() != Some(&p) && n > 0 => {
                            if let Some(r) = recorder.take() {
                                r.finish();
                            }
                            match Recorder::start(&p, &mic_fifo, &sys_fifo, fw, fh) {
                                Ok(r) => {
                                    shared.rec_frames.store(0, Ordering::Relaxed);
                                    // The first frame is due now; its audio starts at the moment that frame was captured: now − opsin's pipe − the camera's own latency (the operator's constant less the downstream part, which doesn't apply to a file).
                                    let now = wall_ms();
                                    rec_next_due = now;
                                    // WHY/PROOF: extra_ms is the operator's constant (keys or the saved matrix) and can sit under the downstream share — the u32 subtraction underflows.
                                    let cam_ms = shared.extra_ms.load(Ordering::Relaxed).saturating_sub(DOWNSTREAM_MS) as f64;
                                    let pipe_ms = shared.pipe_ms10.load(Ordering::Relaxed) as f64 / 10.;
                                    let from = now - pipe_ms - cam_ms;
                                    *shared.mic.feed.lock().unwrap() = Some((mic_fifo.clone(), from));
                                    *shared.sys.feed.lock().unwrap() = Some((sys_fifo.clone(), from));
                                    send(LiveMsg::Status(format!("live: recording → {}", p.display())));
                                    recorder = Some(r);
                                }
                                Err(e) => {
                                    *shared.record.lock().unwrap() = None;
                                    send(LiveMsg::Status(format!("live: record failed: {e}")));
                                }
                            }
                        }
                        (None, Some(_)) => {
                            if let Some(r) = recorder.take() {
                                let p = r.path.clone();
                                let dropped = r.dropped.load(Ordering::Relaxed);
                                *shared.mic.feed.lock().unwrap() = None;
                                *shared.sys.feed.lock().unwrap() = None;
                                r.finish();
                                send(LiveMsg::Status(if dropped > 0 { format!("live: recording saved → {} ({dropped} frames dropped: encoder fell behind — duplicated in the file, timing intact)", p.display()) } else { format!("live: recording saved → {}", p.display()) }));
                            }
                        }
                        _ => {}
                    }
                }
                let (mjpeg, meta) = match stream.next() {
                    Ok(f) => f,
                    Err(e) => {
                        // A replugged camera comes back on a NEW node and leaves this fd on the deleted one: every dequeue fails at once, forever. That was a `continue` — a 100% spin behind a black viewfinder (2026-11-04). Drop the dead stream (ENODEV, which its Drop ignores) and reopen whatever camera is there, once a second, until it answers or live is stopped.
                        send(LiveMsg::Status(format!("live: {path} lost ({e}) — waiting for the camera")));
                        drop(stream);
                        loop {
                            if shared.stop.load(Ordering::Relaxed) {
                                break 'capture;
                            }
                            std::thread::sleep(std::time::Duration::from_secs(1));
                            if let Ok((p, s)) = open_camera() {
                                (path, stream) = (p, s);
                                break;
                            }
                        }
                        send(LiveMsg::Status(format!("live: {path} → {LOOPBACK} (camera back)")));
                        continue;
                    }
                };
                let captured_ms = meta.timestamp.sec as f64 * 1e3 + meta.timestamp.usec as f64 / 1e3;
                let options = zune_core::options::DecoderOptions::default().jpeg_set_out_colorspace(zune_core::colorspace::ColorSpace::RGB);
                let mut dec = zune_jpeg::JpegDecoder::new_with_options(std::io::Cursor::new(mjpeg), options);
                let Ok(px) = dec.decode() else { continue };
                let got = dec.dimensions().unwrap_or((0, 0));
                // WHY/PROOF: the frame is the camera's JPEG, external input: the 4:2:0 planes the stream and a recording take pair pixels 2×2, so an odd side has no plane to go to (the chroma rows would run short and the slices panic), and a decode whose length is not its stated size would index past the buffer.
                if got.0 == 0 || got.1 == 0 || got.0 % 2 != 0 || got.1 % 2 != 0 || px.len() != got.0 * got.1 * 3 {
                    if bad_size != Some(got) {
                        bad_size = Some(got);
                        send(LiveMsg::Status(format!("live: {path} sends {}×{} frames ({} bytes decoded), which opsin cannot use: both sides must be even", got.0, got.1, px.len())));
                    }
                    continue;
                }
                bad_size = None;
                if got != (fw, fh) {
                    // A new size (the first frame's, or the camera changed mode): the buffers, the loopback stream and the scan are all per size. A recording is one size for its whole file, so one in progress ends here, said.
                    (fw, fh) = got;
                    n = fw * fh;
                    out = vec![0u8; n * 3];
                    yuv = vec![0u8; n * 3 / 2];
                    overlay = None;
                    #[cfg(feature = "calibrate")]
                    {
                        cal_info = webcam_raw_info(fw, fh);
                    }
                    drop(stdin.take());
                    if let Some(mut f) = ffmpeg.take() {
                        let _ = f.kill();
                        let _ = f.wait();
                    }
                    ffmpeg = loopback(fw, fh);
                    stdin = ffmpeg.as_mut().and_then(|f| f.stdin.take());
                    let mut status = match &ffmpeg {
                        Some(_) => format!("live: {path} {fw}×{fh} → {LOOPBACK}"),
                        None => format!("live: {path} {fw}×{fh} (no {LOOPBACK} — viewfinder only; load v4l2loopback for a virtual camera)"),
                    };
                    if let Some(r) = recorder.take() {
                        *shared.mic.feed.lock().unwrap() = None;
                        *shared.sys.feed.lock().unwrap() = None;
                        status = format!("{status}; recording ended at the size change → {}", r.path.display());
                        r.finish();
                        *shared.record.lock().unwrap() = None;
                    }
                    send(LiveMsg::Status(status));
                }

                #[cfg(feature = "calibrate")]
                if shared.scan_requested.swap(false, Ordering::Relaxed) {
                    if cal_settings.is_none() {
                        let (ok, s) = chameleon::get_settings();
                        if ok {
                            cal_settings = Some(s);
                        }
                    }
                    let result = match &cal_settings {
                        None => Err("chameleon settings unavailable (~/.config/Verichrome/settings.cfg)".to_string()),
                        Some(settings) => {
                            let mut linear = scan_input(&px);
                            match chameleon::scan_target(&mut chameleon::ImageData::F32Data(&mut linear), &mut cal_info, settings, true) {
                                Some((_, _, _, report, warning, live, cal)) => {
                                    // chameleon live's normalization: white to the weakest row, then the green row pulled to 0.8.
                                    let m = &mut cal_info.cam2terminal9;
                                    let wr = m[0] + m[1] + m[2];
                                    let wg = m[3] + m[4] + m[5];
                                    let wb = m[6] + m[7] + m[8];
                                    let scale = 1. / wr.min(wg).min(wb);
                                    for v in m.iter_mut() {
                                        *v *= scale;
                                    }
                                    for v in &mut m[3..6] {
                                        *v *= 0.8;
                                    }
                                    {
                                        let mut s = shared.matrix.lock().unwrap();
                                        for r in 0..3 {
                                            for c in 0..3 {
                                                s[r][c] = m[r * 3 + c];
                                            }
                                            s[r][3] = 1.;
                                        }
                                    }
                                    if let Some(lo) = live {
                                        overlay = Some(live_overlay(&lo, settings, fw, fh));
                                        shared.overlay_frames.store(45, Ordering::Relaxed);
                                    }
                                    let readout = match cal {
                                        Some(c) => format!("cal: gamma {:.2}  IR {:+.1}% {:+.1}% {:+.1}%  UV {:.1}%  target #{} life {:.0}%{}", c.gamma, c.ir[0] * 100., c.ir[1] * 100., c.ir[2] * 100., c.uv * 100., c.serial, c.life * 100., if c.warning.is_empty() { String::new() } else { format!("  ⚠ {}", c.warning.trim()) }),
                                        None => "cal: scanned".to_string(),
                                    };
                                    let mut text: String = report.iter().map(|s| s.to_string()).collect();
                                    text.push_str(&warning);
                                    Ok(ScanReport { readout, report: text })
                                }
                                None => Err(format!("scan rejected: {}", chameleon::get_last_scan_error().unwrap_or_else(|| "no target found".into()))),
                            }
                        }
                    };
                    send(LiveMsg::Scan(result));
                }

                let m = shared.applied();
                let clip = shared.clip.load(Ordering::Relaxed);
                let ev_gain = f32::from_bits(shared.ev_gain.load(Ordering::Relaxed));
                let hdr = shared.hdr.load(Ordering::Relaxed);
                let show_overlay = shared.overlay_frames.load(Ordering::Relaxed) > 0;
                if show_overlay {
                    shared.overlay_frames.fetch_sub(1, Ordering::Relaxed);
                }
                let want_frame = shared.viewfinder.load(Ordering::Relaxed) && !shared.frame_pending.load(Ordering::Relaxed);
                // Full-resolution viewfinder. The buffers are reused across frames and only taken (moved out, reallocated lazily next frame) when the UI wants one; no per-row allocation.
                if want_frame {
                    lin_buf.resize(n * 3, 0);
                    codes_buf.resize(n * 3, 0);
                }
                use rayon::prelude::*;
                let row_w = fw * 3;
                // One parallel pass over output rows (turned 180° when the camera is mounted upside down — read once per frame, so a Flip lands on a frame boundary): linearize, overlay, matrix, then the loopback byte; the viewfinder rows (when wanted) are written in the same pass from the same linear values.
                let turn = shared.turn.load(Ordering::Relaxed);
                let work = |h: usize, orow: &mut [u8], lrow: Option<&mut [i32]>, crow: Option<&mut [u16]>| {
                    let (mut lrow, mut crow) = (lrow, crow);
                    for w in 0..fw {
                        let (sh, sw) = if turn { (fh - 1 - h, fw - 1 - w) } else { (h, w) };
                        let s = (sh * fw + sw) * 3;
                        let (mut r, mut g, mut b) = (lin_lut[px[s] as usize] as f32, lin_lut[px[s + 1] as usize] as f32, lin_lut[px[s + 2] as usize] as f32);
                        let mut light = [0u16; 3];
                        if show_overlay {
                            if let Some(o) = &overlay {
                                if sw >= o.x0 && sw < o.x0 + o.w && sh >= o.y0 && sh < o.y0 + o.h {
                                    let p = (sh - o.y0) * o.w + (sw - o.x0);
                                    let (ov, i) = (&o.rgba, p * 4);
                                    let a = ov[i + 3];
                                    if a > 0. {
                                        r = ov[i] * 65535. * a + r * (1. - a);
                                        g = ov[i + 1] * 65535. * a + g * (1. - a);
                                        b = ov[i + 2] * 65535. * a + b * (1. - a);
                                    }
                                    light = o.light[p];
                                }
                            }
                        }
                        let (tr, tg, tb) = (m[0] * r + m[1] * g + m[2] * b, m[3] * r + m[4] * g + m[5] * b, m[6] * r + m[7] * g + m[8] * b);
                        let enc = |v: f32, e: u16| stream_byte(v, e, ev_gain, clip, hdr, &enc_lut);
                        orow[w * 3] = enc(tr, light[0]);
                        orow[w * 3 + 1] = enc(tg, light[1]);
                        orow[w * 3 + 2] = enc(tb, light[2]);
                        if let Some(l) = lrow.as_deref_mut() {
                            l[w * 3] = tr as i32;
                            l[w * 3 + 1] = tg as i32;
                            l[w * 3 + 2] = tb as i32;
                        }
                        if let Some(c) = crow.as_deref_mut() {
                            c[w * 3] = px[s] as u16;
                            c[w * 3 + 1] = px[s + 1] as u16;
                            c[w * 3 + 2] = px[s + 2] as u16;
                        }
                    }
                };
                pool.install(|| {
                    if want_frame {
                        out.par_chunks_mut(row_w).zip(lin_buf.par_chunks_mut(row_w)).zip(codes_buf.par_chunks_mut(row_w)).enumerate().for_each(|(h, ((orow, lrow), crow))| work(h, orow, Some(lrow), Some(crow)));
                    } else {
                        out.par_chunks_mut(row_w).enumerate().for_each(|(h, orow)| work(h, orow, None, None));
                    }
                    rgb_to_yuv420(&out, &mut yuv, fw, fh);
                });
                if let Some(s) = stdin.as_mut() {
                    if s.write_all(&yuv).is_err() {
                        stdin = None;
                        send(LiveMsg::Status(format!("live: {LOOPBACK} stream ended — viewfinder only")));
                    }
                }
                if let Some(r) = recorder.as_mut() {
                    // CFR conform on the wall clock: this frame stands for every output slot that has come due (a slow camera duplicates), and none if its slot hasn't (a fast one drops).
                    let now = wall_ms();
                    let mut ok = true;
                    let mut slots = 0;
                    while rec_next_due <= now + FRAME_MS / 2. && ok {
                        ok = r.write(&yuv);
                        if ok {
                            shared.rec_frames.fetch_add(1, Ordering::Relaxed);
                        }
                        rec_next_due += FRAME_MS;
                        slots += 1;
                        if slots >= 4 && rec_next_due < now - FRAME_MS * 4. {
                            // Far behind (the encoder stalled): resync rather than flood the queue with duplicates that would only be dropped.
                            rec_next_due = now;
                        }
                    }
                    if !ok {
                        let p = r.path.clone();
                        *shared.mic.feed.lock().unwrap() = None;
                        *shared.sys.feed.lock().unwrap() = None;
                        recorder.take().unwrap().finish();
                        *shared.record.lock().unwrap() = None;
                        send(LiveMsg::Status(format!("live: recording ended (encoder closed) → {}", p.display())));
                    }
                }
                // opsin's share of the A/V delay: capture stamp → handed to ffmpeg. EMA so the readout doesn't flicker; a nonsense stamp (a driver on another clock) is ignored.
                let pipe = monotonic_ms() - captured_ms;
                if pipe > 0. && pipe < 2000. {
                    let prev = shared.pipe_ms10.load(Ordering::Relaxed) as f64 / 10.;
                    let ema = if prev == 0. { pipe } else { prev * 0.9 + pipe * 0.1 };
                    shared.pipe_ms10.store((ema * 10.) as u32, Ordering::Relaxed);
                }
                frame_no += 1;
                if frame_no % 30 == 0 {
                    if let Some(m) = mic.as_mut() {
                        m.set_delay(shared.av_delay_ms());
                    }
                }
                if want_frame {
                    shared.frame_pending.store(true, Ordering::Relaxed);
                    let emissive = overlay.as_ref().filter(|_| show_overlay).map(|o| o.vf[turn as usize].clone());
                    send(LiveMsg::Frame(Frame { w: fw, h: fh, lin: std::mem::take(&mut lin_buf), codes: std::mem::take(&mut codes_buf), emissive }));
                }
            }
            drop(stdin);
            if let Some(r) = recorder.take() {
                *shared.mic.feed.lock().unwrap() = None;
                *shared.sys.feed.lock().unwrap() = None;
                r.finish();
            }
            drop(mic);
            if let Some(mut f) = ffmpeg.take() {
                let _ = f.kill();
                let _ = f.wait();
            }
        })
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod light_tests {
    use super::*;

    /// The stream adds the logo's light after EV, clip and rolloff: light lands at exactly its own byte over black whatever the exposure, and a lit channel never trips the clip indicator.
    #[test]
    fn stream_light_lands_at_its_own_value() {
        let lut = stream_lut();
        for ev in [0.0625f32, 1., 16.] {
            for hdr in [false, true] {
                for clip in [false, true] {
                    assert_eq!(stream_byte(0., 65535, ev, clip, hdr, &lut), 255, "white light at ev {ev} hdr {hdr} clip {clip}");
                    assert_eq!(stream_byte(0., 20000, ev, clip, hdr, &lut), lut[20000], "grey light moved at ev {ev} hdr {hdr}");
                }
            }
        }
        // Unlit, the boundary is unchanged: overs flag under the clip indicator, and clamp without it.
        assert_eq!(stream_byte(70000., 0, 1., true, false, &lut), lut[0]);
        assert_eq!(stream_byte(70000., 0, 1., false, false, &lut), 255);
    }

    /// The mount survives the file both ways, beside the matrix and the A/V constant; a file written before the Flip pill (no `turn_180`) reads as turned, the mount live always assumed.
    #[test]
    fn turn_round_trips_in_the_config() {
        let parse = |sec: vsf::VsfSection| {
            let bytes = sec.encode();
            let mut ptr = 0;
            vsf::VsfSection::parse(&bytes, &mut ptr).unwrap()
        };
        let m: Vec<f32> = (0..9).map(|i| i as f32).collect();
        for turn in [false, true] {
            let back = parse(config_section(Some(m.clone()), 123, turn));
            assert_eq!(turn_of(Some(&back)), turn);
            assert!(matches!(back.get_field("matrix").and_then(|f| f.values.first()), Some(vsf::VsfType::t_f5(t)) if t.data == m));
            assert!(matches!(back.get_field("av_extra_ms").and_then(|f| f.values.first()), Some(vsf::VsfType::u5(123))));
        }
        let mut old = vsf::VsfSection::new("colour_matrix");
        old.add_field("matrix", vsf::VsfType::t_f5(vsf::Tensor::new(vec![3, 3], m)));
        assert!(turn_of(Some(&parse(old))));
        assert!(turn_of(None));
    }

    /// The viewfinder shows the frame turned 180°: the light must land on the same scene pixel there as in the stream.
    #[cfg(feature = "calibrate")]
    #[test]
    fn viewfinder_light_turns_with_the_frame() {
        let (x0, y0, w, h) = (10, 20, 3, 2);
        let light: Vec<[u16; 3]> = (0..w * h).map(|i| [i as u16 + 1; 3]).collect();
        let vf = viewfinder_light(WIDTH, HEIGHT, x0, y0, w, h, &light);
        for sy in y0..y0 + h {
            for sx in x0..x0 + w {
                assert_eq!(vf.at(WIDTH - 1 - sx, HEIGHT - 1 - sy), light[(sy - y0) * w + (sx - x0)], "source ({sx},{sy})");
            }
        }
        assert_eq!(vf.at(0, 0), [0; 3]);
    }
}

#[cfg(all(test, feature = "calibrate"))]
mod overlay_tests {
    use super::*;

    /// Live's overlay must land on the frame it was solved from. A real target (chameleon's Colour.dng, rendered to an 8-bit gamma-2 4K frame the way a webcam delivers it) goes through live's own scan input, RawInfo, warp, bin and composite units; the patch wedges sit on their own patches, so they must agree. chameleon's white-level guard was `.max(1.0)`, a ceiling on this 0..1 input, and ran the overlay log2(1/white) stops hot (Nick 2026-10-07: "still at least a stop bright... this is on live").
    #[test]
    fn live_overlay_lands_on_the_frame() {
        let src = std::path::Path::new("/mnt/Harbor/Code/chameleon/Colour.dng");
        if !src.exists() {
            return;
        }
        let (ok, settings) = chameleon::get_settings();
        if !ok {
            return;
        }
        let dec = crate::convert::load_any(src).unwrap();
        let (w, h, lin) = crate::convert::to_linear(&dec).unwrap();
        let mut sorted = lin.clone();
        sorted.sort();
        // Expose so the brightest patches sit well under sensor white — the case the old guard got wrong.
        let k = 0.6 * 65535. / sorted[sorted.len() * 995 / 1000].max(1) as f32;
        let mut px = vec![0u8; WIDTH * HEIGHT * 3];
        for y in 0..h.min(HEIGHT) {
            for x in 0..w.min(WIDTH) {
                for c in 0..3 {
                    let v = (lin[(y * w + x) * 3 + c] as f32 * k / 65535.).clamp(0., 1.);
                    px[(y * WIDTH + x) * 3 + c] = (v.sqrt() * 255.).round() as u8;
                }
            }
        }
        let mut cal_info = webcam_raw_info(WIDTH, HEIGHT);
        let mut linear = scan_input(&px);
        let r = chameleon::scan_target(&mut chameleon::ImageData::F32Data(&mut linear), &mut cal_info, &settings, true);
        let (_, _, _, _, _, live, _) = r.expect("scan");
        let lo = live.expect("overlay");
        let o = live_overlay(&lo, &settings, WIDTH, HEIGHT);
        let (x0, y0, ow, oh, rgba) = (o.x0, o.y0, o.w, o.h, &o.rgba);
        // The logo is light, not paint: its cell is TRUE black in the scene raster, and the light beside it is white text at exactly 65535 somewhere plus a rail at exactly 65535 in one channel somewhere, each normalized on the frame pixels the stream shows.
        let lit: Vec<usize> = (0..o.light.len()).filter(|&p| o.light[p] != [0; 3]).collect();
        assert!(!lit.is_empty(), "no logo light");
        for &p in &lit {
            let i = p * 4;
            if rgba[i + 3] > 0.999 {
                assert!(rgba[i..i + 3].iter().all(|&v| v == 0.), "logo cell not true black at {p}: {:?}", &rgba[i..i + 4]);
            }
        }
        assert!(o.light.iter().any(|c| *c == [65535; 3]), "the wordmark never reaches display white");
        assert!(o.light.iter().any(|c| c.contains(&65535) && c.iter().any(|&v| v < 65000)), "the rail never reaches white in a channel");
        // And the stream shows the white text at full white at any exposure.
        let lut = stream_lut();
        for ev in [0.25f32, 4.] {
            assert_eq!(stream_byte(0., 65535, ev, false, true, &lut), 255);
        }
        if let Some(dir) = std::env::var_os("OV_DUMP") {
            // The overlay rect as the stream encodes it (identity matrix, ev 1, no rolloff): scene overlay composited before, logo light added last.
            let lin_lut = frame_lin_lut();
            let mut out = format!("P6\n{ow} {oh}\n255\n").into_bytes();
            for sy in y0..y0 + oh {
                for sx in x0..x0 + ow {
                    let p = (sy - y0) * ow + (sx - x0);
                    let s = (sy.min(HEIGHT - 1) * WIDTH + sx.min(WIDTH - 1)) * 3;
                    let a = rgba[p * 4 + 3];
                    for c in 0..3 {
                        let v = rgba[p * 4 + c] * 65535. * a + lin_lut[px[s + c] as usize] as f32 * (1. - a);
                        out.push(stream_byte(v, o.light[p][c], 1., false, false, &lut));
                    }
                }
            }
            std::fs::write(std::path::Path::new(&dir).join("live_logo.ppm"), out).unwrap();
        }
        let lin_lut = frame_lin_lut();
        let (mut near, mut over, mut n) = (0usize, 0usize, 0usize);
        for sy in y0..(y0 + oh).min(HEIGHT) {
            for sx in x0..(x0 + ow).min(WIDTH) {
                let i = ((sy - y0) * ow + (sx - x0)) * 4;
                let s = (sy * WIDTH + sx) * 3;
                let cap: f32 = (0..3).map(|c| lin_lut[px[s + c] as usize] as f32).sum();
                let o: f32 = (0..3).map(|c| rgba[i + c] * 65535.).sum();
                if rgba[i + 3] < 0.999 || cap < 0.02 * 65535. || o <= 0. {
                    continue;
                }
                let stops = (o / cap).log2();
                n += 1;
                near += (stops.abs() < 1.) as usize;
                over += (stops > 3.) as usize;
            }
        }
        assert!(n > 1000, "too few comparable pixels: {n}");
        assert!(near * 10 > n * 4, "only {near}/{n} overlay pixels within a stop of the frame");
        assert!(over * 50 < n, "{over}/{n} overlay pixels more than 3 stops OVER the frame");
    }

    /// The stream's planes at the size the SIGMA fp really sends (1620×1080, 3:2): every Y, Cb and Cr sample is written, a grey frame is grey (chroma at 128) and luma lands where its byte says, at a size other than the 3840×2160 the driver names.
    #[test]
    fn yuv_planes_follow_the_frames_own_size() {
        let (w, h) = (1620usize, 1080usize);
        let rgb = vec![200u8; w * h * 3];
        let mut yuv = vec![0u8; w * h * 3 / 2];
        rgb_to_yuv420(&rgb, &mut yuv, w, h);
        let y = 16 + ((200 * ((219 * 65536) / 255)) >> 16) as u8;
        assert!(yuv[..w * h].iter().all(|&v| v == y || v == y - 1), "luma: {} for a byte of 200, wanted {y}", yuv[0]);
        assert!(yuv[w * h..].iter().all(|&v| v == 128), "a grey frame carries chroma");
    }
}
