//! Image loading + VSF conversion, used by the viewer. `load_any` decodes any supported source (VSF-Image passthrough, or camera RAW/DNG via limbus) into a [`Decoded`] — a `SpectralImage` carrying its own tiered colour_profile; `to_linear` renders it, deriving the display matrix from that profile and baking the debayer bin + matrix into one integer pass (signed output); `write_vsf` saves the image.
//!
//! Colour, per the VERICHROME IDT taxonomy: the DNG path is an **Absolute IDT** — camera → XYZ → linear **VSF RGB** by straight matrix inversion, illuminant cast preserved, no chromatic adaptation (that's a Creative IDT and not welcome here). The STORED reference is VSF RGB (spectral 703/523/462nm primaries, Illuminant E) — never Rec.2020 or XYZ, which are display/rendering targets resolved at read time. **Relative (DSR)** rendering comes from a chameleon magic-9 when one exists for the source — that entry just gets elected first. The monitor is assumed Rec.2020 primaries / gamma-2 — an assumption that lives at DISPLAY (concatenation `VSF_RGB2REC2020 × stored`), NOT in the stored file. Sources without any matrix render raw-camera.
//!
//! Matrix convention: opsin stays row-major throughout (row = output channel, `m[out*3 + in]`), matching the DNG ColorMatrix spec and this crate's `inv3`/`matmul3`/`build_coefs`. vsf::colour stores the SAME matrices column-major, so its numeric constants are pulled in via the `t3` transpose — one source of truth for the primaries, no convention clash.

use rayon::prelude::*;
use std::path::Path;
use vsf::spectral_image::{ColourProfile, IdtClass, PlaneLayout, ProfileEntry, ProfileTier, Provenance, SpectralChannel, SpectralImage, Transfer, ViewOp, ViewTransform};
use vsf::{BitPackedTensor, Tensor};

/// Is `path` a file the viewer lists for arrow navigation? Decided by its first bytes ([`crate::sniff`]), never its name: a file whose bytes carry a signature we decode. A file with no signature still OPENS (the headerless guesser takes it) — it just isn't swept up when arrowing thru a folder of images.
pub fn is_supported(path: &Path) -> bool {
    matches!(crate::sniff::sniff_path(path), Some(k) if k != crate::sniff::Kind::Unknown)
}

/// A decoded image ready to render: the spectral data, carrying its own tiered [`vsf::spectral_image::ColourProfile`] in `img.profile` (`None` ⇒ the samples ARE VSF RGB: untagged data is VSF RGB by specification, so absence is a complete statement, not a gap, and it renders thru the identity with Illuminant E as its white). The display matrix is derived from the profile at render time — nothing display-space is stored.
#[derive(Clone)]
pub struct Decoded {
    pub img: SpectralImage,
    /// The writer's declared opening gain, in stops — DNG `BaselineExposure` (tag 50730), which lumis writes with its on-screen display gain so a converter opens the frame at the brightness it was graded at. NOT the operator's exposure: this is the file's own statement about how it should be rendered, a hue-free scalar and so a Technical IDT by the VERICHROME taxonomy. It is applied with the rest of the characterization in `display_matrix` and DERIVED FRESH every render, never folded into the slider — if the slider absorbed it, an export would record `baseline + operator` and the next open would apply the baseline again on top, doubling it every round trip.
    pub baseline_ev: f32,
    /// The SOURCE file's sample depth, which is not `img.bit_depth()`. Every display-referred ingest expands its samples into linear u16 and packs the plane at 16, so the stored depth describes opsin's buffer, not the file — an 8-bit WebP would otherwise report itself as 16-bit in the HUD (Nick 2026-09-22: "it says 16 bit planar, and it's 8 bit three channel"). The plane's depth still drives the histogram, which reads actual stored counts; this is for the reading shown to the operator.
    pub src_bits: u8,
    /// The maker's recommended crop, `[x0, y0, x1, y1)` in SENSOR pixel coordinates (the stored plane's own grid) — DNG `DefaultCropOrigin`/`DefaultCropSize` offset by `ActiveArea`, or a camera's published crop (a CR2's 5472×3648 inside its 5568×3708 sensor). A suggestion, never applied: the plane and the view show everything recorded, masked borders included, and the crop tool starts here when switched on (Nick 2026-10-08: "show the full area… when you press the crop button it auto-sizes to the suggested manufacturer crop").
    pub crop_hint: Option<[usize; 4]>,
    /// The capture facts — the exposure triangle, optics, when and where, body and lens — read from the source's headers at ingest (EXIF/DNG) or carried by a VSF visual. `baseline` is mirrored in `baseline_ev` above. What a VSF convert keeps that a DNG→JPEG loses.
    pub capture: vsf::visual::Capture,
    /// Foreign metadata carried verbatim across a VSF convert: XMP packet, ICC bytes, the source's profile name and calibration signature.
    pub foreign: vsf::visual::Foreign,
    /// The camera's spectral response under its calibration light, when the source carried one (a VSF `characterization`, or a pasted DNG's `verichrome:` XMP) — the Relative IDT's stored half.
    pub response: Option<vsf::visual::SpectralResponse>,
    /// Free text the source carries — a visual's `text` (lumis writes its exposure provenance there) — kept across a convert.
    pub text: String,
    /// The observer the characterization's matrices target, as the source names it (`cie1931`, `cvrl2006`); empty when unstated.
    pub observer: String,
}

/// Transpose a 3×3 — bridges vsf::colour's column-major storage to opsin's row-major convention. const so the bridged constants are compile-time.
const fn t3(m: [f32; 9]) -> [f32; 9] {
    [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
}

/// The identity camera→VSF-RGB matrix: what renders samples that already are VSF RGB, and the matrix of an `Assumed` entry for a camera nobody characterized.
const IDENTITY3: [f32; 9] = [1., 0., 0., 0., 1., 0., 0., 0., 1.];

/// CIE XYZ → linear VSF RGB (row-major), from vsf's authoritative constant. The stored characterization target: spectral 703/523/462nm primaries, Illuminant E white.
const XYZ_TO_VSF_RGB: [f32; 9] = t3(vsf::colour::XYZ2VSF_RGB);

/// linear VSF RGB → linear Rec.2020 (row-major) — the DISPLAY concatenation applied to the stored camera→VSF-RGB matrix. Never stored; the monitor assumption lives only here.
const VSF_RGB_TO_REC2020: [f32; 9] = t3(vsf::colour::VSF_RGB2REC2020);

pub(crate) fn matmul3(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    let mut m = [0f32; 9];
    for r in 0..3 {
        for c in 0..3 {
            m[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
        }
    }
    m
}

pub(crate) fn inv3(m: &[f32; 9]) -> Option<[f32; 9]> {
    let det = m[0] * (m[4] * m[8] - m[5] * m[7])
        - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1. / det;
    Some([
        (m[4] * m[8] - m[5] * m[7]) * inv_det,
        (m[2] * m[7] - m[1] * m[8]) * inv_det,
        (m[1] * m[5] - m[2] * m[4]) * inv_det,
        (m[5] * m[6] - m[3] * m[8]) * inv_det,
        (m[0] * m[8] - m[2] * m[6]) * inv_det,
        (m[2] * m[3] - m[0] * m[5]) * inv_det,
        (m[3] * m[7] - m[4] * m[6]) * inv_det,
        (m[1] * m[6] - m[0] * m[7]) * inv_det,
        (m[0] * m[4] - m[1] * m[3]) * inv_det,
    ])
}

/// EXIF LightSource code → CIE XYZ whitepoint (Y = 1). The codes DNG CalibrationIlluminant tags actually use; anything unrecognised (including 0 = absent) assumes D65 — the same scene-illuminant assumption as the Rec.2020 monitor target.
fn illuminant_xyz(code: u16) -> [f32; 3] {
    match code {
        2 | 17 => [1.09850, 1., 0.35585],  // tungsten / Standard A
        20 => [0.95682, 1., 0.92149],      // D55
        22 => [0.94972, 1., 1.22638],      // D75
        23 => [0.96422, 1., 0.82521],      // D50
        _ => [0.95047, 1., 1.08883],       // D65 / daylight / default
    }
}

/// A single Absolute entry: `matrix` takes camera → linear VSF RGB, `tier` says how it was come by, `illuminant` is the scene white the display scalar is derived from.
fn absolute_entry(matrix: [f32; 9], source: &str, tier: ProfileTier, illuminant: u16) -> ProfileEntry {
    ProfileEntry { matrix, source: source.to_string(), class: IdtClass::Absolute, tier, illuminant, transfer: Transfer::Linear, scale: None }
}

/// A profile of one entry, targeting VSF RGB, with no DNG matrices, patches or calibration riding along.
fn single_entry_profile(entry: ProfileEntry) -> ColourProfile {
    ColourProfile { target: "vsf_rgb".to_string(), entries: vec![entry], dng_colormatrix: [None, None], patches: None, cal: None }
}

/// **Absolute IDT** characterization from a DNG colour matrix (`XYZ → camera`): camera → XYZ → linear **VSF RGB**, straight inversion, NO chromatic adaptation and NO scaling — the scene illuminant's cast is preserved as captured, per the VERICHROME taxonomy (chromatic adaptation / "white balance" is a Creative IDT). The matrix is stored unscaled; the illuminant code rides alongside so display can re-derive an exposure scalar. `None` if the matrix is singular. `source` names which DNG matrix this came from. Is the file's matrix a chameleon IDT? Three ways to know: named so ("Verichrome scene-relative IDT", chameleon's own DNG); a `CameraCalibrationSignature` beginning "VERICHROME" (the appended-IFD paste, `idt.rs`) whose XMP doesn't say the pasted IDT was merely a `model`-tier transplant; or the OLD in-place paste's signature — ONE matrix in every ColorMatrix slot at D50, which a factory pair never has. The identity sentinel (an uncalibrated lumis frame) is never one.
pub(crate) fn chameleon_idt(cm1: Option<[f32; 9]>, ill1: u16, cm2: Option<[f32; 9]>, named_verichrome: bool, uncalibrated: bool, signed: bool, xmp_tier: Option<&str>) -> bool {
    named_verichrome
        || (signed && xmp_tier != Some("model"))
        || (!uncalibrated
            && match (cm1, cm2) {
                (Some(a), Some(b)) => a == b,
                (Some(_), None) => ill1 == 23,
                _ => false,
            })
}

pub(crate) fn derive_profile(cm: [f32; 9], illuminant: u16, source: &str) -> Option<ProfileEntry> {
    let cam_to_xyz = inv3(&cm)?;
    let matrix = matmul3(&XYZ_TO_VSF_RGB, &cam_to_xyz);
    Some(ProfileEntry {
        matrix,
        source: source.to_string(),
        class: IdtClass::Absolute,
        tier: ProfileTier::Model,
        illuminant,
        transfer: Transfer::Linear,
        scale: None,
    })
}

/// The display matrix for an image: `VSF_RGB2REC2020 × (camera→VSF RGB)`, then normalized so the scene white lands at display peak 1 (a legally-exposed scene doesn't clip). The scalar is DERIVED here, never stored — it depends on the monitor target. NO profile is not an error and not "uncharacterized": untagged samples ARE VSF RGB by specification, so the camera matrix is the identity and the white is Illuminant E — which XYZ→VSF RGB maps to exactly (1, 1, 1), VSF RGB being E-normalized, so for the VSF-RGB target the normalization is provably a no-op. `None` only when the target isn't VSF RGB or the result is singular ⇒ raw passthrough. `baseline_ev` is the file's declared opening gain (see [`Decoded::baseline_ev`]), folded in here as `2^ev` beside the white normalization — the same place, for the same reason: it is the file's statement, derived fresh, never stored. The linear space a render lands in. `Rec2020` is the viewer's display space; `VsfRgb` keeps the buffer in VSF RGB for a host that converts at its own display step (photon, 2026-09-11: "vsf rgb as much as possible").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Rec2020,
    VsfRgb,
}

/// The gain the render actually applies to each CAMERA channel, for a reader that works in raw counts — the display matrix's row sums. A neutral capture (equal normalized counts in every channel) lands at `gains[ch]` of display white in channel `ch`, so this is the scalar that takes a raw count to the screen: the file's `baseline_ev` AND the colour transform's own per-channel weight, which for a Bayer camera is most of it (green is the sensitive channel, so its row sums well below red's and blue's). A flat `2^baseline` instead puts the three channels wherever the matrix happens to disagree — on a lumis frame declaring +3.925 that is +0.27 / −1.17 / +0.56 stops, a 1.75-stop spread between channels (Nick 2026-10-02: "histogram is nowhere near accurate when working with dng's that have an exposure bias set"). Falls back to a flat `2^baseline` when there is no usable matrix, which is what the render does too.
pub fn display_channel_gains(dec: &Decoded, target: Target) -> [f32; 3] {
    match display_matrix(&dec.img, target, dec.baseline_ev) {
        Some(m) => [m[0] + m[1] + m[2], m[3] + m[4] + m[5], m[6] + m[7] + m[8]],
        None => [dec.baseline_ev.exp2(); 3],
    }
}

/// Camera counts ABOVE BLACK → display-linear (white = 1), the exact per-channel transform the render applies to a sample: each camera channel normalized by its own white−black range, then the display matrix. `baseline_ev` is left OUT — a caller that wants the file's opening gain multiplies `2^(baseline + operator)` itself, the way the viewer's overlay draw does. For anything drawn in raw sensor terms over the capture (the calibration overlay, which chameleon emits as raw counts scaled to the scanned white patch) — it lands on the same tone as the pixels under it by construction. Identity-over-range when there is no usable matrix, which is what the render does too.
pub fn camera_to_display(dec: &Decoded, target: Target) -> [f32; 9] {
    let mut m = display_matrix(&dec.img, target, 0.).unwrap_or([1., 0., 0., 0., 1., 0., 0., 0., 1.]);
    let k = dec.img.channel_count();
    for ch in 0..3 {
        let black = level(&dec.img.black, ch, k, "black").unwrap_or(0.);
        let white = level(&dec.img.white, ch, k, "white").unwrap_or(65535.);
        // WHY/PROOF: black and white are the file's levels, and white at or under black would divide by zero or flip the channel.
        let range = (white - black).max(1.);
        for o in 0..3 {
            m[o * 3 + ch] /= range;
        }
    }
    m
}

fn display_matrix(img: &SpectralImage, target: Target, baseline_ev: f32) -> Option<[f32; 9]> {
    let gain = baseline_ev.exp2();
    let Some(profile) = img.profile.as_ref() else {
        return display_from(&IDENTITY3, [1., 1., 1.], target, gain);
    };
    if profile.target != "vsf_rgb" {
        return None;
    }
    let entry = profile.entries.first()?;
    display_from(&entry.matrix, illuminant_xyz(entry.illuminant), target, gain)
}

/// The display matrix for a camera→VSF-RGB `matrix` whose scene white is `wp` (XYZ), landing in `target`. The exposure scalar is the white's own landing in the target space — cam_wp = CM·wp, and disp·cam_wp reduces to (XYZ→target)·wp, independent of the camera matrix — so it comes straight from the whitepoint. One function for both the characterized and the identity case, so they cannot drift apart.
fn display_from(matrix: &[f32; 9], wp: [f32; 3], target: Target, gain: f32) -> Option<[f32; 9]> {
    let (mut disp, xyz_to_target) = match target {
        Target::VsfRgb => (*matrix, XYZ_TO_VSF_RGB),
        Target::Rec2020 => (matmul3(&VSF_RGB_TO_REC2020, matrix), matmul3(&VSF_RGB_TO_REC2020, &XYZ_TO_VSF_RGB)),
    };
    let m = &xyz_to_target;
    let lit = [
        m[0] * wp[0] + m[1] * wp[1] + m[2] * wp[2],
        m[3] * wp[0] + m[4] * wp[1] + m[5] * wp[2],
        m[6] * wp[0] + m[7] * wp[1] + m[8] * wp[2],
    ];
    let peak = lit[0].max(lit[1]).max(lit[2]);
    if peak <= 0. || !peak.is_finite() {
        return None;
    }
    for v in &mut disp {
        *v *= gain / peak;
    }
    Some(disp)
}

/// Where a frame sits in its clip (a VSF RAW clip, `vsf::visual::clip`): which frame of how many, and that frame's own facts for the readout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipPlace {
    pub frame: usize,
    pub count: usize,
    /// Exposures the frame sums (1 for real-time video).
    pub exposures: u32,
    pub exposure_s: f32,
    /// The clip's frame period, nanoseconds.
    pub period_ns: u64,
}

/// Frame `frame` of the clip at `input`, as a still's decode, and its place; `None` when `input` is not a VSF clip. The clip is read in place, one frame's bytes at a time (a stacked clip is 30 MB a frame and runs to many gigabytes: Nick's first, 2026-12-27, is 428 frames in 12.7 GB), never the whole file.
pub fn load_clip_frame(input: &Path, frame: usize) -> Option<Result<(Decoded, ClipPlace), String>> {
    if crate::sniff::sniff_path(input) != Some(crate::sniff::Kind::Vsf) {
        return None;
    }
    let file = std::fs::File::open(input).ok()?;
    let reader = vsf::visual::clip::Reader::open(file).ok()?;
    Some((|| {
        let count = reader.frames().len();
        if count == 0 {
            return Err("a clip with no frames".to_string());
        }
        // WHY/PROOF: the frame asked for is the caller's (a slider, an arrow key, a walk that began in another clip) and the count is the file's; past the end indexes off the clip's frames.
        let frame = frame.min(count - 1);
        let entry = &reader.frames()[frame];
        let place = ClipPlace { frame, count, exposures: entry.exposures, exposure_s: entry.meta.exposure_s, period_ns: reader.spec().period_ns };
        let mut v = reader.visual().map_err(|e| e.to_string())?;
        v.planes = vec![reader.frame_plane(frame).map_err(|e| e.to_string())?];
        Ok((decoded_of_visual(v)?, place))
    })())
}


/// Decode any file into a [`Decoded`]. The bytes say what they are ([`crate::sniff`]); the name is never consulted. VSF-Image files are read directly (the profile round-trips inside the file, so a reopened VSF renders colour-managed); JPEG, WebP and JXL take their display-referred ingests; the TIFF/RAW family goes thru limbus with a camera→VSF-RGB profile when a ColorMatrix is present. Bytes with no signature, or a recognised file its decoder rejects, become a picture anyway thru [`crate::headerless`] — the decoder's complaint rides in `model` so the HUD says why you are looking at bytes.
pub fn load_any(input: &Path) -> Result<Decoded, String> {
    use crate::sniff::Kind;
    // A clip opens on its first frame, read in place: every reader of pictures (the thumbnailer, a conversion, Photon) gets a still of it without the file being read whole.
    if let Some(r) = load_clip_frame(input, 0) {
        return r.map(|(dec, _)| dec);
    }
    let bytes = std::fs::read(input).map_err(|e| format!("{}: {e}", input.display()))?;
    let kind = crate::sniff::sniff(&bytes);
    match decode_known(input, &bytes, kind) {
        Ok(dec) => Ok(dec),
        Err(why) => {
            let mut dec = crate::headerless::guess(&bytes).map_err(|e| format!("{}: {e}", input.display()))?;
            if kind != Kind::Unknown {
                dec.img.model = format!("{} ({}: {why})", dec.img.model, kind.label());
            }
            Ok(dec)
        }
    }
}

/// [`load_any`] without the headerless fallback: only a decoder that recognises the bytes may answer, so a VSF that holds no image (a log, a message) or a file with no signature is an error rather than a picture of its bytes. The thumbnailer's load — a file manager should show the type's icon for those, not noise.
pub fn load_known(input: &Path) -> Result<Decoded, String> {
    let bytes = std::fs::read(input).map_err(|e| format!("{}: {e}", input.display()))?;
    let kind = crate::sniff::sniff(&bytes);
    decode_known(input, &bytes, kind).map_err(|why| if kind == crate::sniff::Kind::Unknown { "no signature opsin decodes".to_string() } else { format!("{}: {why}", kind.label()) })
}

/// The decoder the signature names; `Err` for [`crate::sniff::Kind::Unknown`] (empty message — there is no decoder to complain).
fn decode_known(input: &Path, bytes: &[u8], kind: crate::sniff::Kind) -> Result<Decoded, String> {
    use crate::sniff::Kind;
    match kind {
        Kind::Vsf if has_scene(bytes) => vsf::types::renderable::read_scene(bytes).and_then(|scene| ingest_vector(&scene)),
        Kind::Vsf => vsf::visual::Visual::read(bytes).map_err(|e| e.to_string()).and_then(decoded_of_visual),
        Kind::Jxl => ingest_jxl(bytes),
        Kind::Jpeg => ingest_jpeg(bytes),
        Kind::WebP => ingest_webp(bytes),
        Kind::Tiff | Kind::Cr3 | Kind::Raf | Kind::Crw => ingest_image(input),
        Kind::Unknown => Err(String::new()),
    }
}

/// The long side, in pixels, a vector scene is drawn at for viewing. Enough for the whole mark to stay crisp at a full-screen fit; zooming past it shows these pixels.
const VECTOR_SIDE: usize = 1 << 11;

/// Whether a VSF document holds a vector scene (a `vector` section), which is drawn rather than read as an image.
fn has_scene(bytes: &[u8]) -> bool {
    vsf::container::Document::open(bytes).is_ok_and(|d| d.entry(vsf::types::renderable::SCENE_SECTION).is_some())
}

/// A vector scene drawn by vsf's reference rasterizer, fitted to the root node's `view`, and ingested as the linear VSF RGB it is. Objects the rasterizer does not draw (text, widgets) are named in the HUD's first line.
fn ingest_vector(scene: &vsf::VsfType) -> Result<Decoded, String> {
    let vsf::VsfType::ron(root) = scene else { return Err("a vector scene's root is not a node, so it has no view to show".into()) };
    let view = root.view.as_ref().ok_or("the scene's root node has no view: opsin cannot tell what region to show")?.to_f64();
    let (hw, hh) = (view[2], view[3]);
    if !(hw > 0. && hh > 0.) {
        return Err(format!("the scene's view has half-size {hw} × {hh}"));
    }
    // The longer half-size takes VECTOR_SIDE; the other keeps the view's aspect, never below one pixel.
    let long = hw.max(hh);
    let (w, h) = (((VECTOR_SIDE as f64 * hw / long).round() as usize).max(1), ((VECTOR_SIDE as f64 * hh / long).round() as usize).max(1));
    let drawn = vsf::raster::render(scene, w, h, vsf::raster::Affine::fit([view[0], view[1]], [hw, hh], w, h));
    let mut label = format!("vector scene, {} objects", root.children.len());
    if !drawn.skipped.is_empty() {
        label.push_str(&format!(" (not drawn: {})", drawn.skipped.join(", ")));
    }
    Ok(ingest_linear_vsf_rgb(w, h, drawn.image.planar_u16(), &label))
}

/// A host that already linearised into VSF RGB (photon's `image`-crate path for the formats opsin has no decoder for — PNG, GIF, BMP) → a [`Decoded`] with NO profile. That is the correct representation, not a shortcut: untagged samples are VSF RGB by specification, so absence is the complete statement and an identity entry would only restate it under a tier that has no honest value for it (Nick 2026-09-22: "it IS VSF RGB if there is no profile attached"). With no entry to carry `source`, the label goes where the headerless guesser already puts its verdict — `model`, the HUD's first line.
pub fn ingest_linear_vsf_rgb(w: usize, h: usize, planar: Vec<u16>, source: &str) -> Decoded {
    // The caller handed us linear u16 — that IS the source depth as far as opsin can see.
    let mut dec = planar_rgb(w, h, planar, None, 16);
    dec.img.model = source.to_string();
    dec
}

/// Assemble a display-referred ingest into a [`Decoded`]: LINEAR planar u16 RGB (transfer already un-done by the caller) + a single `Assumed`-tier entry mapping the tagged/conventional display primaries → VSF RGB. Shared by the JXL, JPEG, WebP and display-referred TIFF paths — the characterization is the format's word, not a measurement, and `Assumed` says so honestly. The view log for an EXIF Orientation (tag 274) — the capture's display-time claim, recorded verbatim and never applied to the stored plane. Codes 2..=8 are real transforms; 1 (normal), 0 and limbus's absent-sentinel 9 record nothing. Every source that carries the tag goes through here, so they all land in the same op that [`orientation_code`] reads back.
fn orientation_view(code: u16) -> Option<ViewTransform> {
    (2..=8).contains(&code).then(|| ViewTransform {
        space: "vsf_rgb_linear".to_string(),
        ops: vec![ViewOp { name: "orientation".to_string(), class: IdtClass::Technical, params: vec![code as f32] }],
    })
}

/// Orientation (tag 0x0112) from an EXIF TIFF block — IFD0 only, where the tag lives. Either byte order. `None` for a malformed block or an absent tag; never panics on hostile bytes.
fn exif_orientation(tiff: &[u8]) -> Option<u16> {
    // WHY/PROOF: every `.get` here — the block, its IFD offset and its entry count are the file's bytes, and any of them can point past the end.
    let le = match tiff.get(..4)? {
        [b'I', b'I', 42, 0] => true,
        [b'M', b'M', 0, 42] => false,
        _ => return None,
    };
    let u16_at = |o: usize| tiff.get(o..o + 2).map(|b| if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) });
    let u32_at = |o: usize| tiff.get(o..o + 4).map(|b| if le { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) } else { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) });
    let ifd = u32_at(4)? as usize;
    let count = u16_at(ifd)? as usize;
    (0..count).find_map(|i| {
        let e = ifd + 2 + i * 12;
        // SHORT (type 3), one value: it sits in the first two bytes of the value field, in the block's byte order.
        (u16_at(e)? == 0x0112 && u16_at(e + 2)? == 3).then(|| u16_at(e + 8)).flatten()
    })
}

/// The EXIF block of a JPEG: the APP1 segment opening `Exif\0\0`, walked marker by marker up to the scan data (EXIF must precede it).
fn jpeg_exif(bytes: &[u8]) -> Option<&[u8]> {
    // WHY/PROOF: every `.get` here — segment lengths are the file's bytes and can run past the end, and a length under 2 would reverse the slice.
    if bytes.get(..2)? != [0xFF, 0xD8] {
        return None;
    }
    let mut o = 2;
    loop {
        // Fill bytes (repeated 0xFF) may pad between segments.
        while *bytes.get(o)? == 0xFF && *bytes.get(o + 1)? == 0xFF {
            o += 1;
        }
        if *bytes.get(o)? != 0xFF {
            return None;
        }
        let marker = *bytes.get(o + 1)?;
        match marker {
            0xDA | 0xD9 => return None,
            0x01 | 0xD0..=0xD7 => {
                o += 2;
                continue;
            }
            _ => {}
        }
        let len = u16::from_be_bytes([*bytes.get(o + 2)?, *bytes.get(o + 3)?]) as usize;
        let data = bytes.get(o + 4..o + 2 + len.max(2))?;
        if marker == 0xE1 && data.starts_with(b"Exif\0\0") {
            return Some(&data[6..]);
        }
        o += 2 + len;
    }
}

/// The EXIF block of a WebP: the RIFF `EXIF` chunk. The spec says it holds a bare TIFF block; some writers keep JPEG's `Exif\0\0` prefix, so that is stripped when present.
fn webp_exif(bytes: &[u8]) -> Option<&[u8]> {
    // WHY/PROOF: every `.get` here — chunk sizes are the file's bytes and can run past the end.
    if bytes.get(..4)? != b"RIFF" || bytes.get(8..12)? != b"WEBP" {
        return None;
    }
    let mut o = 12;
    while o + 8 <= bytes.len() {
        let size = u32::from_le_bytes(bytes[o + 4..o + 8].try_into().ok()?) as usize;
        let data = bytes.get(o + 8..o + 8 + size)?;
        if &bytes[o..o + 4] == b"EXIF" {
            return Some(data.strip_prefix(b"Exif\0\0").unwrap_or(data));
        }
        // Chunks pad to an even length.
        o += 8 + size + (size & 1);
    }
    None
}

fn display_referred(w: usize, h: usize, planar: Vec<u16>, cam_to_vsf: [f32; 9], source: &str, tier: ProfileTier, illuminant: u16, src_bits: u8) -> Decoded {
    planar_rgb(w, h, planar, Some(single_entry_profile(absolute_entry(cam_to_vsf, source, tier, illuminant))), src_bits)
}

/// The planar linear-u16 RGB image every non-raw ingest lands in, under `profile` — `None` for samples that are VSF RGB already.
fn planar_rgb(w: usize, h: usize, planar: Vec<u16>, profile: Option<ColourProfile>, src_bits: u8) -> Decoded {
    let img = SpectralImage {
        width: w,
        height: h,
        channels: rgb_channel_names().into_iter().map(|name| SpectralChannel { name, curve: None }).collect(),
        layout: PlaneLayout::Planar,
        samples: BitPackedTensor::pack(16, vec![3, h, w], &planar),
        black: vec![0.; 3],
        white: vec![65535.; 3],
        make: String::new(),
        model: String::new(),
        provenance: Provenance::default(),
        profile,
        view: None,
    };
    Decoded { img, src_bits, baseline_ev: 0., crop_hint: None, capture: Default::default(), foreign: Default::default(), response: None, text: String::new(), observer: String::new() }
}

/// The colour decision every 8-bit display-referred ingest makes: an embedded matrix/TRC ICC profile is a DECLARED characterization and wins (its curves linearize, its colorants → XYZ → VSF RGB, `Model` tier, source `icc:<description>`); no profile — or one of a kind opsin can't honour — falls back to the sRGB convention at `Assumed` tier, and the fallback says so in the source when a profile was there but declined. Returns the linear planar plane + the camera→VSF matrix + the source label + the tier.
fn display_referred_8bit(px: &[u8], stride: usize, n: usize, icc: Option<&[u8]>, convention: &str) -> (Vec<u16>, [f32; 9], String, ProfileTier, u16) {
    match icc.and_then(crate::icc::parse) {
        Some(p) => {
            let cam_to_vsf = matmul3(&XYZ_TO_VSF_RGB, &p.rgb_to_xyz);
            (icc8_to_linear_planar(px, stride, n, &p.trc), cam_to_vsf, format!("icc:{}", p.description), ProfileTier::Model, illuminant_code_of(p.white))
        }
        None => {
            let source = if icc.is_some() { format!("{convention} (embedded ICC not matrix/TRC — declined)") } else { convention.to_string() };
            (srgb8_to_linear_planar(px, stride, n), t3(vsf::colour::SRGB2VSF_RGB), source, ProfileTier::Assumed, 21)
        }
    }
}

/// The EXIF LightSource code nearest an XYZ white — so a profile's own white drives the display exposure scalar (D65 for sRGB/Rec.2020/P3; D50 for a print-side profile).
fn illuminant_code_of(w: [f32; 3]) -> u16 {
    [21u16, 23, 20, 22, 17].into_iter().min_by(|&a, &b| {
        let d = |c: u16| { let x = illuminant_xyz(c); (x[0] - w[0]).powi(2) + (x[2] - w[2]).powi(2) };
        d(a).total_cmp(&d(b))
    }).unwrap()
}

/// Interleaved 8-bit → LINEAR planar u16 through per-channel ICC curves (three 256-entry LUTs built per call — the curves are the file's). Alpha composited over black like the sRGB path.
fn icc8_to_linear_planar(px: &[u8], stride: usize, n: usize, trc: &[crate::icc::Trc; 3]) -> Vec<u16> {
    let lut: Vec<[u16; 256]> = trc
        .iter()
        .map(|t| {
            let mut l = [0u16; 256];
            for (v, out) in l.iter_mut().enumerate() {
                *out = (t.linear(v as f32 / 255.) * 65535.).round() as u16;
            }
            l
        })
        .collect();
    let mut planar = vec![0u16; n * 3];
    let (rp, rest) = planar.split_at_mut(n);
    let (gp, bp) = rest.split_at_mut(n);
    rp.par_iter_mut().zip(gp.par_iter_mut()).zip(bp.par_iter_mut()).enumerate().for_each(|(i, ((r, g), b))| {
        let s = i * stride;
        let (lr, lg, lb) = (lut[0][px[s] as usize] as u32, lut[1][px[s + 1] as usize] as u32, lut[2][px[s + 2] as usize] as u32);
        if stride == 4 {
            let a = px[s + 3] as u32;
            *r = ((lr * a + 127) / 255) as u16;
            *g = ((lg * a + 127) / 255) as u16;
            *b = ((lb * a + 127) / 255) as u16;
        } else {
            *r = lr as u16;
            *g = lg as u16;
            *b = lb as u16;
        }
    });
    planar
}

/// JPEG → [`Decoded`]: an embedded matrix/TRC ICC (APP2) is honoured — see [`display_referred_8bit`] — else assumed sRGB (the web's defined default — same assumption every platform makes), sRGB EOTF un-done to linear via a 256-entry LUT, stored planar u16 with an sRGB→VSF-RGB `Assumed` entry.  EXIF Orientation (APP1) is recorded as the view log's `orientation` op, like every TIFF-family source — display honours it, the stored plane stays as encoded; greyscale JPEGs come back RGB from the decoder's requested output space.
#[allow(deprecated)]
fn ingest_jpeg(bytes: &[u8]) -> Result<Decoded, String> {
    let options = zune_core::options::DecoderOptions::default().jpeg_set_out_colorspace(zune_core::colorspace::ColorSpace::RGB);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(std::io::Cursor::new(bytes), options);
    let rgb = dec.decode().map_err(|e| e.to_string())?;
    let info = dec.info().ok_or_else(|| format!("no dimensions"))?;
    let (w, h) = (info.width as usize, info.height as usize);
    let n = w * h;
    if rgb.len() != n * 3 {
        return Err(format!("decoded {} bytes for {w}×{h}×3", rgb.len()));
    }
    let icc = dec.icc_profile();
    let (planar, m, source, tier, ill) = display_referred_8bit(&rgb, 3, n, icc.as_deref(), "jpeg_assumed_srgb");
    let mut out = display_referred(w, h, planar, m, &source, tier, ill, 8);
    out.img.view = jpeg_exif(bytes).and_then(exif_orientation).and_then(orientation_view);
    Ok(out)
}

/// Interleaved sRGB8 (`stride` bytes a pixel: 3 for RGB, 4 for RGBA) → LINEAR planar u16 RGB, `n` pixels. sRGB EOTF un-done via a 256-entry LUT built once per process. With a fourth byte the pixel is composited over black (the linear value scaled by alpha) — opsin has no alpha plane, and a transparent region carrying leftover colour would otherwise render as garbage; over black is what a viewer with no backdrop honestly shows.
fn srgb8_to_linear_planar(px: &[u8], stride: usize, n: usize) -> Vec<u16> {
    static LUT: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    // The input IS sRGB-encoded (untagged JPEG/WebP, the web default), and vsf has no undeprecated sRGB EOTF, so the legacy curve is the honest decode — same as the other sRGB sites in this file.
    #[allow(deprecated)]
    let lut = LUT.get_or_init(|| {
        let mut t = [0u16; 256];
        for (v, out) in t.iter_mut().enumerate() {
            *out = (vsf::colour::srgb_eotf(v as f32 / 255.) * 65535.).round() as u16;
        }
        t
    });
    let mut planar = vec![0u16; n * 3];
    let (rp, rest) = planar.split_at_mut(n);
    let (gp, bp) = rest.split_at_mut(n);
    rp.par_iter_mut().zip(gp.par_iter_mut()).zip(bp.par_iter_mut()).enumerate().for_each(|(i, ((r, g), b))| {
        let s = i * stride;
        let (lr, lg, lb) = (lut[px[s] as usize] as u32, lut[px[s + 1] as usize] as u32, lut[px[s + 2] as usize] as u32);
        if stride == 4 {
            let a = px[s + 3] as u32;
            *r = ((lr * a + 127) / 255) as u16;
            *g = ((lg * a + 127) / 255) as u16;
            *b = ((lb * a + 127) / 255) as u16;
        } else {
            *r = lr as u16;
            *g = lg as u16;
            *b = lb as u16;
        }
    });
    planar
}

/// Untagged-convention WebP → [`Decoded`]: the JPEG path's twin. Lossy and lossless both decode to RGB8 (RGBA8 when the extended header carries alpha — composited over black in linear), assumed sRGB like every web file, linearized and stored planar u16 with the same sRGB→VSF-RGB `Assumed` entry. An animated file yields its first frame. An embedded matrix/TRC ICC chunk is honoured, else the sRGB convention; EXIF Orientation (the `EXIF` chunk) is recorded as a view op, matching JPEG.
fn ingest_webp(bytes: &[u8]) -> Result<Decoded, String> {
    let mut dec = image_webp::WebPDecoder::new(std::io::Cursor::new(bytes)).map_err(|e| e.to_string())?;
    let (w, h) = dec.dimensions();
    let (w, h) = (w as usize, h as usize);
    let n = w * h;
    let stride = if dec.has_alpha() { 4 } else { 3 };
    let len = dec.output_buffer_size().ok_or_else(|| format!("{w}×{h} does not fit in memory"))?;
    let mut px = vec![0u8; len];
    dec.read_image(&mut px).map_err(|e| e.to_string())?;
    if px.len() != n * stride {
        return Err(format!("decoded {} bytes for {w}×{h}×{stride}", px.len()));
    }
    let icc = dec.icc_profile().ok().flatten();
    let (planar, m, source, tier, ill) = display_referred_8bit(&px, stride, n, icc.as_deref(), "webp_assumed_srgb");
    let mut out = display_referred(w, h, planar, m, &source, tier, ill, 8);
    out.img.view = webp_exif(bytes).and_then(exif_orientation).and_then(orientation_view);
    Ok(out)
}

/// Display-referred JXL → [`Decoded`]. The inverse concession to [`export_srgb_jpeg`]'s forward one: a JXL carries finished display colour (lumis exports are Rec.2020 primaries + gamma; web files are sRGB), so ingest un-does the transfer (EOTF → linear) and stores the result as a 16-bit planar plane whose profile entry maps that display space → VSF RGB — `Assumed` tier, because the characterization is the format tag, not a measurement. The decoder applies the codestream orientation itself (JXL's own display contract — decoders MUST honour it, unlike EXIF's advisory tag), so no orientation view op is recorded. An embedded matrix/TRC ICC is honoured (its curves and colorants, `Model` tier); other ICC kinds and HDR (PQ/HLG) enum streams are declined rather than guessed at.
fn ingest_jxl(bytes: &[u8]) -> Result<Decoded, String> {
    use jxl_oxide::color::{ColourEncoding, Primaries, TransferFunction};
    let image = jxl_oxide::JxlImage::builder().read(bytes).map_err(|e| e.to_string())?;
    // EOTF to LINEARIZE the decoded samples. jxl gamma signalling is the OETF gamma (lumis writes 0.5 for its sqrt encode), parsed with `inverted: true` ⇒ EOTF exponent = 1e7/g. An ICC-profiled stream decodes in the profile's own space: its curves and colorants apply, matrix/TRC only.
    enum Eotf {
        Linear,
        Srgb,
        Pow(f32),
        Icc([crate::icc::Trc; 3]),
        /// BT.2100 PQ / HLG: light relative to diffuse white, highlights above it kept.
        Pq,
        Hlg,
    }
    let (cam_to_vsf, eotf, source, tier, illuminant): ([f32; 9], Eotf, String, ProfileTier, u16) = match &image.image_header().metadata.colour_encoding {
        ColourEncoding::Enum(enc) => {
            // Display space → linear VSF RGB, from the tagged primaries (white D65 for both). This is the profile entry's matrix — the stored plane is linear in the TAGGED primaries; VSF RGB is reached at read time like every other source.
            let m: [f32; 9] = match enc.primaries {
                Primaries::Srgb => t3(vsf::colour::SRGB2VSF_RGB),
                Primaries::Bt2100 => inv3(&VSF_RGB_TO_REC2020).ok_or("Rec.2020 primaries matrix singular")?,
                other => return Err(format!("unsupported JXL primaries {other:?}")),
            };
            let eotf = match enc.tf {
                TransferFunction::Linear => Eotf::Linear,
                TransferFunction::Srgb => Eotf::Srgb,
                TransferFunction::Gamma { g, inverted } if g > 0 => Eotf::Pow(if inverted { 1e7 / g as f32 } else { g as f32 / 1e7 }),
                TransferFunction::Pq => Eotf::Pq,
                TransferFunction::Hlg => Eotf::Hlg,
                other => return Err(format!("unsupported JXL transfer function {other:?}")),
            };
            (m, eotf, "jxl_colour_encoding".to_string(), ProfileTier::Assumed, 21)
        }
        ColourEncoding::IccProfile(_) => {
            let p = image.original_icc().and_then(crate::icc::parse).ok_or("ICC-profiled JXL: embedded profile is not matrix/TRC — declined")?;
            (matmul3(&XYZ_TO_VSF_RGB, &p.rgb_to_xyz), Eotf::Icc(p.trc.clone()), format!("icc:{}", p.description), ProfileTier::Model, illuminant_code_of(p.white))
        }
    };

    let render = image.render_frame(0).map_err(|e| e.to_string())?;
    let fb = render.image_all_channels();
    let (w, h, ch) = (fb.width(), fb.height(), fb.channels());
    if ch < 3 {
        return Err(format!("{ch}-channel JXL — RGB only"));
    }
    let n = w * h;
    let buf = fb.buf();
    // Interleaved f32 [h,w,ch] → linear planar u16 [3,h,w], alpha (ch 4) dropped. Rows are independent — rayon over the three planes' output rows via one pass per plane keeps it simple: iterate output rows of the planar buffer jointly instead.
    // Light is relative to diffuse white (1.0). SDR transfers top out there and white is 65535 as before; PQ and HLG carry light above it, so white drops to 65535 / peak and the highlights keep their place above white instead of clipping.
    let light_of = |e: f32, c: usize| -> f32 {
        // WHY/PROOF: the decoder hands back the file's floats, which sit outside 0..1 for out-of-gamut and HDR overshoot — powf of a negative is NaN and the PQ/HLG curves are defined on 0..1 only.
        let e = e.clamp(0., 1.);
        #[allow(deprecated)]
        match &eotf {
            Eotf::Linear => e,
            Eotf::Srgb => vsf::colour::srgb_eotf(e),
            Eotf::Pow(p) => e.powf(*p),
            Eotf::Icc(trc) => trc[c].linear(e),
            Eotf::Pq => vsf::colour::transfer::pq_light(e),
            Eotf::Hlg => vsf::colour::transfer::hlg_light(e),
        }
    };
    // WHY/PROOF: an all-black (or wholly dim) PQ/HLG file peaks at 0 (or under 1), and 65535 / 0 is an infinite white — SDR-range content keeps white at 65535.
    let peak = if matches!(eotf, Eotf::Pq | Eotf::Hlg) { buf.par_chunks(ch).map(|px| (0..3).map(|c| light_of(px[c], c)).fold(0f32, f32::max)).reduce(|| 0., f32::max).max(1.) } else { 1. };
    let white = 65535. / peak;
    let mut planar = vec![0u16; n * 3];
    let (rp, rest) = planar.split_at_mut(n);
    let (gp, bp) = rest.split_at_mut(n);
    let lin_of = |e: f32, c: usize| -> u16 { (light_of(e, c) * white).round() as u16 };
    rp.par_iter_mut().zip(gp.par_iter_mut()).zip(bp.par_iter_mut()).enumerate().for_each(|(i, ((r, g), b))| {
        let s = i * ch;
        *r = lin_of(buf[s], 0);
        *g = lin_of(buf[s + 1], 1);
        *b = lin_of(buf[s + 2], 2);
    });

    // JXL declares its sample depth in the image header; it is not always 8.
    // WHY/PROOF: the sample depth is the file's header — 0 or past 32 is not a depth any later shift or LUT can take.
    let src_bits = image.image_header().metadata.bit_depth.bits_per_sample().clamp(1, 32) as u8;
    let mut dec = display_referred(w, h, planar, cam_to_vsf, &source, tier, illuminant, src_bits);
    dec.img.white = vec![white; 3];
    Ok(dec)
}

/// DNG `BaselineExposure` (tag 50730) in stops, or 0 when the file has none, isn't a TIFF, or divides by zero. See [`Decoded::baseline_ev`].
fn baseline_ev_of(input: &Path) -> f32 {
    crate::tiff::FrameMeta::read_path(input).ok().and_then(|m| m.baseline_exposure).map_or(0., |(n, d)| if d == 0 { 0. } else { n as f32 / d as f32 })
}

/// Camera RAW / DNG → [`Decoded`], in memory (no file written). Decodes via limbus, packs the sensor plane as a `BitPackedTensor` at native bit depth, records the CFA as a channel-index tile, and derives the camera→Rec.2020 cmx from the DNG ColorMatrix1 when present (3-channel sources only).
pub fn ingest_image(input: &Path) -> Result<Decoded, String> {
    let (info, pixels) = limbus::read_dng(input).ok_or_else(|| format!("{}: unable to decode", input.display()))?;

    let bit_depth = if info.bitdepth >= 1 && info.bitdepth <= 16 { info.bitdepth } else { 16 };

    if info.rgb {
        // An already-demosaiced RGB TIFF is DISPLAY-REFERRED, not sensor counts: it takes the JPEG/WebP rule — an embedded matrix/TRC ICC (tag 34675) is honoured, else assumed sRGB — through the shared display-referred path, linearized to planar u16. (lumis's own 16-bit TIFFs are sqrt-encoded Rec.2020; the ones it tags say so via ICC, the early untagged ones fall to the sRGB convention.) EXIF orientation rides as a view op like every TIFF-family source.
        let n = info.width * info.height;
        if pixels.len() != n * 3 {
            return Err(format!("RGB source pixel count {} != {}×{}×3", pixels.len(), info.width, info.height));
        }
        let meta = crate::tiff::FrameMeta::read_path(input).ok();
        let icc = meta.as_ref().and_then(|m| m.icc.as_deref());
        let white = ((1u32 << bit_depth) - 1) as f32;
        let (m, source, tier, illuminant, trc) = match icc.and_then(crate::icc::parse) {
            Some(p) => (matmul3(&XYZ_TO_VSF_RGB, &p.rgb_to_xyz), format!("icc:{}", p.description), ProfileTier::Model, illuminant_code_of(p.white), Some(p.trc)),
            None => (t3(vsf::colour::SRGB2VSF_RGB), if icc.is_some() { "tiff_assumed_srgb (embedded ICC not matrix/TRC — declined)".to_string() } else { "tiff_assumed_srgb".to_string() }, ProfileTier::Assumed, 21, None),
        };
        // Per-channel LUT over the native code range (256 or 65536 entries): the ICC curve, or sRGB's.
        let lut: Vec<Vec<u16>> = (0..3)
            .map(|c| {
                (0..=white as usize)
                    .map(|v| {
                        let e = v as f32 / white;
                        #[allow(deprecated)]
                        let l = match &trc {
                            Some(t) => t[c].linear(e),
                            None => vsf::colour::srgb_eotf(e),
                        };
                        (l * 65535.).round() as u16
                    })
                    .collect()
            })
            .collect();
        let mut planar = vec![0u16; n * 3];
        let (rp, rest) = planar.split_at_mut(n);
        let (gp, bp) = rest.split_at_mut(n);
        rp.par_iter_mut().zip(gp.par_iter_mut()).zip(bp.par_iter_mut()).enumerate().for_each(|(i, ((r, g), b))| {
            // WHY/PROOF: a file whose samples exceed its declared bit depth indexes past the LUT, which has only 2^bits entries.
            *r = lut[0][(pixels[i * 3] as usize).min(white as usize)];
            *g = lut[1][(pixels[i * 3 + 1] as usize).min(white as usize)];
            *b = lut[2][(pixels[i * 3 + 2] as usize).min(white as usize)];
        });
        let mut dec = display_referred(info.width, info.height, planar, m, &source, tier, illuminant, bit_depth as u8);
        dec.baseline_ev = baseline_ev_of(input);
        dec.img.make = info.make.trim_end_matches('\0').trim().to_string();
        dec.img.model = info.model.trim_end_matches('\0').trim().to_string();
        dec.img.view = orientation_view(info.orientation as u16);
        return Ok(dec);
    }
    let (channels, layout, samples) = {
        let tile_h = info.cfah as usize;
        let tile_w = info.cfaw as usize;
        if tile_h * tile_w == 0 || info.cfa.len() != tile_h * tile_w {
            return Err(format!("CFA tile {}×{} doesn't match pattern length {}", tile_h, tile_w, info.cfa.len()));
        }
        if pixels.len() != info.width * info.height {
            return Err(format!("mosaic pixel count {} != {}×{}", pixels.len(), info.width, info.height));
        }
        let k = (*info.cfa.iter().max().unwrap() as usize) + 1;
        let names: Vec<String> = if k == 3 { rgb_channel_names().to_vec() } else { (0..k).map(|i| format!("ch{i}")).collect() };
        (
            names,
            PlaneLayout::Mosaic { cfa: Tensor::new(vec![tile_h, tile_w], info.cfa.clone()) },
            BitPackedTensor::pack(bit_depth, vec![info.height, info.width], &pixels),
        )
    };
    let k = channels.len();

    // Tiered colour_profile only for 3-channel sources with a DNG colour matrix — Absolute-IDT `model`-tier entries (see derive_profile). BOTH matrices become entries, daylight-characterized one FIRST (better fit for typical scenes; ordering is a reader policy, not a destroyed decision — the loser is still carried). The verbatim DNG tags ride alongside so the derivation is auditable and re-derivable. Multispectral (k≠3) awaits the spectral resolve. An IDENTITY ColorMatrix1 with no ColorMatrix2 is lumis's explicit "uncalibrated" sentinel (chameleon hasn't scanned this camera yet) — not a characterization. Treating it as one would push raw camera counts through XYZ→VSF-RGB as if they were XYZ: the green, desaturated render. No profile ⇒ honest raw-camera rendering, and the HUD says so.
    let identity = |m: &[f32; 9]| m.iter().zip(&[1f32, 0., 0., 0., 1., 0., 0., 0., 1.]).all(|(a, b)| (a - b).abs() < 1e-6);
    // The DNG's effective XYZ→camera per slot is `CameraCalibration × ColorMatrix`, as the specification has every reader compute it (identity calibration when the file carries none). A VERICHROME paste lives in the calibration slot — see `idt.rs` — so this is where it takes effect.
    let effective = |cm: Option<[f32; 9]>, cc: Option<[f32; 9]>| cm.map(|cm| match cc { Some(cc) => matmul3(&cc, &cm), None => cm });
    let cm1 = effective(info.colourmatrix1, info.cameracalibration1);
    let cm2 = effective(info.colourmatrix2, info.cameracalibration2);
    let uncalibrated = cm1.as_ref().is_some_and(identity) && cm2.is_none();
    // Header read only (a non-TIFF or a missing tag just reads as absent): the profile name, the pairing signature, and the `verichrome:` XMP that names the IDT's class and tier.
    let meta = crate::tiff::FrameMeta::read_path(input).ok();
    let verichrome = meta.as_ref().and_then(|m| m.profile_name.as_deref()).is_some_and(|n| n.to_ascii_lowercase().contains("verichrome"));
    let xmp = meta.as_ref().and_then(|m| m.xmp.as_deref()).and_then(|b| std::str::from_utf8(b).ok()).map(str::to_string);
    let xmp_class = xmp.as_deref().and_then(|x| crate::idt::xmp_attr(x, "IdtClass"));
    let xmp_tier = xmp.as_deref().and_then(|x| crate::idt::xmp_attr(x, "IdtTier"));
    let signed = info.calibration_signature.starts_with("VERICHROME");
    let chameleon = chameleon_idt(cm1, info.calibrationilluminant1, cm2, verichrome, uncalibrated, signed, xmp_tier.as_deref());
    let model = if chameleon { Vec::new() } else { limbus::model_matrices(&info.make, &info.model) };
    let profile = if k == 3 && (!uncalibrated || !model.is_empty()) {
        let daylight = |code: u16| matches!(code, 0 | 1 | 9 | 10 | 20 | 21 | 22 | 23);
        // A chameleon IDT is `unit` / `relative` unless its own XMP says otherwise (a paste records what it pasted).
        let tier = |mut e: ProfileEntry| {
            if chameleon {
                e.tier = match xmp_tier.as_deref() { Some("model") => ProfileTier::Model, _ => ProfileTier::Unit };
                e.class = match xmp_class.as_deref() { Some("absolute") => IdtClass::Absolute, _ => IdtClass::Relative };
            }
            e
        };
        let candidates: Vec<([f32; 9], u16, &str)> = if model.is_empty() {
            let src = |n: u8, cc: bool| if cc { if n == 1 { "dng_cameracalibration1×colormatrix1" } else { "dng_cameracalibration2×colormatrix2" } } else if n == 1 { "dng_colormatrix1" } else { "dng_colormatrix2" };
            [(cm1, info.calibrationilluminant1, src(1, info.cameracalibration1.is_some())), (cm2, info.calibrationilluminant2, src(2, info.cameracalibration2.is_some()))].into_iter().filter_map(|(m, ill, src)| m.map(|m| (m, ill, src))).collect()
        } else {
            model.iter().map(|&(ill, m)| (m, ill, "adobe_model_matrix")).collect()
        };
        // Order best-first: the daylight-family entry ahead of the rest (stable, so a pair keeps its own order otherwise).
        let mut entries: Vec<ProfileEntry> = candidates.into_iter().filter_map(|(m, ill, src)| derive_profile(m, ill, src).map(tier)).collect();
        entries.sort_by_key(|e| !daylight(e.illuminant));
        {
            // A RAW with no ColorMatrix is camera-native counts nobody has characterized — which is NOT "no profile": absence means the samples already are VSF RGB, and sensor counts are not that. The honest entry is the identity at `Assumed`: the camera's native space is taken as ≈VSF RGB and the tier says that is a guess, which is exactly what `Assumed` exists to mark. Illuminant 0 (unknown) normalizes as daylight.
            let entries = if entries.is_empty() { vec![absolute_entry(IDENTITY3, "no_colormatrix", ProfileTier::Assumed, 0)] } else { entries };
            Some(ColourProfile {
                target: "vsf_rgb".to_string(),
                entries,
                dng_colormatrix: [
                    info.colourmatrix1.map(|m| (m, info.calibrationilluminant1)),
                    info.colourmatrix2.map(|m| (m, info.calibrationilluminant2)),
                ],
                patches: None,
                cal: None,
            })
        }
    } else {
        None
    };

    // EXIF Orientation (tag 274) enters the view log verbatim — the camera's display-time claim, never applied to the sensor plane.
    let view = orientation_view(info.orientation as u16);

    let img = SpectralImage {
        width: info.width,
        height: info.height,
        channels: channels.into_iter().map(|name| SpectralChannel { name, curve: None }).collect(),
        layout,
        samples,
        black: vec![info.black; k],
        white: vec![info.white; k],
        make: info.make.trim_end_matches('\0').trim().to_string(),
        model: info.model.trim_end_matches('\0').trim().to_string(),
        provenance: Provenance::default(),
        profile,
        view,
    };

    // The baseline lives only in the TIFF headers — limbus does not surface it — and it is a fact about the FILE, so it is read here where `Decoded` is built rather than in the viewer, which would leave `--check`, `--convert` and photon rendering without it.
    let crop_hint = info.crop.map(|[x, y, w, h]| [x as usize, y as usize, (x + w) as usize, (y + h) as usize]).filter(|&[x0, y0, x1, y1]| x0 < x1 && y0 < y1 && x1 <= info.width && y1 <= info.height);
    let baseline_ev = baseline_ev_of(input);
    let (mut capture, foreign) = match crate::tiff::FrameMeta::read_path(input) {
        Ok(m) => capture_of_meta(&m),
        Err(_) => (vsf::visual::Capture::default(), vsf::visual::Foreign::default()),
    };
    capture.make = img.make.clone();
    capture.model = img.model.clone();
    capture.baseline = baseline_ev;
    // A pasted DNG carries the response in its XMP; the VSF convert keeps it in `characterization`.
    let response = foreign.xmp.as_deref().and_then(|b| std::str::from_utf8(b).ok()).and_then(crate::idt::IdtResponse::from_xmp).map(|r| crate::idt::response_to_vsf(&r));
    Ok(Decoded { img, src_bits: bit_depth as u8, baseline_ev, crop_hint, capture, foreign, response, text: String::new(), observer: String::new() })
}

/// The HDR highlight rolloff — Photon's audio wire shaper (`call/qgain.rs::cubic_rail`) on the u16 display domain: `y = (3x − (x³ >> 32)) >> 1`, i.e. `(3x − x³)/2` with the rail at 65535. Integer, branchless, one multiply chain; `f(0) = 0`, `f(rail) = rail`, slope 3/2 at black, slope 0 exactly at the rail — a soft shoulder that reaches display white tangentially, so the clamp lands where the curve is already flat and no edge shows; its only distortion product is 3rd-order. Brightens the low end (+0.58 stop) and compresses the top; pull exposure down ~3× and the top ~1.5 stops that used to clip now roll off. The input must already sit in 0..65535: past the rail the cubic FOLDS BACK, so overs pin to the rail first — every caller's encode-boundary clamp does that, so this function trusts its input. Per channel, in linear, at the ONE encode boundary — viewer LUT and JPEG export call this same function, so they are bit-identical. A Creative op: recorded, never silent. Oriel's `sin(πx/2)` rolloff is the same shape within 0.023.
#[inline]
pub fn hdr_rail(x: i64) -> i64 {
    // WHY/PROOF: every caller hands in 0..65535, and over that range the cubic is monotone and never negative but tops out at 65536 for x = 65535 — one past the LUTs it indexes.
    ((3 * x - ((x * x * x) >> 32)) >> 1).min(65535)
}

/// `dr_curve` view-op params for [`hdr_rail`]: polynomial coefficients [c0, c1, c2, c3] of f(x) = Σ cᵢxⁱ.
pub const HDR_CURVE_COEFS: [f32; 4] = [0., 1.5, 0., -0.5];

/// Why an output path was refused, decided before a byte is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputRefusal {
    /// The target is the source. An export is a rendering: nothing is ever written back to the source, so this is refused outright and no second ask lifts it.
    IsSource,
    /// The target exists and is not the source: it is replaced only on an explicit second ask (the armed second press in the view, `--overwrite` on the CLI).
    Exists,
}

/// The one path check every export and convert runs before writing. `overwrite` is the explicit second ask; it never lifts [`OutputRefusal::IsSource`].
pub fn check_output(source: Option<&Path>, out: &Path, overwrite: bool) -> Result<(), OutputRefusal> {
    if source.is_some_and(|s| same_path(s, out)) {
        return Err(OutputRefusal::IsSource);
    }
    if out.exists() && !overwrite {
        return Err(OutputRefusal::Exists);
    }
    Ok(())
}

/// Two spellings of one file: equal as given, or equal once canonicalised when both resolve (a symlink, a `./x` spelling, a relative path against an absolute one must not slip a write past the source).
pub fn same_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// Write `out` thru a temp file beside it: `write` fills the temp, and only its success renames the temp over `out`, so a failed encode never leaves a truncated target. A failure removes the temp.
pub fn write_via_temp(out: &Path, write: impl FnOnce(&Path) -> Result<(), String>) -> Result<(), String> {
    let name = out.file_name().ok_or_else(|| format!("{}: no file name to write", out.display()))?;
    let mut tmp_name = std::ffi::OsString::from(".");
    tmp_name.push(name);
    tmp_name.push(format!(".{}.opsin-tmp", std::process::id()));
    let tmp = out.with_file_name(tmp_name);
    let r = write(&tmp).and_then(|()| std::fs::rename(&tmp, out).map_err(|e| format!("{}: {e}", out.display())));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

/// Export the rendered view as an sRGB JPEG — the ONE legacy-space concession, for posts on platforms that assume sRGB and strip everything else. Input is [`to_linear`]'s output (signed linear Rec.2020, white = 65535, orientation already applied); the live exposure is baked as a linear gain, then Rec.2020 → sRGB (thru vsf's deprecated legacy constants — deliberately: sRGB IS the legacy), clamp to gamut (the single display clamp, same boundary rule as the viewer), the HDR rolloff when on (same [`hdr_rail`] the viewer encodes with, so the JPEG is the screen), sRGB OETF, quality-95 JPEG. Untagged on purpose — an untagged JPEG is defined-sRGB everywhere that matters, which is exactly the consistency being bought. Nothing is written back to the source: the sensor plane stays as captured, the JPEG is a rendering.
pub fn export_srgb_jpeg(lin: &[i32], w: usize, h: usize, ev: f32, hdr: bool, out: &Path) -> Result<(), String> {
    if w > u16::MAX as usize || h > u16::MAX as usize {
        return Err(format!("{w}×{h} exceeds JPEG's 65535 dimension limit"));
    }
    let rgb8 = srgb8(lin, w, h, ev, hdr)?;
    // The encoder truncates its file on open, so it gets the temp beside the target; the target changes only once the whole JPEG is on disk.
    write_via_temp(out, |tmp| {
        let encoder = jpeg_encoder::Encoder::new_file(tmp, 95).map_err(|e| format!("{}: {e}", out.display()))?;
        encoder.encode(&rgb8, w as u16, h as u16, jpeg_encoder::ColorType::Rgb).map_err(|e| format!("{}: {e}", out.display()))
    })
}

/// The sRGB encode behind [`export_srgb_jpeg`] and [`write_thumbnail`]: [`to_linear`]'s output → interleaved 8-bit sRGB, exposure baked as a linear gain, Rec.2020 → sRGB, the single display clamp, the HDR rolloff when on, sRGB OETF.
#[allow(deprecated)]
pub fn srgb8(lin: &[i32], w: usize, h: usize, ev: f32, hdr: bool) -> Result<Vec<u8>, String> {
    if lin.len() != w * h * 3 {
        return Err(format!("linear buffer {} != {w}×{h}×3", lin.len()));
    }
    const SRGB_FROM_VSF_RGB: [f32; 9] = t3(vsf::colour::VSF_RGB2SRGB);
    let m = matmul3(&SRGB_FROM_VSF_RGB, &inv3(&VSF_RGB_TO_REC2020).ok_or("Rec.2020 matrix singular")?);
    let gain = (2f32).powf(ev) / 65535.;
    let mut rgb8 = vec![0u8; w * h * 3];
    rgb8.par_chunks_mut(w * 3).zip(lin.par_chunks(w * 3)).for_each(|(orow, irow)| {
        for x in 0..w {
            let c = [irow[x * 3] as f32 * gain, irow[x * 3 + 1] as f32 * gain, irow[x * 3 + 2] as f32 * gain];
            for o in 0..3 {
                // WHY/PROOF: lin is signed file light thru the exposure gain and leaves 0..1 both ways — `hdr_rail` folds back past the rail, and that is the one clamp before it.
                let v = (m[o * 3] * c[0] + m[o * 3 + 1] * c[1] + m[o * 3 + 2] * c[2]).clamp(0., 1.);
                // Through the integer rail so the export's shoulder is bit-identical to the viewer's LUT.
                let v = if hdr { hdr_rail((v * 65535.).round() as i64) as f32 / 65535. } else { v };
                orow[x * 3 + o] = (vsf::colour::srgb_oetf(v) * 255.).round() as u8;
            }
        }
    });
    Ok(rgb8)
}

/// A file manager's thumbnail — the freedesktop thumbnailer contract (`opsin --thumbnail %i %o %s`): decode `input` ([`load_known`] — no picture of bytes), render it as the viewer opens it (the binned [`to_linear`], the file's recorded exposure else EV 0, HDR off), box-fold the long edge to `size`, and write an sRGB PNG to `out`. sRGB like the JPEG export, because that is what a file manager assumes of a thumbnail. Nothing is written to the source.
pub fn write_thumbnail(input: &Path, size: usize, out: &Path) -> Result<(), String> {
    // A clip's thumbnail is its first frame.
    let dec = match load_clip_frame(input, 0) {
        Some(r) => r?.0,
        None => load_known(input)?,
    };
    let ev = stored_exposure_ev(&dec.img).unwrap_or(0.);
    let (w, h, lin) = to_linear(&dec)?;
    drop(dec);
    // WHY/PROOF: size is the thumbnailer's %s argument, and 0 would fold to a 0-wide frame that divides by zero.
    let (w, h, lin) = fold_linear(lin, w, h, size.max(1));
    let rgb8 = srgb8(&lin, w, h, ev, false)?;
    let file = std::fs::File::create(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().and_then(|mut wr| wr.write_image_data(&rgb8)).map_err(|e| format!("{}: {e}", out.display()))
}

/// Fold linear i32 RGB to `max_edge` on the long side: a box mean over the source block of each output pixel, integer all the way, the division remainder carried along the row per channel so the row's sum is exact instead of every pixel sitting up to an LSB low. Returns the input untouched when it already fits.
pub fn fold_linear(lin: Vec<i32>, w: usize, h: usize, max_edge: usize) -> (usize, usize, Vec<i32>) {
    if w.max(h) <= max_edge || w == 0 || h == 0 {
        return (w, h, lin);
    }
    // WHY/PROOF: w and h are the file's, and an extreme aspect scales the short side to 0 — every box below would divide by it.
    let (tw, th) = if w >= h { (max_edge, (h * max_edge / w).max(1)) } else { ((w * max_edge / h).max(1), max_edge) };
    let mut out = vec![0i32; tw * th * 3];
    out.par_chunks_mut(tw * 3).enumerate().for_each(|(ty, row)| {
        let y0 = ty * h / th;
        let y1 = (ty + 1) * h / th;
        let mut rem = [0i64; 3];
        for tx in 0..tw {
            let x0 = tx * w / tw;
            let x1 = (tx + 1) * w / tw;
            let mut acc = [0i64; 3];
            let mut n = 0i64;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let i = (sy * w + sx) * 3;
                    acc[0] += lin[i] as i64;
                    acc[1] += lin[i + 1] as i64;
                    acc[2] += lin[i + 2] as i64;
                    n += 1;
                }
            }
            for ch in 0..3 {
                let t = acc[ch] + rem[ch];
                let q = t.div_euclid(n);
                rem[ch] = t - q * n;
                row[tx * 3 + ch] = q as i32;
            }
        }
    });
    (tw, th, out)
}

/// Serialize a `SpectralImage` to a VSF-Image file.
pub fn write_vsf(dec: &Decoded, output: &Path) -> Result<(), String> {
    let v = visual_of(dec);
    ascii_text(&v)?;
    let bytes = v.write()?;
    write_via_temp(output, |tmp| std::fs::write(tmp, &bytes).map_err(|e| format!("{}: {e}", output.display())))
}

/// The free text a visual writes as `a` (ASCII text) where vsf has no error to return and panics on text that is not ASCII: the camera's and the DNG's words (make, model, lens, profile name, the EXIF date) and a sidecar's title, text and observer can legitimately be anything, so the write is refused here, naming the field, before vsf sees it.
fn ascii_text(v: &vsf::visual::Visual) -> Result<(), String> {
    let mut text: Vec<(&str, &str)> = vec![("title", &v.title), ("text", &v.text), ("observer", &v.observer), ("profile_name", &v.foreign.profile_name), ("calibration_signature", &v.foreign.calibration_signature)];
    if let Some(c) = &v.capture {
        text.extend([("at_text", c.at_text.as_str()), ("make", &c.make), ("model", &c.model), ("sensor_module", &c.sensor_module), ("lens", &c.lens), ("mode", &c.mode), ("stack", &c.stack), ("shading", &c.shading)]);
    }
    if let Some(cal) = v.characterization.as_ref().and_then(|p| p.cal.as_ref()) {
        text.push(("cal_timestamp", &cal.timestamp));
    }
    if let Some(r) = &v.response {
        text.push(("response_prior", &r.prior));
    }
    for (name, s) in text {
        vsf::Ascii::new(s).map_err(|e| format!("{name}: {e}"))?;
    }
    Ok(())
}

/// The visual a decode writes as: the image's plane, profile and view log through the bridge, plus the capture facts (baseline included), the maker's crop and orientation on the plane, and the foreign metadata verbatim — nothing the ingest read is dropped.
pub fn visual_of(dec: &Decoded) -> vsf::visual::Visual {
    let mut capture = dec.capture.clone();
    capture.baseline = dec.baseline_ev;
    let mut v = vsf::visual::Visual::from_spectral_image(&dec.img, Some(capture), dec.foreign.clone());
    if let Some(p) = v.planes.first_mut() {
        p.maker_crop = dec.crop_hint.map(|[x0, y0, x1, y1]| [x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32]);
        p.orientation = orientation_code(&dec.img);
        p.at = dec.capture.at;
    }
    v.response = dec.response.clone();
    v.text = dec.text.clone();
    v.observer = dec.observer.clone();
    v
}

/// A visual back into a decode: the primary plane as the image, the capture facts and foreign metadata on the decode, the baseline mirrored, the maker's crop as the hint.
fn decoded_of_visual(v: vsf::visual::Visual) -> Result<Decoded, String> {
    let mut img = v.to_spectral_image().map_err(|e| e.to_string())?;
    let plane = v.primary_plane().ok_or("visual has no plane")?;
    // The plane's EXIF orientation is a hint for the `orientation` op (`idt/image.md`); a writer that stated it only on the plane (lumis) still means it, so it becomes the first view op unless the graph already orients.
    if (2..=8).contains(&plane.orientation) && orientation_code(&img) == 1 {
        let op = ViewOp { name: "orientation".to_string(), class: IdtClass::Technical, params: vec![plane.orientation as f32] };
        match img.view.as_mut() {
            Some(view) => view.ops.insert(0, op),
            None => img.view = orientation_view(plane.orientation),
        }
    }
    let crop_hint = plane.maker_crop.map(|[x, y, w, h]| [x as usize, y as usize, (x + w) as usize, (y + h) as usize]).filter(|&[x0, y0, x1, y1]| x0 < x1 && y0 < y1 && x1 <= plane.width && y1 <= plane.height);
    let capture = v.capture.clone().unwrap_or_default();
    let src_bits = if plane.depth == 0 { img.bit_depth() } else { plane.depth };
    Ok(Decoded { baseline_ev: capture.baseline, crop_hint, src_bits, capture, foreign: v.foreign.clone(), response: v.response.clone(), text: v.text.clone(), observer: v.observer.clone(), img })
}

/// The capture facts and foreign metadata out of a TIFF-family header. EXIF's date-time is local with no zone, so it rides as text; the instant stays unknown rather than guessed.
pub fn capture_of_meta(m: &crate::tiff::FrameMeta) -> (vsf::visual::Capture, vsf::visual::Foreign) {
    // A zero rational is a maker's "unknown" (a manual lens reports f/0 and 0 mm), not a measurement.
    let rat = |(n, d): (u32, u32)| if d == 0 || n == 0 { None } else { Some(n as f32 / d as f32) };
    let capture = vsf::visual::Capture {
        exposure_s: m.exposure_s.and_then(rat),
        f_number: m.f_number.and_then(rat),
        iso: m.iso.filter(|i| *i > 0).map(|i| i as f32),
        focal_mm: m.focal.and_then(rat),
        at_text: m.datetime.clone().unwrap_or_default(),
        location: m.gps.map(|(lat, lon)| vsf::types::WorldCoord::from_lat_lon(lat, lon)),
        altitude_m: m.altitude_m,
        mode: "single".into(),
        ..Default::default()
    };
    let foreign = vsf::visual::Foreign { xmp: m.xmp.clone(), icc: m.icc.clone(), profile_name: m.profile_name.clone().unwrap_or_default(), calibration_signature: m.cc_signature.clone().unwrap_or_default() };
    (capture, foreign)
}

pub(crate) fn rgb_channel_names() -> [String; 3] {
    ["R".to_string(), "G".to_string(), "B".to_string()]
}

/// Fixed-point shift for the render path. Q24 with u16 samples and i64 accumulation leaves ~2^23 of headroom even for a 36-sample X-Trans tile; coefficient quantisation error is ~2^-24 relative — three orders below the u16 output step.
const QSHIFT: u32 = 24;

/// Per-camera-channel integer render constants: `contribution_o = (coef[o] · raw_count) >> QSHIFT`, with `bias[o]` (the accumulated black level, same scale) subtracted once per output pixel. Derived in f64 from cmx × bin-weight × black/white normalisation × 65535 — float exists only HERE, deriving constants; the per-pixel loop is integer multiply-accumulate and one shift.
struct ChannelCoef {
    coef: [i64; 3],
}

/// Per-channel sensor level under the two contracts the metadata actually blesses: one scalar broadcast to every channel, or exactly one level per channel. Anything else is a malformed file — fail loud, never silently reuse a neighbour's level.
fn level(levels: &[f32], ch: usize, k: usize, what: &str) -> Result<f32, String> {
    match levels.len() {
        1 => Ok(levels[0]),
        n if n == k => Ok(levels[ch]),
        n => Err(format!("{what} level: {n} entries for {k} channels — neither scalar nor per-channel")),
    }
}

/// Build per-channel coefficient rows + the per-output bias. `tile_count[ch]` = samples of that channel per accumulation unit (tile for mosaic, 1 for planar). Channels ≥ 3 (or with degenerate ranges) get zero rows.
fn build_coefs(img: &SpectralImage, cmx: &Option<[f32; 9]>, tile_count: &[f64]) -> Result<(Vec<ChannelCoef>, [i64; 3]), String> {
    let identity = [1f32, 0., 0., 0., 1., 0., 0., 0., 1.];
    let m = cmx.as_ref().unwrap_or(&identity);
    let k = tile_count.len();
    let mut rows = Vec::with_capacity(k);
    let mut bias = [0i64; 3];
    let scale = (1u64 << QSHIFT) as f64;
    // Levels are validated against the IMAGE's channel count, not the render subset: planar renders take the first three channels of a possibly-wider file whose level arrays cover all its channels.
    let kimg = img.channel_count();
    for ch in 0..k {
        let black = level(&img.black, ch, kimg, "black")? as f64;
        let white = level(&img.white, ch, kimg, "white")? as f64;
        let range = white - black;
        let mut coef = [0i64; 3];
        if ch < 3 && range > 0. && tile_count[ch] > 0. {
            for o in 0..3 {
                let c = m[o * 3 + ch] as f64 * 65535. / (tile_count[ch] * range);
                coef[o] = (c * scale).round() as i64;
                // The black level enters once per sample; a tile has tile_count samples of this channel.
                bias[o] += (c * scale * black * tile_count[ch]).round() as i64;
            }
        }
        rows.push(ChannelCoef { coef });
    }
    Ok((rows, bias))
}

/// Round-to-nearest shift-down, SIGNED — no clamp: sub-black noise stays negative and above-white speculars stay above white, so exposure can move them back into view. The single display clamp lives at the encode boundary, after the exposure multiply. Magnitude proof for the i32 cast: coef·raw ≈ |m|·65535·(raw−black)/range, and raw overshoots white by small factors — a few 2^20 at the wildest, nowhere near 2^31.
#[inline]
fn q_to_lin(acc: i64) -> i32 {
    ((acc + (1i64 << (QSHIFT - 1))) >> QSHIFT) as i32
}

/// Inverse (gather) mapping of an EXIF orientation: DISPLAY pixel (dx, dy) → source pixel in the PRE-orientation `w × h` buffer. Identity for codes outside 2..=8. Shared by the display permute and the histogram's raw-sample lookup, so they can never disagree about which sensor tile a screen pixel shows.
pub fn orientation_src(code: u16, w: usize, h: usize, dx: usize, dy: usize) -> (usize, usize) {
    match code {
        2 => (w - 1 - dx, dy),
        3 => (w - 1 - dx, h - 1 - dy),
        4 => (dx, h - 1 - dy),
        5 => (dy, dx),
        6 => (dy, h - 1 - dx),
        7 => (w - 1 - dy, h - 1 - dx),
        8 => (w - 1 - dy, dx),
        _ => (dx, dy),
    }
}

/// Forward mapping of an EXIF orientation: SOURCE pixel (sx, sy) in the pre-orientation `w × h` buffer → the DISPLAY pixel showing it. The exact inverse of [`orientation_src`] (tested over every code) — for carrying a sensor-space rect, like the maker's crop, onto the screen.
pub fn orientation_dst(code: u16, w: usize, h: usize, sx: usize, sy: usize) -> (usize, usize) {
    match code {
        2 => (w - 1 - sx, sy),
        3 => (w - 1 - sx, h - 1 - sy),
        4 => (sx, h - 1 - sy),
        5 => (sy, sx),
        6 => (h - 1 - sy, sx),
        7 => (h - 1 - sy, w - 1 - sx),
        8 => (sy, w - 1 - sx),
        _ => (sx, sy),
    }
}

/// Compose an EXIF orientation code with a further 90° display rotation: the code `r` such that `display(r) = rot(display(code))`. The eight codes are the dihedral group of the frame; each is a signed 2×2 map from source axes to display axes (x right, y down; 6 = rotate 90 CW ⇒ x' = h−1−y, y' = x ⇒ [[0,−1],[1,0]] — the same convention [`orientation_src`] inverts), so composition is a 2×2 integer product and a table lookup. `cw` false ⇒ counter-clockwise. Applying CW four times from any code returns it.
pub fn rotate_code(code: u16, cw: bool) -> u16 {
    const M: [[i8; 4]; 8] = [
        [1, 0, 0, 1],   // 1 normal
        [-1, 0, 0, 1],  // 2 mirror H
        [-1, 0, 0, -1], // 3 rotate 180
        [1, 0, 0, -1],  // 4 mirror V
        [0, 1, 1, 0],   // 5 transpose
        [0, -1, 1, 0],  // 6 rotate 90 CW
        [0, -1, -1, 0], // 7 transverse
        [0, 1, -1, 0],  // 8 rotate 90 CCW
    ];
    let m = M[(code - 1) as usize];
    let r: [i8; 4] = if cw { M[5] } else { M[7] };
    // r · m
    let p = [r[0] * m[0] + r[1] * m[2], r[0] * m[1] + r[1] * m[3], r[2] * m[0] + r[3] * m[2], r[2] * m[1] + r[3] * m[3]];
    M.iter().position(|c| *c == p).map(|i| i as u16 + 1).unwrap_or(1)
}

/// The operator's recorded exposure from the view log, in stops — the `exposure` op opsin writes when converting to VSF. `None` when the file records none, which is every source but a VSF opsin has graded. This is the OPERATOR's setting, so it lands on the slider, unlike the file's `baseline_ev`, which is characterization and goes into the render.
pub fn stored_exposure_ev(img: &SpectralImage) -> Option<f32> {
    img.view
        .as_ref()
        .and_then(|v| v.ops.iter().find(|op| op.name == "exposure"))
        .and_then(|op| op.params.first())
        .copied()
        .filter(|ev| ev.is_finite())
}

/// The EXIF orientation code from the view log: the `orientation` op's first param when present and a real transform (2..=8), else 1 (display as stored).
pub fn orientation_code(img: &SpectralImage) -> u16 {
    img.view
        .as_ref()
        .and_then(|v| v.ops.iter().find(|op| op.name == "orientation"))
        .and_then(|op| op.params.first())
        .map(|&p| p as u16)
        .filter(|c| (2..=8).contains(c))
        .unwrap_or(1)
}

/// Apply an EXIF orientation code to an interleaved 3-channel buffer — display-time only, the stored sensor plane is never touched. Codes 5..=8 swap the output dims; anything outside 2..=8 passes through unmoved. Mapping is (source → display): 2 mirror-H, 3 rotate 180, 4 mirror-V, 5 transpose, 6 rotate 90 CW, 7 transverse, 8 rotate 90 CCW — implemented as the INVERSE gather (each destination pixel fetches its source) so destination rows are independent and split across the rayon pool.
fn apply_orientation(w: usize, h: usize, rgb: Vec<i32>, code: u16) -> (usize, usize, Vec<i32>) {
    if !(2..=8).contains(&code) {
        return (w, h, rgb);
    }
    let (ow, oh) = if code >= 5 { (h, w) } else { (w, h) };
    let mut out = vec![0i32; rgb.len()];
    out.par_chunks_mut(ow * 3).enumerate().for_each(|(dy, out_row)| {
        for dx in 0..ow {
            let (sx, sy) = orientation_src(code, w, h, dx, dy);
            let src = (sy * w + sx) * 3;
            out_row[dx * 3..dx * 3 + 3].copy_from_slice(&rgb[src..src + 3]);
        }
    });
    (ow, oh, out)
}

/// A plane deeper than 16 bits, seen through its top 16: the render, the histogram and the pixel readout all work on u16 counts, and a deep plane (a Lumis stack's exact sums: 638 frames of a Pixel 8 Pro is 20 bits, Nick 2026-12-26) has no u16 form (`unpack_u16` panics above 16, which left the window's bar at 60 % forever). The counts are shifted down by `depth − 16` and the black and white levels divided by the same power of two, so every ratio the render takes is the file's own to within the bits dropped. This is a VIEW of the plane: the file, and the decode a conversion writes from, keep every bit. A plane of 16 bits or fewer is borrowed as it is.
pub fn window16(img: &SpectralImage) -> Result<std::borrow::Cow<'_, SpectralImage>, String> {
    let depth = img.bit_depth();
    if depth <= 16 {
        return Ok(std::borrow::Cow::Borrowed(img));
    }
    // WHY/PROOF: the depth is the file's, and vsf unpacks into u64 at most (it panics past 64); a wider plane is refused by name instead.
    if depth > 64 {
        return Err(format!("a {depth}-bit plane: opsin reads planes up to 64 bits"));
    }
    let shift = depth as u32 - 16;
    // Unpacked a block of samples at a time across the pool, each block reading only its own bytes: one thread walking a 50 MP plane a sample at a time took a second, and a clip pays it every frame.
    let view = vsf::types::packed_view::BitPackedView::of(&img.samples)?;
    let total = view.len();
    const BLOCK: usize = 1 << 16;
    let mut counts = vec![0u16; total];
    counts.par_chunks_mut(BLOCK).enumerate().try_for_each(|(i, out)| -> Result<(), String> {
        let n = out.len();
        // Up to 32 bits a sample reads thru a u64 window; wider needs the u128 one, several times slower.
        if depth <= 32 {
            for (o, v) in out.iter_mut().zip(view.unpack_range_u32(i * BLOCK, n)?) {
                *o = (v >> shift) as u16;
            }
        } else {
            for (o, v) in out.iter_mut().zip(view.unpack_range_u64(i * BLOCK, n)?) {
                *o = (v >> shift) as u16;
            }
        }
        Ok(())
    })?;
    let scale = 1. / (1u64 << shift) as f32;
    let mut out = img.clone();
    out.samples = BitPackedTensor::pack(16, img.samples.shape.clone(), &counts);
    out.black = img.black.iter().map(|b| b * scale).collect();
    out.white = img.white.iter().map(|w| w * scale).collect();
    Ok(std::borrow::Cow::Owned(out))
}

/// Render to linear SIGNED interleaved RGB, white at 65535 — values outside 0..65535 are preserved (negative = read noise below black / out-of-Rec.2020-gamut; above = speculars past the illuminant peak), so exposure can recover them; the single display clamp happens at the encode boundary, and so does the clip indicator (lumis `preview_sub` semantics after the display matrix + EV gain — see `encode_pixels`), so this buffer stays clean for both re-encoding and JPEG export. Mosaic: each CFA tile → one output pixel (2:1 for a 2×2 Bayer). The debayer bin, the black/white normalisation, and the camera→Rec.2020 cmx are **baked into integer Q24 constants** — the per-pixel work is one `i64` multiply-accumulate per (sample × output) and a shift; no float touches a pixel (see [`build_coefs`]). Without a cmx the constants encode a plain channel-averaged bin (raw camera space). Planar sources take the first three channels. Last, the view log's `orientation` op (EXIF tag 274, recorded at ingest) permutes the OUTPUT buffer — display honours the camera's claim while the stored plane stays exactly as captured.
pub fn to_linear(dec: &Decoded) -> Result<(usize, usize, Vec<i32>), String> {
    to_linear_in(dec, Target::Rec2020)
}

/// [`to_linear`] with the landing space chosen: the same integer pipeline, only the matrix differs. The same render at the sensor's OWN resolution: RCD demosaic instead of the tile bin, so an exported JPEG is a full-resolution deliverable rather than the quarter-pixel-count view buffer (a 4080×3072 Bayer frame exported 2040×1536 until 2026-10-05). Bayer only — RCD is a 2×2 algorithm, so a quad-Bayer tile, a planar source or anything else falls back to [`to_linear_in`], which is also exactly right for them: a planar source has nothing to demosaic. `progress` is called with 0..=1 as the passes complete, for a host that draws a bar.
pub fn to_linear_full(dec: &Decoded, target: Target, progress: &dyn Fn(f32)) -> Result<(usize, usize, Vec<i32>), String> {
    let img = &dec.img;
    let PlaneLayout::Mosaic { cfa } = &img.layout else { return to_linear_in(dec, target) };
    if cfa.shape[0] != 2 || cfa.shape[1] != 2 {
        return to_linear_in(dec, target);
    }
    let win = window16(img)?;
    let img = &*win;
    let (w, h) = (img.width, img.height);
    let counts = img.samples.unpack_u16();
    progress(0.05);

    // RCD wants each pixel's own CFA channel in place, the other two zero; it fills them in.
    // WHY/PROOF: CFA channel indices are the file's, and past 2 they index off RCD's three channels.
    let tile: Vec<usize> = cfa.data.iter().map(|&c| (c as usize).min(2)).collect();
    let mut rcd = crate::debayer::RcdData::new(w, h, Box::new(move |row: usize, col: usize| tile[(row % 2) * 2 + col % 2]));
    for y in 0..h {
        let row = &mut rcd.data[y];
        for x in 0..w {
            row[x][(rcd.fc)(y, x)] = counts[y * w + x];
        }
    }
    progress(0.15);
    rcd.rcd_demosaic(&crate::debayer::RawImage::new(w, h));
    progress(0.75);

    // Same colour math as the binned path, one sample per channel per pixel instead of a tile's worth.
    let cmx = display_matrix(img, target, dec.baseline_ev);
    let (rows, bias) = build_coefs(img, &cmx, &[1f64; 3])?;
    let mut rgb = vec![0i32; w * h * 3];
    rgb.par_chunks_mut(w * 3).enumerate().for_each(|(y, out_row)| {
        let src = &rcd.data[y];
        for x in 0..w {
            let cam = [src[x][0] as i64, src[x][1] as i64, src[x][2] as i64];
            for o in 0..3 {
                let acc = rows[0].coef[o] * cam[0] + rows[1].coef[o] * cam[1] + rows[2].coef[o] * cam[2] - bias[o];
                out_row[x * 3 + o] = q_to_lin(acc);
            }
        }
    });
    // RCD is a 5×5 algorithm: its interior loops run 4..n−4, and its own `border_interpolate` replicates the ring from row 4 — which is itself still inside the partially-converged zone. On a flat field the outer pixels come back ~44% high, and on a real 12 MP frame that ring was the whole of the 0.31% the full render differed from the binned one. So the ring takes the BINNED render instead: the tile average through the same matrix — real data at half resolution, which is exactly what the viewer shows there — rather than a fabricated replica of a bad row.
    const RCD_EDGE: usize = 8;
    if w > RCD_EDGE * 2 && h > RCD_EDGE * 2 {
        let mut tile_count = vec![0f64; 3];
        for &c in &cfa.data {
            // WHY/PROOF: CFA channel indices are the file's, and past 2 they index off the three-slot count.
            tile_count[(c as usize).min(2)] += 1.;
        }
        let (brows, bbias) = build_coefs(img, &cmx, &tile_count)?;
        let binned_at = |x: usize, y: usize| -> [i32; 3] {
            let (bx, by) = (x / 2 * 2, y / 2 * 2);
            let mut acc = [-bbias[0], -bbias[1], -bbias[2]];
            for ty in 0..2 {
                for tx in 0..2 {
                    // WHY/PROOF: CFA channel indices are the file's, and past 2 they index off the three binned rows.
                    let ch = (cfa.data[ty * 2 + tx] as usize).min(2);
                    let c = &brows[ch].coef;
                    let v = counts[(by + ty) * w + bx + tx] as i64;
                    for o in 0..3 {
                        acc[o] += c[o] * v;
                    }
                }
            }
            [q_to_lin(acc[0]), q_to_lin(acc[1]), q_to_lin(acc[2])]
        };
        for y in 0..h {
            let edge_row = y < RCD_EDGE || y >= h - RCD_EDGE;
            for x in 0..w {
                if edge_row || x < RCD_EDGE || x >= w - RCD_EDGE {
                    let px = binned_at(x, y);
                    rgb[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&px);
                }
            }
        }
    }
    progress(0.95);
    let out = apply_orientation(w, h, rgb, orientation_code(img));
    progress(1.);
    Ok(out)
}

pub fn to_linear_in(dec: &Decoded, target: Target) -> Result<(usize, usize, Vec<i32>), String> {
    to_linear_of(&*window16(&dec.img)?, dec.baseline_ev, target)
}

/// [`to_linear_in`] on a plane already at 16 bits or under ([`window16`]'s), for a caller that windows once and reads the plane twice (the view: the render and its raw copy).
pub fn to_linear_of(img: &SpectralImage, baseline_ev: f32, target: Target) -> Result<(usize, usize, Vec<i32>), String> {
    // Display matrix derived fresh from the stored VSF-RGB profile: VSF_RGB2REC2020 × elected entry (the identity when there is no profile — the samples are VSF RGB), white-normalized. None ⇒ raw passthrough, only for a foreign target or a singular result.
    let cmx = display_matrix(img, target, baseline_ev);
    let counts = img.samples.unpack_u16();

    let (out_w, out_h, rgb) = match &img.layout {
        PlaneLayout::Mosaic { cfa } => {
            let th = cfa.shape[0];
            let tw = cfa.shape[1];
            let ow = img.width / tw;
            let oh = img.height / th;

            // Per-CFA-channel sample count in one tile (uniform across the image).
            let kmax = *cfa.data.iter().max().unwrap_or(&0) as usize + 1;
            let mut tile_count = vec![0f64; kmax];
            for &c in &cfa.data {
                tile_count[c as usize] += 1.;
            }
            let (rows, bias) = build_coefs(img, &cmx, &tile_count)?;

            // Output rows are independent (each reads only its own tile rows), so the pass splits across the rayon pool.
            let mut rgb = vec![0i32; ow * oh * 3];
            rgb.par_chunks_mut(ow * 3).enumerate().for_each(|(by, out_row)| {
                for bx in 0..ow {
                    let mut acc = [-bias[0], -bias[1], -bias[2]];
                    for ty in 0..th {
                        let row = (by * th + ty) * img.width + bx * tw;
                        for tx in 0..tw {
                            let ch = cfa.data[ty * tw + tx] as usize;
                            let c = &rows[ch].coef;
                            let v = counts[row + tx] as i64;
                            acc[0] += c[0] * v;
                            acc[1] += c[1] * v;
                            acc[2] += c[2] * v;
                        }
                    }
                    out_row[bx * 3] = q_to_lin(acc[0]);
                    out_row[bx * 3 + 1] = q_to_lin(acc[1]);
                    out_row[bx * 3 + 2] = q_to_lin(acc[2]);
                }
            });
            (ow, oh, rgb)
        }
        PlaneLayout::Planar => {
            let k = img.channel_count();
            if k < 3 {
                return Err(format!("need ≥3 channels for an RGB rendering, got {k}"));
            }
            let (rows, bias) = build_coefs(img, &cmx, &vec![1f64; 3])?;
            let n = img.width * img.height;
            let w = img.width;
            let mut rgb = vec![0i32; n * 3];
            rgb.par_chunks_mut(w * 3).enumerate().for_each(|(y, out_row)| {
                for x in 0..w {
                    let i = y * w + x;
                    let cam = [counts[i] as i64, counts[n + i] as i64, counts[2 * n + i] as i64];
                    for o in 0..3 {
                        let acc = rows[0].coef[o] * cam[0] + rows[1].coef[o] * cam[1] + rows[2].coef[o] * cam[2] - bias[o];
                        out_row[x * 3 + o] = q_to_lin(acc);
                    }
                }
            });
            (img.width, img.height, rgb)
        }
    };

    Ok(apply_orientation(out_w, out_h, rgb, orientation_code(img)))
}

#[cfg(test)]
mod tests {

    /// A vector document is drawn, not read as an image: fitted to its root node's view at the view's aspect, named in the HUD with the objects it could not draw.
    #[test]
    fn a_vector_scene_is_drawn_at_its_views_aspect() {
        use vsf::types::{Ellipse, Node, Nums, Paint, Text};
        let mut root = Node::new();
        root.view = Some(Nums::centre_half_f32([0., 0.], [2., 1.]));
        root.children.push(vsf::VsfType::roe(Box::new(Ellipse { geometry: Nums::centre_half_f32([0., 0.], [1., 1.]), rotation: None, start: None, sweep: None, fill: Some(Paint::colour(vsf::VsfType::rck).unwrap()), stroke: None })));
        root.children.push(vsf::VsfType::rot(Box::new(Text::new(vsf::VsfType::a(vsf::Ascii::lit("hi")), Nums::f32(vec![2], vec![0., 0.]).unwrap(), vsf::types::Num::from(0.25f32), Paint::colour(vsf::VsfType::rck).unwrap()))));
        let (name, fields) = vsf::types::renderable::scene_section(vsf::VsfType::ron(Box::new(root)));
        let bytes = vsf::vsf_builder::VsfBuilder::new().add_section(name, fields).build().unwrap();
        let dec = super::decode_known(std::path::Path::new("scene.vsf"), &bytes, crate::sniff::sniff(&bytes)).unwrap();
        assert_eq!((dec.img.width, dec.img.height), (super::VECTOR_SIDE, super::VECTOR_SIDE / 2));
        assert!(dec.img.model.contains("2 objects") && dec.img.model.contains("rot text"), "{}", dec.img.model);
    }
    use super::*;

    /// A fresh scratch directory per test, so the path checks never see another test's files.
    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("opsin-out-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn output_check_refuses_the_source_however_spelled() {
        let dir = scratch("source");
        let src = dir.join("shot.jpg");
        std::fs::write(&src, b"original").unwrap();
        // The same path, and the same file thru a different spelling: both are the source, and no second ask lifts the refusal.
        assert_eq!(check_output(Some(&src), &src, false), Err(OutputRefusal::IsSource));
        assert_eq!(check_output(Some(&src), &src, true), Err(OutputRefusal::IsSource));
        // Path equality already folds a `.` component, so the spelling that only canonicalisation resolves is a symlink to the source.
        #[cfg(unix)]
        {
            let link = dir.join("link.jpg");
            std::os::unix::fs::symlink(&src, &link).unwrap();
            assert_ne!(link, src);
            assert_eq!(check_output(Some(&src), &link, true), Err(OutputRefusal::IsSource));
            assert_eq!(check_output(Some(&link), &src, true), Err(OutputRefusal::IsSource));
        }
        // A DNG beside its camera JPEG: the JPEG is not the source, so it is the existing-target case, never the source case.
        let dng = dir.join("shot.dng");
        std::fs::write(&dng, b"raw").unwrap();
        assert_eq!(check_output(Some(&dng), &src, false), Err(OutputRefusal::Exists));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn output_check_asks_before_an_existing_target_and_passes_a_fresh_one() {
        let dir = scratch("exists");
        let src = dir.join("shot.dng");
        std::fs::write(&src, b"raw").unwrap();
        let fresh = dir.join("shot.jpg");
        assert_eq!(check_output(Some(&src), &fresh, false), Ok(()));
        std::fs::write(&fresh, b"camera jpeg").unwrap();
        assert_eq!(check_output(Some(&src), &fresh, false), Err(OutputRefusal::Exists));
        assert_eq!(check_output(Some(&src), &fresh, true), Ok(()));
        // No source at all (a live frame): only the existing-target rule applies.
        assert_eq!(check_output(None, &fresh, false), Err(OutputRefusal::Exists));
        assert_eq!(check_output(None, &dir.join("live.jpg"), false), Ok(()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn temp_write_leaves_the_target_intact_when_the_encode_fails() {
        let dir = scratch("temp");
        let out = dir.join("shot.jpg");
        std::fs::write(&out, b"camera jpeg").unwrap();
        // An encode that writes half its output and then fails: the target keeps every byte, and no temp is left beside it.
        let r = write_via_temp(&out, |tmp| {
            std::fs::write(tmp, b"half a").unwrap();
            Err("encoder fell over".to_string())
        });
        assert_eq!(r, Err("encoder fell over".to_string()));
        assert_eq!(std::fs::read(&out).unwrap(), b"camera jpeg");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        // An encode that succeeds replaces the target whole, and again leaves nothing beside it.
        write_via_temp(&out, |tmp| std::fs::write(tmp, b"new jpeg").map_err(|e| e.to_string())).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"new jpeg");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A 2×1 buffer: pixel A left, pixel B right, distinct per-channel values.
    fn two_px() -> Vec<i32> {
        vec![1, 2, 3, 4, 5, 6]
    }

    #[test]
    fn orientation_identity_and_invalid_pass_through() {
        for code in [0, 1, 9, 42] {
            let (w, h, out) = apply_orientation(2, 1, two_px(), code);
            assert_eq!((w, h), (2, 1));
            assert_eq!(out, two_px());
        }
    }

    #[test]
    fn orientation_transforms_map_corners_correctly() {
        // (code, expected dims, expected buffer) for the 2×1 [A B] source.
        let a = [1, 2, 3];
        let b = [4, 5, 6];
        let cat = |first: &[i32; 3], second: &[i32; 3]| [first.as_slice(), second.as_slice()].concat();
        let cases = [
            (2, (2, 1), cat(&b, &a)),  // mirror-H: [B A]
            (3, (2, 1), cat(&b, &a)),  // rotate 180 of a single row = mirror-H
            (4, (2, 1), cat(&a, &b)),  // mirror-V of a single row = unchanged
            (5, (1, 2), cat(&a, &b)),  // transpose: column [A; B]
            (6, (1, 2), cat(&a, &b)),  // rotate 90 CW: column [A; B] (h=1 so no flip)
            (7, (1, 2), cat(&b, &a)),  // transverse: column [B; A]
            (8, (1, 2), cat(&b, &a)),  // rotate 90 CCW: column [B; A]
        ];
        for (code, dims, expect) in cases {
            let (w, h, out) = apply_orientation(2, 1, two_px(), code);
            assert_eq!((w, h), dims, "dims for code {code}");
            assert_eq!(out, expect, "buffer for code {code}");
        }
    }

    /// A lossless 2×2 WebP with alpha thru the ingest: the fully opaque sRGB white and mid-grey pixels land at their linear u16 values, the transparent one composites to black, the half-alpha one to half its linear value.
    #[test]
    fn webp_ingests_srgb_and_composites_alpha_over_black() {
        // Pixels row-major: white α255, sRGB 128 α255, white α0, white α128.
        let px: [u8; 16] = [255, 255, 255, 255, 128, 128, 128, 255, 255, 255, 255, 0, 255, 255, 255, 128];
        let mut bytes = Vec::new();
        image_webp::WebPEncoder::new(&mut bytes).encode(&px, 2, 2, image_webp::ColorType::Rgba8).unwrap();
        let path = std::env::temp_dir().join(format!("opsin-webp-test-{}.webp", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let dec = load_any(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!((dec.img.width, dec.img.height), (2, 2));
        assert_eq!(dec.img.profile.as_ref().unwrap().entries[0].source, "webp_assumed_srgb");
        // Planar [3, h, w]: the red plane is the first four samples.
        let all = dec.img.samples.unpack_u16();
        let r = &all[..4];
        #[allow(deprecated)]
        let grey = (vsf::colour::srgb_eotf(128. / 255.) * 65535.).round() as u16;
        assert_eq!(r[0], 65535);
        assert_eq!(r[1], grey);
        assert_eq!(r[2], 0);
        assert_eq!(r[3], ((65535u32 * 128 + 127) / 255) as u16);
        // The green and blue planes agree with red for the neutral pixels.
        assert_eq!(all[4 + 1], grey);
        assert_eq!(all[8 + 3], ((65535u32 * 128 + 127) / 255) as u16);
    }

    /// The crate's own hero image is a lossy VP8 WebP: it opens, at its known size, thru the same path.
    #[test]
    fn webp_lossy_hero_opens() {
        let path = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/opsin.webp"));
        let dec = load_any(path).unwrap();
        assert_eq!((dec.img.width, dec.img.height), (1024, 1024));
        assert!(is_supported(path));
    }

    /// A minimal EXIF block: TIFF header + IFD0 with the one Orientation entry, in either byte order.
    fn exif_block(code: u16, le: bool) -> Vec<u8> {
        let (w16, w32): (fn(u16) -> [u8; 2], fn(u32) -> [u8; 4]) = if le { (u16::to_le_bytes, u32::to_le_bytes) } else { (u16::to_be_bytes, u32::to_be_bytes) };
        let mut t = if le { b"II".to_vec() } else { b"MM".to_vec() };
        t.extend(w16(42));
        t.extend(w32(8));
        t.extend(w16(1));
        t.extend(w16(0x0112));
        t.extend(w16(3));
        t.extend(w32(1));
        t.extend(w16(code));
        t.extend([0, 0]);
        t.extend(w32(0));
        t
    }

    /// A 16×8 sRGB frame, left half white, right half black — so a rotation is unambiguous.
    fn half_white() -> Vec<u8> {
        (0..8).flat_map(|_| (0..16).flat_map(|x| [if x < 8 { 255u8 } else { 0 }; 3])).collect()
    }

    /// After orientation 6 (rotate 90° CW) the left half of the stored frame is the TOP half of the display.
    fn assert_turned_cw(dec: &Decoded) {
        assert_eq!(orientation_code(&dec.img), 6);
        let (w, h, lin) = to_linear(dec).unwrap();
        assert_eq!((w, h), (8, 16), "display dims");
        let mean = |rows: std::ops::Range<usize>| rows.clone().flat_map(|y| (0..w).map(move |x| (y, x))).map(|(y, x)| lin[(y * w + x) * 3 + 1] as f64).sum::<f64>() / (rows.len() * w) as f64;
        assert!(mean(0..6) > 50_000. && mean(10..16) < 5_000., "top {} bottom {}", mean(0..6), mean(10..16));
    }

    /// A chameleon IDT is recognised whether chameleon wrote the DNG (named) or opsin pasted it in place (one matrix in every slot, D50); a factory pair, a factory single at A or D65, and the uncalibrated identity sentinel are not.
    #[test]
    fn chameleon_idt_is_recognised_by_name_or_paste_signature() {
        let (m, f) = ([1., 0.1, 0., 0., 1., 0., 0., 0., 1.], [0.9, 0., 0., 0., 1., 0.2, 0., 0., 1.]);
        assert!(chameleon_idt(Some(m), 17, Some(f), true, false, false, None), "named");
        assert!(chameleon_idt(Some(m), 23, Some(m), false, false, false, None), "old paste: same matrix in both slots");
        assert!(chameleon_idt(Some(m), 23, None, false, false, false, None), "old paste: a lone D50 matrix");
        assert!(chameleon_idt(Some(m), 17, Some(f), false, false, true, Some("unit")), "signed calibration, unit");
        assert!(chameleon_idt(Some(m), 17, Some(f), false, false, true, None), "signed calibration, no XMP tier");
        assert!(!chameleon_idt(Some(m), 17, Some(f), false, false, true, Some("model")), "signed, but a model-tier transplant");
        assert!(!chameleon_idt(Some(m), 17, Some(f), false, false, false, None), "factory pair");
        assert!(!chameleon_idt(Some(m), 21, None, false, false, false, None), "factory single at D65");
        assert!(!chameleon_idt(Some(IDENTITY3), 23, None, false, true, false, None), "uncalibrated sentinel");
        assert!(!chameleon_idt(None, 0, None, false, false, false, None), "no matrix");
    }

    #[test]
    fn orientation_dst_inverts_orientation_src() {
        let (w, h) = (5, 3);
        for code in 1..=8u16 {
            let (dw, dh) = if code >= 5 { (h, w) } else { (w, h) };
            for dy in 0..dh {
                for dx in 0..dw {
                    let (sx, sy) = orientation_src(code, w, h, dx, dy);
                    assert_eq!(orientation_dst(code, w, h, sx, sy), (dx, dy), "code {code}");
                }
            }
        }
    }

    #[test]
    fn exif_orientation_reads_both_byte_orders_and_rejects_junk() {
        for code in 1..=8 {
            assert_eq!(exif_orientation(&exif_block(code, true)), Some(code));
            assert_eq!(exif_orientation(&exif_block(code, false)), Some(code));
        }
        assert_eq!(exif_orientation(b"II*\0"), None);
        assert_eq!(exif_orientation(&[]), None);
        let mut cut = exif_block(6, false);
        cut.truncate(14);
        assert_eq!(exif_orientation(&cut), None, "truncated IFD must not read past the end");
    }

    /// A JPEG's EXIF Orientation (APP1) reaches the display: tagged rotate-90-CW, it renders turned (Nick 2026-10-08: "Jpeg rotation metadata seems to be ignored").
    #[test]
    fn jpeg_exif_orientation_turns_the_display() {
        let mut enc = Vec::new();
        jpeg_encoder::Encoder::new(&mut enc, 95).encode(&half_white(), 16, 8, jpeg_encoder::ColorType::Rgb).unwrap();
        for le in [true, false] {
            let exif = exif_block(6, le);
            let mut app1 = vec![0xFF, 0xE1];
            app1.extend(((exif.len() + 8) as u16).to_be_bytes());
            app1.extend(b"Exif\0\0");
            app1.extend(&exif);
            let mut jpg = enc[..2].to_vec();
            jpg.extend(&app1);
            jpg.extend(&enc[2..]);
            assert_turned_cw(&ingest_jpeg(&jpg).unwrap());
        }
        // Untagged: nothing recorded, displayed as stored.
        assert!(ingest_jpeg(&enc).unwrap().img.view.is_none());
    }

    /// A WebP's EXIF chunk (extended format) reaches the display the same way — bare TIFF block per the spec, or JPEG-style `Exif\0\0`-prefixed as some writers emit.
    #[test]
    fn webp_exif_orientation_turns_the_display() {
        let mut simple = Vec::new();
        image_webp::WebPEncoder::new(&mut simple).encode(&half_white(), 16, 8, image_webp::ColorType::Rgb8).unwrap();
        for prefixed in [false, true] {
            let mut exif = if prefixed { b"Exif\0\0".to_vec() } else { Vec::new() };
            exif.extend(exif_block(6, true));
            let mut body = b"WEBP".to_vec();
            body.extend(b"VP8X");
            body.extend(10u32.to_le_bytes());
            body.extend([0x08, 0, 0, 0]); // EXIF present
            body.extend(&15u32.to_le_bytes()[..3]);
            body.extend(&7u32.to_le_bytes()[..3]);
            body.extend(&simple[12..]); // the VP8L chunk
            body.extend(b"EXIF");
            body.extend((exif.len() as u32).to_le_bytes());
            body.extend(&exif);
            if exif.len() & 1 == 1 {
                body.push(0);
            }
            let mut webp = b"RIFF".to_vec();
            webp.extend((body.len() as u32).to_le_bytes());
            webp.extend(body);
            assert_turned_cw(&ingest_webp(&webp).unwrap());
        }
    }

    #[test]
    fn to_linear_honours_view_orientation() {
        // 2×1 planar RGB with no profile — VSF RGB by specification — tagged rotate-90-CCW (code 8): display comes back 1×2 with the right pixel on top. Rendered in VSF RGB so the camera matrix is the identity and the white (Illuminant E) normalizes to exactly 1: the values pass through bit-exact and only the orientation moves them. The stored plane is untouched.
        let img = SpectralImage {
            width: 2,
            height: 1,
            channels: rgb_channel_names().into_iter().map(|name| SpectralChannel { name, curve: None }).collect(),
            layout: PlaneLayout::Planar,
            samples: BitPackedTensor::pack(16, vec![3, 1, 2], &[10u16, 20, 30, 40, 50, 60]),
            black: vec![0.; 3],
            white: vec![65535.; 3],
            make: String::new(),
            model: String::new(),
            provenance: Provenance::default(),
            profile: None,
            view: Some(ViewTransform {
                space: "vsf_rgb_linear".to_string(),
                ops: vec![ViewOp { name: "orientation".to_string(), class: IdtClass::Technical, params: vec![8.] }],
            }),
        };
        let (w, h, lin) = to_linear_in(&Decoded { img, src_bits: 16, baseline_ev: 0., crop_hint: None, capture: Default::default(), foreign: Default::default(), response: None, text: String::new(), observer: String::new() }, Target::VsfRgb).unwrap();
        assert_eq!((w, h), (1, 2));
        assert_eq!(lin, vec![20, 40, 60, 10, 30, 50]);
    }

    /// A profile-less 2×1 planar RGB at the given baseline, rendered in VSF RGB. No profile ⇒ identity matrix and Illuminant E, which normalizes to exactly 1, so at baseline 0 the stored counts pass through bit-exact and any change is the baseline alone. A neutral capture — every channel at the same fraction of its range — renders to exactly `frac × display_channel_gains`, which is the contract the histogram leans on to place a raw count where its light actually lands. Uses a real camera matrix and a nonzero baseline, so the row sums are nothing like `2^baseline` (the lumis frame of 2026-10-02: 18.3 / 6.8 / 22.4 against a flat 15.2) and a scalar gain would show the three channels up to 1.75 stops apart.
    #[test]
    fn neutral_capture_lands_at_the_channel_gains() {
        let dng_cm1 = [1.23615396, -0.3672920167, -0.07938161492, -0.3309353888, 1.556956172, 0.127306819, -0.1197145134, 0.4332881272, 0.5436184406];
        let entry = derive_profile(dng_cm1, 21, "test").unwrap();
        let (black, white) = (3023f32, 48320f32);
        for frac in [0.25f32, 0.5, 0.75] {
            let v = (black + frac * (white - black)).round() as u16;
            let img = SpectralImage {
                width: 2,
                height: 2,
                channels: rgb_channel_names().into_iter().map(|name| SpectralChannel { name, curve: None }).collect(),
                layout: PlaneLayout::Mosaic { cfa: Tensor::new(vec![2, 2], vec![1u8, 2, 0, 1]) },
                samples: BitPackedTensor::pack(16, vec![2, 2], &[v; 4]),
                black: vec![black; 3],
                white: vec![white; 3],
                make: String::new(),
                model: String::new(),
                provenance: Provenance::default(),
                profile: Some(ColourProfile { target: "vsf_rgb".to_string(), entries: vec![entry.clone()], dng_colormatrix: [None, None], patches: None, cal: None }),
                view: None,
            };
            let dec = Decoded { img, src_bits: 16, baseline_ev: 3.925, crop_hint: None, capture: Default::default(), foreign: Default::default(), response: None, text: String::new(), observer: String::new() };
            let gains = display_channel_gains(&dec, Target::Rec2020);
            let lin = to_linear(&dec).unwrap().2;
            for ch in 0..3 {
                let rendered = lin[ch] as f32 / 65535.;
                let predicted = frac * gains[ch];
                assert!((rendered - predicted).abs() < 2e-3, "frac {frac} ch {ch}: rendered {rendered} vs histogram's {predicted}");
            }
        }
        // And the whole point: those gains are NOT a flat 2^baseline.
        let dec = Decoded {
            img: SpectralImage {
                width: 2, height: 2,
                channels: rgb_channel_names().into_iter().map(|name| SpectralChannel { name, curve: None }).collect(),
                layout: PlaneLayout::Mosaic { cfa: Tensor::new(vec![2, 2], vec![1u8, 2, 0, 1]) },
                samples: BitPackedTensor::pack(16, vec![2, 2], &[0u16; 4]),
                black: vec![black; 3], white: vec![white; 3],
                make: String::new(), model: String::new(), provenance: Provenance::default(),
                profile: Some(ColourProfile { target: "vsf_rgb".to_string(), entries: vec![entry], dng_colormatrix: [None, None], patches: None, cal: None }),
                view: None,
            },
            src_bits: 16,
            baseline_ev: 3.925,
            crop_hint: None,
            capture: Default::default(),
            foreign: Default::default(),
            response: None,
            text: String::new(),
            observer: String::new(),
        };
        let gains = display_channel_gains(&dec, Target::Rec2020);
        let flat = 3.925f32.exp2();
        assert!((gains[1] / flat).log2() < -1., "green should sit over a stop below a flat 2^baseline, got {:+.2} stops", (gains[1] / flat).log2());
        assert!((gains[2] / flat).log2() > 0.4, "blue should sit above it, got {:+.2} stops", (gains[2] / flat).log2());
    }

    /// The full-resolution path returns the sensor's own dimensions and the same light as the binned one — a JPEG is a deliverable, so it must not be a quarter of the pixels (2026-10-05). A non-Bayer tile has nothing RCD can do, so it falls back to the binned render rather than refuse.
    #[test]
    fn full_resolution_render_matches_the_binned_one() {
        let dng_cm1 = [1.23615396, -0.3672920167, -0.07938161492, -0.3309353888, 1.556956172, 0.127306819, -0.1197145134, 0.4332881272, 0.5436184406];
        let entry = derive_profile(dng_cm1, 21, "test").unwrap();
        let profile = Some(ColourProfile { target: "vsf_rgb".to_string(), entries: vec![entry], dng_colormatrix: [None, None], patches: None, cal: None });
        // A flat field: binning averages a tile, demosaicing interpolates it, and on uniform light the two must land in the same place. (Real content agrees to ~0.3%; a synthetic ramp does not, and that difference is the demosaic doing its job at an edge, not an error.)
        let (w, h) = (64usize, 48usize);
        let counts: Vec<u16> = vec![24000; w * h];
        let mk = |cfa: Tensor<u8>| SpectralImage {
            width: w, height: h,
            channels: rgb_channel_names().into_iter().map(|name| SpectralChannel { name, curve: None }).collect(),
            layout: PlaneLayout::Mosaic { cfa },
            samples: BitPackedTensor::pack(16, vec![h, w], &counts),
            black: vec![3023.; 3], white: vec![48320.; 3],
            make: String::new(), model: String::new(), provenance: Provenance::default(),
            profile: profile.clone(), view: None,
        };
        let dec = Decoded { img: mk(Tensor::new(vec![2, 2], vec![1u8, 2, 0, 1])), src_bits: 16, baseline_ev: 0., crop_hint: None, capture: Default::default(), foreign: Default::default(), response: None, text: String::new(), observer: String::new() };
        let (bw, bh, blin) = to_linear(&dec).unwrap();
        let (fw, fh, flin) = to_linear_full(&dec, Target::Rec2020, &|_| {}).unwrap();
        assert_eq!((bw, bh), (w / 2, h / 2), "the binned path halves each axis");
        assert_eq!((fw, fh), (w, h), "the full path keeps the sensor's own dimensions");
        for ch in 0..3 {
            let mb: f64 = blin.iter().skip(ch).step_by(3).map(|&v| v as f64).sum::<f64>() / (bw * bh) as f64;
            let mf: f64 = flin.iter().skip(ch).step_by(3).map(|&v| v as f64).sum::<f64>() / (fw * fh) as f64;
            assert!((mf / mb - 1.).abs() < 0.01, "ch{ch}: binned mean {mb:.0} vs full {mf:.0}");
        }
        // Quad-Bayer: RCD is a 2×2 algorithm, so this falls back to the binned render.
        let quad = Decoded { img: mk(Tensor::new(vec![4, 4], vec![1u8, 1, 2, 2, 1, 1, 2, 2, 0, 0, 1, 1, 0, 0, 1, 1])), src_bits: 16, baseline_ev: 0., crop_hint: None, capture: Default::default(), foreign: Default::default(), response: None, text: String::new(), observer: String::new() };
        let (qw, qh, _) = to_linear_full(&quad, Target::Rec2020, &|_| {}).unwrap();
        assert_eq!((qw, qh), (w / 4, h / 4), "a non-Bayer tile falls back to the bin");
    }

    fn render_at_baseline(baseline_ev: f32) -> Vec<i32> {
        let img = SpectralImage {
            width: 2,
            height: 1,
            channels: rgb_channel_names().into_iter().map(|name| SpectralChannel { name, curve: None }).collect(),
            layout: PlaneLayout::Planar,
            samples: BitPackedTensor::pack(16, vec![3, 1, 2], &[10u16, 20, 30, 40, 50, 60]),
            black: vec![0.; 3],
            white: vec![65535.; 3],
            make: String::new(),
            model: String::new(),
            provenance: Provenance::default(),
            profile: None,
            view: None,
        };
        to_linear_in(&Decoded { img, src_bits: 16, baseline_ev, crop_hint: None, capture: Default::default(), foreign: Default::default(), response: None, text: String::new(), observer: String::new() }, Target::VsfRgb).unwrap().2
    }

    #[test]
    fn baseline_exposure_gains_the_render() {
        // The file's declared opening gain is a power of two in stops, applied with the characterization.
        let plain = render_at_baseline(0.);
        assert_eq!(plain, vec![10, 30, 50, 20, 40, 60], "baseline 0 passes the counts thru untouched");
        assert_eq!(render_at_baseline(1.), plain.iter().map(|v| v * 2).collect::<Vec<_>>(), "+1 EV doubles");
        assert_eq!(render_at_baseline(-1.), plain.iter().map(|v| v / 2).collect::<Vec<_>>(), "-1 EV halves");
        // And it is a scalar: it cannot move a ratio, so it cannot shift hue. That is what makes it Technical.
        let up = render_at_baseline(2.);
        assert_eq!(up[0] * plain[1], plain[0] * up[1], "channel ratios survive the gain");
    }

    #[test]
    fn stored_exposure_op_lands_on_the_slider_not_the_render() {
        let mut img = SpectralImage {
            width: 1,
            height: 1,
            channels: rgb_channel_names().into_iter().map(|name| SpectralChannel { name, curve: None }).collect(),
            layout: PlaneLayout::Planar,
            samples: BitPackedTensor::pack(16, vec![3, 1, 1], &[10u16, 20, 30]),
            black: vec![0.; 3],
            white: vec![65535.; 3],
            make: String::new(),
            model: String::new(),
            provenance: Provenance::default(),
            profile: None,
            view: None,
        };
        // A file that records nothing leaves the slider where the operator left it.
        assert_eq!(stored_exposure_ev(&img), None);
        let op = |name: &str, v: f32| ViewTransform { space: "vsf_rgb_linear".to_string(), ops: vec![ViewOp { name: name.to_string(), class: IdtClass::Technical, params: vec![v] }] };
        img.view = Some(op("exposure", 1.5));
        assert_eq!(stored_exposure_ev(&img), Some(1.5));
        // It is the OPERATOR's setting, so it must not also gain the render — that double-count is the whole reason baseline and slider stay separate.
        let plain = to_linear_in(&Decoded { img: img.clone(), src_bits: 16, baseline_ev: 0., crop_hint: None, capture: Default::default(), foreign: Default::default(), response: None, text: String::new(), observer: String::new() }, Target::VsfRgb).unwrap().2;
        assert_eq!(plain, vec![10, 20, 30], "a recorded exposure does not touch the render");
        // An orientation-only log records no exposure; a non-finite param is not one either.
        img.view = Some(op("orientation", 8.));
        assert_eq!(stored_exposure_ev(&img), None);
        img.view = Some(op("exposure", f32::NAN));
        assert_eq!(stored_exposure_ev(&img), None);
    }

    #[test]
    fn rotate_code_is_the_dihedral_group() {
        // Four CW turns is the identity from every code; CW then CCW is the identity; the pure rotations cycle 1→6→3→8→1.
        for c in 1..=8u16 {
            let mut x = c;
            for _ in 0..4 {
                x = rotate_code(x, true);
            }
            assert_eq!(x, c, "4×CW from {c}");
            assert_eq!(rotate_code(rotate_code(c, true), false), c, "CW·CCW from {c}");
        }
        assert_eq!(rotate_code(1, true), 6);
        assert_eq!(rotate_code(6, true), 3);
        assert_eq!(rotate_code(3, true), 8);
        assert_eq!(rotate_code(8, true), 1);
        // And the composed code renders as the composed transform: rotating a 6-oriented render once more CW must equal a 3 (180°) render of the same plane.
        let src: Vec<i32> = (0..12).collect();
        let (w6, h6, r6) = apply_orientation(2, 2, src.clone(), 6);
        let (_, _, r6_then_cw) = apply_orientation(w6, h6, r6, 6);
        let (_, _, r3) = apply_orientation(2, 2, src, rotate_code(6, true));
        assert_eq!(r6_then_cw, r3);
    }

    #[test]
    fn rotate90_cw_puts_top_right_first() {
        // 2×2 source [A B; C D], code 6 (rotate 90 CW) → [C A; D B].
        let src: Vec<i32> = (0..12).collect(); // A=0.., B=3.., C=6.., D=9..
        let (w, h, out) = apply_orientation(2, 2, src, 6);
        assert_eq!((w, h), (2, 2));
        let px = |i: usize| &out[i * 3..i * 3 + 3];
        assert_eq!(px(0), &[6, 7, 8]); // C
        assert_eq!(px(1), &[0, 1, 2]); // A
        assert_eq!(px(2), &[9, 10, 11]); // D
        assert_eq!(px(3), &[3, 4, 5]); // B
    }
}
#[cfg(test)]
mod visual_roundtrip {
    //! The M1 go/no-go: a camera file converted to a VSF visual loses nothing the viewer renders from or the HUD shows, an IDT pastes into the VSF and unpastes byte for byte, and limbus reads the visual as a raw.

    fn fixtures() -> Vec<std::path::PathBuf> {
        ["/mnt/Harbor/Code/chameleon/Colour.dng", "/mnt/Chiton/MEGA/VERICHROME/Test RAWs/Sigma FP D65.DNG", "/mnt/Chiton/MEGA/Colour/Stock a7R3 color data/Sunny.ARW", "/mnt/Chiton/MEGA/Colour/LS45/210722-Color-TestPhotos/Shoes/IMG_5568.CR2"]
            .iter()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
            .collect()
    }

    #[test]
    fn convert_keeps_everything_and_renders_identically() {
        let dir = std::env::temp_dir().join(format!("opsin-visual-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for src in fixtures() {
            let dec = super::load_any(&src).unwrap();
            let out = dir.join(src.file_name().unwrap()).with_extension("vsf");
            super::write_vsf(&dec, &out).unwrap();
            let back = super::load_any(&out).unwrap();
            let name = src.file_name().unwrap().to_string_lossy();
            assert_eq!(back.img.samples, dec.img.samples, "{name}: plane");
            assert_eq!(back.img.layout, dec.img.layout, "{name}: layout");
            assert_eq!((back.img.black.clone(), back.img.white.clone()), (dec.img.black.clone(), dec.img.white.clone()), "{name}: levels");
            assert_eq!(back.img.profile, dec.img.profile, "{name}: profile");
            assert_eq!(back.img.view, dec.img.view, "{name}: view ops");
            assert_eq!((back.img.make.as_str(), back.img.model.as_str()), (dec.img.make.as_str(), dec.img.model.as_str()), "{name}: make/model");
            assert_eq!(back.baseline_ev, dec.baseline_ev, "{name}: baseline");
            assert_eq!(back.crop_hint, dec.crop_hint, "{name}: maker crop");
            assert_eq!(back.capture, dec.capture, "{name}: capture facts");
            assert_eq!(back.foreign, dec.foreign, "{name}: foreign metadata");
            assert_eq!(back.response, dec.response, "{name}: spectral response");
            // The triangle survives when the source had one (chameleon's own DNG writer emits no EXIF IFD, so Colour.dng has none to carry).
            if let Ok(m) = crate::tiff::FrameMeta::read_path(&src) {
                // A zero rational is the maker's "unknown" (Sunny.ARW: a manual lens reports f/0), carried as absent.
                let known = |r: Option<(u32, u32)>| r.is_some_and(|(n, d)| n > 0 && d > 0);
                assert_eq!(back.capture.exposure_s.is_some(), known(m.exposure_s), "{name}: exposure not carried");
                assert_eq!(back.capture.f_number.is_some(), known(m.f_number), "{name}: f-number not carried");
                assert_eq!(back.capture.iso.is_some(), m.iso.is_some_and(|i| i > 0), "{name}: ISO not carried");
                assert_eq!(back.capture.location.is_some(), m.gps.is_some(), "{name}: GPS not carried");
            }
            assert!(back.foreign.xmp.is_some() || back.foreign.icc.is_some() || !back.foreign.profile_name.is_empty() || src.extension().unwrap() != "DNG", "{name}: foreign metadata empty");
            // The render is identical, pixel for pixel.
            let a = super::to_linear(&dec).unwrap();
            let b = super::to_linear(&back).unwrap();
            assert_eq!((a.0, a.1), (b.0, b.1), "{name}: render dims");
            assert_eq!(a.2, b.2, "{name}: render");
            // limbus reads the visual as a raw with the same geometry.
            let (info, px) = limbus::read_dng(&out).expect("limbus reads the visual");
            assert_eq!((info.width, info.height), (dec.img.width, dec.img.height), "{name}: limbus dims");
            assert_eq!(px.len(), dec.img.samples.len(), "{name}: limbus sample count");
            assert_eq!(info.colourmatrix1.is_some(), dec.img.profile.as_ref().map_or(false, |p| p.dng_colormatrix[0].is_some()), "{name}: limbus matrix");
            std::fs::remove_file(&out).ok();
        }
        std::fs::remove_dir(&dir).ok();
    }

    #[test]
    fn a_plane_orientation_hint_orients_the_render_and_text_and_observer_survive() {
        // As lumis writes it: orientation stated on the plane only, no view op; free text and an observer on the visual.
        use vsf::spectral_image::{ColourProfile, IdtClass, PlaneLayout, ProfileEntry, ProfileTier, SpectralChannel, Transfer};
        use vsf::types::{BitPackedTensor, Tensor};
        let samples: Vec<u16> = (0..8 * 4).map(|i| (i * 97 % 1000) as u16 + 64).collect();
        let channels = super::rgb_channel_names().into_iter().map(|name| SpectralChannel { name, curve: None }).collect();
        let mut plane = vsf::visual::Plane::sensor("b0", "s0", 8, 4, channels, PlaneLayout::Mosaic { cfa: Tensor::new(vec![2, 2], vec![0u8, 1, 1, 2]) }, vec![64.; 3], vec![1023.; 3], BitPackedTensor::pack_u16(10, vec![4, 8], &samples));
        plane.orientation = 6;
        // The observer belongs to a characterization; lumis writes the camera's own matrix when nothing better exists.
        let profile = ColourProfile { target: "vsf_rgb".into(), entries: vec![ProfileEntry { matrix: [1., 0., 0., 0., 1., 0., 0., 0., 1.], source: "android_sensor_color_transform".into(), class: IdtClass::Absolute, tier: ProfileTier::Model, illuminant: 21, transfer: Transfer::Linear, scale: None }], dng_colormatrix: [None, None], patches: None, cal: None };
        let mut v = vsf::visual::Visual::still(plane, None, Some(profile), &[]);
        v.text = "Lumis average | integration: 1x 0.0039s".into();
        v.observer = "cie1931".into();
        let dir = std::env::temp_dir().join(format!("opsin-orient-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("lumis.vsf");
        std::fs::write(&p, v.write().unwrap()).unwrap();
        let dec = super::load_any(&p).unwrap();
        assert_eq!(super::orientation_code(&dec.img), 6);
        let (w, h, _) = super::to_linear(&dec).unwrap();
        assert!(h > w, "a code-6 frame renders portrait: {w}×{h}");
        assert_eq!((dec.text.as_str(), dec.observer.as_str()), ("Lumis average | integration: 1x 0.0039s", "cie1931"));
        // And a convert keeps all three, without stacking a second orientation op.
        let again = dir.join("again.vsf");
        super::write_vsf(&dec, &again).unwrap();
        let back = super::load_any(&again).unwrap();
        assert_eq!(back.img.view.as_ref().map(|v| v.ops.iter().filter(|o| o.name == "orientation").count()), Some(1));
        assert_eq!((back.text, back.observer), (dec.text, dec.observer));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn idt_pastes_into_a_visual_as_a_generation_and_unpastes_byte_exact() {
        let donor = std::path::Path::new("/mnt/Chiton/MEGA/VERICHROME/Test RAWs/Sigma FP D65.DNG");
        let target_src = std::path::Path::new("/mnt/Chiton/MEGA/VERICHROME/Test RAWs/01.DNG");
        if !donor.exists() || !target_src.exists() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("opsin-visual-paste-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("target.vsf");
        super::write_vsf(&super::load_any(target_src).unwrap(), &target).unwrap();
        let before = std::fs::read(&target).unwrap();
        // Before: the factory pair elects as Adobe's per-model matrix (Model/Absolute) — or the file's own.
        let dec0 = super::load_any(&target).unwrap();
        let tier0 = dec0.img.profile.as_ref().unwrap().entries[0].tier;
        assert_eq!(tier0, vsf::spectral_image::ProfileTier::Model);
        // Paste the chameleon IDT (same body, focal may differ → force), with a spectral response riding along.
        let mut clip = crate::idt::IdtClip::copy_from(donor).unwrap();
        clip.response = Some(crate::idt::IdtResponse { start_nm: 380.0, step_nm: 10.0, channels: vec![vec![0.1; 36], vec![0.5; 36], vec![0.9; 36]], prior: "shortest".into(), light: Some([3u8; 32]) });
        let report = clip.paste_into(&target, true).unwrap();
        assert_eq!(report.vsf_generation, Some(1));
        let after = std::fs::read(&target).unwrap();
        assert_eq!(&after[..before.len()], &before[..], "a paste must not touch a byte of the original");
        // After: Unit/Relative, the pasted matrix in front, and a copy out is the clip's exact rationals.
        let dec1 = super::load_any(&target).unwrap();
        let e = &dec1.img.profile.as_ref().unwrap().entries[0];
        assert_eq!((e.tier, e.class), (vsf::spectral_image::ProfileTier::Unit, vsf::spectral_image::IdtClass::Relative));
        assert_eq!(e.source, "verichrome_paste");
        assert!(dec1.foreign.calibration_signature.starts_with("VERICHROME relative unit"));
        let back = crate::idt::IdtClip::copy_from(&target).unwrap();
        assert_eq!(back.provenance.class, "relative");
        // The response landed in the characterization, reads back through the decode, and survives a re-convert.
        assert_eq!(back.response, clip.response);
        assert_eq!(dec1.response.as_ref().map(|r| r.channels.len()), Some(3));
        let again = dir.join("again.vsf");
        super::write_vsf(&dec1, &again).unwrap();
        assert_eq!(super::load_any(&again).unwrap().response, dec1.response);
        // The rationals went through f32 (the profile slot is f32); they agree to f32 precision.
        for ((n1, d1), (n2, d2)) in back.matrix.iter().zip(&clip.matrix) {
            let (a, b) = (*n1 as f64 / *d1 as f64, *n2 as f64 / *d2 as f64);
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
        // The render changed (a different matrix) and the plane did not.
        assert_eq!(dec1.img.samples, dec0.img.samples);
        assert_ne!(super::to_linear(&dec1).unwrap().2, super::to_linear(&dec0).unwrap().2);
        // Unpaste: byte-identical to before.
        crate::idt::IdtClip::unpaste(&target).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), before);
        assert!(crate::idt::IdtClip::unpaste(&target).is_err());
        std::fs::remove_file(&target).ok();
        std::fs::remove_dir(&dir).ok();
    }

    /// A plane deeper than 16 bits opens (Nick 2026-12-26: a 20-bit Lumis stack hung the load at 60 %): a 20-bit mosaic whose counts are a 16-bit plane's times 16 renders to exactly what that 16-bit plane renders to, since the window drops the four low bits and scales the levels with them. The decode itself keeps its 20 bits.
    #[test]
    fn a_deep_plane_renders_as_its_top_sixteen_bits() {
        use super::*;
        let (w, h) = (64usize, 48usize);
        let shallow: Vec<u16> = (0..w * h).map(|i| (3000 + (i * 37) % 50000) as u16).collect();
        let deep: Vec<u32> = shallow.iter().map(|&v| (v as u32) << 4).collect();
        let make = |samples: BitPackedTensor, black: f32, white: f32| Decoded {
            img: SpectralImage {
                width: w,
                height: h,
                channels: ["R", "G", "B"].into_iter().map(|n| SpectralChannel { name: n.to_string(), curve: None }).collect(),
                layout: PlaneLayout::Mosaic { cfa: Tensor::new(vec![2, 2], vec![1u8, 2, 0, 1]) },
                samples,
                black: vec![black; 3],
                white: vec![white; 3],
                make: String::new(),
                model: String::new(),
                provenance: Provenance::default(),
                profile: None,
                view: None,
            },
            src_bits: 16,
            baseline_ev: 0.,
            crop_hint: None,
            capture: Default::default(),
            foreign: Default::default(),
            response: None,
            text: String::new(),
            observer: String::new(),
        };
        let a = make(BitPackedTensor::pack(16, vec![h, w], &shallow), 2552., 40792.);
        let b = make(BitPackedTensor::pack(20, vec![h, w], &deep), 2552. * 16., 40792. * 16.);
        assert_eq!(b.img.bit_depth(), 20);
        assert_eq!(to_linear(&a).unwrap(), to_linear(&b).unwrap(), "the binned render");
        assert_eq!(to_linear_full(&a, Target::Rec2020, &|_| {}).unwrap(), to_linear_full(&b, Target::Rec2020, &|_| {}).unwrap(), "the full-resolution render");
        assert!(matches!(window16(&a.img).unwrap(), std::borrow::Cow::Borrowed(_)), "a 16-bit plane is not copied");
    }
}
