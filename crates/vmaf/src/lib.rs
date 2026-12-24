//! VMAF, Netflix's measure of how close a re-encoded picture looks to its original: 0 to 100 for each picture, where
//! about 6 points is a difference people just notice. A safe wrapper around libvmaf (compiled in by `vmaf-head-sys`),
//! fed luma planes: the models look at brightness only. It decodes nothing.
//!
//! ```
//! use vmaf::{Luma, Model, Vmaf};
//! let original = vec![120u8; 320 * 180];
//! let mut vmaf = Vmaf::new(Model::Tv, 2)?;
//! let picture = Luma { bytes: &original, width: 320, height: 180, stride: 320 };
//! vmaf.push(picture, picture)?;
//! assert!(vmaf.finish()?.mean() > 95.0);
//! # Ok::<(), anyhow::Error>(())
//! ```

use anyhow::{Context, ensure};
use std::ffi::{CStr, CString, c_int};
use std::mem::MaybeUninit;
use std::ptr::{NonNull, null_mut};
use vmaf_head_sys as sys;

/// How the picture is watched, which decides what is noticed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Model {
    /// A 1080p television from three screen heights away (`vmaf_v0.6.1`, the usual one).
    #[default]
    Tv,
    /// The same on a phone, where less is noticed: higher scores.
    Phone,
    /// As `Tv`, but giving no credit for sharpening or contrast added by the encoder (`vmaf_v0.6.1neg`).
    TvNoGain,
    /// A 4K television from one and a half screen heights away (`vmaf_4k_v0.6.1`).
    Tv4k,
}

impl Model {
    fn version(self) -> &'static CStr {
        match self {
            Model::Tv | Model::Phone => c"vmaf_v0.6.1",
            Model::TvNoGain => c"vmaf_v0.6.1neg",
            Model::Tv4k => c"vmaf_4k_v0.6.1",
        }
    }

    fn flags(self) -> u64 {
        u64::from(if self == Model::Phone { sys::VmafModelFlags_VMAF_MODEL_FLAG_ENABLE_TRANSFORM } else { sys::VmafModelFlags_VMAF_MODEL_FLAGS_DEFAULT })
    }
}

/// An 8-bit luma plane, as video stores it (video range, 16–235): `stride` bytes a row, the first `width` of them
/// picture.
#[derive(Clone, Copy)]
pub struct Luma<'a> {
    pub bytes: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
}

/// Scores pairs of pictures, in display order.
pub struct Vmaf {
    context: NonNull<sys::VmafContext>,
    model: NonNull<sys::VmafModel>,
    size: Option<(usize, usize)>,
    pushed: u32,
}

// SAFETY: libvmaf keeps no thread-local state; the context and model may move between threads, and every use takes
// `&mut self` or `self`.
unsafe impl Send for Vmaf {}

fn check(status: c_int, what: &str) -> anyhow::Result<()> {
    ensure!(status == 0, "libvmaf: {what}: {}", std::io::Error::from_raw_os_error(-status));
    Ok(())
}

impl Vmaf {
    /// `threads` pictures are scored at a time (0: in the caller's thread).
    pub fn new(model: Model, threads: u32) -> anyhow::Result<Self> {
        let config = sys::VmafConfiguration { log_level: sys::VmafLogLevel_VMAF_LOG_LEVEL_ERROR, n_threads: threads, n_subsample: 1, cpumask: 0, gpumask: 0 };
        let mut context = null_mut();
        // SAFETY: an out-parameter; the configuration is passed by value.
        check(unsafe { sys::vmaf_init(&mut context, config) }, "starting")?;
        let context = NonNull::new(context).context("libvmaf: no context")?;

        let name = CString::new("vmaf")?;
        let mut config = sys::VmafModelConfig { name: name.as_ptr(), flags: model.flags() };
        let mut loaded = null_mut();
        // SAFETY: an out-parameter; the name and version are C strings that live across the call, which copies them.
        let status = unsafe { sys::vmaf_model_load(&mut loaded, &mut config, model.version().as_ptr()) };
        let loaded = check(status, "loading the model").and_then(|()| NonNull::new(loaded).context("libvmaf: no model"));
        let model = match loaded {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: the context made above, not used again.
                unsafe { sys::vmaf_close(context.as_ptr()) };
                return Err(e);
            }
        };
        let vmaf = Self { context, model, size: None, pushed: 0 }; // from here, dropping it frees both
        // SAFETY: a live context and model.
        check(unsafe { sys::vmaf_use_features_from_model(vmaf.context.as_ptr(), vmaf.model.as_ptr()) }, "setting up the model")?;
        Ok(vmaf)
    }

    /// The next picture, as it was and as it came out. Every picture must be the same size.
    pub fn push(&mut self, original: Luma, encoded: Luma) -> anyhow::Result<()> {
        let size = (original.width, original.height);
        ensure!(size == (encoded.width, encoded.height), "the pictures differ in size: {}x{} and {}x{}", size.0, size.1, encoded.width, encoded.height);
        ensure!(*self.size.get_or_insert(size) == size, "the picture size changed to {}x{}", size.0, size.1);
        let (mut original, mut encoded) = (Picture::copy(original)?, Picture::copy(encoded)?);
        // SAFETY: a live context and two pictures it has not seen. It takes them over (and clears ours) unless it fails.
        let status = unsafe { sys::vmaf_read_pictures(self.context.as_ptr(), &mut original.0, &mut encoded.0, self.pushed) };
        check(status, "reading a picture")?;
        self.pushed += 1;
        Ok(())
    }

    /// Waits for the last pictures and gives every score.
    pub fn finish(self) -> anyhow::Result<Scores> {
        if self.pushed == 0 {
            return Ok(Scores(Vec::new()));
        }
        // SAFETY: a live context; two null pictures mean the end.
        check(unsafe { sys::vmaf_read_pictures(self.context.as_ptr(), null_mut(), null_mut(), 0) }, "finishing")?;
        let mut scores = Vec::with_capacity(self.pushed as usize);
        for i in 0..self.pushed {
            let mut score = 0.0;
            // SAFETY: a live context and model; an out-parameter.
            check(unsafe { sys::vmaf_score_at_index(self.context.as_ptr(), self.model.as_ptr(), &mut score, i) }, "scoring a picture")?;
            scores.push(score);
        }
        Ok(Scores(scores))
    }
}

impl Drop for Vmaf {
    fn drop(&mut self) {
        // SAFETY: ours, and not used again. Closing first: it waits for the threads.
        unsafe {
            sys::vmaf_close(self.context.as_ptr());
            sys::vmaf_model_destroy(self.model.as_ptr());
        }
    }
}

/// A picture in libvmaf's own memory, freed on drop unless libvmaf took it over (which clears it).
struct Picture(sys::VmafPicture);

impl Picture {
    fn copy(from: Luma) -> anyhow::Result<Self> {
        let Luma { bytes, width, height, stride } = from;
        ensure!(width >= 16 && height >= 16, "a {width}x{height} picture is too small");
        ensure!(stride >= width && bytes.len() >= stride * (height - 1) + width, "a {width}x{height} picture in {} bytes", bytes.len());
        let mut picture = MaybeUninit::uninit();
        let (w, h) = (u32::try_from(width)?, u32::try_from(height)?);
        // SAFETY: an out-parameter, initialised when the call succeeds (checked before it is read).
        let picture = unsafe {
            check(sys::vmaf_picture_alloc(picture.as_mut_ptr(), sys::VmafPixelFormat_VMAF_PIX_FMT_YUV400P, 8, w, h), "allocating a picture")?;
            Self(picture.assume_init())
        };
        let to_stride = usize::try_from(picture.0.stride[0])?;
        // SAFETY: libvmaf allocated `stride` bytes for each of the `height` rows, and nothing else refers to them yet.
        let to = unsafe { std::slice::from_raw_parts_mut(picture.0.data[0].cast::<u8>(), to_stride * height) };
        for (to, from) in to.chunks_exact_mut(to_stride).zip(bytes.chunks(stride)) {
            to[..width].copy_from_slice(&from[..width]);
        }
        Ok(picture)
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        if !self.0.ref_.is_null() {
            // SAFETY: still ours: libvmaf clears a picture it takes over.
            unsafe { sys::vmaf_picture_unref(&mut self.0) };
        }
    }
}

/// A score for each picture, in order.
#[derive(Clone, Debug, PartialEq)]
pub struct Scores(pub Vec<f64>);

impl Scores {
    /// The usual figure for a whole video. 0 when there are no pictures.
    pub fn mean(&self) -> f64 {
        if self.0.is_empty() { 0.0 } else { self.0.iter().sum::<f64>() / self.0.len() as f64 }
    }

    /// The score that `share` (0.0–1.0) of the pictures are at or below: 0.01 for the worst hundredth, 0.5 for the median.
    pub fn percentile(&self, share: f64) -> f64 {
        let mut sorted = self.0.clone();
        sorted.sort_by(f64::total_cmp);
        let last = sorted.len().saturating_sub(1);
        sorted.get((share.clamp(0.0, 1.0) * last as f64).round() as usize).copied().unwrap_or(0.0)
    }
}

/// libvmaf's version.
pub fn version() -> String {
    // SAFETY: a static C string.
    unsafe { CStr::from_ptr(sys::vmaf_version()) }.to_string_lossy().into_owned()
}
