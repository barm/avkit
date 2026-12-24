//! How close a re-encoded video looks to its original, with VMAF: decodes both, lines their pictures up by time and
//! scores each pair. Either may be a broadcast transport stream or a fragmented MP4 with HEVC video.
//!
//! An interlaced broadcast is deinterlaced first, one picture per field, as a recording of it would be: the score is
//! then for the encoding alone, not for the deinterlacing. An encode smaller than its original is enlarged to match.

#![cfg(target_os = "macos")]
#![forbid(unsafe_code)]

mod pictures;
mod scale;

pub use pictures::{Picture, Pictures};
pub use vmaf::Model;

use anyhow::ensure;
use scale::Scaler;
use std::path::Path;
use vmaf::{Luma, Scores, Vmaf};

/// Pictures this close in time (seconds) are the same one: well under the 1/60 s between the closest two.
const SAME: f64 = 0.004;

#[derive(Clone, Debug)]
pub struct Options {
    pub model: Model,
    /// Pictures scored at a time.
    pub threads: u32,
    /// Compare only this much from the start.
    pub seconds: Option<f64>,
}

impl Default for Options {
    fn default() -> Self {
        Self { model: Model::Tv, threads: std::thread::available_parallelism().map_or(4, |n| n.get() as u32), seconds: None }
    }
}

/// What came out.
#[derive(Clone, Debug)]
pub struct Comparison {
    /// When each compared picture is shown, in seconds from the first, and its score at the same place in `scores`.
    pub times: Vec<f64>,
    pub scores: Scores,
    /// Pictures of the original with none at that time in the encode, and the other way round.
    pub missing: usize,
    pub extra: usize,
    /// Coded pictures that could not be decoded, in the original and in the encode.
    pub undecodable: (usize, usize),
}

impl Comparison {
    /// The worst picture: when, and its score.
    pub fn lowest(&self) -> Option<(f64, f64)> {
        self.times.iter().copied().zip(self.scores.0.iter().copied()).min_by(|a, b| a.1.total_cmp(&b.1))
    }
}

/// Scores `encoded` against `original`, which must start at the same picture. `progress` hears the seconds done.
pub fn compare(original: &Path, encoded: &Path, options: &Options, progress: &mut dyn FnMut(f64)) -> anyhow::Result<Comparison> {
    let (mut originals, mut encodes) = (Pictures::open(original)?, Pictures::open(encoded)?);
    let mut vmaf = Vmaf::new(options.model, options.threads)?;
    let mut scaler = None;
    let mut times = Vec::new();
    let (mut missing, mut extra) = (0, 0);
    let wanted = |p: &Picture| options.seconds.is_none_or(|end| p.time < end);
    let next = |from: &mut Pictures| from.next().transpose().map(|p| p.filter(wanted));

    let (mut a, mut b) = (next(&mut originals)?, next(&mut encodes)?);
    loop {
        match (&a, &b) {
            (None, None) => break,
            (Some(_), None) => {
                missing += 1;
                a = next(&mut originals)?;
            }
            (None, Some(_)) => {
                extra += 1;
                b = next(&mut encodes)?;
            }
            (Some(x), Some(y)) if x.time < y.time - SAME => {
                missing += 1;
                a = next(&mut originals)?;
            }
            (Some(x), Some(y)) if y.time < x.time - SAME => {
                extra += 1;
                b = next(&mut encodes)?;
            }
            (Some(x), Some(y)) => {
                push(&mut vmaf, x, y, &mut scaler)?;
                times.push(x.time);
                progress(x.time);
                (a, b) = (next(&mut originals)?, next(&mut encodes)?);
            }
        }
    }
    ensure!(!times.is_empty(), "no pictures to compare");
    Ok(Comparison { times, scores: vmaf.finish()?, missing, extra, undecodable: (originals.undecodable(), encodes.undecodable()) })
}

fn push(vmaf: &mut Vmaf, original: &Picture, encoded: &Picture, scaler: &mut Option<Scaler>) -> anyhow::Result<()> {
    let (to, from) = (original.buffer.size(), encoded.buffer.size());
    ensure!(from.0 <= to.0 && from.1 <= to.1, "the encode ({}x{}) is bigger than its original ({}x{})", from.0, from.1, to.0, to.1);
    original.buffer.luma(|bytes, width, height, stride| {
        let original = Luma { bytes, width, height, stride };
        encoded.buffer.luma(|bytes, w, h, stride| {
            if from == to {
                return vmaf.push(original, Luma { bytes, width: w, height: h, stride });
            }
            let bytes = scaler.get_or_insert_with(|| Scaler::new(from, to)).scale(bytes, stride);
            vmaf.push(original, Luma { bytes, width, height, stride: width })
        })?
    })?
}
