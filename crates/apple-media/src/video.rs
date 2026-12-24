//! Full-frame video with VideoToolbox: decoding broadcast video into pixel buffers (MPEG-2 has no hardware decoder
//! on Apple Silicon, but VideoToolbox's software one works) and encoding them to HEVC in hardware. Safe code over
//! the sessions in `vt`.

use crate::vt::{self, CODEC_HEVC, Compression, Decompression, PIXEL_FORMAT_420V, keys, no, time, yes};
use anyhow::anyhow;
use objc2_core_foundation::{CFArray, CFNumber, CFRetained};
use objc2_core_media::CMFormatDescription;
use objc2_core_video::{CVPixelBuffer, CVPixelBufferGetHeight, CVPixelBufferGetWidth};

pub use crate::vt::CODEC_MPEG2;

/// A decoded picture (a retained CVPixelBuffer), released on drop.
#[derive(Clone)]
pub struct PixelBuffer(CFRetained<CVPixelBuffer>);

// SAFETY: CoreVideo pixel buffers are reference-counted objects that may be passed between threads; we only read
// them once decoded, and writers (the deinterlacer) hold the only reference to a buffer they fill.
unsafe impl Send for PixelBuffer {}

impl PixelBuffer {
    pub fn new(buffer: CFRetained<CVPixelBuffer>) -> Self {
        Self(buffer)
    }
    pub fn cv(&self) -> &CVPixelBuffer {
        &self.0
    }
    pub fn size(&self) -> (usize, usize) {
        (CVPixelBufferGetWidth(&self.0), CVPixelBufferGetHeight(&self.0))
    }
    /// Reads the luma plane: `f` gets its bytes, width, height and bytes per row.
    pub fn luma<R>(&self, f: impl FnOnce(&[u8], usize, usize, usize) -> R) -> anyhow::Result<R> {
        vt::read_plane(&self.0, 0, f).ok_or_else(|| anyhow!("cannot read the picture's luma"))
    }
    /// The picture as a JPEG (`quality` 0.0–1.0), scaled down so its longer side is at most `max_side`.
    pub fn jpeg(&self, max_side: u32, quality: f64) -> anyhow::Result<Vec<u8>> {
        vt::jpeg(&self.0, max_side, quality)
    }
}

/// A decoded picture and its presentation time (in the timescale it was given in).
pub struct Decoded {
    pub pts: i64,
    pub picture: PixelBuffer,
}

/// Decodes broadcast MPEG-2 (or another codec VideoToolbox knows by its four-character code) into pixel buffers.
pub struct Decoder {
    session: Decompression,
    format: CFRetained<CMFormatDescription>,
    timescale: u32,
}

impl Decoder {
    pub fn new(codec: u32, width: u32, height: u32, timescale: u32) -> anyhow::Result<Self> {
        Self::with_format(vt::video_format(codec, width, height)?, timescale, None)
    }

    /// An HEVC decoder for a track's parameter sets (VPS, SPS, PPS); samples are length-prefixed NAL units.
    /// With `size`, VideoToolbox scales the pictures to that size as it decodes them (in hardware).
    pub fn hevc(parameter_sets: &[Vec<u8>], nal_length_size: u8, timescale: u32, size: Option<(u32, u32)>) -> anyhow::Result<Self> {
        Self::with_format(vt::hevc_format(parameter_sets, nal_length_size)?, timescale, size)
    }

    /// An H.264 decoder for these parameter sets (NAL units without start codes); samples are then given as
    /// length-prefixed NAL units (4-byte lengths).
    pub fn h264(sps: &[u8], pps: &[u8], timescale: u32) -> anyhow::Result<Self> {
        Self::with_format(vt::h264_format(sps, pps)?, timescale, None)
    }

    fn with_format(format: CFRetained<CMFormatDescription>, timescale: u32, size: Option<(u32, u32)>) -> anyhow::Result<Self> {
        // 420v: what the encoder takes.
        let k = keys();
        let pixel = CFNumber::new_i32(PIXEL_FORMAT_420V as i32);
        let attributes = match size {
            Some((w, h)) => {
                let (w, h) = (CFNumber::new_i32(w as i32), CFNumber::new_i32(h as i32));
                vt::dict(&[(k.pixel_format, &pixel), (k.width, &w), (k.height, &h)])
            }
            None => vt::dict(&[(k.pixel_format, &pixel)]),
        };
        let mut session = Decompression::new(&format, Some(attributes.as_ref()))?;
        if size.is_some() {
            session.set(k.decoder_pixel_transfer, averaging().as_ref())?;
        }
        Ok(Self { session, format, timescale })
    }

    /// Decode without waiting for each picture (batch work, faster than real time): pictures come out of later
    /// calls, and all of them by `flush`.
    pub fn asynchronous(&mut self) {
        self.session.asynchronous();
    }

    /// Decode one coded picture; returns the pictures that came out (in decode order: sort by `pts`).
    pub fn decode(&mut self, data: &[u8], dts: i64, pts: i64) -> anyhow::Result<Vec<Decoded>> {
        let sample = vt::sample(data, &self.format, time(pts, self.timescale), time(dts, self.timescale))?;
        self.session.decode(&sample).map_err(|e| anyhow!("video decode: {e:#}"))?;
        self.session.drain().into_iter().map(|p| p.map(|(pts, picture)| Decoded { pts, picture }).map_err(|e| anyhow!("video decode: OSStatus {e}"))).collect()
    }

    pub fn flush(&mut self) -> Vec<Decoded> {
        self.session.wait();
        self.session.drain().into_iter().filter_map(Result::ok).map(|(pts, picture)| Decoded { pts, picture }).collect()
    }
}

/// An encoded picture: times in the encoder's timescale, data as length-prefixed NAL units.
pub struct Encoded {
    pub pts: i64,
    pub dts: i64,
    pub data: Vec<u8>,
    pub keyframe: bool,
}

/// How hard the encoder squeezes: an average bitrate, or a constant quality (0.0-1.0) that spends bits where the
/// picture needs them, so a static newsroom is small and a football game keeps its detail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rate {
    Bitrate(i64),
    Quality(f32),
    /// Constant quality, but held under `max_bps` (over any `CAP_WINDOW_SECS`): easy pictures stay small, and a
    /// busy one (a football game) is held at the cap instead of growing without bound.
    CappedQuality {
        quality: f32,
        max_bps: i64,
    },
}

/// The stretch a [`Rate::CappedQuality`] cap applies over (decode time). Long enough that a single keyframe or a
/// burst of motion borrows from its neighbours; short enough that a game cannot run over for minutes.
pub const CAP_WINDOW_SECS: f64 = 4.0;

/// With a hard data-rate limit and no average bitrate, VideoToolbox's HEVC encoder aims at about this share of the
/// limit (Apple: "a safe margin below"), and holds there on busy pictures. Measured on 720p football: a limit of
/// 6 Mbit/s peaked at 4.6 over 4 s, one of 8 at 5.9. So the limit set is the cap divided by this, and the output
/// stays just under the cap.
const LIMIT_SHARE: f64 = 0.75;

/// Pixel-transfer settings that scale pictures down by averaging pixels. VideoToolbox's default decimates (keeps every
/// n-th pixel), which aliases.
fn averaging() -> CFRetained<objc2_core_foundation::CFDictionary<objc2_core_foundation::CFString, objc2_core_foundation::CFType>> {
    let k = keys();
    vt::dict(&[(k.downsampling_mode, k.downsampling_average.as_ref())])
}

/// HEVC in hardware: no B-frames (decode order is presentation order), a keyframe whenever asked and at least
/// every `max_key_secs`. Pictures of another size than the session's are scaled to it by VideoToolbox (in
/// hardware; 1080 broadcasts to 720p, say).
pub struct Encoder {
    session: Compression,
    /// The `hvcC` box body, from the first keyframe.
    hvcc: Option<Vec<u8>>,
    timescale: u32,
}

impl Encoder {
    pub fn new(width: u32, height: u32, rate: Rate, fps: f64, max_key_secs: f64, realtime: bool, timescale: u32) -> anyhow::Result<Self> {
        let k = keys();
        let spec = vt::dict(&[(k.hardware_encoder, yes())]);
        let mut session = Compression::new(width, height, CODEC_HEVC, Some(spec.as_ref()))?;
        session.set(k.real_time, if realtime { yes() } else { no() })?;
        session.set(k.profile_level, k.hevc_main_auto)?;
        session.set(k.allow_reordering, no())?;
        match rate {
            Rate::Bitrate(bps) => session.set(k.average_bit_rate, &CFNumber::new_i64(bps))?,
            Rate::Quality(q) => session.set(k.quality, &CFNumber::new_f64(f64::from(q.clamp(0.0, 1.0))))?,
            Rate::CappedQuality { quality, max_bps } => {
                session.set(k.quality, &CFNumber::new_f64(f64::from(quality.clamp(0.0, 1.0))))?;
                let bytes = CFNumber::new_f64(max_bps as f64 / LIMIT_SHARE / 8.0 * CAP_WINDOW_SECS);
                let secs = CFNumber::new_f64(CAP_WINDOW_SECS);
                session.set(k.data_rate_limits, CFArray::from_objects(&[&*bytes, &*secs]).as_ref())?;
            }
        }
        session.set(k.max_key_interval, &CFNumber::new_f64(max_key_secs))?;
        session.set(k.expected_frame_rate, &CFNumber::new_f64(fps))?;
        // Pictures of another size are scaled to the session's: averaged, not decimated.
        session.set(k.encoder_pixel_transfer, averaging().as_ref())?;
        session.prepare();
        Ok(Self { session, hvcc: None, timescale })
    }

    /// Encode a picture shown at `pts` for `duration`; `key` forces a keyframe. Returns what came out.
    pub fn encode(&mut self, picture: &PixelBuffer, pts: i64, duration: i64, key: bool) -> anyhow::Result<Vec<Encoded>> {
        // Made when needed (a keyframe every 2 s): CoreFoundation dictionaries can't be kept in a Send type.
        let force_key = key.then(|| vt::dict(&[(keys().force_key_frame, yes())]));
        self.session.encode(picture.cv(), time(pts, self.timescale), time(duration, self.timescale), force_key.as_deref().map(AsRef::as_ref))?;
        self.take()
    }

    /// What has come out: the encoded pictures, or the first error.
    fn take(&mut self) -> anyhow::Result<Vec<Encoded>> {
        let mut out = Vec::new();
        for frame in self.session.drain() {
            let s = frame.map_err(|e| anyhow!("HEVC encode: OSStatus {e}"))?;
            if self.hvcc.is_none() {
                self.hvcc = s.hvcc;
            }
            out.push(Encoded { pts: s.pts, dts: s.dts, data: s.data, keyframe: s.keyframe });
        }
        Ok(out)
    }

    /// Everything still in the encoder.
    pub fn finish(&mut self) -> anyhow::Result<Vec<Encoded>> {
        self.session.complete()?;
        self.take()
    }

    /// The `hvcC` box body, once the first picture is out.
    pub fn hvcc(&self) -> Option<&[u8]> {
        self.hvcc.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mpegts::{Demuxer, Unit};

    /// Decode a whole broadcast capture (not in the repository: set `AVKIT_TS_SAMPLE` to a .ts file).
    #[test]
    fn decodes_broadcast_mpeg2() {
        let Ok(path) = std::env::var("AVKIT_TS_SAMPLE") else { return };
        let bytes = std::fs::read(path).unwrap();
        let mut d = Demuxer::new();
        let mut units = d.push(&bytes);
        units.extend(d.flush());
        let mut dec: Option<Decoder> = None;
        let mut pictures = Vec::new();
        let mut fed = 0;
        for u in &units {
            if let Unit::Video { pts, dts, data, .. } = u {
                if dec.is_none() {
                    let Some((w, h)) = mpegts::mpeg2::size(data) else { continue };
                    dec = Some(Decoder::new(vt::CODEC_MPEG2, w, h, 90_000).unwrap());
                    let _ = &dec;
                }
                pictures.extend(dec.as_mut().unwrap().decode(data, *dts, *pts).unwrap());
                fed += 1;
            }
        }
        pictures.extend(dec.as_mut().unwrap().flush());
        let size = pictures[0].picture.size();
        eprintln!("fed {fed} pictures, got {} of {size:?}", pictures.len());
        assert!(pictures.len() + 3 >= fed && !pictures.is_empty());

        // And encode them to HEVC, a keyframe every 2 s, at an average bitrate, at constant quality, and at constant
        // quality under a cap into a session half the size (the encoder scales the pictures down itself).
        pictures.sort_by_key(|p| p.pts);
        let half = (size.0 as u32 / 2, size.1 as u32 / 2);
        for (rate, (w, h)) in [
            (Rate::Bitrate(4_000_000), (size.0 as u32, size.1 as u32)),
            (Rate::Quality(0.6), (size.0 as u32, size.1 as u32)),
            (Rate::CappedQuality { quality: 0.6, max_bps: 2_000_000 }, half),
        ] {
            let mut enc = Encoder::new(w, h, rate, 30.0, 2.0, false, 90_000).unwrap();
            let t0 = std::time::Instant::now();
            let origin = pictures[0].pts;
            let mut out = Vec::new();
            let mut next_key = 0;
            for (i, p) in pictures.iter().enumerate() {
                let pts = p.pts - origin;
                let dur = pictures.get(i + 1).map_or(1500, |n| n.pts - p.pts);
                let key = pts >= next_key;
                if key {
                    next_key += 180_000;
                }
                out.extend(enc.encode(&p.picture, pts, dur, key).unwrap());
            }
            out.extend(enc.finish().unwrap());
            let bytes: usize = out.iter().map(|e| e.data.len()).sum();
            let keys = out.iter().filter(|e| e.keyframe).count();
            let secs = (pictures[pictures.len() - 1].pts - origin) as f64 / 90_000.0;
            let mbps = bytes as f64 * 8.0 / secs / 1e6;
            eprintln!("{rate:?} at {w}x{h}: encoded {} pictures, {} keyframes, {mbps:.2} Mbit/s, in {:?}", out.len(), keys, t0.elapsed());
            if let Rate::CappedQuality { max_bps, .. } = rate {
                assert!(mbps * 1e6 <= max_bps as f64 * 1.05, "{mbps:.2} Mbit/s over the cap");
            }
            assert_eq!(out.len(), pictures.len());
            assert!(enc.hvcc().is_some_and(|h| h.len() > 23));
            assert!(out.windows(2).all(|w| w[1].dts > w[0].dts && w[0].pts == w[0].dts), "no reordering");
        }
    }
}
