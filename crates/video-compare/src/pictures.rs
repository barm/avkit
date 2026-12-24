//! A video file's pictures, one at a time in display order.

use anyhow::{Context, bail, ensure};
use apple_media::video::{CODEC_MPEG2, Decoder, PixelBuffer};
use fmp4::read::{self as mp4, TrackKind};
use fmp4::stream::Fragments;
use metal_deinterlace::Deinterlacer;
use mpegts::h264::{self, Slice, SpsInfo};
use mpegts::{Demuxer, Unit, VideoCodec, mpeg2};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

/// Ticks a second of a broadcast's clock.
const BROADCAST_CLOCK: u32 = 90_000;
/// Decoded pictures held back to put them in display order: more than any stream reorders.
const REORDER: usize = 8;
/// A longer gap than this between two broadcast pictures (seconds) is a break in the reception, not a slow picture.
const MAX_GAP: i64 = 1;

/// A picture and when it is shown, in seconds from the first one.
pub struct Picture {
    pub time: f64,
    pub buffer: PixelBuffer,
}

/// One coded picture.
struct Coded {
    codec: VideoCodec,
    data: Vec<u8>,
    pts: i64,
    dts: i64,
}

enum Input {
    /// A fragmented MP4 with HEVC video.
    Mp4 { init: mp4::Init, track: u32, fragments: Fragments<BufReader<File>> },
    /// A broadcast transport stream: MPEG-2 or H.264.
    Broadcast { file: File, demuxer: Demuxer, sps: Option<SpsInfo>, first_field: Option<(Coded, Slice)> },
}

/// Reads and decodes a file's pictures. An interlaced broadcast gives one picture per field (59.94 a second from
/// 1080i), deinterlaced. A gap in a broadcast of over a second is closed up. Coded pictures that cannot be decoded
/// are left out and counted.
pub struct Pictures {
    input: Input,
    ticks: u32,
    decoder: Option<Decoder>,
    /// The first picture decoded: those shown before it need pictures from before the file starts.
    started: Option<i64>,
    coded: VecDeque<Coded>,
    ended: bool,
    reorder: BTreeMap<i64, PixelBuffer>,
    clock: Clock,
    fields: Option<Fields>,
    ready: VecDeque<Picture>,
    undecodable: usize,
}

impl Pictures {
    /// Opens a transport stream (it starts with its sync byte) or a fragmented MP4.
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let mut first = [0u8; 1];
        File::open(path).and_then(|mut f| f.read_exact(&mut first)).with_context(|| format!("opening {}", path.display()))?;
        let (input, ticks, decoder) = if first[0] == 0x47 {
            (Input::Broadcast { file: File::open(path)?, demuxer: Demuxer::new(), sps: None, first_field: None }, BROADCAST_CLOCK, None)
        } else {
            let (init, fragments) = fmp4::stream::open(path, 1)?;
            let init = mp4::parse_init(&init)?;
            let track = init.track(|k| matches!(k, TrackKind::Hevc { .. })).with_context(|| format!("{}: no HEVC video", path.display()))?;
            let TrackKind::Hevc { parameter_sets, nal_length_size, .. } = &track.kind else { unreachable!() };
            let decoder = Decoder::hevc(parameter_sets, *nal_length_size, track.timescale, None)?;
            let (id, ticks) = (track.id, track.timescale);
            (Input::Mp4 { init, track: id, fragments }, ticks, Some(decoder))
        };
        let max_gap = matches!(input, Input::Broadcast { .. }).then_some(MAX_GAP * i64::from(ticks));
        Ok(Self {
            input,
            ticks,
            decoder,
            started: None,
            coded: VecDeque::new(),
            ended: false,
            reorder: BTreeMap::new(),
            clock: Clock { max_gap, ..Clock::default() },
            fields: None,
            ready: VecDeque::new(),
            undecodable: 0,
        })
    }

    /// Coded pictures left out so far because they could not be decoded.
    pub fn undecodable(&self) -> usize {
        self.undecodable
    }

    /// Reads some more coded pictures; false at the end of the file.
    fn read(&mut self) -> anyhow::Result<bool> {
        match &mut self.input {
            Input::Mp4 { init, track, fragments } => {
                let Some(batch) = fragments.next() else { return Ok(false) };
                let batch = batch?;
                for s in mp4::parse_fragments(init, &batch)?.into_iter().filter(|s| s.track == *track) {
                    let data = batch.get(s.offset..s.offset + s.size).context("a picture runs past its fragment")?.to_vec();
                    self.coded.push_back(Coded { codec: VideoCodec::Hevc, data, pts: s.pts, dts: s.dts });
                }
                Ok(true)
            }
            Input::Broadcast { file, demuxer, .. } => {
                let mut bytes = vec![0; 1 << 18];
                let n = file.read(&mut bytes)?;
                let units = if n > 0 { demuxer.push(&bytes[..n]) } else { demuxer.flush() };
                for unit in units {
                    if let Unit::Video { codec, pts, dts, data } = unit {
                        self.broadcast(Coded { codec, data, pts, dts })?;
                    }
                }
                if n == 0
                    && let Input::Broadcast { first_field, .. } = &mut self.input
                {
                    self.coded.extend(first_field.take().map(|(c, _)| c));
                }
                Ok(n > 0)
            }
        }
    }

    /// Queues a broadcast's coded picture. H.264 may send the two fields of a picture apart: they are put together,
    /// at the first one's times.
    fn broadcast(&mut self, unit: Coded) -> anyhow::Result<()> {
        let Input::Broadcast { sps, first_field, .. } = &mut self.input else { unreachable!() };
        match unit.codec {
            VideoCodec::Mpeg2 => self.coded.push_back(unit),
            VideoCodec::H264 => {
                if let Some((s, _)) = h264::parameter_sets(&unit.data) {
                    *sps = h264::sps_info(&s);
                }
                let slice = sps.as_ref().and_then(|sps| h264::first_slice(&unit.data, sps)).filter(|s| s.field.is_some());
                if let Some((mut first, first_slice)) = first_field.take() {
                    if slice.is_some_and(|s| s.frame_num == first_slice.frame_num && s.field != first_slice.field) {
                        first.data.extend_from_slice(&unit.data);
                        self.coded.push_back(first);
                        return Ok(());
                    }
                    self.coded.push_back(first); // a field on its own
                }
                match slice {
                    Some(slice) => *first_field = Some((unit, slice)),
                    None => self.coded.push_back(unit),
                }
            }
            VideoCodec::Hevc => bail!("HEVC in a transport stream is not handled"),
        }
        Ok(())
    }

    /// Makes the decoder for a broadcast from the headers sent with a keyframe; false if this picture has none.
    fn start(&mut self, Coded { codec, data, .. }: &Coded) -> anyhow::Result<bool> {
        let (decoder, interlaced, top_first) = if *codec == VideoCodec::Mpeg2 {
            let Some((w, h)) = mpeg2::size(data) else { return Ok(false) };
            let (interlaced, top_first) = mpeg2::scan(data);
            (Decoder::new(CODEC_MPEG2, w, h, self.ticks)?, interlaced.unwrap_or(h == 1080 || h == 480), top_first.unwrap_or(true))
        } else {
            let Some((sps, pps)) = h264::parameter_sets(data) else { return Ok(false) };
            let info = h264::sps_info(&sps).context("unreadable H.264 headers")?;
            (Decoder::h264(&sps, &pps, self.ticks)?, info.interlaced, true)
        };
        self.decoder = Some(decoder);
        self.started = None;
        if interlaced && self.fields.is_none() {
            self.fields = Some(Fields { deinterlacer: None, top_first, window: VecDeque::new(), step: 0 });
        }
        Ok(true)
    }

    fn decode(&mut self, coded: Coded) -> anyhow::Result<()> {
        if self.decoder.is_none() && !self.start(&coded)? {
            return Ok(());
        }
        if coded.pts < *self.started.get_or_insert(coded.pts) {
            return Ok(());
        }
        let h264 = coded.codec == VideoCodec::H264;
        let data = if h264 { h264::to_length_prefixed(&coded.data) } else { coded.data };
        match self.decoder.as_mut().expect("made above").decode(&data, coded.dts, coded.pts) {
            Ok(out) => self.reorder.extend(out.into_iter().map(|p| (p.pts, p.picture))),
            Err(_) => {
                self.undecodable += 1;
                if h264 {
                    self.decoder = None; // VideoToolbox's does not recover by itself: again from the next keyframe
                }
            }
        }
        while self.reorder.len() > REORDER {
            self.show_next()?;
        }
        Ok(())
    }

    /// Passes on the earliest picture held back.
    fn show_next(&mut self) -> anyhow::Result<()> {
        let Some((pts, buffer)) = self.reorder.pop_first() else { return Ok(()) };
        let Some(at) = self.clock.place(pts) else { return Ok(()) };
        match &mut self.fields {
            Some(f) => f.push(at, buffer, self.ticks, &mut self.ready),
            None => {
                self.ready.push_back(Picture { time: at as f64 / f64::from(self.ticks), buffer });
                Ok(())
            }
        }
    }

    fn advance(&mut self) -> anyhow::Result<Option<Picture>> {
        loop {
            if let Some(p) = self.ready.pop_front() {
                return Ok(Some(p));
            }
            if let Some(coded) = self.coded.pop_front() {
                self.decode(coded)?;
            } else if self.ended {
                return Ok(None);
            } else if !self.read()? {
                while let Some(coded) = self.coded.pop_front() {
                    self.decode(coded)?;
                }
                if let Some(d) = &mut self.decoder {
                    self.reorder.extend(d.flush().into_iter().map(|p| (p.pts, p.picture)));
                }
                while !self.reorder.is_empty() {
                    self.show_next()?;
                }
                if let Some(f) = &mut self.fields {
                    f.finish(self.ticks, &mut self.ready)?;
                }
                self.ended = true;
            }
        }
    }
}

impl Iterator for Pictures {
    type Item = anyhow::Result<Picture>;

    fn next(&mut self) -> Option<Self::Item> {
        self.advance().transpose()
    }
}

/// Places pictures on a timeline that starts at 0.
#[derive(Default)]
struct Clock {
    /// Longer steps than this are closed up.
    max_gap: Option<i64>,
    origin: Option<i64>,
    last: Option<i64>,
    step: i64,
}

impl Clock {
    /// Where the picture at `pts` goes; `None` for one that is late or repeated.
    fn place(&mut self, pts: i64) -> Option<i64> {
        let origin = self.origin.get_or_insert(pts);
        if let Some(last) = self.last {
            let step = pts - last;
            if step <= 0 {
                return None;
            }
            if self.max_gap.is_some_and(|max| step > max) {
                *origin += step - self.step;
            } else {
                self.step = step;
            }
        }
        self.last = Some(pts);
        Some(pts - *origin)
    }
}

/// Turns interlaced pictures into one per field, each made with the pictures before and after it.
struct Fields {
    deinterlacer: Option<Deinterlacer>,
    top_first: bool,
    /// The previous picture and the one waiting for its next.
    window: VecDeque<(i64, PixelBuffer)>,
    step: i64,
}

impl Fields {
    fn push(&mut self, at: i64, buffer: PixelBuffer, ticks: u32, out: &mut VecDeque<Picture>) -> anyhow::Result<()> {
        if self.window.is_empty() {
            self.window.push_back((at, buffer.clone())); // the first is its own previous
        }
        self.window.push_back((at, buffer));
        if self.window.len() == 3 {
            self.middle(ticks, out)?;
            self.window.pop_front();
        }
        Ok(())
    }

    /// The last picture is its own next.
    fn finish(&mut self, ticks: u32, out: &mut VecDeque<Picture>) -> anyhow::Result<()> {
        if let Some((at, buffer)) = self.window.back().cloned() {
            self.window.push_back((at + self.step, buffer));
            self.middle(ticks, out)?;
            self.window.clear();
        }
        Ok(())
    }

    fn middle(&mut self, ticks: u32, out: &mut VecDeque<Picture>) -> anyhow::Result<()> {
        let [(_, previous), (at, current), (next_at, next)] = self.window.make_contiguous() else { bail!("three pictures expected") };
        let size = current.size();
        ensure!(previous.size() == size && next.size() == size, "the picture size changes partway");
        self.step = *next_at - *at;
        let d = match &mut self.deinterlacer {
            Some(d) => d,
            none => none.insert(Deinterlacer::new(size.0, size.1)?),
        };
        let first = u32::from(!self.top_first);
        for (at, keep, early) in [(*at, first, true), (*at + self.step / 2, 1 - first, false)] {
            let buffer = d.field(previous, current, next, keep, early)?;
            out.push_back(Picture { time: at as f64 / f64::from(ticks), buffer });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closes_up_a_gap_and_drops_late_pictures() {
        let mut c = Clock { max_gap: Some(90_000), ..Clock::default() };
        let placed: Vec<_> = [5000, 8000, 7000, 11_000, 911_000, 914_000].map(|t| c.place(t)).into();
        assert_eq!(placed, [Some(0), Some(3000), None, Some(6000), Some(9000), Some(12_000)]);
    }
}
