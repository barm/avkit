#![cfg(target_os = "macos")]

use fmp4_shrink::{Settings, shrink};
use std::path::{Path, PathBuf};
use video_compare::{Options, Pictures, compare};

fn fixture(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(path)
}

fn recording() -> PathBuf {
    fixture("fmp4/tests/fixtures/media.mp4")
}

/// A re-encoded copy of the recording, in a folder of its own.
fn copy(name: &str, height: u32, quality: f32) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    shrink(&recording(), &dir, &Settings { height, quality, ..Settings::default() }, &mut |_| {}).unwrap();
    dir.join("media.mp4")
}

fn against(original: &Path, encoded: &Path) -> video_compare::Comparison {
    compare(original, encoded, &Options::default(), &mut |_| {}).unwrap()
}

#[test]
fn a_recording_matches_itself_and_a_worse_copy_scores_lower() {
    let same = against(&recording(), &recording());
    assert_eq!((same.missing, same.extra, same.undecodable), (0, 0, (0, 0)));
    assert!(same.scores.mean() > 95.0, "{}", same.scores.mean());

    let good = against(&recording(), &copy("good", 2160, 0.9));
    let poor = against(&recording(), &copy("poor", 2160, 0.05));
    let small = against(&recording(), &copy("small", 90, 0.9));
    for c in [&good, &poor, &small] {
        assert_eq!((c.times.len(), c.missing, c.extra), (same.times.len(), 0, 0));
    }
    let [good, poor, small] = [good, poor, small].map(|c| c.scores.mean());
    eprintln!("good {good:.1}, poor {poor:.1}, small {small:.1}");
    assert!(good > poor + 3.0 && good > small + 3.0, "good {good}, poor {poor}, small {small}");
}

#[test]
fn compares_only_the_start_when_asked() {
    let options = Options { seconds: Some(1.0), ..Options::default() };
    let c = compare(&recording(), &recording(), &options, &mut |_| {}).unwrap();
    assert!(c.times.last().is_some_and(|t| (0.9..1.0).contains(t)), "{:?}", c.times.last());
}

#[test]
fn refuses_an_encode_bigger_than_its_original() {
    assert!(compare(&copy("smaller", 90, 0.5), &recording(), &Options::default(), &mut |_| {}).is_err());
}

/// Each kind of broadcast. Interlaced ones give a picture per field, so all of these are 59.94 a second.
#[test]
fn reads_broadcasts() {
    for name in [
        "video-compare/tests/fixtures/mpeg2-interlaced.ts",
        "mpegts/tests/fixtures/h264-480i-eac3.ts",
        "mpegts/tests/fixtures/h264-720p.ts",
        "mpegts/tests/fixtures/h264-paff-open-gop.ts",
    ] {
        let path = fixture(name);
        let mut pictures = Pictures::open(&path).unwrap();
        let times: Vec<f64> = pictures.by_ref().map(|p| p.unwrap().time).collect();
        eprintln!("{name}: {} pictures, {} undecodable", times.len(), pictures.undecodable());
        assert!(times.len() > 5, "{name}: {}", times.len());
        // One clip is cut off partway through a picture, and before some of those shown between its last few.
        let (cut_off, uneven) = if name.contains("paff") { (1, 6) } else { (0, 0) };
        assert_eq!((times[0], pictures.undecodable()), (0.0, cut_off), "{name}");
        assert!(times[..times.len() - uneven].windows(2).all(|w| (w[1] - w[0] - 1.0 / 59.94).abs() < 0.001), "{name}: {times:?}");
        let same = against(&path, &path);
        assert_eq!((same.times, same.missing, same.extra), (times, 0, 0), "{name}");
        assert!(same.scores.mean() > 95.0, "{name}: {}", same.scores.mean());
    }
}

/// A clip too short to hold a keyframe has nothing to show.
#[test]
fn says_when_there_are_no_pictures() {
    let path = fixture("mpegts/tests/fixtures/cbs-head.ts");
    assert_eq!(Pictures::open(&path).unwrap().count(), 0);
    let error = compare(&path, &recording(), &Options::default(), &mut |_| {}).unwrap_err();
    assert!(error.to_string().contains("no pictures"), "{error}");
}
