use vmaf::{Luma, Model, Vmaf};

const W: usize = 320;
const H: usize = 180;

/// A textured picture that moves a little with `n`, with up to `noise` added to or taken from each pixel.
fn picture(n: usize, noise: i32) -> Vec<u8> {
    let mut seed = 12345u32 + n as u32;
    (0..W * H)
        .map(|i| {
            let (x, y) = ((i % W + n) as f32, (i / W) as f32);
            let v = 128.0 + 40.0 * (x / 9.0).sin() * (y / 7.0).cos() + 20.0 * (x / 2.5).sin();
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (v as i32 + (seed >> 16) as i32 % (2 * noise + 1) - noise).clamp(16, 235) as u8
        })
        .collect()
}

fn luma(bytes: &[u8]) -> Luma<'_> {
    Luma { bytes, width: W, height: H, stride: W }
}

fn score(model: Model, threads: u32, noise: i32) -> Vec<f64> {
    let mut v = Vmaf::new(model, threads).unwrap();
    for n in 0..12 {
        v.push(luma(&picture(n, 0)), luma(&picture(n, noise))).unwrap();
    }
    v.finish().unwrap().0
}

fn mean(scores: &[f64]) -> f64 {
    scores.iter().sum::<f64>() / scores.len() as f64
}

#[test]
fn worse_pictures_score_lower() {
    let [same, slight, bad] = [0, 6, 30].map(|noise| score(Model::Tv, 4, noise));
    assert_eq!((same.len(), slight.len(), bad.len()), (12, 12, 12));
    let [same, slight, bad] = [same, slight, bad].map(|s| mean(&s));
    assert!(same > 95.0, "{same}");
    assert!(slight < same - 1.0 && bad < slight - 10.0, "{same} {slight} {bad}");
}

#[test]
fn a_phone_hides_more_and_threads_change_nothing() {
    let tv = score(Model::Tv, 0, 15);
    assert_eq!(tv, score(Model::Tv, 4, 15));
    assert!(mean(&score(Model::Phone, 0, 15)) > mean(&tv));
}

#[test]
fn every_model_loads() {
    for model in [Model::Tv, Model::Phone, Model::TvNoGain, Model::Tv4k] {
        assert!(score(model, 2, 0).iter().all(|s| (90.0..=100.0).contains(s)), "{model:?}");
    }
}

#[test]
fn row_padding_is_left_out() {
    let plain = picture(0, 0);
    let padded: Vec<u8> = plain.chunks(W).flat_map(|row| row.iter().copied().chain([0; 13])).collect();
    let mut v = Vmaf::new(Model::Tv, 0).unwrap();
    v.push(luma(&plain), Luma { bytes: &padded, stride: W + 13, ..luma(&plain) }).unwrap();
    assert!(v.finish().unwrap().mean() > 95.0);
}

#[test]
fn refuses_pictures_that_do_not_match() {
    let p = picture(0, 0);
    let mut v = Vmaf::new(Model::Tv, 0).unwrap();
    let smaller = Luma { height: H / 2, ..luma(&p) };
    assert!(v.push(luma(&p), smaller).is_err());
    v.push(luma(&p), luma(&p)).unwrap();
    assert!(v.push(smaller, smaller).is_err(), "the size changed");
    assert!(v.push(luma(&p), luma(&p[..p.len() - 1])).is_err(), "bytes missing");
    assert_eq!(v.finish().unwrap().0.len(), 1);
}

#[test]
fn nothing_pushed_gives_no_scores() {
    let scores = Vmaf::new(Model::Tv, 2).unwrap().finish().unwrap();
    assert_eq!((scores.mean(), scores.percentile(0.5), scores.0.len()), (0.0, 0.0, 0));
}

#[test]
fn percentiles() {
    let s = vmaf::Scores(vec![90.0, 50.0, 70.0, 80.0, 60.0]);
    assert_eq!([0.0, 0.25, 0.5, 1.0].map(|p| s.percentile(p)), [50.0, 60.0, 70.0, 90.0]);
}
