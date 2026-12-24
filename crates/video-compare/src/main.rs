//! `video-compare <original> <encoded> [--phone | --4k | --no-gain] [--seconds N]`

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    use anyhow::Context;
    use video_compare::{Model, Options, compare};

    const USAGE: &str = "usage: video-compare <original> <encoded> [--phone | --4k | --no-gain] [--seconds N]";
    let mut options = Options::default();
    let mut files = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--phone" => options.model = Model::Phone,
            "--4k" => options.model = Model::Tv4k,
            "--no-gain" => options.model = Model::TvNoGain,
            "--seconds" => options.seconds = Some(args.next().context(USAGE)?.parse().context("--seconds takes a number")?),
            a if a.starts_with('-') => anyhow::bail!("unknown option {a}\n{USAGE}"),
            _ => files.push(arg),
        }
    }
    let [original, encoded] = files.as_slice() else { anyhow::bail!(USAGE) };

    let started = std::time::Instant::now();
    let mut said = 0.0;
    let c = compare(original.as_ref(), encoded.as_ref(), &options, &mut |secs| {
        if secs - said >= 60.0 {
            said = secs;
            eprintln!("{} done, {:.1}x real time", clock(secs), secs / started.elapsed().as_secs_f64());
        }
    })?;
    println!("VMAF {:.1} (0 to 100, higher is closer to the original)", c.scores.mean());
    println!("worst hundredth of the pictures: {:.1} or lower", c.scores.percentile(0.01));
    if let Some((at, score)) = c.lowest() {
        println!("lowest: {score:.1} at {}", clock(at));
    }
    println!("{} pictures compared in {:.0} s", c.times.len(), started.elapsed().as_secs_f64());
    if c.missing + c.extra > 0 {
        println!("not compared: {} pictures only in the original, {} only in the encode", c.missing, c.extra);
    }
    if c.undecodable != (0, 0) {
        println!("could not be decoded: {} pictures of the original, {} of the encode", c.undecodable.0, c.undecodable.1);
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn clock(secs: f64) -> String {
    let s = secs as u64;
    format!("{}:{:02}:{:05.2}", s / 3600, s / 60 % 60, secs % 60.0)
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("macOS only");
}
