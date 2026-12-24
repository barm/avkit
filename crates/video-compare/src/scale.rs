//! Bicubic scaling of a luma plane: what VMAF's authors enlarge a smaller encode with before scoring it.

/// The four source pixels an output pixel is made from, and their weights (Catmull-Rom).
fn taps(from: usize, to: usize) -> Vec<([usize; 4], [f32; 4])> {
    let ratio = from as f32 / to as f32;
    (0..to)
        .map(|o| {
            let centre = (o as f32 + 0.5) * ratio - 0.5;
            let base = centre.floor();
            let t = centre - base;
            let at = std::array::from_fn(|i| (base as isize + i as isize - 1).clamp(0, from as isize - 1) as usize);
            let weights = [((-0.5 * t + 1.0) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1.0, ((-1.5 * t + 2.0) * t + 0.5) * t, (0.5 * t - 0.5) * t * t];
            (at, weights)
        })
        .collect()
}

/// Scales pictures of one size to another.
pub struct Scaler {
    from: (usize, usize),
    to: (usize, usize),
    columns: Vec<([usize; 4], [f32; 4])>,
    rows: Vec<([usize; 4], [f32; 4])>,
    /// The picture scaled across but not yet down.
    wide: Vec<f32>,
    out: Vec<u8>,
}

impl Scaler {
    pub fn new(from: (usize, usize), to: (usize, usize)) -> Self {
        Self { from, to, columns: taps(from.0, to.0), rows: taps(from.1, to.1), wide: vec![0.0; to.0 * from.1], out: vec![0; to.0 * to.1] }
    }

    /// The plane (`stride` bytes a row) at the new size, without padding.
    pub fn scale(&mut self, plane: &[u8], stride: usize) -> &[u8] {
        let width = self.to.0;
        for (row, to) in plane.chunks(stride).zip(self.wide.chunks_exact_mut(width)) {
            let row = &row[..self.from.0];
            for (to, (at, w)) in to.iter_mut().zip(&self.columns) {
                *to = f32::from(row[at[0]]) * w[0] + f32::from(row[at[1]]) * w[1] + f32::from(row[at[2]]) * w[2] + f32::from(row[at[3]]) * w[3];
            }
        }
        for (to, (at, w)) in self.out.chunks_exact_mut(width).zip(&self.rows) {
            let [a, b, c, d] = at.map(|y| &self.wide[y * width..(y + 1) * width]);
            for (x, to) in to.iter_mut().enumerate() {
                *to = (a[x] * w[0] + b[x] * w[1] + c[x] * w[2] + d[x] * w[3]).round() as u8;
            }
        }
        &self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_a_picture_of_the_same_size() {
        let plane: Vec<u8> = (0..20 * 10).map(|i| (i * 7 % 251) as u8).collect();
        assert_eq!(Scaler::new((20, 10), (20, 10)).scale(&plane, 20), plane);
    }

    #[test]
    fn enlarges_a_ramp_evenly_and_ignores_padding() {
        // 8 pixels a row, 16, 32, ...; then 2 bytes of padding.
        let plane: Vec<u8> = (0..4).flat_map(|_| (0..10).map(|x| if x < 8 { x * 16 + 16 } else { 255 })).collect();
        let mut s = Scaler::new((8, 4), (16, 8));
        let out = s.scale(&plane, 10);
        assert_eq!(out.len(), 16 * 8);
        assert!(out.chunks(16).all(|r| r == &out[..16]));
        assert_eq!(&out[4..12], [44, 52, 60, 68, 76, 84, 92, 100].as_slice());
    }
}
