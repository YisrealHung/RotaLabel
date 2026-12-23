//! Display-only brightness for the canvas; image files and exports never see it.

use egui::{Color32, ColorImage};
use image::RgbImage;
use rayon::prelude::*;

pub const BRIGHTNESS_LIMIT: i32 = 100;
pub const BRIGHTNESS_STEP: i32 = 10;

/// Gamma curve for a brightness level. Unlike adding an offset, it keeps black and
/// white fixed, so shadows open up without clipping the highlights (and vice versa).
fn brightness_lut(level: i32) -> [u8; 256] {
    let gamma = 2f32.powf(-(level as f32) / 50.0);
    std::array::from_fn(|i| ((i as f32 / 255.0).powf(gamma) * 255.0).round() as u8)
}

pub fn adjusted_image(img: &RgbImage, level: i32) -> ColorImage {
    let size = [img.width() as usize, img.height() as usize];
    if level == 0 {
        return ColorImage::from_rgb(size, img.as_raw());
    }
    let lut = brightness_lut(level);
    let pixels = img
        .as_raw()
        .par_chunks_exact(3)
        .with_min_len(1 << 14)
        .map(|p| Color32::from_rgb(lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize]))
        .collect();
    ColorImage { size, pixels }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_zero_is_identity() {
        let lut = brightness_lut(0);
        assert!((0..256).all(|i| lut[i] as usize == i));
    }

    #[test]
    fn levels_brighten_or_darken_and_keep_endpoints() {
        for level in [-BRIGHTNESS_LIMIT, -10, 10, BRIGHTNESS_LIMIT] {
            let lut = brightness_lut(level);
            assert_eq!((lut[0], lut[255]), (0, 255));
            assert!(lut.windows(2).all(|w| w[0] <= w[1]));
            assert_eq!(lut[128] > 128, level > 0);
        }
    }

    #[test]
    fn adjusted_image_keeps_layout_and_source() {
        let img = RgbImage::from_fn(3, 2, |x, y| image::Rgb([x as u8 * 50, y as u8 * 90, 128]));
        let before = img.clone();
        let out = adjusted_image(&img, 40);
        let lut = brightness_lut(40);
        assert_eq!(out.size, [3, 2]);
        assert_eq!(out[(2, 1)], Color32::from_rgb(lut[100], lut[90], lut[128]));
        assert_eq!(img, before);
    }
}
