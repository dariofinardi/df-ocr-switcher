use std::path::Path;
use image::RgbImage;
use crate::error::Result;

/// Carica una singola immagine (PNG, JPEG, BMP, TIFF pagina singola, …)
/// e la converte in RGB8.
pub fn load_image(path: impl AsRef<Path>) -> Result<RgbImage> {
    Ok(image::open(path)?.to_rgb8())
}
