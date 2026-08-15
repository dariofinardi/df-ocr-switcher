//! Engine Tesseract 5.5 via tesseract5-rs (feature: tesseract-engine).
//!
//! Usa `Ocr5Engine` per text recognition, `LayoutAnalyzer` di ppocr-rs
//! per layout analysis, `DocOrientationClassifier` di ppocr-rs per rotazione.
//! Le word-bbox vengono da `TesseractHierarchy::iter_words()`.

use std::path::PathBuf;

use image::{imageops, RgbImage};
use ppocr_rs::{
    DocOrientation, DocOrientationClassifier, LayoutAnalyzer, LayoutBox,
    ModelHub, PpStructureModel,
};
use tesseract5_rs::{BoundingBox, Ocr5Engine, OcrOptions as TessOpts};

use crate::engine::{
    assemble_in_reading_order, OcrLayoutBox, OcrPageResult,
    RecognizedLine, RecognizedWord,
};
use crate::error::Result;

use super::OcrEngine;

// ─── Config ──────────────────────────────────────────────────────────────────

pub struct TesseractEngineConfig {
    /// Lingue Tesseract (es. `"ita+eng"`).
    pub lang:      String,
    /// Path tessdata dir. Se `None` usa `default_tessdata_dir()`.
    pub tessdata:  Option<PathBuf>,
    /// Path modello orientamento. Se `None` usa ModelHub.
    pub ori_model: Option<PathBuf>,
    /// Page Segmentation Mode (default `None` = auto).
    pub psm:       Option<u8>,
}

impl Default for TesseractEngineConfig {
    fn default() -> Self {
        Self {
            lang:      "ita+eng".into(),
            tessdata:  None,
            ori_model: None,
            psm:       None,
        }
    }
}

// ─── Engine ──────────────────────────────────────────────────────────────────

pub struct TesseractEngine {
    engine: Ocr5Engine,
    ori:    Option<DocOrientationClassifier>,
}

impl TesseractEngine {
    pub fn new(cfg: TesseractEngineConfig) -> Result<Self> {
        let hub = ModelHub::with_default_cache()?;

        let engine = Ocr5Engine::new(TessOpts {
            lang:           cfg.lang,
            psm:            cfg.psm,
            tessdata_dir:   cfg.tessdata,
            with_hierarchy: true,
        })?;

        let ori = {
            let ori_path = if let Some(p) = cfg.ori_model {
                p
            } else {
                match hub.ensure_single(PpStructureModel::DocOrientation) {
                    Ok(p) => p.onnx,
                    Err(e) => {
                        eprintln!("[df-ocr-switcher/tesseract] orientamento disabilitato: {e}");
                        return Ok(Self { engine, ori: None });
                    }
                }
            };
            match DocOrientationClassifier::from_path(&ori_path) {
                Ok(clf) => Some(clf),
                Err(e)  => {
                    eprintln!("[df-ocr-switcher/tesseract] orientamento disabilitato: {e}");
                    None
                }
            }
        };

        Ok(Self { engine, ori })
    }
}

impl OcrEngine for TesseractEngine {
    fn process_page(&mut self, img: &RgbImage, layout: &mut LayoutAnalyzer) -> Result<OcrPageResult> {
        // ── Step 1: orientamento (ppocr-rs DocOrientationClassifier) ──────
        let (page_angle, upright) = if let Some(clf) = self.ori.as_mut() {
            let (orient, _) = clf.classify(img)?;
            let deg = orient.degrees();
            let rot = rotate_upright(img, orient);
            (deg, rot)
        } else {
            (0u32, img.clone())
        };
        let (w, h) = upright.dimensions();

        // ── Step 2: layout analysis (ppocr-rs PP-DocLayoutV3) ─────────────
        let layout_boxes_raw = layout.analyze(&upright)?;
        let layout_boxes: Vec<OcrLayoutBox> = layout_boxes_raw.iter().map(lb_to_ocr).collect();

        // ── Step 3: Tesseract OCR → TesseractHierarchy ────────────────────
        let raw = upright.as_raw();
        let out = self.engine.recognize(
            raw,
            w as i32, h as i32,
            3, (w * 3) as i32,
        )?;

        // ── Step 4: assegnazione al layout + ordine di lettura ────────────
        //
        // Prima qui c'era un'assegnazione locale (containment + box più
        // vicino) che però **non riordinava**: i blocchi uscivano
        // nell'ordine in cui Tesseract li aveva incontrati, che su una
        // pagina a due colonne significa alternare una riga a sinistra e
        // una a destra. Ora si passa dall'assemblaggio condiviso, lo stesso
        // che usa il canale PP-OCR: l'ordine di lettura è quello del
        // modello di layout, e dentro ogni regione l'XY-Cut separa le
        // colonne invece di interlacciarle.
        let hierarchy = out.hierarchy.unwrap_or_default();
        let lines: Vec<RecognizedLine> = hierarchy.iter_lines()
            .map(|line| RecognizedLine {
                text:       line.text.clone(),
                bbox:       to_core_bbox(&line.bbox),
                confidence: line.confidence,
                words: line.words.iter().map(|w| RecognizedWord {
                    text:       w.text.clone(),
                    bbox:       to_core_bbox(&w.bbox),
                    confidence: w.confidence,
                }).collect(),
            })
            .collect();

        let (blocks, words) = assemble_in_reading_order(lines, &layout_boxes_raw);

        Ok(OcrPageResult {
            page_angle, page_width: w, page_height: h,
            layout_boxes, blocks, words,
            tables: vec![], formulas: vec![],
        })
    }
}

// ─── Helper ──────────────────────────────────────────────────────────────────

fn rotate_upright(img: &RgbImage, orient: DocOrientation) -> RgbImage {
    match orient {
        DocOrientation::Deg0   => img.clone(),
        DocOrientation::Deg90  => imageops::rotate270(img),
        DocOrientation::Deg180 => imageops::rotate180(img),
        DocOrientation::Deg270 => imageops::rotate90(img),
    }
}

/// BoundingBox di tesseract5-rs -> BoundingBox del nucleo puro, che e' il
/// tipo su cui operano gli algoritmi condivisi di lettura.
fn to_core_bbox(b: &BoundingBox) -> ppocr_rs::core::BoundingBox {
    ppocr_rs::core::BoundingBox::from_lrtb(b.left, b.top, b.right, b.bottom)
}

fn lb_to_ocr(lb: &LayoutBox) -> OcrLayoutBox {
    OcrLayoutBox {
        class_name:    format!("{:?}", lb.class),
        semantic:      lb.class.semantic(),
        x1: lb.xmin(), y1: lb.ymin(),
        x2: lb.xmax(), y2: lb.ymax(),
        reading_order: lb.reading_order,
    }
}
