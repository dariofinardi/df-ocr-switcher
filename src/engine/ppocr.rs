//! Engine PaddleOCR PP-OCRv6 via ppocr-rs.
//!
//! Pipeline:
//!   DocOrientationClassifier → rotate_upright
//!   LayoutAnalyzer (PP-DocLayoutV3)
//!   detect_with_layout (OCR testo)
//!   [opt] TableStructureRecognizer (SLANeXt wired)
//!   [opt] FormulaRecognizer (PP-FormulaNet-plus-L)

use std::path::PathBuf;

use image::{imageops, RgbImage};
use ppocr_rs::{
    DocOrientation, DocOrientationClassifier, FormulaRecognizer,
    LayoutAnalyzer, LayoutBox, ModelHub, OcrLite, OcrOptions, Point,
    PpOcrVersion, PpStructureModel, SemanticClass,
    TableCellBox, TableStructureRecognizer, TextBlockWithLayout,
};

use crate::engine::{
    assemble_in_reading_order, OcrFormula, OcrLayoutBox, OcrPageResult, OcrTable,
    RecognizedLine, RecognizedWord,
};
use crate::error::{Error, Result};

use super::OcrEngine;

// ─── Config ──────────────────────────────────────────────────────────────────

/// Path espliciti per i modelli OCR (det/rec/dict).
pub struct OcrModelPaths {
    pub det:  PathBuf,
    pub rec:  PathBuf,
    pub dict: PathBuf,
    /// Classificatore di orientamento per riga (0°/180°). Senza, le righe
    /// verticali ruotate dal crop restano capovolte una volta su due.
    pub cls:  Option<PathBuf>,
}

/// Path espliciti per il modello table structure (SLANeXt wired/wireless o SLANet_plus).
pub struct TableModelPaths {
    /// Path al file `.onnx` (SLANeXt wired di default, oppure SLANet_plus).
    pub structure_onnx: PathBuf,
    /// Path al dizionario `table_structure_dict.txt`.
    pub structure_dict: PathBuf,
    /// Input size in pixel. `None` = default 512 (SLANeXt).
    /// Usare `Some(488)` per SLANet_plus.
    pub input_size: Option<u32>,
}

/// Configurazione per `PpOcrEngine`.
pub struct PpOcrEngineConfig {
    /// Versione PP-OCRv6: Tiny (default), Small, Medium.
    pub tier: PpOcrVersion,
    /// Path esplicito `inference.onnx` orientamento. Se `None` usa ModelHub.
    pub ori_model: Option<PathBuf>,
    /// Path esplicito per det/rec/dict OCR. Se `None` usa ModelHub.
    pub ocr_models: Option<OcrModelPaths>,
    /// Thread inferenza ONNX (default: 4).
    pub num_threads: usize,
    /// Path esplicito per SLANeXt table structure. Se `None` tenta ModelHub.
    pub table_models: Option<TableModelPaths>,
    /// Abilita il riconoscimento della **struttura interna** delle tabelle
    /// (celle → GFM). Default `false`.
    ///
    /// Il default è spento perché il costo non è proporzionato al
    /// guadagno sulla macchina tipica: i rilevatori di celle sono modelli
    /// DETR da ~123 MB ciascuno, l'architettura più cara su CPU, e su un
    /// documento normale aggiungono più tempo di tutto il resto della
    /// pagina messo insieme.
    ///
    /// Va detto che **la tabella viene comunque riconosciuta come
    /// regione**: PP-DocLayoutV3 la classifica, quindi il markup di tipo
    /// tabella e il testo contenuto ci sono anche con questo flag spento.
    /// Ciò che si perde è solo la griglia delle celle. Chi la vuole — e
    /// ha l'hardware per pagarla — la attiva esplicitamente.
    pub enable_tables: bool,
    /// Abilita il decoder formula (PP-FormulaNet → LaTeX). Default `false`:
    /// il decoder autoregressive è costoso (~3 s/formula su CPU).
    /// Attivare solo quando si vuole output LaTeX effettivo.
    pub enable_formula_decoder: bool,
}

impl Default for PpOcrEngineConfig {
    fn default() -> Self {
        Self {
            // Medium: e' l'unico tier distribuito dal pacchetto
            // ocr-paddle-v6, ed e' quello misurato (98,6% richiamo sui
            // moduli fiscali). Tiny e small restano scelte esplicite.
            tier:                  PpOcrVersion::V6Medium,
            ori_model:             None,
            ocr_models:            None,
            num_threads:           4,
            table_models:          None,
            enable_tables:         false,
            enable_formula_decoder: false,
        }
    }
}

// ─── Engine ──────────────────────────────────────────────────────────────────

pub struct PpOcrEngine {
    ocr:         OcrLite,
    ori:         Option<DocOrientationClassifier>,
    table_rec:   Option<TableStructureRecognizer>,
    formula_rec: Option<FormulaRecognizer>,
    /// Il classificatore per riga è caricato: si può chiedere a
    /// detect_with_layout di correggere le righe capovolte.
    has_cls:     bool,
}

impl PpOcrEngine {
    /// Costruisce l'engine caricando i modelli.
    ///
    /// Table e formula recognizer sono opzionali: se i modelli non sono in
    /// cache e `fetch-models` non è attivo, la feature viene disabilitata
    /// con un warning su stderr ma l'engine rimane utilizzabile.
    pub fn new(cfg: PpOcrEngineConfig) -> Result<Self> {
        let hub = ModelHub::with_default_cache()?;

        // ── Modelli OCR ───────────────────────────────────────────────────
        let (det, rec, dict, cls) = if let Some(p) = cfg.ocr_models {
            (p.det, p.rec, p.dict, p.cls)
        } else {
            let paths = hub.ensure(cfg.tier)?;
            (paths.det_onnx, paths.rec_onnx, paths.dict_txt, None)
        };

        // Il cls per riga non è un optional qualunque: il crop dei box
        // verticali ruota di 90° i ritagli alti-e-stretti, ma il verso è
        // indovinato — una volta su due il testo esce capovolto di 180°,
        // e senza cls resta capovolto. È il motivo per cui la barra
        // laterale dell'articolo arXiv usciva come "A2G2 [2'S5] I1161…".
        let mut ocr = OcrLite::new();
        let has_cls = match &cls {
            Some(c) if c.exists() => {
                ocr.init_models_with_dict(
                    det.to_str().ok_or_else(|| Error::Other("det path non UTF-8".into()))?,
                    c.to_str().ok_or_else(|| Error::Other("cls path non UTF-8".into()))?,
                    rec.to_str().ok_or_else(|| Error::Other("rec path non UTF-8".into()))?,
                    dict.to_str().ok_or_else(|| Error::Other("dict path non UTF-8".into()))?,
                    cfg.num_threads,
                )?;
                true
            }
            _ => {
                ocr.init_models_no_angle(
                    det.to_str().ok_or_else(|| Error::Other("det path non UTF-8".into()))?,
                    rec.to_str().ok_or_else(|| Error::Other("rec path non UTF-8".into()))?,
                    dict.to_str().ok_or_else(|| Error::Other("dict path non UTF-8".into()))?,
                    cfg.num_threads,
                )?;
                eprintln!("[df-ocr-switcher] cls per riga assente: le righe \
                           verticali possono uscire capovolte");
                false
            }
        };

        // ── Modello orientamento (opzionale — fallisce silenziosamente) ──────
        let ori = if let Some(ori_path) = cfg.ori_model {
            match DocOrientationClassifier::from_path(&ori_path) {
                Ok(clf) => Some(clf),
                Err(e) => {
                    eprintln!("[df-ocr-switcher] orientamento disabilitato: {e}");
                    None
                }
            }
        } else {
            match hub.ensure_single(PpStructureModel::DocOrientation) {
                Ok(sp) => match DocOrientationClassifier::from_path(&sp.onnx) {
                    Ok(clf) => Some(clf),
                    Err(e)  => {
                        eprintln!("[df-ocr-switcher] orientamento disabilitato: {e}");
                        None
                    }
                },
                Err(_) => None, // modello non in cache → skip silenzioso
            }
        };

        // ── Table structure recognizer (opzionale) ────────────────────────
        let table_rec = if cfg.enable_tables {
            match load_table_recognizer(&hub, cfg.table_models) {
                Ok(rec) => Some(rec),
                Err(e)  => {
                    eprintln!("[df-ocr-switcher] table recognition disabilitato: {e}");
                    None
                }
            }
        } else {
            None
        };

        // ── Formula recognizer (opzionale, decoder disabilitato di default) ─
        let formula_rec = match load_formula_recognizer(&hub, cfg.enable_formula_decoder) {
            Ok(mut rec) => {
                rec.decoder_enabled = cfg.enable_formula_decoder;
                Some(rec)
            }
            Err(e) => {
                if cfg.enable_formula_decoder {
                    eprintln!("[df-ocr-switcher] formula recognition disabilitato: {e}");
                }
                None
            }
        };

        Ok(Self { ocr, ori, table_rec, formula_rec, has_cls })
    }
}

impl OcrEngine for PpOcrEngine {
    fn process_page(&mut self, img: &RgbImage, layout: &mut LayoutAnalyzer) -> Result<OcrPageResult> {
        // ── Step 1: orientamento ──────────────────────────────────────────
        let (page_angle, upright) = if let Some(clf) = self.ori.as_mut() {
            let (orient, _conf) = clf.classify(img)?;
            let degrees = orient.degrees();
            let rotated = rotate_upright(img, orient);
            (degrees, rotated)
        } else {
            (0u32, img.clone())
        };
        let (w, h) = upright.dimensions();

        // ── Step 2: layout-aware OCR ──────────────────────────────────────
        let opts = OcrOptions {
            return_word_box:     true,
            use_doc_orientation: false,
            ..OcrOptions::default()
        };
        // do_angle segue il cls: chiederlo senza il modello caricato non
        // avrebbe senso. most_angle=true come nel canale di produzione.
        let result = self.ocr.detect_with_layout(
            &upright, layout,
            10, 960, 0.6, 0.3, 1.6,
            self.has_cls, self.has_cls,
            opts,
        )?;

        // ── Step 3: table pipeline ────────────────────────────────────────
        let tables = if let Some(rec) = self.table_rec.as_mut() {
            extract_tables(&upright, &result.layout_boxes, &result.blocks, rec)
        } else {
            vec![]
        };

        // ── Step 4: formula pipeline ──────────────────────────────────────
        let formulas = if let Some(rec) = self.formula_rec.as_mut() {
            extract_formulas(&upright, &result.layout_boxes, rec)
        } else {
            vec![]
        };

        // ── Step 5: converti in OcrPageResult ────────────────────────────
        let layout_boxes = result.layout_boxes.iter().map(lb_to_ocr).collect();
        // Stesso assemblaggio del canale Tesseract, e non è una ridondanza:
        // `detect_with_layout` di ppocr-rs assegna già le regioni, ma
        // ordina le righe dentro ciascuna solo per centroide y poi x.
        // Su una regione che copre due colonne — caso frequente quando il
        // modello emette un box unico — quell'ordine interlaccia le
        // colonne riga per riga. Passando da qui si applica l'XY-Cut, e
        // soprattutto i due canali producono lo stesso ordine a parità di
        // pagina: la conformità è una conseguenza del codice condiviso,
        // non una convenzione da mantenere in due posti.
        let lines: Vec<RecognizedLine> = result.blocks.iter()
            .map(|blk| {
                let (x1, y1, x2, y2) = aabb(&blk.block.box_points);
                let bbox = ppocr_rs::core::BoundingBox::from_lrtb(
                    x1 as i32, y1 as i32, x2 as i32, y2 as i32);
                // PP-OCR può non emettere le word-box (return_word_box off):
                // in quel caso la riga vale come parola unica, così un
                // consumatore trova comunque il testo posizionato.
                let words = if blk.block.words.is_empty() {
                    vec![RecognizedWord {
                        text: blk.block.text.clone(),
                        bbox,
                        confidence: blk.block.text_score,
                    }]
                } else {
                    blk.block.words.iter().map(|w| {
                        let (wx1, wy1, wx2, wy2) = aabb(&w.box_points);
                        RecognizedWord {
                            text: w.text.clone(),
                            bbox: ppocr_rs::core::BoundingBox::from_lrtb(
                                wx1 as i32, wy1 as i32, wx2 as i32, wy2 as i32),
                            confidence: w.score,
                        }
                    }).collect()
                };
                RecognizedLine {
                    text:       blk.block.text.clone(),
                    bbox,
                    confidence: blk.block.text_score,
                    words,
                }
            })
            .collect();

        let (blocks, words) = assemble_in_reading_order(lines, &result.layout_boxes);

        Ok(OcrPageResult {
            page_angle, page_width: w, page_height: h,
            layout_boxes, blocks, words, tables, formulas,
        })
    }
}

// ─── Table pipeline ───────────────────────────────────────────────────────────

fn extract_tables(
    img:    &RgbImage,
    lbs:    &[LayoutBox],
    blocks: &[TextBlockWithLayout],
    rec:    &mut TableStructureRecognizer,
) -> Vec<OcrTable> {
    lbs.iter()
        .enumerate()
        .filter(|(_, lb)| lb.class.semantic() == SemanticClass::Table)
        .filter_map(|(i, lb)| {
            let crop = crop_lb(img, lb);
            match rec.recognize(&crop) {
                Ok(structure) => {
                    let gfm = table_to_gfm(&structure.cell_boxes, blocks, lb);
                    Some(OcrTable { layout_idx: i as i32, gfm })
                }
                Err(e) => {
                    eprintln!("[df-ocr-switcher] SLANeXt errore su tabella {i}: {e}");
                    None
                }
            }
        })
        .collect()
}

/// Converte le cell_boxes + testo OCR full-page in GFM Markdown table.
///
/// Le coordinate delle cell_boxes sono relative al crop tabella
/// → vanno traslate in coordinate di pagina aggiungendo (lb.x, lb.y).
fn table_to_gfm(
    cells:  &[TableCellBox],
    blocks: &[TextBlockWithLayout],
    lb:     &LayoutBox,
) -> String {
    if cells.is_empty() {
        return String::new();
    }

    // Ordina per centroide Y poi X
    let mut indexed: Vec<(usize, f32, f32)> = cells.iter()
        .enumerate()
        .map(|(i, c)| (i, (c.x1 + c.x2) * 0.5, (c.y1 + c.y2) * 0.5))
        .collect();
    indexed.sort_by(|a, b| a.2.partial_cmp(&b.2)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then(a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)));

    // Stima numero colonne: massima densità in Y (prima riga)
    let first_y = indexed.first().map(|e| e.2).unwrap_or(0.0);
    let n_cols  = indexed.iter().filter(|e| (e.2 - first_y).abs() < 20.0).count().max(1);

    let mut md = String::new();
    for (row_i, chunk) in indexed.chunks(n_cols).enumerate() {
        // Ordina celle della riga per X
        let mut row = chunk.to_vec();
        row.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        md.push('|');
        for &(ci, _, _) in &row {
            let text = collect_cell_text(blocks, &cells[ci], lb.x, lb.y);
            md.push_str(&format!(" {} |", text.replace('|', "\\|")));
        }
        md.push('\n');

        if row_i == 0 {
            md.push('|');
            for _ in 0..row.len() { md.push_str("---|"); }
            md.push('\n');
        }
    }
    md
}

/// Trova il testo dei blocchi OCR il cui centroide cade dentro la cella.
/// `lb_x / lb_y` = offset del crop tabella in coordinate pagina.
fn collect_cell_text(
    blocks: &[TextBlockWithLayout],
    cell:   &TableCellBox,
    lb_x:   u32,
    lb_y:   u32,
) -> String {
    let cx1 = lb_x as f32 + cell.x1;
    let cy1 = lb_y as f32 + cell.y1;
    let cx2 = lb_x as f32 + cell.x2;
    let cy2 = lb_y as f32 + cell.y2;

    let mut parts: Vec<(u32, &str)> = blocks.iter()
        .filter(|b| {
            let bx = b.centroid_x as f32;
            let by = b.centroid_y as f32;
            bx >= cx1 && bx <= cx2 && by >= cy1 && by <= cy2
        })
        .map(|b| (b.centroid_y, b.block.text.trim()))
        .collect();
    parts.sort_by_key(|(y, _)| *y);
    parts.iter()
        .filter(|(_, t)| !t.is_empty())
        .map(|(_, t)| *t)
        .collect::<Vec<_>>()
        .join(" ")
}

// ─── Formula pipeline ─────────────────────────────────────────────────────────

fn extract_formulas(
    img:  &RgbImage,
    lbs:  &[LayoutBox],
    rec:  &mut FormulaRecognizer,
) -> Vec<OcrFormula> {
    lbs.iter()
        .enumerate()
        .filter(|(_, lb)| lb.class.semantic() == SemanticClass::Equation)
        .filter_map(|(i, lb)| {
            let crop = crop_lb(img, lb);
            match rec.recognize(&crop) {
                Ok(fr) => Some(OcrFormula { layout_idx: i as i32, latex: fr.latex }),
                Err(e) => {
                    eprintln!("[df-ocr-switcher] formula rec errore su regione {i}: {e}");
                    None
                }
            }
        })
        .collect()
}

// ─── Model loaders ───────────────────────────────────────────────────────────

fn load_table_recognizer(
    hub:   &ModelHub,
    paths: Option<TableModelPaths>,
) -> std::result::Result<TableStructureRecognizer, Box<dyn std::error::Error>> {
    let (onnx, dict, input_size) = if let Some(p) = paths {
        (p.structure_onnx, p.structure_dict, p.input_size)
    } else {
        let sp = hub.ensure_single(PpStructureModel::TableStructureWired)?;
        let onnx = sp.onnx;
        let dict = sp.dict_txt.ok_or("SLANeXt: dict_txt mancante")?;
        (onnx, dict, None)
    };
    let rec = TableStructureRecognizer::from_path_with_dict(&onnx, Some(&dict))?;
    Ok(if let Some(sz) = input_size { rec.with_input_size(sz) } else { rec })
}

fn load_formula_recognizer(
    hub:     &ModelHub,
    enabled: bool,
) -> std::result::Result<FormulaRecognizer, Box<dyn std::error::Error>> {
    if !enabled {
        // Carica in modalità stub (decoder_enabled = false): nessuna inferenza
        // ma struttura inizializzata. Se i modelli non sono in cache → skip.
        let sp = hub.ensure_single(PpStructureModel::FormulaRec)?;
        let tok = sp.tokenizer_json.as_deref();
        Ok(FormulaRecognizer::from_paths(&sp.onnx, tok)?)
    } else {
        let sp = hub.ensure_single(PpStructureModel::FormulaRec)?;
        let tok = sp.tokenizer_json.as_deref();
        Ok(FormulaRecognizer::from_paths(&sp.onnx, tok)?)
    }
}

// ─── Helper ──────────────────────────────────────────────────────────────────

/// Crop di un LayoutBox dall'immagine.
fn crop_lb(img: &RgbImage, lb: &LayoutBox) -> RgbImage {
    let x = lb.x.min(img.width().saturating_sub(1));
    let y = lb.y.min(img.height().saturating_sub(1));
    let w = lb.w.min(img.width().saturating_sub(x));
    let h = lb.h.min(img.height().saturating_sub(y));
    imageops::crop_imm(img, x, y, w, h).to_image()
}

fn rotate_upright(img: &RgbImage, orient: DocOrientation) -> RgbImage {
    match orient {
        DocOrientation::Deg0   => img.clone(),
        DocOrientation::Deg90  => imageops::rotate270(img),
        DocOrientation::Deg180 => imageops::rotate180(img),
        DocOrientation::Deg270 => imageops::rotate90(img),
    }
}

fn aabb(pts: &[Point]) -> (u32, u32, u32, u32) {
    let x1 = pts.iter().map(|p| p.x).min().unwrap_or(0);
    let y1 = pts.iter().map(|p| p.y).min().unwrap_or(0);
    let x2 = pts.iter().map(|p| p.x).max().unwrap_or(0);
    let y2 = pts.iter().map(|p| p.y).max().unwrap_or(0);
    (x1, y1, x2, y2)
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
