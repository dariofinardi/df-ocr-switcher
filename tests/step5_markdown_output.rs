//! Step 5 — Markdown output: GFM table + LaTeX formula, niente placeholder.
//!
//! Test unitari puri (nessun modello richiesto):
//!   - page_to_markdown con tabella GFM pre-calcolata
//!   - page_to_markdown con formula LaTeX pre-calcolata
//!   - Fallback a testo OCR quando tables/formulas è vuoto
//!   - Nessun <!-- TABLE --> nel markdown
//!
//! Test integrazione (#[ignore]):
//!   - Processa TIFF reale e verifica assenza placeholder.

use df_ocr_switcher::{
    DocPipeline, OcrBlock, OcrFormula, OcrLayoutBox, OcrModelPaths, OcrPageResult, OcrTable,
    OutputFormat, PpOcrEngine, PpOcrEngineConfig, TableModelPaths,
    page_to_markdown,
};
use ppocr_rs::SemanticClass;
use std::path::{Path, PathBuf};

// ─── Helper ──────────────────────────────────────────────────────────────────

fn empty_result() -> OcrPageResult {
    OcrPageResult {
        page_angle: 0, page_width: 800, page_height: 600,
        layout_boxes: vec![], blocks: vec![], words: vec![],
        tables: vec![], formulas: vec![],
    }
}

fn lb(semantic: SemanticClass, reading_order: i32, _layout_idx: usize) -> OcrLayoutBox {
    OcrLayoutBox {
        class_name: format!("{semantic:?}"),
        semantic,
        x1: 0, y1: 0, x2: 100, y2: 50,
        reading_order,
    }
}

fn block(text: &str, layout_idx: i32) -> OcrBlock {
    OcrBlock { text: text.into(), x1: 0, y1: 0, x2: 100, y2: 10, confidence: 1.0, layout_idx }
}

// ─── Unit test: GFM table ────────────────────────────────────────────────────

#[test]
fn table_rendered_as_gfm() {
    let gfm = "| A | B |\n|---|---|\n| 1 | 2 |\n";
    let result = OcrPageResult {
        layout_boxes: vec![lb(SemanticClass::Table, 0, 0)],
        blocks:       vec![block("valore tabella", 0)],
        tables:       vec![OcrTable { layout_idx: 0, gfm: gfm.into() }],
        ..empty_result()
    };
    let md = page_to_markdown(&result);
    assert!(md.contains("| A | B |"), "GFM header mancante");
    assert!(md.contains("|---|---|"), "GFM separator mancante");
    assert!(!md.contains("<!-- TABLE -->"), "placeholder non deve comparire");
}

#[test]
fn table_fallback_to_ocr_when_empty_gfm() {
    let result = OcrPageResult {
        layout_boxes: vec![lb(SemanticClass::Table, 0, 0)],
        blocks:       vec![block("testo raw tabella", 0)],
        tables:       vec![OcrTable { layout_idx: 0, gfm: String::new() }],
        ..empty_result()
    };
    let md = page_to_markdown(&result);
    assert!(md.contains("testo raw tabella"), "fallback OCR mancante");
    assert!(!md.contains("<!-- TABLE -->"), "placeholder non deve comparire");
}

#[test]
fn table_fallback_when_no_tables_vec() {
    // tables: vec![] — nessun modello tabella caricato
    let result = OcrPageResult {
        layout_boxes: vec![lb(SemanticClass::Table, 0, 0)],
        blocks:       vec![block("contenuto tabella OCR", 0)],
        tables:       vec![], // nessuna struttura
        ..empty_result()
    };
    let md = page_to_markdown(&result);
    assert!(md.contains("contenuto tabella OCR"), "fallback OCR deve apparire");
    assert!(!md.contains("<!-- TABLE -->"), "placeholder non deve mai comparire");
}

// ─── Unit test: LaTeX formula ─────────────────────────────────────────────────

#[test]
fn formula_rendered_as_latex_block() {
    let result = OcrPageResult {
        layout_boxes: vec![lb(SemanticClass::Equation, 0, 0)],
        blocks:       vec![block("E=mc2", 0)],
        formulas:     vec![OcrFormula { layout_idx: 0, latex: r"E = mc^2".into() }],
        ..empty_result()
    };
    let md = page_to_markdown(&result);
    assert!(md.contains("$$"), "blocco LaTeX mancante");
    assert!(md.contains(r"E = mc^2"), "LaTeX formula mancante");
}

#[test]
fn formula_fallback_to_ocr_when_no_rec() {
    let result = OcrPageResult {
        layout_boxes: vec![lb(SemanticClass::Equation, 0, 0)],
        blocks:       vec![block("E mc2 testo", 0)],
        formulas:     vec![], // nessun modello formula
        ..empty_result()
    };
    let md = page_to_markdown(&result);
    assert!(md.contains("E mc2 testo"), "fallback OCR formula mancante");
}

// ─── Unit test: combinato tabella + testo ─────────────────────────────────────

#[test]
fn mixed_layout_order() {
    let gfm = "| X |\n|---|\n| 1 |\n";
    let result = OcrPageResult {
        layout_boxes: vec![
            lb(SemanticClass::Title, 0, 0),
            lb(SemanticClass::Table, 1, 1),
            lb(SemanticClass::Text,  2, 2),
        ],
        blocks: vec![
            block("Titolo", 0),
            block("fallback", 1),
            block("Testo dopo tabella", 2),
        ],
        tables: vec![OcrTable { layout_idx: 1, gfm: gfm.into() }],
        ..empty_result()
    };
    let md = page_to_markdown(&result);
    // Titolo prima
    let pos_title = md.find("# Titolo").expect("titolo mancante");
    // Poi tabella GFM
    let pos_table = md.find("| X |").expect("tabella GFM mancante");
    // Poi testo
    let pos_text  = md.find("Testo dopo tabella").expect("testo mancante");

    assert!(pos_title < pos_table, "titolo deve precedere tabella");
    assert!(pos_table < pos_text,  "tabella deve precedere testo");
    assert!(!md.contains("<!-- TABLE -->"), "placeholder non deve comparire");
}

// ─── Integration test ────────────────────────────────────────────────────────

fn layout_model() -> PathBuf {
    if let Ok(p) = std::env::var("PPOCR_LAYOUT_MODEL") {
        return PathBuf::from(p);
    }
    let base = std::env::var("PPOCR_MODELS_DIR")
        .unwrap_or_else(|_| "models/paddleocr".into());
    PathBuf::from(base).join("layout").join("PP-DocLayoutV3.onnx")
}

fn ocr_model_paths() -> OcrModelPaths {
    let base = std::env::var("PPOCR_MODELS_DIR")
        .unwrap_or_else(|_| "models/paddleocr".into());
    let latin = PathBuf::from(&base).join("latin");
    OcrModelPaths {
        det:  latin.join("det.onnx"),
        rec:  latin.join("rec_latin.onnx"),
        dict: latin.join("dict_latin.txt"),
        // cls opzionale: questi test non toccano righe capovolte
        cls: None,
    }
}

fn table_model_paths() -> TableModelPaths {
    let base = std::env::var("PPOCR_MODELS_DIR")
        .unwrap_or_else(|_| "models/paddleocr".into());
    let dir = PathBuf::from(base).join("table");
    TableModelPaths {
        structure_onnx: dir.join("SLANet_plus.onnx"),
        structure_dict: dir.join("table_structure_dict.txt"),
        input_size:     Some(488),
    }
}

const TIFF_DIR: &str = r"C:\Progetti\anonimator\tests\ROGITO SINTETICO TIFF";

#[test]
#[ignore]
fn no_placeholder_in_real_output() {
    let tiff_dir = Path::new(TIFF_DIR);
    if !tiff_dir.exists() { return; }

    let layout_path = layout_model();
    if !layout_path.exists() { return; }

    let engine = PpOcrEngine::new(PpOcrEngineConfig {
        enable_tables: true,
        ocr_models:   Some(ocr_model_paths()),
        table_models: Some(table_model_paths()),
        ..PpOcrEngineConfig::default()
    }).expect("PpOcrEngine::new");

    let mut pipeline = DocPipeline::new(Box::new(engine), &layout_path)
        .expect("DocPipeline::new");

    let tiff_file = std::fs::read_dir(tiff_dir)
        .expect("read_dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| matches!(p.extension().and_then(|x| x.to_str()), Some("tiff" | "tif")))
        .expect("nessun TIFF");

    let md = pipeline.process_file(&tiff_file, OutputFormat::Markdown)
        .expect("process_file");

    assert!(!md.is_empty(), "markdown non deve essere vuoto");
    assert!(
        !md.contains("<!-- TABLE -->"),
        "placeholder <!-- TABLE --> non deve comparire dopo Step 5"
    );
    eprintln!("MD length: {} chars", md.len());
}
