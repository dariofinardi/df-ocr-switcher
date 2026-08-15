//! Step 4 — Formula pipeline.
//!
//! Test unitari puri (nessun modello richiesto):
//!   - Verifica struttura OcrFormula
//!   - Verifica che il decoder sia disabilitato di default
//!   - Verifica che enable_formula_decoder cambi il flag
//!
//! Test integrazione (#[ignore], richiede PP-FormulaNet in ModelHub):
//!   - formula_pipeline_rogito_tiff: processa TIFF e verifica che la pipeline
//!     giri senza errori anche senza formule nel documento.
//!
//! NOTA: PP-FormulaNet-plus-L (~800 MB) non è in cache locale.
//! La pipeline gestisce la mancanza gracefully (formula_rec = None).
//! I test di integrazione verificano che il pipeline run non crashi.

use df_ocr_switcher::{DocPipeline, OcrFormula, OcrModelPaths, OutputFormat, PpOcrEngine, PpOcrEngineConfig, TableModelPaths};
use std::path::{Path, PathBuf};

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

// ─── Unit test: struttura OcrFormula ──────────────────────────────────────────

#[test]
fn formula_struct_roundtrip() {
    let f = OcrFormula { layout_idx: 3, latex: r"\frac{a}{b}".into() };
    assert_eq!(f.layout_idx, 3);
    assert_eq!(f.latex, r"\frac{a}{b}");

    let json = serde_json::to_string(&f).expect("serialize");
    let back: OcrFormula = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back.layout_idx, 3);
    assert_eq!(back.latex, r"\frac{a}{b}");
}

#[test]
fn formula_decoder_disabled_by_default() {
    // enable_formula_decoder = false di default → nessun download modello tentato in modo bloccante
    let cfg = PpOcrEngineConfig::default();
    assert!(!cfg.enable_formula_decoder, "decoder deve essere false di default");
}

#[test]
fn formula_decoder_flag_propagates() {
    let cfg = PpOcrEngineConfig {
        enable_formula_decoder: true,
        ..PpOcrEngineConfig::default()
    };
    assert!(cfg.enable_formula_decoder);
}

// ─── Integration test ─────────────────────────────────────────────────────────

#[test]
#[ignore]
fn formula_pipeline_rogito_tiff_no_crash() {
    // Verifica che la pipeline giri senza crash anche se:
    //   a) PP-FormulaNet non è in cache (formula_rec = None, graceful)
    //   b) Il TIFF non contiene formule matematiche
    let tiff_dir = Path::new(TIFF_DIR);
    assert!(tiff_dir.exists(), "TIFF dir non trovata: {TIFF_DIR}");

    let layout_path = layout_model();
    assert!(layout_path.exists(), "PP-DocLayoutV3.onnx non trovato: {}", layout_path.display());

    let engine = PpOcrEngine::new(PpOcrEngineConfig {
        enable_tables:          false, // non necessario qui
        enable_formula_decoder: true,  // prova ad attivare decoder (graceful se modello manca)
        ocr_models:             Some(ocr_model_paths()),
        table_models:           Some(table_model_paths()),
        ..PpOcrEngineConfig::default()
    }).expect("PpOcrEngine::new");

    let mut pipeline = DocPipeline::new(Box::new(engine), &layout_path)
        .expect("DocPipeline::new");

    // Processa solo il primo TIFF per velocità
    let tiff_file = std::fs::read_dir(tiff_dir)
        .expect("read_dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| matches!(p.extension().and_then(|x| x.to_str()), Some("tiff" | "tif")))
        .expect("nessun TIFF trovato");

    let md = pipeline.process_file(&tiff_file, OutputFormat::Markdown)
        .expect("process_file non deve crashare");

    // Output non vuoto
    assert!(!md.is_empty(), "markdown output non deve essere vuoto");

    let fname = tiff_file.file_name().unwrap().to_str().unwrap();
    eprintln!("=== {fname}: {} caratteri MD ===", md.len());

    // Nessuna formula in testo giuridico = ok, non è un fallimento
    let has_latex = md.contains('$') || md.contains("\\frac");
    eprintln!("Formule LaTeX trovate: {has_latex}");
}
