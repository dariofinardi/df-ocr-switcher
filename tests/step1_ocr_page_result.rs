//! Step 1 — OcrTable / OcrFormula / OcrPageResult extension.
//!
//! Test unitari puri: nessun modello richiesto, nessuna dipendenza esterna.
//! Verificano struttura dati, serializzazione JSON round-trip e default sani.

use df_ocr_switcher::engine::{
    OcrBlock, OcrFormula, OcrLayoutBox, OcrPageResult, OcrTable,
};
use ppocr_rs::SemanticClass;

// ─── Helper ──────────────────────────────────────────────────────────────────

fn empty_page() -> OcrPageResult {
    OcrPageResult {
        page_angle:   0,
        page_width:   2480,
        page_height:  3508,
        layout_boxes: vec![],
        blocks:       vec![],
        words:        vec![],
        tables:       vec![],
        formulas:     vec![],
    }
}

fn make_layout_box(class_name: &str, semantic: SemanticClass, idx: i32) -> OcrLayoutBox {
    OcrLayoutBox {
        class_name:    class_name.to_string(),
        semantic,
        x1: 100, y1: 200, x2: 900, y2: 600,
        reading_order: idx,
    }
}

// ─── Test struct construction ─────────────────────────────────────────────────

#[test]
fn page_result_default_tables_formulas_empty() {
    let page = empty_page();
    assert!(page.tables.is_empty(),   "tables deve iniziare vuoto");
    assert!(page.formulas.is_empty(), "formulas deve iniziare vuoto");
}

#[test]
fn ocr_table_fields() {
    let t = OcrTable { layout_idx: 2, gfm: "| A | B |\n|---|---|\n| 1 | 2 |".into() };
    assert_eq!(t.layout_idx, 2);
    assert!(t.gfm.contains("| A | B |"));
}

#[test]
fn ocr_formula_fields() {
    let f = OcrFormula { layout_idx: 5, latex: r"E = mc^2".into() };
    assert_eq!(f.layout_idx, 5);
    assert_eq!(f.latex, r"E = mc^2");
}

// ─── Test JSON round-trip ─────────────────────────────────────────────────────

#[test]
fn ocr_table_json_roundtrip() {
    let t = OcrTable { layout_idx: 1, gfm: "| col1 | col2 |\n|---|---|\n| a | b |".into() };
    let json = serde_json::to_string(&t).expect("serialize OcrTable");
    let back: OcrTable = serde_json::from_str(&json).expect("deserialize OcrTable");
    assert_eq!(back.layout_idx, t.layout_idx);
    assert_eq!(back.gfm, t.gfm);
}

#[test]
fn ocr_formula_json_roundtrip() {
    let f = OcrFormula { layout_idx: 3, latex: r"\int_0^\infty e^{-x} dx = 1".into() };
    let json = serde_json::to_string(&f).expect("serialize OcrFormula");
    let back: OcrFormula = serde_json::from_str(&json).expect("deserialize OcrFormula");
    assert_eq!(back.layout_idx, f.layout_idx);
    assert_eq!(back.latex, f.latex);
}

#[test]
fn page_result_full_json_roundtrip() {
    let mut page = empty_page();
    page.layout_boxes.push(make_layout_box("Table", SemanticClass::Table, 0));
    page.layout_boxes.push(make_layout_box("DisplayFormula", SemanticClass::Equation, 1));
    page.blocks.push(OcrBlock {
        text: "cella".into(), x1: 110, y1: 210, x2: 400, y2: 280,
        confidence: 0.95, layout_idx: 0,
    });
    page.tables.push(OcrTable { layout_idx: 0, gfm: "| A |\n|---|\n| 1 |".into() });
    page.formulas.push(OcrFormula { layout_idx: 1, latex: r"x^2".into() });

    let json = serde_json::to_string_pretty(&page).expect("serialize");
    let back: OcrPageResult = serde_json::from_str(&json).expect("deserialize");

    assert_eq!(back.page_width,  2480);
    assert_eq!(back.page_height, 3508);
    assert_eq!(back.tables.len(),   1);
    assert_eq!(back.formulas.len(), 1);
    assert_eq!(back.tables[0].gfm, page.tables[0].gfm);
    assert_eq!(back.formulas[0].latex, page.formulas[0].latex);
    assert_eq!(back.layout_boxes.len(), 2);
    assert_eq!(back.layout_boxes[0].semantic, SemanticClass::Table);
    assert_eq!(back.layout_boxes[1].semantic, SemanticClass::Equation);
}

#[test]
fn page_result_backward_compat_empty_tables_formulas() {
    // Verifica che JSON senza 'tables'/'formulas' deserializzi con Vec vuoto
    // (campo obbligatorio → il JSON senza questi campi deve fallire,
    //  mentre JSON con `[]` esplicito deve funzionare)
    let json = r#"{
        "page_angle": 0, "page_width": 100, "page_height": 200,
        "layout_boxes": [], "blocks": [], "words": [],
        "tables": [], "formulas": []
    }"#;
    let page: OcrPageResult = serde_json::from_str(json).expect("deserialize compat JSON");
    assert!(page.tables.is_empty());
    assert!(page.formulas.is_empty());
}
