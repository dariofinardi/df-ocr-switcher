//! Step 2 — PpOcrEngineConfig: nuovi campi table/formula.
//!
//! Test unitari puri: nessun modello richiesto.
//! Verificano valori di default, costruzione config, flag enable.

use df_ocr_switcher::{PpOcrEngineConfig, TableModelPaths};
use ppocr_rs::PpOcrVersion;
use std::path::PathBuf;

#[test]
fn config_default_values() {
    let cfg = PpOcrEngineConfig::default();
    // Le due funzioni costose sono spente di default. Per le tabelle è un
    // cambio deliberato: i rilevatori di celle sono modelli DETR da ~123 MB
    // e su CPU costano più di tutto il resto della pagina. La tabella
    // resta comunque riconosciuta come regione dal layout, quindi il
    // markup c'è lo stesso — si perde solo la griglia delle celle.
    assert!(!cfg.enable_tables,          "enable_tables deve essere false di default (costo su CPU)");
    assert!(!cfg.enable_formula_decoder, "enable_formula_decoder deve essere false di default");
    assert!(cfg.table_models.is_none(),  "table_models deve essere None di default");
    assert!(cfg.ori_model.is_none());
    assert!(cfg.ocr_models.is_none());
    assert_eq!(cfg.num_threads, 4);
    assert!(matches!(cfg.tier, PpOcrVersion::V6Medium), "il default e' medium: l'unico tier distribuito e misurato");
}

#[test]
fn config_custom_values() {
    let cfg = PpOcrEngineConfig {
        tier:                  PpOcrVersion::V6Small,
        ori_model:             Some(PathBuf::from("/models/ori.onnx")),
        ocr_models:            None,
        num_threads:           8,
        table_models:          Some(TableModelPaths {
            structure_onnx: PathBuf::from("/models/slanext.onnx"),
            structure_dict: PathBuf::from("/models/table_dict.txt"),
            input_size:     None,
        }),
        enable_tables:         false,
        enable_formula_decoder: true,
    };

    assert!(!cfg.enable_tables);
    assert!(cfg.enable_formula_decoder);
    assert!(cfg.table_models.is_some());
    assert_eq!(cfg.num_threads, 8);
    let tm = cfg.table_models.unwrap();
    assert_eq!(tm.structure_onnx, PathBuf::from("/models/slanext.onnx"));
    assert_eq!(tm.structure_dict, PathBuf::from("/models/table_dict.txt"));
    assert_eq!(tm.input_size, None);
}

#[test]
fn table_model_paths_input_size() {
    let slanet_plus = TableModelPaths {
        structure_onnx: PathBuf::from("/models/SLANet_plus.onnx"),
        structure_dict: PathBuf::from("/models/table_structure_dict.txt"),
        input_size:     Some(488),
    };
    assert_eq!(slanet_plus.input_size, Some(488));

    let slanext = TableModelPaths {
        structure_onnx: PathBuf::from("/models/SLANeXt.onnx"),
        structure_dict: PathBuf::from("/models/table_structure_dict.txt"),
        input_size:     None,
    };
    assert_eq!(slanext.input_size, None);
}

#[test]
fn config_with_defaults_struct_update() {
    // Verifica che `..Default::default()` funzioni (usato in ocr_doc.rs)
    let cfg = PpOcrEngineConfig {
        tier: PpOcrVersion::V6Medium,
        num_threads: 2,
        ..PpOcrEngineConfig::default()
    };
    // I campi non elencati ereditano il default: entrambe le funzioni
    // costose restano spente finché non le si chiede esplicitamente.
    assert!(!cfg.enable_tables);
    assert!(!cfg.enable_formula_decoder);
    assert!(cfg.table_models.is_none());
    assert!(matches!(cfg.tier, PpOcrVersion::V6Medium));
    assert_eq!(cfg.num_threads, 2);
}
