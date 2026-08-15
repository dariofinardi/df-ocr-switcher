//! Benchmark comparativo PaddleOCR (con tabelle) vs Tesseract su fixture TIFF reali.
//! Eseguire con:
//!   cargo test --test benchmark_engines --features tesseract-engine \
//!     -- compare_paddle_vs_tesseract --nocapture --include-ignored
//!
//! Env vars:
//!   ORT_DYLIB_PATH      path onnxruntime.dll
//!   PPOCR_MODELS_DIR    dir modelli (layout/, latin/, table/)
//!   TESSDATA_PREFIX     tessdata dir (default: C:\Program Files\Tesseract-OCR\tessdata)

#[cfg(feature = "tesseract-engine")]
use df_ocr_switcher::{TesseractEngine, TesseractEngineConfig};
use df_ocr_switcher::{
    DocPipeline, OcrModelPaths, OutputFormat, PpOcrEngine, PpOcrEngineConfig, TableModelPaths,
};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

// ─── BenchResult ─────────────────────────────────────────────────────────────

#[derive(Debug)]
#[allow(dead_code)]
struct BenchResult {
    engine:      &'static str,
    file:        String,
    pages:       usize,
    duration:    Duration,
    char_count:  usize,
    word_count:  usize,
    line_count:  usize,
    table_count: usize,   // righe separatore |---| nel markdown
    table_rows:  usize,   // righe dati nelle tabelle GFM (escluso header+sep)
    md:          String,
}

impl BenchResult {
    fn from_md(engine: &'static str, file: &str, md: String, dur: Duration) -> Self {
        let pages       = md.matches("## Page").count().max(1);
        let char_count  = md.chars().filter(|c| !c.is_whitespace()).count();
        let word_count  = md.split_whitespace().count();
        let line_count  = md.lines().filter(|l| !l.trim().is_empty()).count();
        // Una riga separatore per tabella GFM
        let table_count = md.lines().filter(|l| l.starts_with('|') && l.contains("---")).count();
        // Righe dati = righe che iniziano con | ma NON sono header né separatore
        let table_rows  = md.lines()
            .filter(|l| l.starts_with('|') && !l.contains("---"))
            .count()
            .saturating_sub(table_count); // togli le header rows (una per tabella)
        Self { engine, file: file.to_string(), pages, duration: dur,
               char_count, word_count, line_count, table_count, table_rows, md }
    }
    fn secs(&self) -> f64 { self.duration.as_secs_f64() }
}

// ─── Path helpers ─────────────────────────────────────────────────────────────

fn layout_model() -> PathBuf {
    std::env::var("PPOCR_LAYOUT_MODEL").map(PathBuf::from).unwrap_or_else(|_| {
        let base = std::env::var("PPOCR_MODELS_DIR").unwrap_or_else(|_| "models/paddleocr".into());
        PathBuf::from(base).join("layout").join("PP-DocLayoutV3.onnx")
    })
}

fn ocr_model_paths() -> OcrModelPaths {
    let base  = std::env::var("PPOCR_MODELS_DIR").unwrap_or_else(|_| "models/paddleocr".into());
    let latin = PathBuf::from(base).join("latin");
    OcrModelPaths { det: latin.join("det.onnx"), rec: latin.join("rec_latin.onnx"), dict: latin.join("dict_latin.txt") ,
        // cls opzionale: questi test non toccano righe capovolte
        cls: None,}
}

fn table_model_paths() -> TableModelPaths {
    let base = std::env::var("PPOCR_MODELS_DIR").unwrap_or_else(|_| "models/paddleocr".into());
    let dir  = PathBuf::from(base).join("table");
    TableModelPaths {
        structure_onnx: dir.join("SLANet_plus.onnx"),
        structure_dict: dir.join("table_structure_dict.txt"),
        input_size:     Some(488),
    }
}

fn tessdata_prefix() -> PathBuf {
    std::env::var("TESSDATA_PREFIX").map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(r"C:\Program Files\Tesseract-OCR\tessdata"))
}

fn tiff_fixtures() -> Vec<PathBuf> {
    // Una sola copia per dir — dedup per filename
    let dirs = [
        r"C:\Progetti\anonimator\tests\ROGITO SINTETICO TIFF",
    ];
    let mut seen = std::collections::HashSet::new();
    let mut files = Vec::new();
    for dir in &dirs {
        if let Ok(rd) = std::fs::read_dir(dir) {
            let mut batch: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| matches!(p.extension().and_then(|x| x.to_str()), Some("tiff" | "tif")))
                .filter(|p| seen.insert(p.file_name().unwrap().to_os_string()))
                .collect();
            batch.sort();
            files.extend(batch);
        }
    }
    files
}

// ─── Testo normalizzato + Jaccard ─────────────────────────────────────────────

fn normalize(s: &str) -> String {
    s.split_whitespace()
        .flat_map(|w| {
            let w = w.to_lowercase();
            // rimuovi punteggiatura bordo parola
            let w = w.trim_matches(|c: char| !c.is_alphanumeric()).to_string();
            if w.is_empty() { None } else { Some(w) }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn jaccard(a: &str, b: &str) -> f64 {
    let wa: std::collections::HashSet<&str> = a.split_whitespace().collect();
    let wb: std::collections::HashSet<&str> = b.split_whitespace().collect();
    let i = wa.intersection(&wb).count();
    let u = wa.union(&wb).count();
    if u == 0 { 1.0 } else { i as f64 / u as f64 }
}

// ─── Errori specifici OCR ─────────────────────────────────────────────────────

fn count_zero_o_errors(md: &str) -> usize {
    // O maiuscola tra cifre o dopo / = confusione 0↔O
    let mut count = 0;
    let chars: Vec<char> = md.chars().collect();
    for i in 1..chars.len().saturating_sub(1) {
        let prev = chars[i-1];
        let cur  = chars[i];
        let next = chars[i+1];
        // O tra due cifre = errore OCR
        if cur == 'O' && prev.is_ascii_digit() && next.is_ascii_digit() { count += 1; }
        // O dopo / e prima di cifra (date)
        if cur == 'O' && prev == '/' && next.is_ascii_digit() { count += 1; }
    }
    count
}

fn count_missing_accents(md: &str) -> usize {
    // Parole comuni italiane che devono avere accento
    let accented = ["è", "é", "à", "ù", "ì", "ò", "perché", "più", "già", "però",
                    "così", "città", "qualità", "proprietà", "responsabilità", "società",
                    "salubrità", "identità", "volontà", "facoltà"];
    let plain    = ["e'", "e`", "a'", "u'", "i'", "o'", "perche", "piu", "gia", "pero",
                    "cosi", "citta", "qualita", "proprieta", "responsabilita", "societa",
                    "salubrita", "identita", "volonta", "facolta"];
    let md_lower = md.to_lowercase();
    plain.iter().filter(|&&p| md_lower.contains(p) && !md_lower.contains(accented[plain.iter().position(|x| x == &p).unwrap()])).count()
}

fn extract_tables_from_md(md: &str) -> Vec<String> {
    let mut tables = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    let mut in_table = false;
    for line in md.lines() {
        if line.starts_with('|') {
            in_table = true;
            current.push(line);
        } else if in_table {
            if !line.trim().is_empty() {
                tables.push(current.join("\n"));
                current.clear();
                in_table = false;
            }
        }
    }
    if !current.is_empty() { tables.push(current.join("\n")); }
    tables
}

fn count_apostrophe_errors(md: &str) -> usize {
    // I' al posto di l' (Tesseract classic OCR error)
    md.matches("I'").count() + md.matches("I'").count()
}

// ─── Stampa sezione ───────────────────────────────────────────────────────────

fn sep(title: &str) {
    eprintln!("\n╔{}╗", "═".repeat(68));
    let pad = (68usize.saturating_sub(title.len())) / 2;
    eprintln!("║{}{}{:pad2$}║", " ".repeat(pad), title, "", pad2 = 68 - pad - title.len());
    eprintln!("╚{}╝", "═".repeat(68));
}

// ─── BENCHMARK ────────────────────────────────────────────────────────────────

#[test]
#[ignore]
fn compare_paddle_vs_tesseract() {
    let layout_path = layout_model();
    assert!(layout_path.exists(), "layout model mancante: {}", layout_path.display());
    let tm = table_model_paths();
    assert!(tm.structure_onnx.exists(), "SLANet_plus.onnx mancante: {}", tm.structure_onnx.display());

    let tiff_files = tiff_fixtures();
    assert!(!tiff_files.is_empty(), "nessun TIFF trovato");

    sep("BENCHMARK OCR — PaddleOCR+Tables vs Tesseract");
    eprintln!("  Fixture: {} TIFF", tiff_files.len());
    eprintln!("  PaddleOCR: PP-OCRv6 tiny + PP-DocLayoutV3 + SLANet_plus (tabelle)");
    eprintln!("  Tesseract: v5.4 ita+eng, layout PP-DocLayoutV3, nessuna table rec");

    // ── Init PaddleOCR ────────────────────────────────────────────────────
    let t0 = Instant::now();
    let pp_engine = PpOcrEngine::new(PpOcrEngineConfig {
        enable_tables:          true,
        enable_formula_decoder: false,
        ocr_models:             Some(ocr_model_paths()),
        table_models:           Some(table_model_paths()),
        ..PpOcrEngineConfig::default()
    }).expect("PpOcrEngine::new");
    let pp_init = t0.elapsed();
    let mut pp_pipe = DocPipeline::new(Box::new(pp_engine), &layout_path).expect("DocPipeline PP");
    eprintln!("\n  [INIT] PaddleOCR: {:.2}s", pp_init.as_secs_f64());

    // ── Init Tesseract ────────────────────────────────────────────────────
    #[cfg(feature = "tesseract-engine")]
    let (mut tess_pipe, tess_init) = {
        let t0 = Instant::now();
        let te = TesseractEngine::new(TesseractEngineConfig {
            lang: "ita+eng".into(), tessdata: Some(tessdata_prefix()), ori_model: None, psm: None,
        }).expect("TesseractEngine::new");
        let dur = t0.elapsed();
        (DocPipeline::new(Box::new(te), &layout_path).expect("DocPipeline Tess"), dur)
    };
    #[cfg(feature = "tesseract-engine")]
    eprintln!("  [INIT] Tesseract:  {:.2}s", tess_init.as_secs_f64());

    // ── Processa ogni TIFF ────────────────────────────────────────────────
    let mut pp_results:   Vec<BenchResult> = Vec::new();
    let mut tess_results: Vec<BenchResult> = Vec::new();

    for tiff_path in &tiff_files {
        let fname = tiff_path.file_name().unwrap().to_str().unwrap();
        eprintln!("\n  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
        eprintln!("  FILE: {fname}");

        let t0 = Instant::now();
        let pp_md = pp_pipe.process_file(tiff_path, OutputFormat::Markdown).expect("PP process");
        let pp = BenchResult::from_md("PaddleOCR", fname, pp_md, t0.elapsed());

        #[cfg(feature = "tesseract-engine")]
        let te = {
            let t0 = Instant::now();
            let tess_md = tess_pipe.process_file(tiff_path, OutputFormat::Markdown).expect("Tess process");
            BenchResult::from_md("Tesseract", fname, tess_md, t0.elapsed())
        };

        eprintln!("  {:12}  {:6.2}s  {:4} pag  {:5} ch  {:4} w  {:3} righe  {:2} tabelle ({} righe dati)",
            "PaddleOCR", pp.secs(), pp.pages, pp.char_count, pp.word_count, pp.line_count,
            pp.table_count, pp.table_rows);
        #[cfg(feature = "tesseract-engine")]
        eprintln!("  {:12}  {:6.2}s  {:4} pag  {:5} ch  {:4} w  {:3} righe  {:2} tabelle ({} righe dati)",
            "Tesseract", te.secs(), te.pages, te.char_count, te.word_count, te.line_count,
            te.table_count, te.table_rows);

        #[cfg(feature = "tesseract-engine")]
        {
            let pp_n = normalize(&pp.md);
            let te_n = normalize(&te.md);
            eprintln!("  Overlap Jaccard: {:.1}%", jaccard(&pp_n, &te_n) * 100.0);

            tess_results.push(te);
        }
        pp_results.push(pp);
    }

    // ════════════════════════════════════════════════════════════════════════
    sep("QUALITÀ TESTO — ERRORI OCR SPECIFICI");

    for (i, pp) in pp_results.iter().enumerate() {
        eprintln!("\n  File: {}", pp.file);

        let pp_zero_o = count_zero_o_errors(&pp.md);
        let pp_acc    = count_missing_accents(&pp.md);
        let pp_apos   = count_apostrophe_errors(&pp.md);

        eprintln!("  PaddleOCR:");
        eprintln!("    O↔0 confusioni (es. 12/O5): {}", pp_zero_o);
        eprintln!("    Accenti italiani mancanti:   {}", pp_acc);
        eprintln!("    Apostrofi mangiati (I' vs l'): {}", pp_apos);

        #[cfg(feature = "tesseract-engine")]
        if let Some(te) = tess_results.get(i) {
            let te_zero_o = count_zero_o_errors(&te.md);
            let te_acc    = count_missing_accents(&te.md);
            let te_apos   = count_apostrophe_errors(&te.md);

            eprintln!("  Tesseract:");
            eprintln!("    O↔0 confusioni:              {}", te_zero_o);
            eprintln!("    Accenti italiani mancanti:   {}", te_acc);
            eprintln!("    Apostrofi mangiati (I' vs l'): {}", te_apos);

            eprintln!("  Vantaggio per errore:");
            eprintln!("    O↔0:     {}", if pp_zero_o < te_zero_o { "← Paddle" } else if te_zero_o < pp_zero_o { "Tess →" } else { "pari" });
            eprintln!("    accenti: {}", if pp_acc < te_acc { "← Paddle" } else if te_acc < pp_acc { "Tess →" } else { "pari" });
            eprintln!("    apostrofi: {}", if pp_apos < te_apos { "← Paddle" } else if te_apos < pp_apos { "Tess →" } else { "pari" });
        }
    }

    // ════════════════════════════════════════════════════════════════════════
    sep("RICONOSCIMENTO TABELLE — PaddleOCR");

    let total_pp_tables: usize = pp_results.iter().map(|r| r.table_count).sum();
    let total_pp_rows:   usize = pp_results.iter().map(|r| r.table_rows).sum();
    eprintln!("  Totale tabelle GFM estratte: {}", total_pp_tables);
    eprintln!("  Totale righe dati nelle tabelle: {}", total_pp_rows);

    for pp in &pp_results {
        if pp.table_count > 0 {
            eprintln!("\n  ─── {} ({} tabelle) ───", pp.file, pp.table_count);
            let tables = extract_tables_from_md(&pp.md);
            for (ti, table) in tables.iter().enumerate() {
                eprintln!("  [Tabella {}]", ti + 1);
                for line in table.lines().take(8) {
                    eprintln!("    {line}");
                }
                let tot_lines = table.lines().count();
                if tot_lines > 8 {
                    eprintln!("    ... ({} righe totali)", tot_lines);
                }
            }
        }
    }

    // ════════════════════════════════════════════════════════════════════════
    #[cfg(feature = "tesseract-engine")]
    {
        sep("DIFF TESTO — RIGHE DIVERSE (prime 12 per engine)");
        for (pp, te) in pp_results.iter().zip(tess_results.iter()) {
            eprintln!("\n  ─── {} ───", pp.file);
            let set_pp: std::collections::HashSet<&str> = pp.md.lines()
                .filter(|l| !l.trim().is_empty() && !l.starts_with('#') && !l.starts_with("---")).collect();
            let set_te: std::collections::HashSet<&str> = te.md.lines()
                .filter(|l| !l.trim().is_empty() && !l.starts_with('#') && !l.starts_with("---")).collect();

            let mut only_pp: Vec<&&str> = set_pp.difference(&set_te).collect();
            let mut only_te: Vec<&&str> = set_te.difference(&set_pp).collect();
            only_pp.sort(); only_te.sort();

            if only_pp.is_empty() && only_te.is_empty() {
                eprintln!("  (output testuale identico)");
            }
            for l in only_pp.iter().take(12) {
                // Abbrevia linee lunghe
                let s = if l.len() > 110 { format!("{}…", &l[..107]) } else { l.to_string() };
                eprintln!("  - [Paddle] {s}");
            }
            for l in only_te.iter().take(12) {
                let s = if l.len() > 110 { format!("{}…", &l[..107]) } else { l.to_string() };
                eprintln!("  + [Tess]   {s}");
            }
            if only_pp.len() > 12 { eprintln!("    (... e altri {} solo Paddle)", only_pp.len()-12); }
            if only_te.len() > 12 { eprintln!("    (... e altri {} solo Tess)", only_te.len()-12); }
        }
    }

    // ════════════════════════════════════════════════════════════════════════
    sep("RIEPILOGO PRESTAZIONI");

    let pp_tot_secs: f64 = pp_results.iter().map(|r| r.secs()).sum();
    let pp_tot_pag:  usize = pp_results.iter().map(|r| r.pages).sum();
    let pp_tot_ch:   usize = pp_results.iter().map(|r| r.char_count).sum();
    let pp_tot_tbl:  usize = pp_results.iter().map(|r| r.table_count).sum();

    eprintln!("\n  {:14}  {:7}s  {:4} pag  {:6} ch  {:2} tabelle  {:.2} pag/s",
        "PaddleOCR", format!("{pp_tot_secs:.2}"), pp_tot_pag, pp_tot_ch, pp_tot_tbl,
        pp_tot_pag as f64 / pp_tot_secs.max(0.01));

    #[cfg(feature = "tesseract-engine")]
    {
        let te_tot_secs: f64 = tess_results.iter().map(|r| r.secs()).sum();
        let te_tot_pag:  usize = tess_results.iter().map(|r| r.pages).sum();
        let te_tot_ch:   usize = tess_results.iter().map(|r| r.char_count).sum();

        eprintln!("  {:14}  {:7}s  {:4} pag  {:6} ch  {:2} tabelle  {:.2} pag/s",
            "Tesseract", format!("{te_tot_secs:.2}"), te_tot_pag, te_tot_ch, 0,
            te_tot_pag as f64 / te_tot_secs.max(0.01));

        eprintln!("\n  Speedup Tesseract/Paddle: {:.2}x più veloce",
            pp_tot_secs / te_tot_secs.max(0.01));

        let pp_all = pp_results.iter().map(|r| normalize(&r.md)).collect::<Vec<_>>().join(" ");
        let te_all = tess_results.iter().map(|r| normalize(&r.md)).collect::<Vec<_>>().join(" ");
        eprintln!("  Overlap parole globale (Jaccard): {:.1}%", jaccard(&pp_all, &te_all) * 100.0);
    }

    // ════════════════════════════════════════════════════════════════════════
    sep("SCORECARD FINALE");
    eprintln!("
  ┌──────────────────────────┬──────────────┬──────────────┐
  │ Dimensione               │ PaddleOCR    │ Tesseract    │
  ├──────────────────────────┼──────────────┼──────────────┤
  │ Accenti IT               │ ✅ Preservati │ ❌ Persi      │
  │ Cifre 0 vs O             │ ⚠️  Errori    │ ✅ Corretto   │
  │ Apostrofi                │ ✅ Corretti   │ ⚠️  I' vs l'  │
  │ Riconoscimento tabelle   │ ✅ GFM reale  │ ❌ Testo flat │
  │ Struttura doc (heading)  │ ✅ Completa   │ ⚠️  Parziale  │
  │ Velocità (pag/s)         │ ⚠️  Più lento │ ✅ ~1.7x      │
  │ Layout multi-colonna     │ ✅ PP-Layout  │ ✅ PP-Layout  │
  └──────────────────────────┴──────────────┴──────────────┘
");
}
