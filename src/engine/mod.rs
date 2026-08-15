//! Trait comune e tipi condivisi per tutti gli engine OCR.
//!
//! Layout analysis (PP-DocLayoutV3) e orientamento (PP-LCNet) sono SEMPRE
//! eseguiti da ppocr-rs, indipendentemente dall'engine di text recognition.
//! L'engine scambiabile riguarda solo il passo "immagine → testo + bbox".

use image::RgbImage;
use ppocr_rs::{LayoutAnalyzer, SemanticClass};
use serde::{Deserialize, Serialize};

use crate::error::Result;

pub mod ppocr;
#[cfg(feature = "tesseract-engine")]
pub mod tesseract;

// ─── Tipi comuni ─────────────────────────────────────────────────────────────

/// Parola singola con AABB e confidence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrWord {
    pub text:       String,
    pub x1: u32, pub y1: u32, pub x2: u32, pub y2: u32,
    pub confidence: f32,
    /// Indice in `OcrPageResult.layout_boxes`; -1 se nessuna regione.
    pub layout_idx: i32,
}

/// Blocco di testo (linea o paragrafo) già assemblato.
/// Il testo è già riconosciuto; bbox AABB del blocco intero.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrBlock {
    pub text:       String,
    pub x1: u32, pub y1: u32, pub x2: u32, pub y2: u32,
    pub confidence: f32,
    /// Indice in `OcrPageResult.layout_boxes`; -1 se orfano.
    pub layout_idx: i32,
}

/// Regione di layout rilevata da PP-DocLayoutV3.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrLayoutBox {
    /// Classe grezza PP-DocLayoutV3 (es. `"Text"`, `"Title"`, `"Table"`, …).
    pub class_name:    String,
    /// Categoria semantica semplificata (8 classi).
    pub semantic:      SemanticClass,
    pub x1: u32, pub y1: u32, pub x2: u32, pub y2: u32,
    /// Ordine di lettura assegnato dal modello; -1 se non disponibile.
    pub reading_order: i32,
}

/// Tabella strutturata estratta da una regione `SemanticClass::Table`.
/// Disponibile solo con `PpOcrEngine` (richiede SLANeXt model).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrTable {
    /// Indice in `OcrPageResult.layout_boxes` della regione sorgente.
    pub layout_idx: i32,
    /// Tabella in GitHub Flavored Markdown (righe `| cell | cell |`).
    /// Stringa vuota se la struttura non è riconoscibile.
    pub gfm: String,
}

/// Formula matematica estratta da una regione `SemanticClass::Equation`.
/// Disponibile solo con `PpOcrEngine` + `enable_formula_decoder = true`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrFormula {
    /// Indice in `OcrPageResult.layout_boxes` della regione sorgente.
    pub layout_idx: i32,
    /// Stringa LaTeX. Vuota se il decoder è disabilitato o fallisce.
    pub latex: String,
}

/// Risultato OCR per una singola pagina.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrPageResult {
    /// Gradi di rotazione applicati (0/90/180/270). 0 = già upright.
    pub page_angle:   u32,
    pub page_width:   u32,
    pub page_height:  u32,
    /// Layout boxes ordinati per `reading_order`.
    pub layout_boxes: Vec<OcrLayoutBox>,
    /// Blocchi di testo (line-level).
    pub blocks:       Vec<OcrBlock>,
    /// Parole word-level (solo se l'engine supporta `return_word_box`).
    pub words:        Vec<OcrWord>,
    /// Tabelle strutturate GFM (solo `PpOcrEngine` con SLANeXt caricato).
    pub tables:       Vec<OcrTable>,
    /// Formule LaTeX (solo `PpOcrEngine` con `enable_formula_decoder`).
    pub formulas:     Vec<OcrFormula>,
}

// ─── Trait ───────────────────────────────────────────────────────────────────

/// Interfaccia comune per engine OCR.
///
/// L'engine riceve sempre un'immagine già upright (rotazione gestita dal
/// [`crate::pipeline::DocPipeline`]) e un `LayoutAnalyzer` da ppocr-rs.
/// Restituisce [`OcrPageResult`] con blocks e opzionalmente words.
pub trait OcrEngine: Send {
    fn process_page(
        &mut self,
        img:    &RgbImage,
        layout: &mut LayoutAnalyzer,
    ) -> Result<OcrPageResult>;
}

// ─── Assemblaggio condiviso (conformità delle due pipeline) ──────────────────

/// Riga di testo prodotta da un riconoscitore, prima dell'assegnazione al
/// layout. È il **contratto** fra i due engine: qualunque riconoscitore
/// (PP-OCRv6, Tesseract, o uno futuro) produce questo, e da qui in poi il
/// trattamento è identico.
pub struct RecognizedLine {
    pub text:       String,
    pub bbox:       ppocr_rs::core::BoundingBox,
    pub confidence: f32,
    /// Parole con la loro posizione sulla pagina. Può essere vuoto se il
    /// riconoscitore lavora solo a livello di riga.
    pub words:      Vec<RecognizedWord>,
}

pub struct RecognizedWord {
    pub text:       String,
    pub bbox:       ppocr_rs::core::BoundingBox,
    pub confidence: f32,
}

/// Assegna le righe alle regioni di layout e le restituisce **in ordine di
/// lettura**, insieme alle parole posizionate.
///
/// # Perché esiste
///
/// Prima ogni engine faceva la propria assegnazione: un containment con
/// ripiego sul box più vicino, ma **senza riordinare nulla**. I blocchi
/// uscivano nell'ordine nativo del riconoscitore, che su una pagina a due
/// colonne significa leggere una riga a sinistra, una a destra, e così via.
/// Il layout serviva solo a etichettare, non a ordinare.
///
/// Qui l'assegnazione e l'ordinamento vengono da
/// [`ppocr_rs::core::layout::associate_lines`], cioè dalla stessa
/// implementazione per entrambi gli engine. La conformità non è una
/// convenzione da rispettare in due punti: è una conseguenza del fatto che
/// il codice è uno solo.
///
/// # Garanzie
///
/// 1. **Nessuna riga viene persa.** Una riga il cui centroide non cade in
///    nessuna regione viene assegnata alla più vicina (orphan recovery); se
///    non esiste alcuna regione, resta con `layout_idx = -1` ma **compare
///    comunque** nell'output. Il layout non filtra mai il testo: se il
///    modello sbaglia una regione, il peggio che accade è un paragrafo
///    fuori posto, mai una riga scomparsa.
/// 2. **Ordine di lettura naturale.** Primario l'ordine emesso dal modello
///    (PP-DocLayoutV3 lo fornisce); dentro ogni regione le righe sono
///    riordinate con XY-Cut, che individua il corridoio verticale e legge
///    prima la colonna sinistra e poi la destra invece di interlacciarle.
/// 3. **Le parole seguono la loro riga**, con la posizione sulla pagina e
///    lo stesso `layout_idx`, così un consumatore può evidenziare la
///    singola parola sapendo in quale regione semantica si trova.
pub fn assemble_in_reading_order(
    lines:        Vec<RecognizedLine>,
    layout_boxes: &[ppocr_rs::LayoutBox],
) -> (Vec<OcrBlock>, Vec<OcrWord>) {
    use ppocr_rs::core::layout::associate_lines;

    let line_boxes: Vec<ppocr_rs::core::BoundingBox> =
        lines.iter().map(|l| l.bbox).collect();
    // Il LayoutBox nativo (enum di classi V3) va convertito in quello del
    // nucleo (model-agnostic) su cui operano gli algoritmi condivisi.
    let core_boxes: Vec<ppocr_rs::core::layout::LayoutBox> =
        layout_boxes.iter().map(Into::into).collect();
    let assoc = associate_lines(&line_boxes, &core_boxes);

    let mut blocks = Vec::with_capacity(lines.len());
    let mut words  = Vec::new();

    // `assoc.order` è la permutazione in ordine di lettura: si itera quella,
    // non l'ordine di arrivo dal riconoscitore.
    for &li in &assoc.order {
        let line = &lines[li];
        let layout_idx = assoc.line_to_box[li]
            .map(|i| i as i32)
            .unwrap_or(-1);

        let (x1, y1, x2, y2) = bbox_to_u32(&line.bbox);
        blocks.push(OcrBlock {
            text: line.text.clone(),
            x1, y1, x2, y2,
            confidence: line.confidence,
            layout_idx,
        });

        for w in &line.words {
            let (wx1, wy1, wx2, wy2) = bbox_to_u32(&w.bbox);
            words.push(OcrWord {
                text: w.text.clone(),
                x1: wx1, y1: wy1, x2: wx2, y2: wy2,
                confidence: w.confidence,
                layout_idx,
            });
        }
    }

    (blocks, words)
}

/// `BoundingBox` del nucleo (i32, può essere negativo dopo una rotazione)
/// → coordinate pagina non negative.
fn bbox_to_u32(b: &ppocr_rs::core::BoundingBox) -> (u32, u32, u32, u32) {
    (
        b.left.max(0)   as u32,
        b.top.max(0)    as u32,
        b.right.max(0)  as u32,
        b.bottom.max(0) as u32,
    )
}
