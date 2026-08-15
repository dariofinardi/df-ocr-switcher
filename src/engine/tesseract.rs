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

        // ── Step 3: Tesseract DENTRO ogni gabbia del layout ───────────────
        //
        // Non sulla pagina intera. È la differenza fra "usare il layout per
        // etichettare" e "usare il layout per leggere".
        //
        // Con `psm 3` Tesseract fa la propria analisi di pagina, e su un
        // documento a due colonne costruisce righe che **attraversano la
        // gronda**: una singola riga contiene la fine di una frase della
        // colonna sinistra e l'inizio di una della destra. Misurato su un
        // articolo arXiv a due colonne, l'output era del tipo
        // «…capabilities of real-time  web search and…  white-on-white
        // text) while remaining fully visible», con i due flussi fusi.
        // Nessun raggruppamento a valle può separarli: le righe sono già
        // sbagliate quando arrivano.
        //
        // Ritagliando la regione, Tesseract vede una colonna sola e non ha
        // modo di sbagliare. Le coordinate tornano poi nello spazio pagina
        // sommando l'origine del ritaglio.
        //
        // Il passaggio finale sull'intera pagina resta necessario per il
        // testo che NON ricade in nessuna regione: il layout può
        // sbagliare, e il vincolo che nessuna riga vada persa viene prima
        // della pulizia dell'output.
        let mut lines: Vec<RecognizedLine> = Vec::new();

        // Margine attorno al ritaglio. Il box del layout è a filo del
        // testo: ritagliando esatto, ascendenti e discendenti dei glifi di
        // bordo finiscono tagliati e Tesseract li legge male o li scarta.
        // Otto pixel bastano a includere il glifo intero senza catturare
        // testo della regione accanto (stessa costante del riferimento
        // browser, BAND_MARGIN = 8).
        const MARGINE: u32 = 8;

        for lb in &layout_boxes_raw {
            let bx = lb.xmin().saturating_sub(MARGINE);
            let by = lb.ymin().saturating_sub(MARGINE);
            let (bw, bh) = (
                (lb.xmax() + MARGINE).saturating_sub(bx),
                (lb.ymax() + MARGINE).saturating_sub(by),
            );
            // Regioni degeneri o fuori pagina: saltate qui, il passaggio a
            // pagina intera le recupera comunque se contengono testo.
            if bw < 8 || bh < 8 || bx >= w || by >= h { continue; }
            let bw = bw.min(w - bx);
            let bh = bh.min(h - by);

            // psm 6: il ritaglio E' gia' un blocco uniforme, l'analisi di
            // pagina qui non serve e puo' solo spezzarlo.
            let _ = self.engine.set_psm(6);
            let crop = image::imageops::crop_imm(&upright, bx, by, bw, bh).to_image();
            let out = match self.engine.recognize(
                crop.as_raw(), bw as i32, bh as i32, 3, (bw * 3) as i32,
            ) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("[df-ocr-switcher/tesseract] regione ({bx},{by}) saltata: {e}");
                    continue;
                }
            };
            let Some(h_reg) = out.hierarchy else { continue };
            for line in h_reg.iter_lines() {
                if line.text.trim().is_empty() { continue; }
                lines.push(RecognizedLine {
                    text:       line.text.clone(),
                    bbox:       trasla(&line.bbox, bx as i32, by as i32),
                    confidence: line.confidence,
                    words: line.words.iter().map(|wd| RecognizedWord {
                        text:       wd.text.clone(),
                        bbox:       trasla(&wd.bbox, bx as i32, by as i32),
                        confidence: wd.confidence,
                    }).collect(),
                });
            }
        }

        let lette: std::collections::HashSet<String> = lines.iter()
            .flat_map(|l| l.text.split_whitespace())
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase())
            .filter(|w| w.chars().count() >= 3)
            .collect();

        // Recupero del testo fuori dalle regioni: qui la pagina e' intera
        // e serve davvero l'analisi di layout di Tesseract, quindi psm 3.
        let _ = self.engine.set_psm(3);
        let out = self.engine.recognize(
            upright.as_raw(),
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
        // Della passata a pagina intera si tengono SOLO le righe il cui
        // centro non cade in nessuna regione: quelle dentro le regioni
        // sono già state lette meglio, una colonna per volta, e
        // riprenderle qui significherebbe duplicare il testo.
        let hierarchy = out.hierarchy.unwrap_or_default();
        for line in hierarchy.iter_lines() {
            if line.text.trim().is_empty() { continue; }
            // Si scarta una riga solo se il suo CONTENUTO è già stato
            // letto dalle regioni. Il criterio è sulle parole, non sulla
            // geometria, e la differenza è sostanziale:
            //
            // - un criterio geometrico ("la riga è coperta dalle regioni")
            //   butterebbe via anche il testo di una zona che il layout ha
            //   sì incluso in un riquadro, ma da cui il ritaglio non ha
            //   estratto nulla. Il testo esisteva e sparirebbe;
            // - un criterio sul contenuto scarta la riga fusa fra due
            //   colonne, perché tutte le sue parole si ritrovano nelle
            //   righe già lette una colonna per volta, e tiene invece la
            //   riga di una zona che il layout non ha riconosciuto, perché
            //   le sue parole non le ha ancora nessuno.
            //
            // Il layout può sbagliare o non riconoscere una zona: quando
            // succede, il testo letto da Tesseract deve restare.
            if parole_gia_lette(&line.text, &lette) { continue; }
            lines.push(RecognizedLine {
                text:       line.text.clone(),
                bbox:       to_core_bbox(&line.bbox),
                confidence: line.confidence,
                words: line.words.iter().map(|w| RecognizedWord {
                    text:       w.text.clone(),
                    bbox:       to_core_bbox(&w.bbox),
                    confidence: w.confidence,
                }).collect(),
            });
        }

        // Le regioni di layout possono sovrapporsi — è legittimo, un
        // riquadro "testo" può stare dentro uno "sezione" — e leggendole
        // una per una la parte in comune finirebbe due volte nel
        // documento. Si tolgono i doppioni: stesso testo e rettangoli che
        // si sovrappongono in modo sostanziale sono la stessa riga letta
        // due volte, non due righe che dicono la stessa cosa.
        dedup_righe_sovrapposte(&mut lines);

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

/// Sposta un BoundingBox dallo spazio del ritaglio a quello della pagina.
fn trasla(b: &BoundingBox, dx: i32, dy: i32) -> ppocr_rs::core::BoundingBox {
    ppocr_rs::core::BoundingBox::from_lrtb(
        b.left + dx, b.top + dy, b.right + dx, b.bottom + dy)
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

/// Rimuove le righe lette più volte perché ricadono in regioni di layout
/// sovrapposte.
///
/// Il criterio è duplice e serve entrambe le parti: **stesso testo** e
/// **rettangoli sovrapposti**. Il solo testo non basta — un documento può
/// legittimamente ripetere una riga («Pagina 1 di 2», una voce in due
/// colonne di una tabella) e cancellarla sarebbe perdere contenuto. La
/// sola sovrapposizione nemmeno: due righe vicine di testo diverso non
/// sono un doppione. Insieme, identificano la stessa riga vista due volte.
///
/// Fra due doppioni si tiene quello con confidenza maggiore: è la lettura
/// fatta nel ritaglio che conteneva la riga per intero.
fn dedup_righe_sovrapposte(lines: &mut Vec<RecognizedLine>) {
    fn normalizza(s: &str) -> String {
        s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
    }
    fn sovrapposte(a: &ppocr_rs::core::BoundingBox, b: &ppocr_rs::core::BoundingBox) -> bool {
        let x = (a.right.min(b.right) - a.left.max(b.left)).max(0) as i64;
        let y = (a.bottom.min(b.bottom) - a.top.max(b.top)).max(0) as i64;
        let inter = x * y;
        if inter == 0 { return false; }
        let area_a = ((a.right - a.left).max(0) as i64) * ((a.bottom - a.top).max(0) as i64);
        let area_b = ((b.right - b.left).max(0) as i64) * ((b.bottom - b.top).max(0) as i64);
        let minore = area_a.min(area_b).max(1);
        // Metà del rettangolo più piccolo: tollera le differenze di
        // ritaglio fra una regione e l'altra senza confondere righe
        // semplicemente adiacenti.
        inter * 2 >= minore
    }

    let mut tenute: Vec<RecognizedLine> = Vec::with_capacity(lines.len());
    for riga in lines.drain(..) {
        let chiave = normalizza(&riga.text);
        if chiave.is_empty() { continue; }
        let mut doppione = None;
        for (i, t) in tenute.iter().enumerate() {
            if normalizza(&t.text) == chiave && sovrapposte(&t.bbox, &riga.bbox) {
                doppione = Some(i);
                break;
            }
        }
        match doppione {
            Some(i) if riga.confidence > tenute[i].confidence => { tenute[i] = riga; }
            Some(_) => {}
            None    => tenute.push(riga),
        }
    }
    *lines = tenute;
}

/// Vero se il contenuto della riga è già stato letto dalle regioni.
///
/// Confronta le parole, non i rettangoli, ed è una scelta che decide se
/// del testo sopravvive o sparisce:
///
/// - la riga che Tesseract ha costruito **fondendo due colonne** ha tutte
///   le sue parole già presenti fra quelle lette una colonna per volta →
///   è ridondante e va scartata, altrimenti il testo fuso rientra dalla
///   finestra;
/// - la riga di una zona che il **layout non ha riconosciuto** contiene
///   parole che nessuno ha ancora letto → va tenuta, anche se
///   geometricamente ricade dentro o vicino a un riquadro.
///
/// La soglia non è al 100%: l'OCR sullo stesso testo, letto una volta a
/// pagina intera e una volta nel ritaglio, produce quasi sempre qualche
/// parola diversa. Chiedere l'identità perfetta lascerebbe passare i
/// doppioni; chiedere troppo poco cancellerebbe righe nuove che citano
/// parole già viste. Quattro parole su cinque è la soglia scelta.
///
/// Le parole sotto i tre caratteri sono ignorate: articoli e preposizioni
/// compaiono ovunque e renderebbero "già letta" qualunque riga.
fn parole_gia_lette(testo: &str, lette: &std::collections::HashSet<String>) -> bool {
    let parole: Vec<String> = testo.split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase())
        .filter(|w| w.chars().count() >= 3)
        .collect();
    if parole.is_empty() {
        // Solo simboli o parole cortissime: non c'è contenuto da salvare e
        // nemmeno da valutare. Si tiene, costa nulla.
        return false;
    }
    let note = parole.iter().filter(|w| lette.contains(*w)).count();
    note * 5 >= parole.len() * 4
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn insieme(parole: &[&str]) -> HashSet<String> {
        parole.iter().map(|w| w.to_lowercase()).collect()
    }

    /// Il caso che il ritaglio per regione serve a risolvere: la riga fusa
    /// fra due colonne va scartata, perché le sue parole sono già state
    /// lette correttamente una colonna per volta.
    #[test]
    fn la_riga_fusa_fra_due_colonne_e_ridondante() {
        let lette = insieme(&[
            "capabilities", "real-time", "web", "search", "integrated", "protocols",
            "white-on-white", "text", "while", "remaining", "fully", "visible",
        ]);
        let fusa = "capabilities of real-time web search and integrated with protocols \
                    white-on-white text) while remaining fully visible";
        assert!(parole_gia_lette(fusa, &lette),
            "la riga fusa contiene solo parole già lette: va scartata");
    }

    /// **Il vincolo che protegge il testo.** Se il layout non riconosce una
    /// zona, quello che Tesseract ci legge non deve andare perso — anche
    /// se la riga sta geometricamente vicino, o dentro, un riquadro.
    #[test]
    fn il_testo_di_una_zona_non_riconosciuta_non_si_butta() {
        let lette = insieme(&["capabilities", "real-time", "web", "search"]);
        let nuova = "Il paziente Mario Rossi presenta una diagnosi di fibrillazione atriale";
        assert!(!parole_gia_lette(nuova, &lette),
            "parole mai lette prima: la riga va tenuta");
    }

    /// Una riga in parte nota e in parte nuova va tenuta: contiene
    /// informazione che altrimenti sparirebbe.
    #[test]
    fn una_riga_solo_parzialmente_nota_si_tiene() {
        let lette = insieme(&["capabilities", "real-time", "web", "search"]);
        let mista = "capabilities real-time web search codice fiscale RSSMRA80A01H501U residenza Milano";
        assert!(!parole_gia_lette(mista, &lette),
            "meno di quattro parole su cinque erano note: si tiene");
    }

    /// L'OCR ripetuto sullo stesso testo produce qualche parola diversa:
    /// pretendere l'identità perfetta lascerebbe passare i doppioni.
    #[test]
    fn tollera_le_differenze_di_riconoscimento() {
        // L'insieme contiene ciò che la lettura per regione ha prodotto
        // sullo STESSO testo: quindi anche le parole comuni.
        let lette = insieme(&[
            "the", "instructions", "these", "adversarial", "prompts", "can",
            "even", "made", "invisible", "innocuous", "human", "observers",
        ]);
        // Una parola letta male su dodici: resta un doppione.
        let quasi = "the instructions These adversarial prompts can even be made \
                     invisible or innocuous to human 0bservers";
        assert!(parole_gia_lette(quasi, &lette),
            "un errore di lettura non deve trasformare un doppione in testo nuovo");
    }

    /// Righe fatte solo di simboli o parole cortissime non hanno contenuto
    /// da valutare: si tengono, costano nulla e non sporcano.
    #[test]
    fn le_righe_senza_parole_significative_si_tengono() {
        let lette = insieme(&["capabilities", "real-time"]);
        assert!(!parole_gia_lette("— | > .", &lette));
        assert!(!parole_gia_lette("", &lette));
    }
}
