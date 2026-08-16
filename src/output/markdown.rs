//! Generatore Markdown da `OcrPageResult`.
//!
//! Strategia:
//! - Per ogni `layout_box` in `reading_order`, raccoglie i `blocks` associati
//!   (`layout_idx` corrispondente) e li concatena.
//! - La formattazione dipende da `SemanticClass`:
//!   - `Title`    → `# testo`
//!   - `Text`     → paragrafo
//!   - `List`     → paragrafo (le righe sono già in `text`)
//!   - `Table`    → GFM table da `result.tables` se disponibile, altrimenti testo OCR
//!   - `Equation` → `$$latex$$` da `result.formulas` se disponibile, altrimenti testo OCR
//!   - `Figure`   → `![figure]()`
//!   - `Header`/`Footer` → citazione `> ` (MAI scartati: è lì che vivono
//!     i dati identificativi — vedi il commento nel match)
//! - I blocchi "orfani" (layout_idx == -1) sono emessi per ultimi come testo
//!   semplice, ordinati per Y.

use ppocr_rs::SemanticClass;

use crate::engine::{OcrBlock, OcrFormula, OcrPageResult, OcrTable};

/// Converte una singola pagina OCR in stringa Markdown.
pub fn page_to_markdown(result: &OcrPageResult) -> String {
    let mut out = String::new();

    // I blocchi arrivano GIÀ in ordine di lettura da
    // `assemble_in_reading_order`: reading order delle regioni, e dentro
    // ciascuna l'XY-Cut che separa le colonne.
    //
    // Prima qui venivano riordinati per (y, x) dentro ogni regione, e le
    // regioni ripercorse per reading_order. Era una seconda copia della
    // stessa logica, con l'aggravante di essere quella sbagliata: su una
    // regione che copre due colonne l'ordinamento per y le interlaccia
    // riga per riga, disfacendo esattamente il lavoro fatto a monte.
    //
    // Ora l'ordine ricevuto si rispetta e basta: si scorrono i blocchi in
    // sequenza e si raggruppano quelli **consecutivi** che appartengono
    // alla stessa regione, per poterli formattare secondo la sua classe
    // semantica. Un solo punto decide l'ordine, ed è quello condiviso fra
    // i due canali.
    if result.blocks.is_empty() {
        return out;
    }

    let mut i = 0usize;
    while i < result.blocks.len() {
        let idx = result.blocks[i].layout_idx;

        // Estende la corsa finché la regione non cambia.
        let mut j = i;
        while j < result.blocks.len() && result.blocks[j].layout_idx == idx {
            j += 1;
        }
        let gruppo: Vec<&OcrBlock> = result.blocks[i..j].iter().collect();
        let text = concat_blocks(&gruppo);
        i = j;

        if text.trim().is_empty() {
            continue;
        }

        // Orfano, oppure indice fuori range (difensivo: un indice non
        // valido non deve far sparire il testo, che è il vincolo
        // principale della pipeline).
        let Some(lb) = usize::try_from(idx).ok().and_then(|u| result.layout_boxes.get(u)) else {
            push_text(&mut out, text.trim());
            continue;
        };

        match lb.semantic {
            SemanticClass::Title => {
                out.push_str("# ");
                out.push_str(text.trim());
                out.push_str("\n\n");
            }
            SemanticClass::Text | SemanticClass::List => {
                push_text(&mut out, text.trim());
            }
            SemanticClass::Table => {
                push_table(&mut out, idx as usize, &result.tables, text.trim());
            }
            SemanticClass::Equation => {
                push_formula(&mut out, idx as usize, &result.formulas, text.trim());
            }
            SemanticClass::Figure => {
                out.push_str("![figure]()\n\n");
            }
            SemanticClass::Header | SemanticClass::Footer => {
                // Si emettono come citazione, NON si scartano. Lo scarto
                // sembrava ragionevole — sono ripetizioni per pagina — ma
                // misurato su una cartella clinica il richiamo crollava
                // all'80%: nell'intestazione c'erano il nome dell'ospedale,
                // l'indirizzo, il telefono e l'IDENTIFICATIVO della
                // cartella. Per un flusso di pseudonimizzazione le regioni
                // header/footer sono proprio dove vivono i dati
                // identificativi: buttarle significa che nessuno le
                // analizzerà mai. Il prefisso `>` conserva la distinzione
                // visiva senza perdere una parola.
                out.push_str("> ");
                out.push_str(text.trim());
                out.push_str("\n\n");
            }
        }
    }

    out
}

/// Converte più pagine in Markdown, separandole con `---`.
pub fn to_markdown(pages: &[OcrPageResult]) -> String {
    pages.iter()
        .enumerate()
        .map(|(i, p)| {
            let header = if pages.len() > 1 {
                format!("## Page {}\n\n", i + 1)
            } else {
                String::new()
            };
            header + &page_to_markdown(p)
        })
        .collect::<Vec<_>>()
        .join("\n---\n\n")
}

// ─── Helper ──────────────────────────────────────────────────────────────────

fn concat_blocks(blocks: &[&OcrBlock]) -> String {
    // Le righe di una regione si uniscono con NEWLINE, non con spazio.
    //
    // Non e' una scelta estetica: unendo con lo spazio, l'etichetta del
    // modulo sulla riga successiva si incolla al valore della precedente
    // ("Dr.ssa Laura Conti" + "Data Ricovero:" -> una riga sola) e le
    // regole NER a valle, che si fermano correttamente a fine riga,
    // catturavano "Laura Conti Data Ricovero" come persona. Il newline
    // conserva il confine di riga che l'OCR aveva trovato; in Markdown e'
    // un soft-break, quindi il paragrafo resta un paragrafo.
    blocks.iter().map(|b| b.text.as_str()).collect::<Vec<_>>().join("\n")
}

fn push_text(out: &mut String, text: &str) {
    if !text.is_empty() {
        out.push_str(text);
        out.push_str("\n\n");
    }
}

/// Emette la tabella GFM da `tables` (se trovata e non vuota) oppure il testo OCR raw.
fn push_table(out: &mut String, layout_idx: usize, tables: &[OcrTable], fallback: &str) {
    if let Some(t) = tables.iter().find(|t| t.layout_idx == layout_idx as i32) {
        if !t.gfm.is_empty() {
            out.push_str(&t.gfm);
            out.push('\n');
            return;
        }
    }
    // Fallback: testo OCR grezzo (nessun modello tabella disponibile)
    push_text(out, fallback);
}

/// Emette la formula LaTeX da `formulas` (se trovata e non vuota) oppure il testo OCR raw.
fn push_formula(out: &mut String, layout_idx: usize, formulas: &[OcrFormula], fallback: &str) {
    if let Some(f) = formulas.iter().find(|f| f.layout_idx == layout_idx as i32) {
        if !f.latex.is_empty() {
            out.push_str("$$\n");
            out.push_str(f.latex.trim());
            out.push_str("\n$$\n\n");
            return;
        }
    }
    // Fallback: testo OCR grezzo
    push_text(out, fallback);
}
