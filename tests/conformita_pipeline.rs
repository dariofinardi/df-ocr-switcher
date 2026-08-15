//! Conformità delle due pipeline (PP-OCRv6 e Tesseract).
//!
//! I requisiti che questi test fissano:
//!
//! - **tutto il testo della pagina viene sempre letto**: nessuna riga può
//!   sparire, nemmeno quando il layout non la copre o non esiste affatto;
//! - **ordine di lettura naturale**: le righe escono nell'ordine in cui un
//!   umano leggerebbe la pagina, non in quello in cui il riconoscitore le
//!   ha incontrate;
//! - **le parole restano posizionate** e portano la regione semantica di
//!   appartenenza.
//!
//! Sono test sull'assemblaggio condiviso, non sui modelli: girano senza
//! ONNX Runtime e senza pesi, quindi valgono per entrambi i canali per
//! costruzione — è lo stesso codice che entrambi attraversano.

use df_ocr_switcher::{assemble_in_reading_order, RecognizedLine, RecognizedWord};
use ppocr_rs::core::BoundingBox;
use ppocr_rs::{LayoutBox, LayoutClass};

/// Riga di comodo: testo + rettangolo, con una parola sola che la ricalca.
fn riga(text: &str, l: i32, t: i32, r: i32, b: i32) -> RecognizedLine {
    RecognizedLine {
        text: text.to_string(),
        bbox: BoundingBox::from_lrtb(l, t, r, b),
        confidence: 90.0,
        words: vec![RecognizedWord {
            text: text.to_string(),
            bbox: BoundingBox::from_lrtb(l, t, r, b),
            confidence: 90.0,
        }],
    }
}

fn box_layout(l: u32, t: u32, r: u32, b: u32, reading_order: i32) -> LayoutBox {
    LayoutBox {
        x: l, y: t, w: r - l, h: b - t,
        class: LayoutClass::Text,
        score: 0.9,
        reading_order,
    }
}

fn testi(blocks: &[df_ocr_switcher::OcrBlock]) -> Vec<&str> {
    blocks.iter().map(|b| b.text.as_str()).collect()
}

/// Il vincolo più importante: **nessuna riga viene persa**, qualunque cosa
/// faccia il modello di layout. Se una riga sparisse, il testo non
/// verrebbe analizzato — e su un documento da pseudonimizzare significa
/// dati sensibili che nessuno vede.
#[test]
fn nessuna_riga_viene_mai_persa() {
    let casi: Vec<(&str, Vec<LayoutBox>)> = vec![
        ("nessuna regione rilevata",      vec![]),
        ("una regione che copre tutto",   vec![box_layout(0, 0, 1000, 1000, 0)]),
        ("regioni che non coprono nulla", vec![box_layout(900, 900, 1000, 1000, 0)]),
        ("due regioni disgiunte",         vec![box_layout(0, 0, 500, 500, 0),
                                               box_layout(500, 500, 1000, 1000, 1)]),
    ];

    for (descrizione, boxes) in casi {
        let lines = vec![
            riga("alfa",  10,  10, 200,  40),
            riga("beta",  10,  50, 200,  80),
            riga("gamma", 10, 600, 200, 630),
        ];
        let attese = lines.len();
        let (blocks, words) = assemble_in_reading_order(lines, &boxes);

        assert_eq!(blocks.len(), attese,
            "caso «{descrizione}»: attese {attese} righe, ottenute {}", blocks.len());
        assert_eq!(words.len(), attese,
            "caso «{descrizione}»: ogni riga porta la sua parola");

        let mut t = testi(&blocks);
        t.sort_unstable();
        assert_eq!(t, vec!["alfa", "beta", "gamma"],
            "caso «{descrizione}»: il contenuto non deve cambiare, solo l'ordine");
    }
}

/// Righe fuori da ogni regione: vanno lette lo stesso e collocate nella
/// sequenza migliore possibile, non accodate a caso.
#[test]
fn le_righe_orfane_vengono_lette_e_ordinate() {
    let boxes = vec![box_layout(0, 0, 500, 100, 0)];
    let lines = vec![
        riga("orfana in basso", 10, 800, 300, 830),
        riga("dentro la regione", 10, 10, 300, 40),
        riga("orfana in mezzo", 10, 400, 300, 430),
    ];
    let (blocks, _) = assemble_in_reading_order(lines, &boxes);

    assert_eq!(blocks.len(), 3, "le orfane non si scartano");
    // La riga dentro la regione viene per prima (reading_order 0); le due
    // orfane seguono, fra loro in ordine verticale.
    assert_eq!(testi(&blocks)[0], "dentro la regione");
    let resto = &testi(&blocks)[1..];
    assert_eq!(resto, &["orfana in mezzo", "orfana in basso"],
        "le orfane seguono l'ordine naturale dall'alto al basso");
}

/// Due colonne dentro un'unica regione: è il caso in cui un ordinamento
/// per sola coordinata y interlaccia le colonne, producendo un testo
/// illeggibile. L'XY-Cut deve leggere prima tutta la colonna sinistra.
#[test]
fn due_colonne_non_vengono_interlacciate() {
    let boxes = vec![box_layout(0, 0, 1000, 500, 0)];
    // Alternate di proposito nell'ordine di arrivo, come farebbe un
    // riconoscitore che scandisce la pagina riga per riga.
    let lines = vec![
        riga("sinistra 1",  10,  10, 400,  40),
        riga("destra 1",   600,  12, 990,  42),
        riga("sinistra 2",  10,  60, 400,  90),
        riga("destra 2",   600,  62, 990,  92),
        riga("sinistra 3",  10, 110, 400, 140),
        riga("destra 3",   600, 112, 990, 142),
    ];
    let (blocks, _) = assemble_in_reading_order(lines, &boxes);
    let ordine = testi(&blocks);

    let pos = |s: &str| ordine.iter().position(|x| *x == s).unwrap();
    assert!(pos("sinistra 3") < pos("destra 1"),
        "tutta la colonna sinistra deve precedere la destra, ordine ottenuto: {ordine:?}");
    assert!(pos("sinistra 1") < pos("sinistra 2") && pos("sinistra 2") < pos("sinistra 3"),
        "dentro la colonna l'ordine resta verticale: {ordine:?}");
}

/// L'ordine di lettura emesso dal modello di layout ha la precedenza sulla
/// posizione geometrica: una regione dichiarata "prima" va letta prima
/// anche se sta più in basso nella pagina.
#[test]
fn il_reading_order_del_modello_ha_la_precedenza() {
    let boxes = vec![
        box_layout(0, 500, 500, 600, 1), // in basso, ma seconda
        box_layout(0,   0, 500, 100, 0), // in alto, ma prima
    ];
    let lines = vec![
        riga("testo in basso", 10, 520, 300, 550),
        riga("testo in alto",  10,  20, 300,  50),
    ];
    let (blocks, _) = assemble_in_reading_order(lines, &boxes);

    assert_eq!(testi(&blocks), vec!["testo in alto", "testo in basso"]);
}

/// Ogni parola conserva la posizione sulla pagina e l'indice della regione
/// semantica: è ciò che permette a un consumatore di evidenziare la
/// singola parola sapendo se sta in un titolo, in un paragrafo o in una
/// tabella.
#[test]
fn le_parole_restano_posizionate_e_sanno_dove_stanno() {
    let boxes = vec![
        box_layout(0,   0, 500, 100, 0),
        box_layout(0, 200, 500, 300, 1),
    ];
    let lines = vec![
        riga("titolo",    10,  20, 300,  50),
        riga("paragrafo", 10, 220, 300, 250),
    ];
    let (blocks, words) = assemble_in_reading_order(lines, &boxes);

    assert_eq!(words.len(), 2);
    for (b, w) in blocks.iter().zip(words.iter()) {
        assert_eq!(b.layout_idx, w.layout_idx,
            "la parola eredita la regione della sua riga");
        assert!(w.x2 > w.x1 && w.y2 > w.y1, "la parola ha un rettangolo valido");
    }
    assert_eq!(words[0].layout_idx, 0);
    assert_eq!(words[1].layout_idx, 1);
}

/// Una pagina senza alcuna regione di layout non deve degradare a
/// "nessun testo": il contenuto va restituito comunque, in ordine
/// geometrico, con `layout_idx = -1` a indicare l'assenza di regione.
#[test]
fn senza_layout_il_testo_esce_comunque_in_ordine() {
    let lines = vec![
        riga("terza",  10, 300, 300, 330),
        riga("prima",  10,  10, 300,  40),
        riga("seconda",10, 150, 300, 180),
    ];
    let (blocks, _) = assemble_in_reading_order(lines, &[]);

    assert_eq!(testi(&blocks), vec!["prima", "seconda", "terza"]);
    assert!(blocks.iter().all(|b| b.layout_idx == -1),
        "senza regioni l'indice è -1, ma il testo c'è tutto");
}
