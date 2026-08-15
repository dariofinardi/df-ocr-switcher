//! Scelta del canale OCR.
//!
//! Decidere quale motore usare è una regola, non un dettaglio di
//! inizializzazione: sbagliarla significa o rinunciare all'accuratezza
//! disponibile, oppure — peggio — scegliere un motore i cui file non ci
//! sono e far fallire l'OCR a documento già aperto.
//!
//! La decisione è una **funzione pura**: prende ciò che si sa
//! (preferenza dell'utente, hardware, modelli presenti) e restituisce una
//! scelta motivata. Il rilevamento dell'hardware, che dipende dalla
//! piattaforma e richiede ONNX Runtime, resta fuori e viene iniettato —
//! così la regola si verifica senza modelli, senza DLL e senza GPU.

use serde::{Deserialize, Serialize};

/// I due canali disponibili.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EngineChoice {
    /// PaddleOCR PP-OCRv6: più accurato, sensibilmente più lento su CPU.
    PpOcr,
    /// Tesseract 5.5: rapido su CPU, buono sul testo ordinario.
    Tesseract,
}

/// Che cosa è effettivamente disponibile sulla macchina.
///
/// I due campi `*_ready` non sono un dettaglio: senza di essi la scelta
/// guarderebbe solo l'hardware e potrebbe indicare un motore i cui pesi
/// non sono installati. È un caso reale — un'installazione che salta il
/// pacchetto opzionale — e produce un errore a metà lavoro invece che
/// una scelta diversa all'inizio.
#[derive(Debug, Clone, Copy)]
pub struct EngineAvailability {
    /// Esiste un execution provider accelerato utilizzabile da ONNX
    /// Runtime (DirectML, CUDA, CoreML…). Va rilevato dal chiamante.
    pub has_accelerator: bool,
    /// I modelli PP-OCRv6 (det + rec + dict) sono presenti.
    pub ppocr_ready: bool,
    /// Tesseract è utilizzabile: libreria caricabile e `tessdata` presente.
    pub tesseract_ready: bool,
}

impl EngineAvailability {
    /// Nessuno dei due canali è utilizzabile.
    pub fn none_ready(&self) -> bool {
        !self.ppocr_ready && !self.tesseract_ready
    }

    fn ready(&self, e: EngineChoice) -> bool {
        match e {
            EngineChoice::PpOcr     => self.ppocr_ready,
            EngineChoice::Tesseract => self.tesseract_ready,
        }
    }
}

/// Perché è stato scelto quel motore. Serve alla UI per spiegarlo
/// all'utente, e ai log per capire a posteriori cosa è successo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// L'utente ha scelto esplicitamente, e la scelta è rispettata.
    UserChoice,
    /// L'utente aveva scelto un motore non installato: si è ripiegato
    /// sull'altro invece di fallire.
    UserChoiceUnavailable,
    /// C'è un acceleratore: si propone il motore più accurato.
    AcceleratorAvailable,
    /// Solo CPU: si propone il motore più rapido.
    CpuOnly,
    /// Un solo motore è installato, non c'è nulla da decidere.
    OnlyOneAvailable,
}

impl Reason {
    /// Testo breve, adatto a una barra di stato.
    pub fn describe(self) -> &'static str {
        match self {
            Self::UserChoice            => "scelta dell'utente",
            Self::UserChoiceUnavailable => "il motore scelto non è installato: usato l'altro",
            Self::AcceleratorAvailable  => "acceleratore disponibile: proposto il motore più accurato",
            Self::CpuOnly               => "solo CPU: proposto il motore più rapido",
            Self::OnlyOneAvailable      => "unico motore installato",
        }
    }
}

/// Esito della decisione.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineDecision {
    /// Il motore da usare.
    pub engine: EngineChoice,
    pub reason: Reason,
    /// `true` se la scelta esplicita dell'utente non è stata onorata
    /// perché quel motore non è installato. La UI dovrebbe dirlo, non
    /// cambiare motore in silenzio.
    pub fell_back: bool,
}

/// Nessun motore utilizzabile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoEngineAvailable;

impl std::fmt::Display for NoEngineAvailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "nessun motore OCR utilizzabile: mancano sia i modelli PP-OCRv6 \
                   sia i dati di Tesseract")
    }
}

impl std::error::Error for NoEngineAvailable {}

/// Decide quale canale usare.
///
/// Le regole, in ordine di precedenza:
///
/// 1. **La scelta esplicita dell'utente vince sempre**, se quel motore è
///    installato. Non si cerca di essere più furbi di chi ha deciso.
/// 2. Se il motore scelto **non** è installato si ripiega sull'altro
///    segnalandolo (`fell_back`), invece di fallire: un OCR meno accurato
///    è comunque preferibile a nessun OCR, ma l'utente deve saperlo.
/// 3. Senza scelta esplicita: con un acceleratore si propone PP-OCRv6,
///    che è più accurato ma su CPU costa circa quattro volte il tempo;
///    solo CPU si propone Tesseract.
/// 4. In ogni caso non si indica mai un motore i cui file non ci sono.
pub fn decide(
    user_choice: Option<EngineChoice>,
    avail:       &EngineAvailability,
) -> Result<EngineDecision, NoEngineAvailable> {
    if avail.none_ready() {
        return Err(NoEngineAvailable);
    }

    if let Some(wanted) = user_choice {
        if avail.ready(wanted) {
            return Ok(EngineDecision {
                engine: wanted,
                reason: Reason::UserChoice,
                fell_back: false,
            });
        }
        // Scelto ma non installato: l'altro c'è per forza, altrimenti
        // saremmo già usciti con NoEngineAvailable.
        let other = match wanted {
            EngineChoice::PpOcr     => EngineChoice::Tesseract,
            EngineChoice::Tesseract => EngineChoice::PpOcr,
        };
        return Ok(EngineDecision {
            engine: other,
            reason: Reason::UserChoiceUnavailable,
            fell_back: true,
        });
    }

    // Nessuna preferenza: se ne è installato uno solo, la scelta è fatta.
    if avail.ppocr_ready != avail.tesseract_ready {
        let engine = if avail.ppocr_ready { EngineChoice::PpOcr } else { EngineChoice::Tesseract };
        return Ok(EngineDecision { engine, reason: Reason::OnlyOneAvailable, fell_back: false });
    }

    // Entrambi disponibili: decide l'hardware.
    Ok(if avail.has_accelerator {
        EngineDecision {
            engine: EngineChoice::PpOcr,
            reason: Reason::AcceleratorAvailable,
            fell_back: false,
        }
    } else {
        EngineDecision {
            engine: EngineChoice::Tesseract,
            reason: Reason::CpuOnly,
            fell_back: false,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entrambi(has_accelerator: bool) -> EngineAvailability {
        EngineAvailability { has_accelerator, ppocr_ready: true, tesseract_ready: true }
    }

    /// La regola più importante: chi ha scelto, ha scelto. Anche quando la
    /// nostra euristica suggerirebbe altro.
    #[test]
    fn la_scelta_dell_utente_vince_sempre() {
        for accel in [true, false] {
            for scelta in [EngineChoice::PpOcr, EngineChoice::Tesseract] {
                let d = decide(Some(scelta), &entrambi(accel)).unwrap();
                assert_eq!(d.engine, scelta,
                    "accel={accel}: la scelta esplicita non è stata rispettata");
                assert_eq!(d.reason, Reason::UserChoice);
                assert!(!d.fell_back);
            }
        }
    }

    #[test]
    fn senza_acceleratore_si_propone_tesseract() {
        let d = decide(None, &entrambi(false)).unwrap();
        assert_eq!(d.engine, EngineChoice::Tesseract);
        assert_eq!(d.reason, Reason::CpuOnly);
    }

    #[test]
    fn con_acceleratore_si_propone_ppocr() {
        let d = decide(None, &entrambi(true)).unwrap();
        assert_eq!(d.engine, EngineChoice::PpOcr);
        assert_eq!(d.reason, Reason::AcceleratorAvailable);
    }

    /// Il caso che rendeva inutilizzabile la scelta automatica: proporre un
    /// motore i cui modelli non sono stati installati.
    #[test]
    fn non_si_propone_mai_un_motore_non_installato() {
        let solo_tess = EngineAvailability {
            has_accelerator: true, // suggerirebbe PP-OCR…
            ppocr_ready: false,    // …che però non c'è
            tesseract_ready: true,
        };
        let d = decide(None, &solo_tess).unwrap();
        assert_eq!(d.engine, EngineChoice::Tesseract);
        assert_eq!(d.reason, Reason::OnlyOneAvailable);

        let solo_paddle = EngineAvailability {
            has_accelerator: false, // suggerirebbe Tesseract…
            ppocr_ready: true,
            tesseract_ready: false, // …che però non c'è
        };
        let d = decide(None, &solo_paddle).unwrap();
        assert_eq!(d.engine, EngineChoice::PpOcr);
    }

    /// Se l'utente chiede un motore non installato si ripiega, ma lo si
    /// dichiara: cambiare motore in silenzio nasconde un problema di
    /// installazione e falsa il confronto dei risultati.
    #[test]
    fn ripiego_dichiarato_se_il_motore_scelto_manca() {
        let solo_tess = EngineAvailability {
            has_accelerator: false, ppocr_ready: false, tesseract_ready: true,
        };
        let d = decide(Some(EngineChoice::PpOcr), &solo_tess).unwrap();
        assert_eq!(d.engine, EngineChoice::Tesseract);
        assert!(d.fell_back, "il ripiego deve essere visibile al chiamante");
        assert_eq!(d.reason, Reason::UserChoiceUnavailable);
    }

    /// Senza nessun motore si fallisce subito, con un messaggio che dice
    /// cosa manca — non a metà dell'elaborazione di un documento.
    #[test]
    fn senza_motori_si_fallisce_subito() {
        let niente = EngineAvailability {
            has_accelerator: true, ppocr_ready: false, tesseract_ready: false,
        };
        assert!(decide(None, &niente).is_err());
        assert!(decide(Some(EngineChoice::PpOcr), &niente).is_err());
        let msg = NoEngineAvailable.to_string();
        assert!(msg.contains("PP-OCRv6") && msg.contains("Tesseract"),
                "il messaggio deve dire quali modelli mancano: {msg}");
    }
}
