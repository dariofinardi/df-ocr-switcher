# df-ocr-switcher

Document OCR pipeline in pure Rust — scanned PDF / multi-page TIFF / image → **Markdown**.

[![Crates.io](https://img.shields.io/crates/v/df-ocr-switcher)](https://crates.io/crates/df-ocr-switcher)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 2021](https://img.shields.io/badge/Rust-2021-orange.svg)](https://www.rust-lang.org/)

Two OCR engines, one interface:

| Engine | Crate | Feature flag |
|--------|-------|-------------|
| **PaddleOCR PP-OCRv6** (default) | [`ppocr-rs`](https://crates.io/crates/ppocr-rs) | _(always on)_ |
| **Tesseract 5.5** | [`tesseract5-rs`](https://crates.io/crates/tesseract5-rs) | `tesseract-engine` |

Page orientation, layout analysis (**PP-DocLayoutV3**) and reading-order
assembly are shared by both engines: swapping the engine changes **only**
the step that turns pixels into characters. Everything before and after is
the same code, so the two channels produce the same structure for the same
page — see [Pipeline](#pipeline).

Table structure recognition (SLANeXt → GFM Markdown) is available in the
PaddleOCR path.

---

## Pipeline

![OCR pipeline](docs/pipeline-ocr.svg)

Every page goes through the same five stages, whichever engine is selected:

```
① page orientation      PP-LCNet doc-ori → rotate upright (0/90/180/270°)
② layout analysis       PP-DocLayoutV3 → regions + reading order
③ text recognition      ← THE ONLY SWAPPABLE STAGE (PP-OCRv6 | Tesseract)
④ reading-order assembly  lines → regions, XY-Cut, words positioned
⑤ output                Markdown with semantic markup, or JSON
```

Stage ② runs **before** ③ on purpose: the layout describes the page, and
the recognizer only has to read it. The PaddleOCR channel also runs the
per-line orientation classifier (cls), so 180°-flipped crops are righted
before recognition. The default recognition models are **PP-OCRv6
medium** (`v6/medium/`), with the older latin models as a declared
fallback.

In the Tesseract channel, stage ③ recognises **inside the layout
regions**: each region is cropped (with a small margin) and read with
`--psm 6` — a crop is a uniform block, not a full page. A full-page
recovery pass (`--psm 3`) then picks up whatever fell outside every
region, and a content-based redundancy check keeps only the genuinely
new words — the layout can fail to classify a zone, but the text read
there is never thrown away.

### What the shared assembly guarantees

Stage ④ is `assemble_in_reading_order`, and it holds three properties that
the engines inherit rather than implement:

1. **No line is ever dropped.** A line whose centroid falls outside every
   region is attached to the nearest one; if the model found no regions at
   all, the line still comes out with `layout_idx = -1`. The layout never
   filters the text — a misclassified region costs you a paragraph out of
   place, never a paragraph gone. On a document you are about to
   pseudonymise, a lost line is text nobody will ever inspect.
2. **Natural reading order.** Primary is the order emitted by the layout
   model; inside each region lines are re-ordered with XY-Cut, which finds
   the vertical corridor and reads the left column before the right one.
   Sorting by `y` alone interleaves columns line by line and produces
   unusable text — that is what this replaces.
3. **Words stay positioned.** Each word carries its box on the page and
   the `layout_idx` of its line, so a consumer can highlight a single word
   and know whether it sits in a title, a paragraph or a table.

In the Markdown output, `Header`/`Footer` regions are emitted as `>`
blockquotes, **never skipped**: on real documents those regions are
exactly where identifying data lives (hospital name, record IDs, contact
lines), and dropping them means nobody downstream will ever inspect that
text. Lines within a region join with newlines, not spaces, so a form
label on the next physical line never glues onto the value above it.

### Writing another engine

Implement `OcrEngine` and return `Vec<RecognizedLine>` — text, box,
confidence and the words. Feed it to `assemble_in_reading_order` and the
three guarantees above come for free; there is no ordering logic to
re-implement, and no way to drift from the other channels.


## Choosing the engine

Which engine to use is a rule, not an initialisation detail: get it wrong
and you either give up accuracy that was available, or — worse — pick an
engine whose model files are missing and fail with the document already
open.

```rust
use df_ocr_switcher::{decide, EngineAvailability, EngineChoice};

let decision = decide(
    user_choice,                       // Option<EngineChoice> from settings
    &EngineAvailability {
        has_accelerator: hw_probe(),   // you detect this; the rule stays pure
        ppocr_ready:     true,
        tesseract_ready: true,
    },
)?;
println!("{:?} — {}", decision.engine, decision.reason.describe());
```

The rules, in order:

1. **An explicit user choice always wins**, if that engine is installed.
   No attempt to outsmart the person who decided.
2. If the chosen engine is *not* installed, fall back to the other and say
   so (`fell_back`) rather than fail — a less accurate OCR beats no OCR,
   but switching silently hides an installation problem and skews any
   comparison of results.
3. With no explicit choice: an accelerator suggests PP-OCRv6 (more
   accurate, roughly four times slower on CPU); CPU-only suggests
   Tesseract.
4. Never suggest an engine whose files are absent.

`decide` is a pure function: no ort, no models, no GPU. Hardware detection
is injected, so the rule is unit-testable and the same decision can be
reproduced from a log.

### Table structure is opt-in

`enable_tables` defaults to **false**. The cell detectors are DETR models
of ~123 MB each — the most expensive architecture on CPU — and on an
ordinary page they cost more than everything else combined.

This does **not** mean tables are ignored: PP-DocLayoutV3 still classifies
the region as a table, so the semantic markup and the text inside it are
there either way. What the flag buys is the internal cell grid, for those
who need it and have the hardware to pay for it.

---

## Installation

```toml
[dependencies]
# PaddleOCR engine only (default):
df-ocr-switcher = "0.1"

# + Tesseract engine:
df-ocr-switcher = { version = "0.1", features = ["tesseract-engine"] }
```

> **Runtime requirement** — ONNX Runtime shared library. Set `ORT_DYLIB_PATH` to the path
> of `onnxruntime.dll` / `libonnxruntime.so` before running. Download from
> [github.com/microsoft/onnxruntime/releases](https://github.com/microsoft/onnxruntime/releases).

---

## Quick start

### Process a TIFF to Markdown (PaddleOCR)

```rust
use df_ocr_switcher::{DocPipeline, OutputFormat, PpOcrEngine, PpOcrEngineConfig};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // PP-DocLayoutV3 model (download from PaddlePaddle ModelHub or build ppocr-rs)
    let layout_model = PathBuf::from("models/paddleocr/layout/PP-DocLayoutV3.onnx");

    // Engine with auto-download of PP-OCRv6 Tiny models
    let engine = PpOcrEngine::new(PpOcrEngineConfig::default())?;
    let mut pipeline = DocPipeline::new(Box::new(engine), &layout_model)?;

    let markdown = pipeline.process_file(
        &PathBuf::from("document.tiff"),
        OutputFormat::Markdown,
    )?;
    println!("{markdown}");
    Ok(())
}
```

### With local model paths (no auto-download)

```rust
use df_ocr_switcher::{DocPipeline, OcrModelPaths, OutputFormat, PpOcrEngine, PpOcrEngineConfig};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let models = PathBuf::from("models/paddleocr");

    let engine = PpOcrEngine::new(PpOcrEngineConfig {
        ocr_models: Some(OcrModelPaths {
            det:  models.join("v6/medium/det.onnx"),
            rec:  models.join("v6/medium/rec.onnx"),
            dict: models.join("v6/medium/dict.txt"),
            // Per-line orientation classifier; None disables the step.
            cls:  Some(models.join("cls/ch_ppocr_mobile_v2.0_cls_infer.onnx")),
        }),
        ..PpOcrEngineConfig::default()
    })?;

    let layout_model = models.join("layout/PP-DocLayoutV3.onnx");
    let mut pipeline = DocPipeline::new(Box::new(engine), &layout_model)?;

    let md = pipeline.process_file(&PathBuf::from("scan.tiff"), OutputFormat::Markdown)?;
    println!("{md}");
    Ok(())
}
```

### With table recognition (GFM Markdown)

```rust
use df_ocr_switcher::{DocPipeline, OcrModelPaths, OutputFormat,
                       PpOcrEngine, PpOcrEngineConfig, TableModelPaths};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let models = PathBuf::from("models/paddleocr");

    let engine = PpOcrEngine::new(PpOcrEngineConfig {
        ocr_models: Some(OcrModelPaths {
            det:  models.join("v6/medium/det.onnx"),
            rec:  models.join("v6/medium/rec.onnx"),
            dict: models.join("v6/medium/dict.txt"),
            cls:  Some(models.join("cls/ch_ppocr_mobile_v2.0_cls_infer.onnx")),
        }),
        enable_tables: true,
        table_models: Some(TableModelPaths {
            structure_onnx: models.join("table/SLANet_plus.onnx"),
            structure_dict: models.join("table/table_structure_dict.txt"),
            input_size:     Some(488),  // SLANet_plus uses 488×488
        }),
        ..PpOcrEngineConfig::default()
    })?;

    let layout_model = models.join("layout/PP-DocLayoutV3.onnx");
    let mut pipeline = DocPipeline::new(Box::new(engine), &layout_model)?;

    let md = pipeline.process_file(&PathBuf::from("document_with_tables.tiff"), OutputFormat::Markdown)?;
    // Tables are rendered as GFM:
    //   | Col A | Col B |
    //   |-------|-------|
    //   | val 1 | val 2 |
    println!("{md}");
    Ok(())
}
```

### Tesseract engine (requires `features = ["tesseract-engine"]`)

```rust
#[cfg(feature = "tesseract-engine")]
use df_ocr_switcher::{DocPipeline, OutputFormat, TesseractEngine, TesseractEngineConfig};
use std::path::PathBuf;

#[cfg(feature = "tesseract-engine")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let layout_model = PathBuf::from("models/paddleocr/layout/PP-DocLayoutV3.onnx");

    let engine = TesseractEngine::new(TesseractEngineConfig {
        lang: "ita+eng".into(),
        tessdata: Some(PathBuf::from("/usr/share/tessdata")),
        ori_model: None,
        psm: None,
    })?;

    let mut pipeline = DocPipeline::new(Box::new(engine), &layout_model)?;
    let md = pipeline.process_file(&PathBuf::from("document.tiff"), OutputFormat::Markdown)?;
    println!("{md}");
    Ok(())
}
```

---

## CLI — `ocr-doc`

The crate ships an `ocr-doc` binary:

```powershell
# ARM64 Windows
$env:ORT_DYLIB_PATH = "C:\path\to\onnxruntime.dll"
$env:PPOCR_MODELS_DIR = "models\paddleocr"

# Basic OCR → Markdown
ocr-doc document.tiff

# With table recognition
ocr-doc document.tiff --tables

# Tesseract engine
ocr-doc document.tiff --engine tesseract --lang ita+eng

# Save to file
ocr-doc document.tiff --tables --output result.md
```

---

## Output formats

| Format | `OutputFormat` | Notes |
|--------|----------------|-------|
| Markdown | `OutputFormat::Markdown` | GFM tables, `#` headings, `$$` LaTeX equations |
| JSON | `OutputFormat::Json` | Per-page structured output with bounding boxes |

---

## Environment variables

| Variable | Description |
|----------|-------------|
| `ORT_DYLIB_PATH` | Path to `onnxruntime.dll` / `libonnxruntime.so` (**required**) |
| `PPOCR_MODELS_DIR` | Base dir for models (`layout/`, `v6/<tier>/`, `cls/`, `table/`; `latin/` as fallback) |
| `PPOCR_LAYOUT_MODEL` | Override PP-DocLayoutV3.onnx path |
| `TESSDATA_PREFIX` | tessdata directory (Tesseract engine) |

---

## Features

| Feature | Default | Description |
|---------|---------|-------------|
| `tesseract-engine` | off | Enable Tesseract 5.5 as alternate OCR engine |
| `searchable-pdf` | off | Add invisible text layer to PDF output (lopdf) |

### ONNX Runtime version

`ort` is pinned to `=2.0.0-rc.13`, the same exact pin as `ppocr-rs`, and
requires **ONNX Runtime 1.28**. The pin must match across the two crates:
the API breaks between release candidates, so a mismatch does not fail at
runtime — Cargo cannot even resolve the dependency graph.

---

## License

MIT — see [LICENSE](LICENSE).
