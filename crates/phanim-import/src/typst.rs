//! Embedded Typst compilation, SVG simplification and document cache.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex, OnceLock};

use phanim_core::error::CoreError;
use typst::Library;
use typst::diag::{FileError, FileResult, SourceDiagnostic};
use typst::foundations::{Bytes, Datetime, Duration};
use typst::syntax::{FileId, RootedPath, Source, VirtualPath, VirtualRoot};
use typst::text::{Font, FontBook};
use typst::utils::LazyHash;
use typst::{LibraryExt, World};
use typst_kit::fonts::{FontStore, embedded, system};
use typst_layout::PagedDocument;
use typst_svg::SvgOptions;

use crate::svg::simplify_typst_svg;

pub const REFERENCE_SIZE: u32 = 144;

struct LruCache {
    order: VecDeque<String>,
    values: HashMap<String, String>,
    limit: usize,
}

impl LruCache {
    fn new(limit: usize) -> Self {
        Self {
            order: VecDeque::new(),
            values: HashMap::new(),
            limit,
        }
    }

    fn get(&mut self, key: &str) -> Option<String> {
        let value = self.values.get(key).cloned()?;
        if let Some(position) = self.order.iter().position(|item| item == key) {
            self.order.remove(position);
        }
        self.order.push_back(key.to_string());
        Some(value)
    }

    fn insert(&mut self, key: String, value: String) {
        if self.values.contains_key(&key)
            && let Some(position) = self.order.iter().position(|item| item == &key)
        {
            self.order.remove(position);
        }
        self.values.insert(key.clone(), value);
        self.order.push_back(key);
        while self.order.len() > self.limit {
            if let Some(oldest) = self.order.pop_front() {
                self.values.remove(&oldest);
            }
        }
    }
}

static DOCUMENT_CACHE: LazyLock<Mutex<LruCache>> = LazyLock::new(|| Mutex::new(LruCache::new(256)));

static FONTS: OnceLock<FontStore> = OnceLock::new();
static LIBRARY: OnceLock<LazyHash<Library>> = OnceLock::new();

// Bundled so the default typography does not depend on what the machine has
// installed. Both families are SIL OFL 1.1, see phanimlib/fonts.
const BUNDLED_FONTS: &[&[u8]] = &[
    include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../phanimlib/fonts/FiraSans-Regular.ttf"
    )),
    include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../phanimlib/fonts/FiraSans-Bold.ttf"
    )),
    include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../phanimlib/fonts/FiraSans-Italic.ttf"
    )),
    include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../phanimlib/fonts/FiraSans-BoldItalic.ttf"
    )),
    include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../phanimlib/fonts/FiraMath-Regular.otf"
    )),
    include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../phanimlib/fonts/FiraMath-Bold.otf"
    )),
];

fn library() -> &'static LazyHash<Library> {
    LIBRARY.get_or_init(|| LazyHash::new(Library::default()))
}

fn fonts() -> &'static FontStore {
    FONTS.get_or_init(|| {
        let mut store = FontStore::new();
        store.extend(embedded());
        // Ahead of the system fonts so an installed variant cannot change
        // how the bundled defaults look.
        for data in BUNDLED_FONTS {
            store.extend(Font::iter(Bytes::new(*data)).map(|font| {
                let info = font.info().clone();
                (font, info)
            }));
        }
        store.extend(system());
        store
    })
}

struct TypstWorld {
    library: LazyHash<Library>,
    source: Source,
    main: FileId,
}

impl TypstWorld {
    fn new(source_text: String) -> Result<Self, CoreError> {
        let vpath = VirtualPath::new("main.typ")
            .map_err(|e| CoreError::value_error(format!("invalid Typst virtual path: {e}")))?;
        let main = FileId::new(RootedPath::new(VirtualRoot::Project, vpath));
        let source = Source::new(main, source_text);
        Ok(Self {
            library: library().clone(),
            source,
            main,
        })
    }
}

impl World for TypstWorld {
    fn library(&self) -> &LazyHash<Library> {
        &self.library
    }

    fn book(&self) -> &LazyHash<FontBook> {
        fonts().book()
    }

    fn main(&self) -> FileId {
        self.main
    }

    fn source(&self, id: FileId) -> FileResult<Source> {
        if id == self.main {
            Ok(self.source.clone())
        } else {
            Err(FileError::NotFound(PathBuf::from(
                id.vpath().get_with_slash(),
            )))
        }
    }

    fn file(&self, id: FileId) -> FileResult<Bytes> {
        if id == self.main {
            Ok(Bytes::new(self.source.text().as_bytes().to_vec()))
        } else {
            Err(FileError::NotFound(PathBuf::from(
                id.vpath().get_with_slash(),
            )))
        }
    }

    fn font(&self, index: usize) -> Option<Font> {
        fonts().font(index)
    }

    fn today(&self, _offset: Option<Duration>) -> Option<Datetime> {
        None
    }
}

fn diagnostics_message(diagnostics: &[SourceDiagnostic]) -> String {
    diagnostics
        .iter()
        .map(|diagnostic| diagnostic.message.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Compile a complete Typst source and return its simplified SVG.
fn compile_source(source_text: String) -> Result<String, CoreError> {
    let world = TypstWorld::new(source_text)?;
    let compiled = typst::compile::<PagedDocument>(&world);
    let document = compiled
        .output
        .map_err(|errors| CoreError::runtime_error(diagnostics_message(&errors)))?;
    let page = document
        .pages()
        .first()
        .ok_or_else(|| CoreError::runtime_error("Typst produced no SVG output"))?;
    let svg = typst_svg::svg(page, &SvgOptions::default());
    simplify_typst_svg(&svg)
}

/// Build the same auto-sized document as `typst_mobject._document`.
pub fn typst_document_source(content: &str, preamble: &str) -> String {
    format!(
        "#set page(width: auto, height: auto, margin: 0pt)\n#set text(size: {REFERENCE_SIZE}pt, fill: white, font: \"Fira Sans\")\n#show math.equation: set text(font: \"Fira Math\")\n{preamble}\n{content}"
    )
}

/// Compile a complete source (no extra document wrapper).
pub fn compile_svg(source: &str) -> Result<String, CoreError> {
    compile_source(source.to_string())
}

/// Compile `(content, preamble)` as a document, cached with a 256-entry LRU.
pub fn compile_document(content: &str, preamble: &str) -> Result<String, CoreError> {
    let key = format!("{content}\u{0}{preamble}");
    if let Ok(mut cache) = DOCUMENT_CACHE.lock()
        && let Some(found) = cache.get(&key)
    {
        return Ok(found);
    }
    let source = typst_document_source(content, preamble);
    let svg = compile_source(source)?;
    if let Ok(mut cache) = DOCUMENT_CACHE.lock() {
        cache.insert(key, svg.clone());
    }
    Ok(svg)
}

pub fn clear_document_cache() {
    if let Ok(mut cache) = DOCUMENT_CACHE.lock() {
        cache.order.clear();
        cache.values.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_fonts_are_in_the_font_book() {
        let families: Vec<String> = fonts()
            .book()
            .families()
            .map(|(family, _)| family.to_string())
            .collect();
        assert!(
            families
                .iter()
                .any(|family| family.eq_ignore_ascii_case("Fira Sans"))
        );
        assert!(
            families
                .iter()
                .any(|family| family.eq_ignore_ascii_case("Fira Math"))
        );
    }

    #[test]
    fn document_sets_the_default_fonts() {
        let source = typst_document_source("x", "");
        assert!(source.contains("font: \"Fira Sans\""));
        assert!(source.contains("font: \"Fira Math\""));
    }
}
