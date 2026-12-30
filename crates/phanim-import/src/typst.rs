//! Embedded Typst compilation, SVG simplification and document cache.

use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::io::{self, Read};
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex, OnceLock, PoisonError, RwLock};
use std::time::Duration as StdDuration;

use phanim_core::error::CoreError;
use typst::Library;
use typst::diag::{FileError, FileResult, SourceDiagnostic};
use typst::foundations::{Bytes, Datetime, Duration};
use typst::syntax::{FileId, RootedPath, Source, VirtualPath, VirtualRoot};
use typst::text::{Font, FontBook};
use typst::utils::LazyHash;
use typst::{LibraryExt, World};
use typst_kit::downloader::Downloader;
use typst_kit::files::{FileLoader, FileStore};
use typst_kit::fonts::{FontStore, embedded, system};
use typst_kit::packages::SystemPackages;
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

/// Longest wait for the package server to answer, and for a whole package.
const CONNECT_TIMEOUT: StdDuration = StdDuration::from_secs(10);
const DOWNLOAD_TIMEOUT: StdDuration = StdDuration::from_secs(120);

/// Gets packages from Typst Universe. Proxies are taken from the environment.
struct PackageDownloader;

impl Downloader for PackageDownloader {
    fn stream(&self, _: &dyn Any, url: &str) -> io::Result<(Option<usize>, Box<dyn Read>)> {
        let tls = ureq::tls::TlsConfig::builder()
            .root_certs(ureq::tls::RootCerts::PlatformVerifier)
            .build();
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .tls_config(tls)
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .timeout_global(Some(DOWNLOAD_TIMEOUT))
            .build()
            .into();
        let response = agent.get(url).call().map_err(|error| match error {
            // Typst then looks for the latest version, to name it in the error
            ureq::Error::StatusCode(404) => io::Error::new(io::ErrorKind::NotFound, error),
            error => io::Error::other(error),
        })?;
        let body = response.into_body();
        let length = body.content_length().and_then(|size| size.try_into().ok());
        Ok((length, Box::new(body.into_reader())))
    }
}

/// Reads the files of packages, from the same folders as the Typst command line. Those of
/// `@preview` that are missing are downloaded.
struct PackageFiles(SystemPackages);

impl FileLoader for PackageFiles {
    fn load(&self, id: FileId) -> FileResult<Bytes> {
        match id.root() {
            VirtualRoot::Package(spec) => self.0.obtain(spec)?.load(id.vpath()),
            VirtualRoot::Project => Err(FileError::NotFound(PathBuf::from(
                id.vpath().get_with_slash(),
            ))),
        }
    }
}

/// Files stay parsed between documents. A compilation holds the lock for reading, so that they do not
/// change while it runs.
static PACKAGES: LazyLock<RwLock<FileStore<PackageFiles>>> = LazyLock::new(|| {
    let packages = SystemPackages::new(PackageDownloader);
    RwLock::new(FileStore::new(PackageFiles(packages)))
});

/// Look for the files of packages again, since the store also remembers what was missing.
fn forget_packages() {
    PACKAGES
        .write()
        .unwrap_or_else(PoisonError::into_inner)
        .reset();
}

struct TypstWorld<'a> {
    library: LazyHash<Library>,
    packages: &'a FileStore<PackageFiles>,
    source: Source,
    main: FileId,
}

impl<'a> TypstWorld<'a> {
    fn new(source_text: String, packages: &'a FileStore<PackageFiles>) -> Result<Self, CoreError> {
        let vpath = VirtualPath::new("main.typ")
            .map_err(|e| CoreError::value_error(format!("invalid Typst virtual path: {e}")))?;
        let main = FileId::new(RootedPath::new(VirtualRoot::Project, vpath));
        let source = Source::new(main, source_text);
        Ok(Self {
            library: library().clone(),
            packages,
            source,
            main,
        })
    }
}

impl World for TypstWorld<'_> {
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
            self.packages.source(id)
        }
    }

    fn file(&self, id: FileId) -> FileResult<Bytes> {
        if id == self.main {
            Ok(Bytes::new(self.source.text().as_bytes().to_vec()))
        } else {
            self.packages.file(id)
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
    let compiled = {
        let packages = PACKAGES.read().unwrap_or_else(PoisonError::into_inner);
        compile_with(source_text, &packages)
    };
    if compiled.is_err() {
        // The next try may have a connection, or a corrected package
        forget_packages();
    }
    compiled
}

fn compile_with(
    source_text: String,
    packages: &FileStore<PackageFiles>,
) -> Result<String, CoreError> {
    let world = TypstWorld::new(source_text, packages)?;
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
    forget_packages();
}

#[cfg(test)]
mod tests {
    use typst_kit::packages::{FsPackages, UniversePackages};

    use super::*;

    struct Offline;

    impl Downloader for Offline {
        fn stream(&self, _: &dyn Any, _: &str) -> io::Result<(Option<usize>, Box<dyn Read>)> {
            Err(io::Error::other("no connection"))
        }
    }

    #[test]
    fn packages_are_read_from_the_cache_or_asked_for() {
        let cache = std::env::temp_dir().join(format!("phanim-typst-{}", std::process::id()));
        let package = cache.join("preview/shapes/1.0.0");
        std::fs::create_dir_all(package.join("src")).unwrap();
        let manifest =
            "[package]\nname = \"shapes\"\nversion = \"1.0.0\"\nentrypoint = \"lib.typ\"\n";
        std::fs::write(package.join("typst.toml"), manifest).unwrap();
        std::fs::write(package.join("lib.typ"), "#import \"src/box.typ\": tile").unwrap();
        std::fs::write(package.join("src/box.typ"), "#let tile = square(fill: red)").unwrap();

        let store = FileStore::new(PackageFiles(SystemPackages::from_parts(
            None,
            Some(FsPackages::new(&cache)),
            UniversePackages::new(Offline),
        )));
        let compile = |source: &str| compile_with(source.to_string(), &store);
        let imported = compile("#import \"@preview/shapes:1.0.0\": tile\n#tile");
        let missing = compile("#import \"@preview/other:1.0.0\": tile");
        let outside = compile("#import \"other.typ\": tile");
        std::fs::remove_dir_all(&cache).unwrap();

        assert_eq!(imported.unwrap(), compile("#square(fill: red)").unwrap());
        assert!(missing.unwrap_err().to_string().contains("no connection"));
        assert!(outside.unwrap_err().to_string().contains("not found"));
    }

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
