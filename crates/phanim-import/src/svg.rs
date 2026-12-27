//! SVG DOM, style/transform inheritance, path parsing and Typst simplification.

use std::collections::HashMap;
use std::f64::consts::TAU;
use std::sync::{LazyLock, Mutex};

use phanim_core::bezier;
use phanim_core::error::CoreError;

const POINT_TOLERANCE: f64 = 1e-8;

#[derive(Clone, Debug, Default)]
pub struct Node {
    pub tag: String,
    pub attrs: Vec<(String, String)>,
    pub children: Vec<Node>,
}

impl Node {
    fn get(&self, key: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn set(&mut self, key: &str, value: String) {
        if let Some((_, existing)) = self.attrs.iter_mut().find(|(k, _)| k == key) {
            *existing = value;
        } else {
            self.attrs.push((key.to_string(), value));
        }
    }

    fn set_default(&mut self, key: &str, value: String) {
        if self.get(key).is_none() {
            self.attrs.push((key.to_string(), value));
        }
    }
}

fn push_attrs(node: &roxmltree::Node<'_, '_>, out: &mut Vec<(String, String)>) {
    for attr in node.attributes() {
        out.push((attr.name().to_string(), attr.value().to_string()));
    }
}

/// Copy an element and those in it, with what a style sheet says of each as its inline style.
fn convert_node(node: roxmltree::Node<'_, '_>, rules: &[Rule]) -> Node {
    let mut attrs = Vec::new();
    push_attrs(&node, &mut attrs);
    let mut converted = Node {
        tag: node.tag_name().name().to_string(),
        attrs,
        children: node
            .children()
            .filter(|c| c.is_element())
            .map(|child| convert_node(child, rules))
            .collect(),
    };
    if let Some(style) = style_from_rules(node, rules) {
        converted.set("style", style);
    }
    converted
}

// ---------------------------------------------------------------------------
// Style sheets

/// What one element has to be: its tag, id and classes, where given.
#[derive(Clone, Debug, Default)]
struct Compound {
    tag: Option<String>,
    ids: Vec<String>,
    classes: Vec<String>,
    /// Whether the compound before it is for the parent, and not for any ancestor.
    child: bool,
}

/// A selector of a style sheet with its declarations.
#[derive(Clone, Debug)]
struct Rule {
    selector: Vec<Compound>,
    /// How many ids, classes and tags it names, by which rules override each other.
    specificity: (usize, usize, usize),
    declarations: String,
}

impl Compound {
    /// Returns `None` for what is not supported, such as `:hover` or `[fill]`.
    fn parse(text: &str) -> Option<Self> {
        let mut compound = Self::default();
        let mut rest = text;
        while !rest.is_empty() {
            let kind = rest.chars().next().filter(|c| matches!(c, '.' | '#' | '*'));
            let name = &rest[kind.map_or(0, char::len_utf8)..];
            let end = name
                .find(|c: char| c.is_ascii() && !c.is_ascii_alphanumeric() && c != '-' && c != '_')
                .unwrap_or(name.len());
            if (end == 0) != (kind == Some('*')) {
                return None;
            }
            let found = name[..end].to_string();
            match kind {
                Some('.') => compound.classes.push(found),
                Some('#') => compound.ids.push(found),
                Some(_) => {}
                None => compound.tag = Some(found),
            }
            rest = &name[end..];
        }
        Some(compound)
    }

    fn matches(&self, node: &roxmltree::Node<'_, '_>) -> bool {
        let has_class = |class: &String| {
            node.attribute("class")
                .is_some_and(|value| value.split_whitespace().any(|name| name == class))
        };
        self.tag
            .as_deref()
            .is_none_or(|tag| tag == node.tag_name().name())
            && self.ids.iter().all(|id| node.attribute("id") == Some(id))
            && self.classes.iter().all(has_class)
    }
}

fn parse_selector(text: &str) -> Option<Vec<Compound>> {
    let mut selector = Vec::new();
    let mut child = false;
    for part in text.replace('>', " > ").split_whitespace() {
        if part == ">" {
            if child || selector.is_empty() {
                return None;
            }
            child = true;
        } else {
            selector.push(Compound {
                child: std::mem::take(&mut child),
                ..Compound::parse(part)?
            });
        }
    }
    (!child && !selector.is_empty()).then_some(selector)
}

fn selects(selector: &[Compound], node: roxmltree::Node<'_, '_>) -> bool {
    let Some((last, before)) = selector.split_last() else {
        return true;
    };
    if !last.matches(&node) {
        return false;
    }
    let reach = if last.child { 1 } else { usize::MAX };
    before.is_empty()
        || node
            .ancestors()
            .skip(1)
            .take(reach)
            .filter(|ancestor| ancestor.is_element())
            .any(|ancestor| selects(before, ancestor))
}

/// Where the block whose opening brace was just passed ends, before its closing brace.
fn block_end(css: &str) -> usize {
    let mut depth = 1;
    for (at, c) in css.char_indices() {
        match c {
            '{' => depth += 1,
            '}' => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return at;
        }
    }
    css.len()
}

/// The rules of a style sheet. Those for conditions, like `@media`, are left out.
fn parse_style_sheet(css: &str, rules: &mut Vec<Rule>) {
    let mut plain = String::new();
    let mut rest = css;
    while let Some((before, comment)) = rest.split_once("/*") {
        plain.push_str(before);
        plain.push(' ');
        rest = comment.split_once("*/").map_or("", |(_, after)| after);
    }
    plain.push_str(rest);
    let plain = plain.replace("<!--", " ").replace("-->", " ");
    let mut rest = plain.as_str();
    while let Some((prelude, block)) = rest.split_once('{') {
        let end = block_end(block);
        rest = block.get(end + 1..).unwrap_or("");
        // After statements such as `@import "a.css";`
        let prelude = prelude.rsplit(';').next().unwrap_or("").trim();
        if prelude.starts_with('@') {
            continue;
        }
        for text in prelude.split(',') {
            let Some(selector) = parse_selector(text) else {
                log::warn!(
                    "SVG selector '{}' is not supported and was ignored",
                    text.trim()
                );
                continue;
            };
            let count = |of: fn(&Compound) -> usize| selector.iter().map(of).sum();
            rules.push(Rule {
                specificity: (
                    count(|part| part.ids.len()),
                    count(|part| part.classes.len()),
                    count(|part| usize::from(part.tag.is_some())),
                ),
                selector,
                declarations: block[..end].to_string(),
            });
        }
    }
}

/// Every rule of the document, from the weakest to the strongest.
fn collect_rules(doc: &roxmltree::Document<'_>) -> Vec<Rule> {
    let mut rules = Vec::new();
    for node in doc.descendants().filter(|n| n.tag_name().name() == "style") {
        let css: String = node
            .children()
            .filter(|child| child.is_text())
            .filter_map(|child| child.text())
            .collect();
        parse_style_sheet(&css, &mut rules);
    }
    // Stable, so that of two equals the later one wins
    rules.sort_by_key(|rule| rule.specificity);
    rules
}

/// The inline style of an element after the rules which select it, or `None` if none does.
///
/// Later declarations win: the attributes come first, then the rules, then the element's own
/// style, and last those marked `!important`.
fn style_from_rules(node: roxmltree::Node<'_, '_>, rules: &[Rule]) -> Option<String> {
    let mut parts: Vec<&str> = rules
        .iter()
        .filter(|rule| selects(&rule.selector, node))
        .map(|rule| rule.declarations.as_str())
        .collect();
    if parts.is_empty() {
        return None;
    }
    parts.extend(node.attribute("style"));
    let (important, normal): (Vec<_>, Vec<_>) = parts
        .iter()
        .flat_map(|part| part.split(';'))
        .map(str::trim)
        .filter(|declaration| !declaration.is_empty())
        .partition(|declaration| declaration.ends_with("!important"));
    let important = important
        .into_iter()
        .map(|declaration| declaration.trim_end_matches("!important").trim_end());
    Some(
        normal
            .into_iter()
            .chain(important)
            .collect::<Vec<_>>()
            .join(";"),
    )
}

pub fn parse_xml(svg: &str) -> Result<Node, CoreError> {
    // Many programs export SVG files with a DOCTYPE
    let options = roxmltree::ParsingOptions {
        allow_dtd: true,
        ..Default::default()
    };
    let doc = roxmltree::Document::parse_with_options(svg, options)
        .map_err(|e| CoreError::value_error(format!("invalid SVG XML: {e}")))?;
    let root = doc.root_element();
    let mut node = convert_node(root, &collect_rules(&doc));
    if node.tag == "svg" && node.get("xmlns").is_none() {
        node.set("xmlns", "http://www.w3.org/2000/svg".to_string());
    }
    Ok(node)
}

fn escape_xml(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn serialize_node(node: &Node, out: &mut String) {
    out.push('<');
    out.push_str(&node.tag);
    for (key, value) in &node.attrs {
        out.push(' ');
        out.push_str(key);
        out.push_str("=\"");
        out.push_str(&escape_xml(value));
        out.push('"');
    }
    if node.children.is_empty() {
        out.push_str(" />");
        return;
    }
    out.push('>');
    for child in &node.children {
        serialize_node(child, out);
    }
    out.push_str("</");
    out.push_str(&node.tag);
    out.push('>');
}

pub fn serialize_xml(node: &Node) -> String {
    let mut out = String::new();
    serialize_node(node, &mut out);
    out
}

// ---------------------------------------------------------------------------
// Transforms

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Matrix {
    pub fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 0.0,
            f: 0.0,
        }
    }

    pub fn multiply(left: Self, right: Self) -> Self {
        Self {
            a: left.a * right.a + left.c * right.b,
            b: left.b * right.a + left.d * right.b,
            c: left.a * right.c + left.c * right.d,
            d: left.b * right.c + left.d * right.d,
            e: left.a * right.e + left.c * right.f + left.e,
            f: left.b * right.e + left.d * right.f + left.f,
        }
    }

    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        (
            self.a * x + self.c * y + self.e,
            self.b * x + self.d * y + self.f,
        )
    }

    pub fn is_identity(&self) -> bool {
        *self == Self::identity()
    }

    pub fn tuple(&self) -> [f64; 6] {
        [self.a, self.b, self.c, self.d, self.e, self.f]
    }
}

fn parse_number_list(value: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let bytes = value.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len()
            && !(bytes[i].is_ascii_digit()
                || bytes[i] == b'+'
                || bytes[i] == b'-'
                || bytes[i] == b'.')
        {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        if bytes[i] == b'+' || bytes[i] == b'-' {
            i += 1;
        }
        let mut saw_digit = false;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            saw_digit = true;
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
                saw_digit = true;
            }
        }
        if !saw_digit {
            i = start + 1;
            continue;
        }
        if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
            let save = i;
            i += 1;
            if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                i += 1;
            }
            let exp_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == exp_start {
                i = save;
            }
        }
        if let Ok(number) = value[start..i].parse::<f64>() {
            out.push(number);
        }
    }
    out
}

fn parse_transform(value: &str) -> Matrix {
    let mut result = Matrix::identity();
    let mut rest = value.trim();
    loop {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
        if rest.is_empty() {
            break;
        }
        let Some(open) = rest.find('(') else { break };
        let name = rest[..open].trim().to_ascii_lowercase();
        let Some(close_rel) = rest[open + 1..].find(')') else {
            break;
        };
        let args_text = &rest[open + 1..open + 1 + close_rel];
        rest = &rest[open + 1 + close_rel + 1..];
        let args = parse_number_list(args_text);
        let transform = match name.as_str() {
            "matrix" if args.len() == 6 => Matrix {
                a: args[0],
                b: args[1],
                c: args[2],
                d: args[3],
                e: args[4],
                f: args[5],
            },
            "translate" if !args.is_empty() => Matrix {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: args[0],
                f: args.get(1).copied().unwrap_or(0.0),
            },
            "scale" if !args.is_empty() => {
                let sx = args[0];
                let sy = args.get(1).copied().unwrap_or(sx);
                Matrix {
                    a: sx,
                    b: 0.0,
                    c: 0.0,
                    d: sy,
                    e: 0.0,
                    f: 0.0,
                }
            }
            "rotate" if !args.is_empty() => {
                let angle = args[0].to_radians();
                let (sin, cos) = angle.sin_cos();
                if args.len() >= 3 {
                    let cx = args[1];
                    let cy = args[2];
                    let translate = Matrix {
                        a: 1.0,
                        b: 0.0,
                        c: 0.0,
                        d: 1.0,
                        e: cx,
                        f: cy,
                    };
                    let rotate = Matrix {
                        a: cos,
                        b: sin,
                        c: -sin,
                        d: cos,
                        e: 0.0,
                        f: 0.0,
                    };
                    let back = Matrix {
                        a: 1.0,
                        b: 0.0,
                        c: 0.0,
                        d: 1.0,
                        e: -cx,
                        f: -cy,
                    };
                    Matrix::multiply(Matrix::multiply(translate, rotate), back)
                } else {
                    Matrix {
                        a: cos,
                        b: sin,
                        c: -sin,
                        d: cos,
                        e: 0.0,
                        f: 0.0,
                    }
                }
            }
            "skewx" if !args.is_empty() => Matrix {
                a: 1.0,
                b: 0.0,
                c: args[0].to_radians().tan(),
                d: 1.0,
                e: 0.0,
                f: 0.0,
            },
            "skewy" if !args.is_empty() => Matrix {
                a: 1.0,
                b: args[0].to_radians().tan(),
                c: 0.0,
                d: 1.0,
                e: 0.0,
                f: 0.0,
            },
            _ => Matrix::identity(),
        };
        result = Matrix::multiply(result, transform);
    }
    result
}

// ---------------------------------------------------------------------------
// Styles and colors

#[derive(Clone, Debug)]
pub struct Style {
    pub fill: Option<String>,
    pub fill_opacity: f64,
    pub stroke: Option<String>,
    pub stroke_opacity: f64,
    pub stroke_width: f64,
    /// Of the node and all groups around it, on top of the two above.
    pub opacity: f64,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            fill: Some("#000000".to_string()),
            fill_opacity: 1.0,
            stroke: None,
            stroke_opacity: 1.0,
            stroke_width: 0.0,
            opacity: 1.0,
        }
    }
}

#[derive(Default)]
struct StyleUpdate {
    fill: Option<String>,
    fill_opacity: Option<f64>,
    stroke: Option<String>,
    stroke_opacity: Option<f64>,
    stroke_width: Option<f64>,
    opacity: Option<f64>,
    has_fill: bool,
    has_stroke: bool,
}

/// The named colors of CSS.
fn named_color(name: &str) -> Option<&'static str> {
    let lower = name.to_ascii_lowercase();
    Some(match lower.as_str() {
        "aliceblue" => "#f0f8ff",
        "antiquewhite" => "#faebd7",
        "aqua" | "cyan" => "#00ffff",
        "aquamarine" => "#7fffd4",
        "azure" => "#f0ffff",
        "beige" => "#f5f5dc",
        "bisque" => "#ffe4c4",
        "black" => "#000000",
        "blanchedalmond" => "#ffebcd",
        "blue" => "#0000ff",
        "blueviolet" => "#8a2be2",
        "brown" => "#a52a2a",
        "burlywood" => "#deb887",
        "cadetblue" => "#5f9ea0",
        "chartreuse" => "#7fff00",
        "chocolate" => "#d2691e",
        "coral" => "#ff7f50",
        "cornflowerblue" => "#6495ed",
        "cornsilk" => "#fff8dc",
        "crimson" => "#dc143c",
        "darkblue" => "#00008b",
        "darkcyan" => "#008b8b",
        "darkgoldenrod" => "#b8860b",
        "darkgray" | "darkgrey" => "#a9a9a9",
        "darkgreen" => "#006400",
        "darkkhaki" => "#bdb76b",
        "darkmagenta" => "#8b008b",
        "darkolivegreen" => "#556b2f",
        "darkorange" => "#ff8c00",
        "darkorchid" => "#9932cc",
        "darkred" => "#8b0000",
        "darksalmon" => "#e9967a",
        "darkseagreen" => "#8fbc8f",
        "darkslateblue" => "#483d8b",
        "darkslategray" | "darkslategrey" => "#2f4f4f",
        "darkturquoise" => "#00ced1",
        "darkviolet" => "#9400d3",
        "deeppink" => "#ff1493",
        "deepskyblue" => "#00bfff",
        "dimgray" | "dimgrey" => "#696969",
        "dodgerblue" => "#1e90ff",
        "firebrick" => "#b22222",
        "floralwhite" => "#fffaf0",
        "forestgreen" => "#228b22",
        "fuchsia" | "magenta" => "#ff00ff",
        "gainsboro" => "#dcdcdc",
        "ghostwhite" => "#f8f8ff",
        "gold" => "#ffd700",
        "goldenrod" => "#daa520",
        "gray" | "grey" => "#808080",
        "green" => "#008000",
        "greenyellow" => "#adff2f",
        "honeydew" => "#f0fff0",
        "hotpink" => "#ff69b4",
        "indianred" => "#cd5c5c",
        "indigo" => "#4b0082",
        "ivory" => "#fffff0",
        "khaki" => "#f0e68c",
        "lavender" => "#e6e6fa",
        "lavenderblush" => "#fff0f5",
        "lawngreen" => "#7cfc00",
        "lemonchiffon" => "#fffacd",
        "lightblue" => "#add8e6",
        "lightcoral" => "#f08080",
        "lightcyan" => "#e0ffff",
        "lightgoldenrodyellow" => "#fafad2",
        "lightgray" | "lightgrey" => "#d3d3d3",
        "lightgreen" => "#90ee90",
        "lightpink" => "#ffb6c1",
        "lightsalmon" => "#ffa07a",
        "lightseagreen" => "#20b2aa",
        "lightskyblue" => "#87cefa",
        "lightslategray" | "lightslategrey" => "#778899",
        "lightsteelblue" => "#b0c4de",
        "lightyellow" => "#ffffe0",
        "lime" => "#00ff00",
        "limegreen" => "#32cd32",
        "linen" => "#faf0e6",
        "maroon" => "#800000",
        "mediumaquamarine" => "#66cdaa",
        "mediumblue" => "#0000cd",
        "mediumorchid" => "#ba55d3",
        "mediumpurple" => "#9370db",
        "mediumseagreen" => "#3cb371",
        "mediumslateblue" => "#7b68ee",
        "mediumspringgreen" => "#00fa9a",
        "mediumturquoise" => "#48d1cc",
        "mediumvioletred" => "#c71585",
        "midnightblue" => "#191970",
        "mintcream" => "#f5fffa",
        "mistyrose" => "#ffe4e1",
        "moccasin" => "#ffe4b5",
        "navajowhite" => "#ffdead",
        "navy" => "#000080",
        "oldlace" => "#fdf5e6",
        "olive" => "#808000",
        "olivedrab" => "#6b8e23",
        "orange" => "#ffa500",
        "orangered" => "#ff4500",
        "orchid" => "#da70d6",
        "palegoldenrod" => "#eee8aa",
        "palegreen" => "#98fb98",
        "paleturquoise" => "#afeeee",
        "palevioletred" => "#db7093",
        "papayawhip" => "#ffefd5",
        "peachpuff" => "#ffdab9",
        "peru" => "#cd853f",
        "pink" => "#ffc0cb",
        "plum" => "#dda0dd",
        "powderblue" => "#b0e0e6",
        "purple" => "#800080",
        "rebeccapurple" => "#663399",
        "red" => "#ff0000",
        "rosybrown" => "#bc8f8f",
        "royalblue" => "#4169e1",
        "saddlebrown" => "#8b4513",
        "salmon" => "#fa8072",
        "sandybrown" => "#f4a460",
        "seagreen" => "#2e8b57",
        "seashell" => "#fff5ee",
        "sienna" => "#a0522d",
        "silver" => "#c0c0c0",
        "skyblue" => "#87ceeb",
        "slateblue" => "#6a5acd",
        "slategray" | "slategrey" => "#708090",
        "snow" => "#fffafa",
        "springgreen" => "#00ff7f",
        "steelblue" => "#4682b4",
        "tan" => "#d2b48c",
        "teal" => "#008080",
        "thistle" => "#d8bfd8",
        "tomato" => "#ff6347",
        "turquoise" => "#40e0d0",
        "violet" => "#ee82ee",
        "wheat" => "#f5deb3",
        "white" => "#ffffff",
        "whitesmoke" => "#f5f5f5",
        "yellow" => "#ffff00",
        "yellowgreen" => "#9acd32",
        "currentcolor" => "#000000",
        _ => return None,
    })
}

fn normalize_hex(hex: &str) -> Option<String> {
    let digits = hex.trim();
    let chars: Vec<char> = digits.chars().collect();
    // 3 and 4 digits are one hex digit per channel, the fourth being alpha,
    // which is dropped like the eighth digit of an 8-digit color.
    let rgb: Vec<char> = match chars.len() {
        3 | 4 => chars[..3].iter().flat_map(|c| [*c, *c]).collect(),
        6 | 8 => chars[..6].to_vec(),
        _ => return None,
    };
    if !rgb.iter().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    Some(format!(
        "#{}",
        rgb.iter().collect::<String>().to_ascii_lowercase()
    ))
}

/// The color of a `rgb()` or `rgba()`, with commas or spaces between the channels.
/// The alpha is dropped, like the one of a hex color.
fn parse_rgb(value: &str) -> Option<String> {
    let lower = value.to_ascii_lowercase();
    let inner = lower
        .strip_prefix("rgb")?
        .trim_start_matches('a')
        .trim_start()
        .strip_prefix('(')?
        .strip_suffix(')')?;
    let mut channels = inner
        .split(|c: char| c == ',' || c == '/' || c.is_whitespace())
        .filter(|part| !part.is_empty())
        .map(|part| {
            let value = match part.strip_suffix('%') {
                Some(percent) => percent.parse::<f64>().ok()? * 255.0 / 100.0,
                None => part.parse::<f64>().ok()?,
            };
            Some(value.round().clamp(0.0, 255.0) as u8)
        });
    let mut channel = || channels.next().flatten();
    let (r, g, b) = (channel()?, channel()?, channel()?);
    Some(format!("#{r:02x}{g:02x}{b:02x}"))
}

/// The value of a property of a node, whose inline style comes before its attributes.
fn property(node: &Node, key: &str) -> Option<String> {
    node.get("style")
        .into_iter()
        .flat_map(parse_inline_style)
        .rfind(|(name, _)| name == key)
        .map(|(_, value)| value)
        .or_else(|| node.get(key).map(str::to_string))
}

/// Whether a node and all in it are left out of the drawing.
fn is_hidden(node: &Node) -> bool {
    property(node, "display").is_some_and(|value| value.eq_ignore_ascii_case("none"))
}

/// The color of the first stop of a gradient, which may take its stops from another.
fn gradient_color(id: &str, ids: &HashMap<String, Node>) -> Option<String> {
    let mut gradient = ids.get(id)?;
    for _ in 0..8 {
        if !matches!(gradient.tag.as_str(), "linearGradient" | "radialGradient") {
            return None;
        }
        if let Some(stop) = gradient.children.iter().find(|child| child.tag == "stop") {
            // A stop is black unless it says otherwise
            return property(stop, "stop-color")
                .map_or_else(|| Some("#000000".to_string()), |color| solid_color(&color));
        }
        let href = gradient
            .get("href")
            .or_else(|| gradient.get("xlink:href"))?;
        gradient = ids.get(href.trim().strip_prefix('#')?)?;
    }
    None
}

fn solid_color(value: &str) -> Option<String> {
    let value = value.trim();
    match value.strip_prefix('#') {
        Some(hex) => normalize_hex(hex),
        None => parse_rgb(value).or_else(|| named_color(value).map(str::to_string)),
    }
}

/// The color of a `fill` or `stroke`, where the inner `None` is no paint at all.
///
/// Returns `None` for a paint which is not known. It counts as not given, so that the
/// shape stays visible.
fn parse_paint(value: &str, ids: &HashMap<String, Node>) -> Option<Option<String>> {
    let value = value.trim();
    if value.is_empty()
        || value.eq_ignore_ascii_case("none")
        || value.eq_ignore_ascii_case("transparent")
    {
        return Some(None);
    }
    if value.eq_ignore_ascii_case("inherit") {
        return None;
    }
    let color = match value.strip_prefix("url(").and_then(|s| s.split_once(')')) {
        Some((target, fallback)) => {
            let id = target
                .trim()
                .trim_matches(['"', '\''])
                .trim_start_matches('#');
            match gradient_color(id, ids) {
                None if !fallback.trim().is_empty() => return parse_paint(fallback, ids),
                color => color,
            }
        }
        None => solid_color(value),
    };
    if color.is_none() {
        log::warn!("SVG paint '{value}' is not supported and was ignored");
    }
    color.map(Some)
}

fn parse_float_prefix(value: &str) -> Option<f64> {
    let trimmed = value.trim();
    let bytes = trimmed.as_bytes();
    let mut end = 0;
    if end < bytes.len() && (bytes[end] == b'+' || bytes[end] == b'-') {
        end += 1;
    }
    let mut saw_digit = false;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
        saw_digit = true;
    }
    if end < bytes.len() && bytes[end] == b'.' {
        end += 1;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
            saw_digit = true;
        }
    }
    if !saw_digit {
        return None;
    }
    // One exponent after the mantissa, with an optional sign and at least one digit.
    if end < bytes.len() && (bytes[end] == b'e' || bytes[end] == b'E') {
        let mut exponent_end = end + 1;
        if exponent_end < bytes.len()
            && (bytes[exponent_end] == b'+' || bytes[exponent_end] == b'-')
        {
            exponent_end += 1;
        }
        let digits_start = exponent_end;
        while exponent_end < bytes.len() && bytes[exponent_end].is_ascii_digit() {
            exponent_end += 1;
        }
        if exponent_end > digits_start {
            end = exponent_end;
        }
    }
    trimmed[..end].parse::<f64>().ok()
}

fn parse_opacity(value: &str) -> Option<f64> {
    parse_float_prefix(value).map(|opacity| {
        let clamped = opacity.clamp(0.0, 1.0);
        (clamped * 255.0).round() / 255.0
    })
}

fn parse_inline_style(value: &str) -> Vec<(String, String)> {
    value
        .split(';')
        .filter_map(|item| {
            let (key, value) = item.split_once(':')?;
            Some((key.trim().to_ascii_lowercase(), value.trim().to_string()))
        })
        .collect()
}

fn apply_local_style(node: &Node, style: &mut Style, ids: &HashMap<String, Node>) {
    let mut update = StyleUpdate::default();
    let mut apply = |key: &str, value: &str| match key {
        "fill" => {
            if let Some(paint) = parse_paint(value, ids) {
                update.has_fill = true;
                update.fill = paint;
            }
        }
        "stroke" => {
            if let Some(paint) = parse_paint(value, ids) {
                update.has_stroke = true;
                update.stroke = paint;
            }
        }
        "fill-opacity" => {
            update.fill_opacity = parse_opacity(value);
        }
        "stroke-opacity" => {
            update.stroke_opacity = parse_opacity(value);
        }
        "opacity" => {
            update.opacity = parse_opacity(value);
        }
        "stroke-width" => {
            update.stroke_width = parse_float_prefix(value).map(f64::abs);
        }
        _ => {}
    };
    for (key, value) in &node.attrs {
        apply(key, value);
    }
    if let Some(inline) = node.get("style") {
        for (key, value) in parse_inline_style(inline) {
            apply(&key, &value);
        }
    }
    if update.has_fill {
        style.fill = update.fill;
        if style.fill.is_none() {
            style.fill_opacity = 0.0;
        } else if update.fill_opacity.is_none() && style.fill_opacity == 0.0 {
            style.fill_opacity = 1.0;
        }
    }
    if update.has_stroke {
        style.stroke = update.stroke;
        if style.stroke.is_none() {
            style.stroke_opacity = 0.0;
        } else {
            if update.stroke_opacity.is_none() && style.stroke_opacity == 0.0 {
                style.stroke_opacity = 1.0;
            }
            if update.stroke_width.is_none() && style.stroke_width == 0.0 {
                style.stroke_width = 1.0;
            }
        }
    }
    if let Some(opacity) = update.fill_opacity
        && style.fill.is_some()
    {
        style.fill_opacity = opacity;
    }
    if let Some(opacity) = update.stroke_opacity
        && style.stroke.is_some()
    {
        style.stroke_opacity = opacity;
    }
    if let Some(width) = update.stroke_width {
        style.stroke_width = width;
    }
    if let Some(opacity) = update.opacity {
        style.opacity *= opacity;
    }
}

// ---------------------------------------------------------------------------
// Path parsing

fn cross2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn find_intersection_2d(p0: [f64; 2], v0: [f64; 2], p1: [f64; 2], v1: [f64; 2]) -> [f64; 2] {
    let numer = cross2d(v1, [p1[0] - p0[0], p1[1] - p0[1]]);
    let denom = cross2d(v1, v0);
    let denom = if denom.abs() < 1e-5 {
        f64::INFINITY
    } else {
        denom
    };
    let ratio = numer / denom;
    [p0[0] + v0[0] * ratio, p0[1] + v0[1] * ratio]
}

fn cubic_quad_approx(a0: [f64; 2], h0: [f64; 2], h1: [f64; 2], a1: [f64; 2]) -> [[f64; 2]; 5] {
    let p = [h0[0] - a0[0], h0[1] - a0[1]];
    let q = [h1[0] - 2.0 * h0[0] + a0[0], h1[1] - 2.0 * h0[1] + a0[1]];
    let r = [
        a1[0] - 3.0 * h1[0] + 3.0 * h0[0] - a0[0],
        a1[1] - 3.0 * h1[1] + 3.0 * h0[1] - a0[1],
    ];
    let a = cross2d(q, r);
    let b = cross2d(p, r);
    let c = cross2d(p, q);
    let disc = b * b - 4.0 * a * c;
    let has_infl = disc > 0.0;
    let sqrt_disc = disc.abs().sqrt();
    let mut t_min = 0.5;
    let mut t_max = 0.5;
    if has_infl {
        let calc = |sign: f64| -> f64 {
            if a == 0.0 {
                if b == 0.0 { 0.0 } else { -c / b }
            } else {
                (-b + sign * sqrt_disc) / (2.0 * a)
            }
        };
        let left = calc(-1.0);
        let right = calc(1.0);
        if left > 0.0 && left < 1.0 {
            t_min = left;
        }
        if right > 0.0 && right < 1.0 {
            t_max = right;
        }
    }
    let t_mid = if t_min != 0.5 { t_min } else { 0.5 };
    let t_mid = if t_max != 0.5 { t_max } else { t_mid };

    let eval = |points: [[f64; 2]; 4], t: f64| -> [f64; 2] {
        let mt = 1.0 - t;
        let w0 = mt * mt * mt;
        let w1 = 3.0 * mt * mt * t;
        let w2 = 3.0 * mt * t * t;
        let w3 = t * t * t;
        [
            w0 * points[0][0] + w1 * points[1][0] + w2 * points[2][0] + w3 * points[3][0],
            w0 * points[0][1] + w1 * points[1][1] + w2 * points[2][1] + w3 * points[3][1],
        ]
    };
    let mid = eval([a0, h0, h1, a1], t_mid);
    let tm = eval(
        [
            [h0[0] - a0[0], h0[1] - a0[1]],
            [h1[0] - h0[0], h1[1] - h0[1]],
            [a1[0] - h1[0], a1[1] - h1[1]],
            [a1[0] - h1[0], a1[1] - h1[1]],
        ],
        t_mid,
    );
    // The tangent cubic is quadratic: re-evaluate with its three control points.
    let tangent = {
        let p0 = [h0[0] - a0[0], h0[1] - a0[1]];
        let p1 = [h1[0] - h0[0], h1[1] - h0[1]];
        let p2 = [a1[0] - h1[0], a1[1] - h1[1]];
        let mt = 1.0 - t_mid;
        [
            mt * mt * p0[0] + 2.0 * mt * t_mid * p1[0] + t_mid * t_mid * p2[0],
            mt * mt * p0[1] + 2.0 * mt * t_mid * p1[1] + t_mid * t_mid * p2[1],
        ]
    };
    let _ = tm;
    let t0 = [h0[0] - a0[0], h0[1] - a0[1]];
    let t1 = [a1[0] - h1[0], a1[1] - h1[1]];
    let i0 = find_intersection_2d(a0, t0, mid, tangent);
    let i1 = find_intersection_2d(a1, t1, mid, tangent);
    [a0, i0, mid, i1, a1]
}

#[derive(Clone, Copy)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

fn v3(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3 { x, y, z }
}

fn xy_equal(a: Vec3, b: Vec3) -> bool {
    (a.x - b.x).abs() < POINT_TOLERANCE && (a.y - b.y).abs() < POINT_TOLERANCE
}

fn angle_between_vectors(a: Vec3, b: Vec3) -> f64 {
    let na = (a.x * a.x + a.y * a.y + a.z * a.z).sqrt();
    let nb = (b.x * b.x + b.y * b.y + b.z * b.z).sqrt();
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    let cosine = (a.x * b.x + a.y * b.y + a.z * b.z) / (na * nb);
    cosine.clamp(-1.0, 1.0).acos()
}

fn points_equal(a: Vec3, b: Vec3) -> bool {
    xy_equal(a, b) && (a.z - b.z).abs() < POINT_TOLERANCE
}

enum PathToken {
    Cmd(char),
    Num(f64),
}

fn tokenize_path(d: &str) -> Option<Vec<PathToken>> {
    let mut tokens = Vec::new();
    let bytes = d.as_bytes();
    let mut i = 0;
    // How many numbers of the current arc command were read
    let mut arc_numbers: Option<usize> = None;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_whitespace() || c == ',' {
            i += 1;
            continue;
        }
        if c.is_ascii_alphabetic() {
            if !"MmZzLlHhVvCcSsQqTtAa".contains(c) {
                return None;
            }
            tokens.push(PathToken::Cmd(c));
            arc_numbers = matches!(c, 'A' | 'a').then_some(0);
            i += 1;
            continue;
        }
        if let Some(count) = &mut arc_numbers {
            *count += 1;
            // The two flags are one digit each, and need nothing between them and the next
            if matches!(*count % 7, 4 | 5) && matches!(c, '0' | '1') {
                tokens.push(PathToken::Num(if c == '1' { 1.0 } else { 0.0 }));
                i += 1;
                continue;
            }
        }
        let start = i;
        if bytes[i] == b'+' || bytes[i] == b'-' {
            i += 1;
        }
        let mut saw_digit = false;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            saw_digit = true;
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
                saw_digit = true;
            }
        }
        if !saw_digit {
            return None;
        }
        if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
            let save = i;
            i += 1;
            if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                i += 1;
            }
            let exp_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == exp_start {
                i = save;
            }
        }
        let number = d[start..i].parse::<f64>().ok()?;
        tokens.push(PathToken::Num(number));
    }
    Some(tokens)
}

struct PathBuilder {
    chunks: Vec<Vec<Vec3>>,
    cubics: Vec<(usize, Vec3, Vec3, Vec3, Vec3)>,
    current: Option<Vec3>,
    subpath_start: Option<Vec3>,
}

impl PathBuilder {
    fn new() -> Self {
        Self {
            chunks: Vec::new(),
            cubics: Vec::new(),
            current: None,
            subpath_start: None,
        }
    }

    fn line_to(&mut self, end: Vec3) {
        if let Some(current) = self.current
            && !xy_equal(current, end)
        {
            let mid = v3(
                (current.x + end.x) / 2.0,
                (current.y + end.y) / 2.0,
                (current.z + end.z) / 2.0,
            );
            self.chunks.push(vec![mid, end]);
        }
        self.current = Some(end);
    }

    fn move_to(&mut self, point: Vec3) {
        if self.chunks.is_empty() {
            self.chunks.push(vec![point]);
        } else if self.chunks.len() == 1 && self.chunks[0].len() == 1 {
            // Nothing has been drawn yet, so the first moveto began an empty
            // subpath. Start at this point instead of leaving a lone point and
            // a null-curve separator in the point data (Typst glyphs open with
            // `M 0 0 m ...`).
            self.chunks[0] = vec![point];
        } else if let Some(current) = self.current {
            self.chunks.push(vec![current, point]);
        }
        self.current = Some(point);
        self.subpath_start = Some(point);
    }
}

fn arc_points(
    current: Vec3,
    rx_in: f64,
    ry_in: f64,
    x_axis_rotation_deg: f64,
    large_arc: bool,
    sweep: bool,
    end: Vec3,
) -> Vec<Vec3> {
    let mut rx = rx_in.abs();
    let mut ry = ry_in.abs();
    if rx == 0.0 || ry == 0.0 || (current.x == end.x && current.y == end.y) {
        // Nothing to draw: the caller falls back to a line to the endpoint, which
        // keeps the point count of the path odd, as the quadratic chunks require.
        return Vec::new();
    }
    let phi = x_axis_rotation_deg.to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();
    let dx = (current.x - end.x) / 2.0;
    let dy = (current.y - end.y) / 2.0;
    let x1p = cos_phi * dx + sin_phi * dy;
    let y1p = -sin_phi * dx + cos_phi * dy;
    let lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lambda > 1.0 {
        let scale = lambda.sqrt();
        rx *= scale;
        ry *= scale;
    }
    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let num = (rx2 * ry2 - rx2 * y1p * y1p - ry2 * x1p * x1p).max(0.0);
    let den = rx2 * y1p * y1p + ry2 * x1p * x1p;
    let mut factor = if den == 0.0 { 0.0 } else { (num / den).sqrt() };
    if large_arc == sweep {
        factor = -factor;
    }
    let cxp = factor * (rx * y1p / ry);
    let cyp = factor * (-ry * x1p / rx);
    let cx = cos_phi * cxp - sin_phi * cyp + (current.x + end.x) / 2.0;
    let cy = sin_phi * cxp + cos_phi * cyp + (current.y + end.y) / 2.0;
    let angle = |ux: f64, uy: f64, vx: f64, vy: f64| -> f64 {
        let dot = ux * vx + uy * vy;
        let det = ux * vy - uy * vx;
        det.atan2(dot)
    };
    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;
    let mut sweep_angle = angle(ux, uy, vx, vy);
    if !sweep && sweep_angle > 0.0 {
        sweep_angle -= TAU;
    } else if sweep && sweep_angle < 0.0 {
        sweep_angle += TAU;
    }
    let n_components = ((8.0 * sweep_angle.abs() / TAU).ceil() as usize).max(1);
    let flat = bezier::quadratic_bezier_points_for_arc(sweep_angle, n_components);
    let rows = flat.len() / 3;
    let start_angle = uy.atan2(ux);
    let mut out = Vec::new();
    let (sin_rot, cos_rot) = (phi.sin(), phi.cos());
    for i in 1..rows {
        let x = flat[i * 3];
        let y = flat[i * 3 + 1];
        // Rotate to the ellipse's start angle, scale by radii, rotate by phi, translate.
        let (s, c) = start_angle.sin_cos();
        let xr = x * c - y * s;
        let yr = x * s + y * c;
        let ex = xr * rx;
        let ey = yr * ry;
        let px = ex * cos_rot - ey * sin_rot + cx;
        let py = ex * sin_rot + ey * cos_rot + cy;
        out.push(v3(px, py, 0.0));
    }
    if let Some(last) = out.last_mut() {
        *last = end;
    }
    out
}

pub fn svg_path_to_points(path_d: &str) -> Option<Vec<f64>> {
    svg_path_to_points_with_options(path_d, false, false)
}

pub fn svg_path_to_points_with_options(
    path_d: &str,
    simple_cubic_approx: bool,
    f32_start: bool,
) -> Option<Vec<f64>> {
    let tokens = tokenize_path(path_d)?;
    if tokens.is_empty() {
        return None;
    }
    let mut index = 0usize;
    let mut command: Option<char> = None;
    let mut builder = PathBuilder::new();
    let mut previous_quadratic_control: Option<Vec3> = None;
    let mut previous_cubic_control: Option<Vec3> = None;
    let mut first_moveto = false;

    let coords = |index: &mut usize, amount: usize| -> Option<Vec<f64>> {
        if *index + amount > tokens.len() {
            return None;
        }
        let mut values = Vec::with_capacity(amount);
        for token in &tokens[*index..*index + amount] {
            match token {
                PathToken::Num(value) => values.push(*value),
                PathToken::Cmd(_) => return None,
            }
        }
        *index += amount;
        Some(values)
    };

    while index < tokens.len() {
        let token_cmd = match &tokens[index] {
            PathToken::Cmd(c) => Some(*c),
            PathToken::Num(_) => None,
        };
        if let Some(c) = token_cmd {
            command = Some(c);
            index += 1;
            if c == 'Z' || c == 'z' {
                let current = builder.current?;
                let start = builder.subpath_start?;
                builder.line_to(start);
                builder.current = Some(start);
                let _ = current;
                previous_quadratic_control = None;
                previous_cubic_control = None;
                command = None;
                continue;
            }
            first_moveto = c == 'M' || c == 'm';
        } else if command.is_none() {
            return None;
        }
        let cmd = command?;
        if cmd == 'Z' || cmd == 'z' {
            continue;
        }
        if (cmd == 'M' || cmd == 'm') && first_moveto {
            let values = coords(&mut index, 2)?;
            let current = builder.current;
            let mut x = values[0];
            let mut y = values[1];
            if cmd == 'm'
                && let Some(current) = current
            {
                x += current.x;
                y += current.y;
            }
            builder.move_to(v3(x, y, 0.0));
            first_moveto = false;
            command = Some(if cmd == 'm' { 'l' } else { 'L' });
            previous_quadratic_control = None;
            previous_cubic_control = None;
            continue;
        }
        match cmd {
            'L' | 'l' | 'M' | 'm' => {
                let values = coords(&mut index, 2)?;
                let current = builder.current?;
                let mut x = values[0];
                let mut y = values[1];
                if cmd == 'l' || cmd == 'm' {
                    x += current.x;
                    y += current.y;
                }
                builder.line_to(v3(x, y, 0.0));
                previous_quadratic_control = None;
                previous_cubic_control = None;
            }
            'H' | 'h' | 'V' | 'v' => {
                let values = coords(&mut index, 1)?;
                let current = builder.current?;
                let mut value = values[0];
                if cmd == 'h' {
                    value += current.x;
                } else if cmd == 'v' {
                    value += current.y;
                }
                let end = if cmd == 'H' || cmd == 'h' {
                    v3(value, current.y, 0.0)
                } else {
                    v3(current.x, value, 0.0)
                };
                builder.line_to(end);
                previous_quadratic_control = None;
                previous_cubic_control = None;
            }
            'Q' | 'q' | 'T' | 't' => {
                let current = builder.current?;
                let (control, end) = if cmd == 'Q' || cmd == 'q' {
                    let values = coords(&mut index, 4)?;
                    let mut cx = values[0];
                    let mut cy = values[1];
                    let mut x = values[2];
                    let mut y = values[3];
                    if cmd == 'q' {
                        cx += current.x;
                        cy += current.y;
                        x += current.x;
                        y += current.y;
                    }
                    (v3(cx, cy, 0.0), v3(x, y, 0.0))
                } else {
                    let values = coords(&mut index, 2)?;
                    let mut x = values[0];
                    let mut y = values[1];
                    if cmd == 't' {
                        x += current.x;
                        y += current.y;
                    }
                    let control = match previous_quadratic_control {
                        Some(prev) => v3(2.0 * current.x - prev.x, 2.0 * current.y - prev.y, 0.0),
                        None => current,
                    };
                    (control, v3(x, y, 0.0))
                };
                let mut control = control;
                if !xy_equal(current, end) {
                    if xy_equal(control, current) {
                        control = v3((control.x + end.x) / 2.0, (control.y + end.y) / 2.0, 0.0);
                    }
                    builder.chunks.push(vec![control, end]);
                }
                builder.current = Some(end);
                previous_quadratic_control = Some(control);
                previous_cubic_control = None;
            }
            'C' | 'c' | 'S' | 's' => {
                let current = builder.current?;
                let (control1, control2, end) = if cmd == 'C' || cmd == 'c' {
                    let values = coords(&mut index, 6)?;
                    let mut c1x = values[0];
                    let mut c1y = values[1];
                    let mut c2x = values[2];
                    let mut c2y = values[3];
                    let mut x = values[4];
                    let mut y = values[5];
                    if cmd == 'c' {
                        c1x += current.x;
                        c1y += current.y;
                        c2x += current.x;
                        c2y += current.y;
                        x += current.x;
                        y += current.y;
                    }
                    (v3(c1x, c1y, 0.0), v3(c2x, c2y, 0.0), v3(x, y, 0.0))
                } else {
                    let values = coords(&mut index, 4)?;
                    let mut c2x = values[0];
                    let mut c2y = values[1];
                    let mut x = values[2];
                    let mut y = values[3];
                    if cmd == 's' {
                        c2x += current.x;
                        c2y += current.y;
                        x += current.x;
                        y += current.y;
                    }
                    let control1 = match previous_cubic_control {
                        Some(prev) => v3(2.0 * current.x - prev.x, 2.0 * current.y - prev.y, 0.0),
                        None => current,
                    };
                    (control1, v3(c2x, c2y, 0.0), v3(x, y, 0.0))
                };
                let chunk_index = builder.chunks.len();
                builder.chunks.push(Vec::new());
                builder
                    .cubics
                    .push((chunk_index, current, control1, control2, end));
                builder.current = Some(end);
                previous_cubic_control = Some(control2);
                previous_quadratic_control = None;
            }
            'A' | 'a' => {
                let current = builder.current?;
                let values = coords(&mut index, 7)?;
                let mut x = values[5];
                let mut y = values[6];
                if cmd == 'a' {
                    x += current.x;
                    y += current.y;
                }
                let end = v3(x, y, 0.0);
                let arc = arc_points(
                    current,
                    values[0],
                    values[1],
                    values[2],
                    values[3] != 0.0,
                    values[4] != 0.0,
                    end,
                );
                if !arc.is_empty() {
                    builder.chunks.push(arc);
                } else if !xy_equal(current, end) {
                    builder.line_to(end);
                }
                builder.current = Some(end);
                previous_quadratic_control = None;
                previous_cubic_control = None;
            }
            _ => return None,
        }
    }

    for (chunk_index, start, control1, control2, end) in builder.cubics.clone() {
        // VMobject point data is float32, so the generic SVG path reads the
        // previous point of each cubic back as float32 before approximating it.
        // The Typst fast path keeps float64 coordinates and must match that
        // reference instead.
        let start = if f32_start {
            v3(
                (start.x as f32) as f64,
                (start.y as f32) as f64,
                (start.z as f32) as f64,
            )
        } else {
            start
        };
        let v1 = v3(control1.x - start.x, control1.y - start.y, 0.0);
        let v2 = v3(end.x - control2.x, end.y - control2.y, 0.0);
        let angle = angle_between_vectors(v1, v2);
        if simple_cubic_approx && angle < std::f64::consts::FRAC_PI_4 {
            let intersection = find_intersection_2d(
                [start.x, start.y],
                [v1.x, v1.y],
                [end.x, end.y],
                [-v2.x, -v2.y],
            );
            let mut handle1 = v3(intersection[0], intersection[1], 0.0);
            if points_equal(handle1, start) {
                handle1 = v3(
                    (handle1.x + end.x) / 2.0,
                    (handle1.y + end.y) / 2.0,
                    handle1.z,
                );
            }
            builder.chunks[chunk_index] = vec![handle1, end];
            continue;
        }
        let approximation = cubic_quad_approx(
            [start.x, start.y],
            [control1.x, control1.y],
            [control2.x, control2.y],
            [end.x, end.y],
        );
        let start_point = v3(approximation[0][0], approximation[0][1], 0.0);
        let mut handle1 = v3(approximation[1][0], approximation[1][1], 0.0);
        let middle = v3(approximation[2][0], approximation[2][1], 0.0);
        let mut handle2 = v3(approximation[3][0], approximation[3][1], 0.0);
        let end_point = v3(approximation[4][0], approximation[4][1], 0.0);
        if xy_equal(handle2, end_point) {
            handle2 = v3(
                (middle.x + end_point.x) / 2.0,
                (middle.y + end_point.y) / 2.0,
                0.0,
            );
        }
        if xy_equal(handle1, start_point) {
            handle1 = v3(
                (start_point.x + middle.x) / 2.0,
                (start_point.y + middle.y) / 2.0,
                0.0,
            );
        }
        builder.chunks[chunk_index] = vec![handle1, middle, handle2, end_point];
    }

    let mut points: Vec<Vec3> = builder.chunks.into_iter().flatten().collect();
    if points.len() >= 3 && points_equal(points[points.len() - 3], points[points.len() - 2]) {
        points.truncate(points.len() - 2);
    }
    if points.is_empty() {
        return None;
    }
    let mut flat = Vec::with_capacity(points.len() * 3);
    for p in points {
        flat.extend_from_slice(&[p.x, p.y, p.z]);
    }
    Some(flat)
}

static RAW_PATH_CACHE: LazyLock<Mutex<HashMap<String, Vec<f64>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub fn raw_path_points(path_d: &str) -> Option<Vec<f64>> {
    raw_path_points_with_options(path_d, false, false)
}

pub fn raw_path_points_with_options(
    path_d: &str,
    simple_cubic_approx: bool,
    f32_start: bool,
) -> Option<Vec<f64>> {
    let key = match (simple_cubic_approx, f32_start) {
        (false, false) => path_d.to_string(),
        (false, true) => format!("vm\u{0}{path_d}"),
        (true, false) => format!("simple\u{0}{path_d}"),
        (true, true) => format!("vm-simple\u{0}{path_d}"),
    };
    if let Some(found) = RAW_PATH_CACHE.lock().ok()?.get(&key) {
        return Some(found.clone());
    }
    let points = svg_path_to_points_with_options(path_d, simple_cubic_approx, f32_start)?;
    if let Ok(mut cache) = RAW_PATH_CACHE.lock() {
        if cache.len() >= 4096 {
            cache.clear();
        }
        cache.insert(key, points.clone());
    }
    Some(points)
}

pub fn clear_raw_path_cache() {
    if let Ok(mut cache) = RAW_PATH_CACHE.lock() {
        cache.clear();
    }
}

pub fn raw_path_cache_size() -> usize {
    RAW_PATH_CACHE.lock().map(|cache| cache.len()).unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Records

#[derive(Clone, Debug)]
pub struct Record {
    pub kind: String,
    pub points: Vec<f64>,
    pub params: Vec<f64>,
    pub transform: [f64; 6],
    pub fill: Option<String>,
    pub fill_opacity: f64,
    pub stroke: Option<String>,
    pub stroke_opacity: f64,
    pub stroke_width: f64,
}

fn parse_points_attr(value: &str) -> Vec<f64> {
    parse_number_list(value)
}

fn collect_ids(node: &Node, ids: &mut HashMap<String, Node>) {
    if let Some(id) = node.get("id") {
        ids.insert(id.to_string(), node.clone());
    }
    for child in &node.children {
        collect_ids(child, ids);
    }
}

#[derive(Clone, Copy)]
struct PathOptions {
    simple_cubic_approx: bool,
    f32_start: bool,
}

fn record_for_shape(
    node: &Node,
    style: &Style,
    transform: Matrix,
    records: &mut Vec<Record>,
    options: PathOptions,
) {
    let style_apply = |rec: &mut Record| {
        rec.fill = style.fill.clone();
        rec.fill_opacity = style.fill_opacity * style.opacity;
        rec.stroke = style.stroke.clone();
        rec.stroke_opacity = style.stroke_opacity * style.opacity;
        rec.stroke_width = style.stroke_width;
        rec.transform = transform.tuple();
    };
    match node.tag.as_str() {
        "path" => {
            let Some(d) = node.get("d") else { return };
            let Some(points) =
                raw_path_points_with_options(d, options.simple_cubic_approx, options.f32_start)
            else {
                return;
            };
            let mut rec = Record {
                kind: "path".to_string(),
                points,
                params: Vec::new(),
                transform: transform.tuple(),
                fill: None,
                fill_opacity: 1.0,
                stroke: None,
                stroke_opacity: 0.0,
                stroke_width: 0.0,
            };
            style_apply(&mut rec);
            records.push(rec);
        }
        "line" => {
            let num = |key: &str, default: f64| {
                node.get(key)
                    .and_then(parse_float_prefix)
                    .unwrap_or(default)
            };
            let mut rec = Record {
                kind: "line".to_string(),
                points: Vec::new(),
                params: vec![
                    num("x1", 0.0),
                    num("y1", 0.0),
                    num("x2", 0.0),
                    num("y2", 0.0),
                ],
                transform: transform.tuple(),
                fill: None,
                fill_opacity: 1.0,
                stroke: None,
                stroke_opacity: 0.0,
                stroke_width: 0.0,
            };
            style_apply(&mut rec);
            records.push(rec);
        }
        "rect" => {
            let num = |key: &str, default: f64| {
                node.get(key)
                    .and_then(parse_float_prefix)
                    .unwrap_or(default)
            };
            let mut rx = num("rx", 0.0);
            let mut ry = num("ry", 0.0);
            if rx > 0.0 && ry == 0.0 {
                ry = rx;
            } else if ry > 0.0 && rx == 0.0 {
                rx = ry;
            }
            let mut rec = Record {
                kind: "rect".to_string(),
                points: Vec::new(),
                params: vec![
                    num("x", 0.0),
                    num("y", 0.0),
                    num("width", 0.0),
                    num("height", 0.0),
                    rx,
                    ry,
                ],
                transform: transform.tuple(),
                fill: None,
                fill_opacity: 1.0,
                stroke: None,
                stroke_opacity: 0.0,
                stroke_width: 0.0,
            };
            style_apply(&mut rec);
            records.push(rec);
        }
        "circle" | "ellipse" => {
            let num = |key: &str, default: f64| {
                node.get(key)
                    .and_then(parse_float_prefix)
                    .unwrap_or(default)
            };
            let (cx, cy) = (num("cx", 0.0), num("cy", 0.0));
            let rx = num("r", 0.0).max(num("rx", 0.0));
            let ry = num("r", 0.0).max(num("ry", 0.0));
            if rx <= 0.0 || ry <= 0.0 {
                return;
            }
            let mut rec = Record {
                kind: "ellipse".to_string(),
                points: Vec::new(),
                params: vec![cx, cy, rx, ry],
                transform: transform.tuple(),
                fill: None,
                fill_opacity: 1.0,
                stroke: None,
                stroke_opacity: 0.0,
                stroke_width: 0.0,
            };
            style_apply(&mut rec);
            records.push(rec);
        }
        "polygon" | "polyline" => {
            let Some(points) = node.get("points") else {
                return;
            };
            let params = parse_points_attr(points);
            if params.len() < 4 {
                return;
            }
            let mut rec = Record {
                kind: node.tag.clone(),
                points: Vec::new(),
                params,
                transform: transform.tuple(),
                fill: None,
                fill_opacity: 1.0,
                stroke: None,
                stroke_opacity: 0.0,
                stroke_width: 0.0,
            };
            style_apply(&mut rec);
            records.push(rec);
        }
        _ => {}
    }
}

fn walk_node(
    node: &Node,
    parent_transform: Matrix,
    parent_style: &Style,
    ids: &HashMap<String, Node>,
    records: &mut Vec<Record>,
    depth: usize,
    options: PathOptions,
) {
    if depth > 32 {
        return;
    }
    match node.tag.as_str() {
        "defs" | "symbol" | "clipPath" | "mask" | "metadata" | "title" | "desc" | "style" => {
            return;
        }
        _ => {}
    }
    if is_hidden(node) {
        return;
    }
    let mut style = parent_style.clone();
    apply_local_style(node, &mut style, ids);
    let local = node
        .get("transform")
        .map(parse_transform)
        .unwrap_or_else(Matrix::identity);
    let transform = Matrix::multiply(parent_transform, local);

    if node.tag == "use" {
        let x = node.get("x").and_then(parse_float_prefix).unwrap_or(0.0);
        let y = node.get("y").and_then(parse_float_prefix).unwrap_or(0.0);
        let transform = Matrix::multiply(
            transform,
            Matrix {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: x,
                f: y,
            },
        );
        let href = node.get("href").or_else(|| node.get("xlink:href"));
        if let Some(href) = href
            && let Some(id) = href.strip_prefix('#')
            && let Some(target) = ids.get(id)
        {
            if target.tag == "defs" || target.tag == "symbol" {
                for child in &target.children {
                    walk_node(child, transform, &style, ids, records, depth + 1, options);
                }
            } else {
                // The referenced node's own transform is applied along with the use.
                walk_node(target, transform, &style, ids, records, depth + 1, options);
            }
        }
        return;
    }

    match node.tag.as_str() {
        "svg" | "g" | "a" => {
            for child in &node.children {
                walk_node(child, transform, &style, ids, records, depth + 1, options);
            }
        }
        "path" | "line" | "rect" | "circle" | "ellipse" | "polygon" | "polyline" => {
            record_for_shape(node, &style, transform, records, options);
        }
        _ => {}
    }
}

pub fn parse_svg_records(svg: &str) -> Result<Vec<Record>, CoreError> {
    parse_svg_records_with_options(svg, false, true)
}

pub fn parse_svg_records_with_options(
    svg: &str,
    simple_cubic_approx: bool,
    f32_start: bool,
) -> Result<Vec<Record>, CoreError> {
    let root = parse_xml(svg)?;
    let mut ids = HashMap::new();
    collect_ids(&root, &mut ids);
    let mut records = Vec::new();
    let options = PathOptions {
        simple_cubic_approx,
        f32_start,
    };
    let style = Style::default();
    // A root transform is rare, but treat it like a group attribute.
    let root_local = root
        .get("transform")
        .map(parse_transform)
        .unwrap_or_else(Matrix::identity);
    if root.tag == "svg" && !is_hidden(&root) {
        let mut root_style = style.clone();
        apply_local_style(&root, &mut root_style, &ids);
        for child in &root.children {
            walk_node(
                child,
                root_local,
                &root_style,
                &ids,
                &mut records,
                0,
                options,
            );
        }
    } else {
        walk_node(&root, root_local, &style, &ids, &mut records, 0, options);
    }
    Ok(records)
}

fn record_bounds(record: &Record) -> Option<(f64, f64, f64, f64)> {
    let mut points: Vec<(f64, f64)> = Vec::new();
    match record.kind.as_str() {
        "path" => {
            for p in record.points.chunks_exact(3) {
                points.push((p[0], p[1]));
            }
        }
        "line" | "polyline" | "polygon" => {
            for p in record.params.chunks_exact(2) {
                points.push((p[0], p[1]));
            }
            if record.kind == "polygon" && record.params.len() >= 4 {
                points.push((record.params[0], record.params[1]));
            }
        }
        "rect" => {
            if record.params.len() >= 6 {
                let (x, y, w, h, rx, ry) = (
                    record.params[0],
                    record.params[1],
                    record.params[2],
                    record.params[3],
                    record.params[4],
                    record.params[5],
                );
                if rx <= 0.0 || ry <= 0.0 {
                    points.extend([(x, y), (x + w, y), (x, y + h), (x + w, y + h)]);
                } else {
                    let rx = rx.min(w / 2.0);
                    let ry = ry.min(h / 2.0);
                    let corners = [
                        (x + w - rx, y + ry, -std::f64::consts::FRAC_PI_2),
                        (x + w - rx, y + h - ry, 0.0),
                        (x + rx, y + h - ry, std::f64::consts::FRAC_PI_2),
                        (x + rx, y + ry, std::f64::consts::PI),
                    ];
                    for (cx, cy, base) in corners {
                        for i in 0..=64 {
                            let angle = base + i as f64 * std::f64::consts::FRAC_PI_2 / 64.0;
                            points.push((cx + rx * angle.cos(), cy + ry * angle.sin()));
                        }
                    }
                }
            }
        }
        "ellipse" if record.params.len() >= 4 => {
            let (cx, cy, rx, ry) = (
                record.params[0],
                record.params[1],
                record.params[2],
                record.params[3],
            );
            for i in 0..1024 {
                let angle = i as f64 * TAU / 1024.0;
                points.push((cx + rx * angle.cos(), cy + ry * angle.sin()));
            }
        }
        _ => {}
    }
    if points.is_empty() {
        return None;
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let matrix = Matrix {
        a: record.transform[0],
        b: record.transform[1],
        c: record.transform[2],
        d: record.transform[3],
        e: record.transform[4],
        f: record.transform[5],
    };
    for (x, y) in points {
        let (tx, ty) = matrix.apply(x, y);
        min_x = min_x.min(tx);
        min_y = min_y.min(ty);
        max_x = max_x.max(tx);
        max_y = max_y.max(ty);
    }
    Some((min_x, min_y, max_x, max_y))
}

fn viewbox_height(root: &Node) -> Option<f64> {
    let view_box = root.get("viewBox").or_else(|| root.get("viewbox"))?;
    let values = parse_number_list(view_box);
    if values.len() == 4 && values[3].is_finite() && values[3] > 0.0 {
        Some(values[3])
    } else {
        None
    }
}

pub fn svg_content_height(svg: &str) -> Result<f64, CoreError> {
    let root = parse_xml(svg)?;
    let view_box_height = viewbox_height(&root);
    let records = parse_svg_records(svg)?;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for record in &records {
        if let Some((_, y0, _, y1)) = record_bounds(record) {
            min_y = min_y.min(y0);
            max_y = max_y.max(y1);
        }
    }
    let height = max_y - min_y;
    if height.is_finite() && height > 0.0 {
        return Ok(height);
    }
    view_box_height
        .ok_or_else(|| CoreError::value_error("SVG has no measurable content or usable viewBox"))
}

// ---------------------------------------------------------------------------
// Typst SVG simplification

fn tag_name(node: &Node) -> &str {
    node.tag.as_str()
}

fn expand_uses(node: &mut Node, symbols: &HashMap<String, Node>, depth: usize) {
    if depth > 32 {
        return;
    }
    let mut index = 0;
    while index < node.children.len() {
        if tag_name(&node.children[index]) == "use" {
            let use_node = node.children[index].clone();
            let href = use_node
                .get("href")
                .or_else(|| use_node.get("xlink:href"))
                .and_then(|h| h.strip_prefix('#'))
                .map(|s| s.to_string());
            let mut replacement = Vec::new();
            let mut found_symbol = false;
            if let Some(id) = href
                && let Some(symbol) = symbols.get(&id)
            {
                found_symbol = true;
                let x = use_node
                    .get("x")
                    .and_then(parse_float_prefix)
                    .unwrap_or(0.0);
                let y = use_node
                    .get("y")
                    .and_then(parse_float_prefix)
                    .unwrap_or(0.0);
                // walk_node composes the use's own transform, then its x/y
                // translate, then the child's transform; do the same here.
                let mut prefix = String::new();
                if let Some(transform) = use_node.get("transform") {
                    prefix.push_str(transform);
                    prefix.push(' ');
                }
                if x != 0.0 || y != 0.0 {
                    prefix.push_str(&format!("translate({x} {y}) "));
                }
                for child in &symbol.children {
                    let mut clone = child.clone();
                    if !prefix.is_empty() {
                        let existing = clone.get("transform").unwrap_or("").to_string();
                        clone.set("transform", format!("{prefix}{existing}"));
                    }
                    for (key, value) in &use_node.attrs {
                        if key == "href"
                            || key == "xlink:href"
                            || key == "x"
                            || key == "y"
                            || key == "transform"
                        {
                            continue;
                        }
                        clone.set_default(key, value.clone());
                    }
                    expand_uses(&mut clone, symbols, depth + 1);
                    replacement.push(clone);
                }
            }
            if !found_symbol {
                // Not a symbol reference: keep the use for the record parser.
                index += 1;
            } else if replacement.is_empty() {
                node.children.remove(index);
            } else {
                let count = replacement.len();
                node.children.splice(index..index + 1, replacement);
                index += count;
            }
        } else {
            expand_uses(&mut node.children[index], symbols, depth + 1);
            index += 1;
        }
    }
}

fn remove_tags(node: &mut Node, tags: &[&str]) {
    node.children
        .retain(|child| !tags.contains(&tag_name(child)));
    for child in &mut node.children {
        remove_tags(child, tags);
    }
}

fn page_size(root: &Node) -> Option<(f64, f64)> {
    let view_box = root.get("viewBox").or_else(|| root.get("viewbox"))?;
    let values = parse_number_list(view_box);
    if values.len() == 4 {
        Some((values[2], values[3]))
    } else {
        None
    }
}

fn path_bbox(path_d: &str) -> Option<(f64, f64, f64, f64)> {
    let points = svg_path_to_points(path_d)?;
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in points.chunks_exact(3) {
        min_x = min_x.min(p[0]);
        min_y = min_y.min(p[1]);
        max_x = max_x.max(p[0]);
        max_y = max_y.max(p[1]);
    }
    Some((min_x, min_y, max_x, max_y))
}

fn fills_page(node: &Node, page: (f64, f64)) -> bool {
    let Some(d) = node.get("d") else { return false };
    let Some((min_x, min_y, max_x, max_y)) = path_bbox(d) else {
        return false;
    };
    let tolerance = 1e-3;
    min_x.abs() <= tolerance
        && min_y.abs() <= tolerance
        && (max_x - page.0).abs() <= tolerance
        && (max_y - page.1).abs() <= tolerance
}

pub fn simplify_typst_svg(svg: &str) -> Result<String, CoreError> {
    let mut root = parse_xml(svg)?;
    let mut symbols = HashMap::new();
    fn collect_symbols(node: &Node, symbols: &mut HashMap<String, Node>) {
        if tag_name(node) == "symbol"
            && let Some(id) = node.get("id")
        {
            symbols.insert(id.to_string(), node.clone());
        }
        for child in &node.children {
            collect_symbols(child, symbols);
        }
    }
    collect_symbols(&root, &mut symbols);
    expand_uses(&mut root, &symbols, 0);
    remove_tags(&mut root, &["symbol", "clipPath"]);
    if let Some(page) = page_size(&root)
        && let Some(index) = root
            .children
            .iter()
            .position(|child| tag_name(child) == "path" && fills_page(child, page))
    {
        root.children.remove(index);
    }
    Ok(serialize_xml(&root))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_simple_path() {
        let points = svg_path_to_points("M0 0 L10 0 L10 10 Z").unwrap();
        assert_eq!(points.len(), 3 * 7);
        assert_eq!(&points[points.len() - 3..], &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn empty_leading_moveto_adds_no_points() {
        // Typst glyphs open with `M 0 0 m ...`; the empty first subpath must
        // not leave a lone point (which breaks closed-path detection) or a
        // spurious segment from the origin.
        let points = svg_path_to_points("M 0 0 m 10 0 L 20 0").unwrap();
        assert_eq!(points.len(), 3 * 3);
        assert_eq!(&points[..3], &[10.0, 0.0, 0.0]);
        assert_eq!(&points[points.len() - 3..], &[20.0, 0.0, 0.0]);
    }

    #[test]
    fn degenerate_arc_falls_back_to_a_line() {
        // Zero radius: the arc adds no points of its own, so the line to its end
        // keeps the path a whole number of quadratic chunks (2n+1 points).
        let points = svg_path_to_points("M0 0 A 0 5 0 0 1 10 0 L 20 0").unwrap();
        assert_eq!(points.len(), 3 * 5);
    }

    #[test]
    fn parses_transform_matrix() {
        let matrix = parse_transform("translate(5 6) scale(2)");
        let (x, y) = matrix.apply(1.0, 1.0);
        assert!((x - 7.0).abs() < 1e-12);
        assert!((y - 8.0).abs() < 1e-12);
    }

    #[test]
    fn parses_use_from_defs() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg"><defs><path id="g0" d="M0 0 L1 0 L1 1 Z"/></defs><use x="2" y="3" href="#g0"/></svg>"##;
        let records = parse_svg_records(svg).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].transform, [1.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn reads_files_with_a_doctype() {
        let svg = r##"<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd"><svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0 L1 0 L1 1 Z"/></svg>"##;
        assert_eq!(parse_svg_records(svg).unwrap().len(), 1);
    }

    #[test]
    fn a_shape_keeps_an_inherited_opacity_and_a_stroke_width_of_zero() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg"><g fill-opacity="0.2"><path fill="#ff0000" stroke="#0000ff" stroke-width="0" d="M0 0 L1 0 L1 1 Z"/></g></svg>"##;
        let record = &parse_svg_records(svg).unwrap()[0];
        assert_eq!((record.fill_opacity, record.stroke_width), (0.2, 0.0));
    }

    #[test]
    fn arc_flags_need_no_separators() {
        let spaced = svg_path_to_points("M0 0 a10 10 0 0 1 10 10 5 5 0 1 0 3 4").unwrap();
        let compact = svg_path_to_points("M0 0a10 10 0 0110 10 5 5 0 103 4").unwrap();
        assert_eq!(spaced, compact);
    }

    #[test]
    fn paint_is_read_in_every_form() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">
            <linearGradient id="stops"><stop style="stop-color: tomato"/><stop stop-color="blue"/></linearGradient>
            <radialGradient id="linked" xlink:href="#stops"/>
            <g fill="FILL"><path d="M0 0 L1 0 L1 1 Z"/></g></svg>"##;
        for (paint, expected) in [
            ("tomato", Some("#ff6347")),
            ("rgb(255 0 0)", Some("#ff0000")),
            ("rgba(255, 50%, 0, 0.5)", Some("#ff8000")),
            ("rgb(0 0 255 / 50%)", Some("#0000ff")),
            ("url(#stops)", Some("#ff6347")),
            ("url('#linked')", Some("#ff6347")),
            ("url(#missing) red", Some("#ff0000")),
            // Not known, so the shape keeps the default
            ("url(#missing)", Some("#000000")),
            ("none", None),
            ("transparent", None),
        ] {
            let record = &parse_svg_records(&svg.replace("FILL", paint)).unwrap()[0];
            assert_eq!(record.fill.as_deref(), expected, "{paint}");
        }
    }

    #[test]
    fn style_sheets_apply_by_specificity() {
        // Each expected fill is that of the path, whose own attributes are the weakest
        for (css, style, expected) in [
            (".a { fill: red }", "", "#ff0000"),
            (".b, .a{fill:red;}", "", "#ff0000"),
            ("/* .a{} */ @import 'x'; path { fill: red }", "", "#ff0000"),
            ("path.a#p { fill: red } .a { fill: blue }", "", "#ff0000"),
            (".a { fill: red } .c { fill: blue }", "", "#0000ff"),
            (
                "#p { fill: red } .a { fill: blue } * { fill: lime }",
                "",
                "#ff0000",
            ),
            ("g .a { fill: red } .a { fill: blue }", "", "#ff0000"),
            ("svg > g > .a { fill: red }", "", "#ff0000"),
            (
                "svg > .a, .a:hover, .a[d], .a + .a { fill: red }",
                "",
                "#008000",
            ),
            (
                "@media print { .a { fill: red } } .none { fill: red }",
                "",
                "#008000",
            ),
            (".a { fill: red }", "fill: blue", "#0000ff"),
            (".a { fill: red !important }", "fill: blue", "#ff0000"),
        ] {
            let svg = format!(
                r##"<svg xmlns="http://www.w3.org/2000/svg"><style><![CDATA[{css}]]></style><g><path id="p" class="a c" fill="green" style="{style}" d="M0 0 L1 0 L1 1 Z"/></g></svg>"##
            );
            let record = &parse_svg_records(&svg).unwrap()[0];
            assert_eq!(record.fill.as_deref(), Some(expected), "{css}");
        }
    }

    #[test]
    fn hidden_shapes_are_left_out() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg"><style>.off { display: none }</style>
            <path id="shape" d="M0 0 L1 0 L1 1 Z"/>
            <path class="off" d="M0 0 L1 0 L1 1 Z"/>
            <path display="none" d="M0 0 L1 0 L1 1 Z"/>
            <g style="display:none"><path display="inline" d="M0 0 L1 0 L1 1 Z"/></g>
            <use class="off" href="#shape"/></svg>"##;
        assert_eq!(parse_svg_records(svg).unwrap().len(), 1);
        let hidden = svg.replacen("<svg", "<svg display=\"none\"", 1);
        assert_eq!(parse_svg_records(&hidden).unwrap().len(), 0);
    }

    #[test]
    fn opacity_multiplies_through_groups() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg"><g opacity="0.2"><path opacity="0.4" stroke="red" fill-opacity="0.6" d="M0 0 L1 0 L1 1 Z"/></g></svg>"##;
        let record = &parse_svg_records(svg).unwrap()[0];
        assert!((record.fill_opacity - 0.2 * 0.4 * 0.6).abs() < 1e-9);
        assert!((record.stroke_opacity - 0.2 * 0.4).abs() < 1e-9);
    }

    #[test]
    fn simplifies_symbol_and_background() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><symbol id="s"><path d="M0 0 L1 1"/></symbol><path d="M0 0 L10 0 L10 10 L0 10 Z"/><use href="#s" x="1" y="2"/></svg>"##;
        let simplified = simplify_typst_svg(svg).unwrap();
        assert!(!simplified.contains("symbol"));
        assert!(simplified.contains("translate(1"));
        assert_eq!(simplified.matches("<path").count(), 1);
    }
}
