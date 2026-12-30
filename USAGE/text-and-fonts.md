# Text and fonts

## Typst text and math

Use `Typst` for regular Typst markup and `MathTypst` for math. Typst compilation is built into the Rust extension. Both compile to vector shapes and can be animated like other mobjects:

```python
from phanimlib import *

class TypstExample(Scene):
    def construct(self):
        title = Typst("*Work* = force × distance", font_size=48)
        equation = MathTypst("W = F · d", font_size=60)
        equation.next_to(title, DOWN)
        self.add(title, equation)
        self.wait(2)
```

`MathTypst` accepts Typst math syntax without surrounding dollar signs. For
example, `MathTypst("sum_(k=1)^n k = (n(n + 1)) / 2")`. Existing `Tex` and
`TexText` objects continue to use LaTeX.

### Typst colors and caching

Colors set inside the Typst document with `#text(fill: ...)` are kept by
default. Pass `color=...` (or `fill_color=...`) to replace every fill with one
color. Compiled SVGs and glyph outlines are cached by text and preamble, so
repeated `Typst` and `MathTypst` objects and shared glyphs are much faster.

### Typst packages

Packages of [Typst Universe](https://typst.app/universe) can be imported, best in the preamble:

```python
Typst(
    "#cetz.canvas({ import cetz.draw: *; circle((0, 0)); line((0, 0), (1, 1)) })",
    typst_preamble='#import "@preview/cetz:0.4.2"',
)
```

The first use downloads the package into the cache folder that the Typst command line uses too. After
that it needs no connection. Your own packages, such as `@local/name:1.0.0`, are read from Typst's data
folder (`%APPDATA%/typst/packages` on Windows, `~/.local/share/typst/packages` on Linux and
`~/Library/Application Support/typst/packages` on macOS). Restart the preview after changing one.
Other files cannot be imported.

## Fonts

The default typography is **Fira Sans** for text and **Fira Math** for math.
Both are shipped in `phanimlib/fonts/` under the SIL Open Font License, so
nothing has to be installed by hand. `Text` uses an installed copy if there is one.

- `Text` and other Pango text use `text.font` from `default_config.yml` /
  `custom_config.yml`.
- Typst documents are compiled with Fira Sans and Fira Math set at the top.
  Override them with `typst_preamble`, which is inserted after those defaults:

  ```python
  Typst(text, typst_preamble="#set text(font: \"Inter\")\n#show math.equation: set text(font: \"STIX Two Math\")")
  MathTypst("x^2", typst_preamble="#show math.equation: set text(font: \"Latin Modern Math\")")
  ```

- LaTeX uses the `neon` template from `tex_templates.yml` (xelatex with
  `fontspec` and `unicode-math`, pointing at the bundled font files). Set
  `tex.template` to another template to change it, or pass
  `template="default"` to a `Tex` call to use the classic Computer Modern setup.

The bundled fonts are unmodified copies of the upstream releases, so the OFL
allows shipping them inside the package; the license texts sit next to them.
