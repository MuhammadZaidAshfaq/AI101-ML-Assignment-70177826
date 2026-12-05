# Vendored fonts

Urdu needs a font that carries the letters and a shaper that joins them. This sandbox has no
system Arabic font, so the two Noto faces below are committed here and loaded directly by
`tools/examples_figure.py`.

| File | Used for | Source |
|---|---|---|
| `NotoNastaliqUrdu.ttf` | the Urdu cells of the C1 examples table | [google/fonts `ofl/notonastaliqurdu`](https://github.com/google/fonts/tree/main/ofl/notonastaliqurdu) |
| `NotoNaskhArabic-Regular.ttf` | fallback for any glyph Nastaliq lacks | [notofonts/notofonts.github.io](https://github.com/notofonts/notofonts.github.io/tree/main/fonts/NotoNaskhArabic) |

Both are released by the Noto project under the **SIL Open Font License 1.1**, which permits
redistribution with the licence notice. See <https://openfontlicense.org>. They are used here
only to render text, are not modified, and are not sold.

Nastaliq is the style Urdu is actually read and printed in; Naskh is the Arabic-style
fallback. `pdflatex` cannot typeset either, which is why the table is rendered to a vector
PDF and included as a figure.
