# NYCU LaTeX Poster Template

This is a format-only poster template based on the existing Gemini poster style, updated with NYCU logo and text placeholders.

## Files

- `poster_template.tex`: main poster template
- `beamerthemegemini.sty`: Gemini Beamer poster theme
- `beamercolorthemeuleth.sty`: poster color theme
- `logos/NYCU_2.png`: included left-side NYCU logo

## Build

```sh
make
```

or:

```sh
latexmk -lualatex -interaction=nonstopmode -halt-on-error poster_template.tex
```

The output will be `poster_template.pdf`.

## Common Edits

- Change poster size in `\usepackage[size=custom, width=122,height=91, scale=0.86]{beamerposter}`.
- Replace `\title`, `\author`, `\institute`, and `\footercontent`.
- Replace placeholder blocks, figures, tables, and equations with poster content.
- Add another logo with `\logoright{\includegraphics[height=...]{...}}`.
