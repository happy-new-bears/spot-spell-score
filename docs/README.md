# Project page

GitHub Pages serves this directory at:

https://happy-new-bears.github.io/spot-spell-score/

Pages settings: **Deploy from a branch**, branch **main**, folder **/docs**.

## Files

- `index.html`: page content, authors, links and the three result tables.
- `styles.css`: design tokens (colours, type scale, spacing) at the top, then components.
- `app.js`: the live demonstration, result tabs and figure zoom.
- `assets/demo/programs.json`: per-element predictions that drive the live demonstration.
- `assets/videos/program_*.mp4`: muted program videos (H.264, up to 1280 px wide, one keyframe per second).
- `assets/images/`: video posters and paper figures.
- `assets/fonts/`: Google Sans and Noto Sans (SIL Open Font License), latin subset.
- `tables.json`: the result tables as data, with the source file's SHA-256.

## Live demonstration

The page plays each program and follows its predicted elements: normal speed inside a
predicted interval, twice as fast between intervals, and a short hold after each
interval while Spell, Score and the score sheet update.

`programs.json` comes from the corrected score sheets (seed 65537 Score model, released
Spot–Spell predictions). Every element score and program TES equals the model output.

## Preview

Video seeking needs HTTP range requests. GitHub Pages supports them; Python's
`http.server` does not, so seek and the element buttons behave poorly with it.
