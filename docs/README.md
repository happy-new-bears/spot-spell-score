# Project page

GitHub Pages serves this directory at:

https://happy-new-bears.github.io/spot-spell-score/

## Publish

Open the repository's **Settings → Pages**. Under **Build and deployment**, select:

- Source: **Deploy from a branch**
- Branch: **main**
- Folder: **/docs**

Save the settings. Subsequent commits to this directory update the page.

## Edit paper metadata

Update `site.json` with the author list, affiliations, venue, and paper links. Author records use `name`, `affiliations` (a list of affiliation IDs), and optional `url` and `equal_contribution` fields. Affiliation records use `id` and `name`.

Set `pdf_url` and `arxiv_url` to their final URLs to activate the corresponding buttons.

## Update assets and results

- `assets/videos/`: the four demonstration videos.
- `assets/images/`: video posters and figures rendered from the paper.
- `demos.json`: video durations and labels.
- `tables.json`: the three main-paper tables and the source file's SHA-256.
- `index.html`: the displayed content and tables.
- `styles.css` and `app.js`: responsive layout and page interactions.

Update each result in both `tables.json` and the corresponding HTML table.

## Preview

From the repository root:

```bash
python3 -m http.server 8000 --directory docs
```

Open `http://localhost:8000`.
