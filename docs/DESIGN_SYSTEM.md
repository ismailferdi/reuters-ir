# Reuters IR — Astryx design system and UI handoff

## 1. Architecture decision

**React 19 + Vite + Astryx Core under `frontend/`.**

FastAPI remains the application server and authorization boundary. It serves the
built React shell for `/`, `/login`, `/register`, `/search`, `/profile`,
`/saved`, and `/evaluation`; it mounts `/assets` (Vite output), `/static`
(favicon), and `/reports` (evaluation exports). Page-level access is still
checked server-side before the shell is returned, so the SPA cannot be used to
bypass admin-only routes. The API, pure-Python retrieval pipeline, index v3,
sessions and single-worker runtime are unchanged.

Why React + Vite: the brief required a real component system, not copied CSS
inside the old standalone templates. Astryx is used directly; the app-specific
theme is compiled once. The old `app/templates/*.html` files were removed.

### Build and run

```bash
cd frontend
npm install
npm run build                 # tsc --noEmit + Vite; writes frontend/dist
cd ..
REUTERS_IR_SECRET=0123456789abcdef0123456789abcdef \
REUTERS_IR_COOKIE_SECURE=0 \
.venv/bin/uvicorn app.main:app --reload
```

The FastAPI server returns 503 with a clear message if `frontend/dist` is
missing. There is no Jinja fallback and no second design system.

### CSP and self-hosting

`app/main.py` sends:

```text
default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline';
img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none';
base-uri 'none'; form-action 'self'; frame-ancestors 'none'
```

Astryx/StyleX injects inline style rules, so `style-src` intentionally allows
inline styles; scripts do not. No CDN, remote font, remote image, or external
script is used. Figtree is a locally bundled variable font (SIL OFL) in
`frontend/src/assets/fonts/`; `OFL.txt` sits alongside it. The previous
neutral-theme Figtree note meant the font name was declared but not loaded; the
current build loads it with `document.fonts.check('14px Figtree') === true`.

## 2. Astryx verification

- Official repository: https://github.com/meta/astryx; site:
  https://astryx.atmeta.com.
- Status: beta.
- Installed packages: `@astryxdesign/core@0.7.19`,
  `@astryxdesign/theme-neutral@0.7.19`, `@astryxdesign/cli@0.7.19`,
  `@stylexjs/stylex@0.19.x`, React/React DOM 19.2.x.
- The Astryx CLI and installed source were used for exact props, layout
  guidance, theme targets and token names. The CLI `theme build` compiles
  `src/themes/soft-lavender/softLavenderTheme.ts` into the checked-in theme JS
  and CSS. `@astryxdesign/charts` is not used; report charts use Matplotlib.
- `frontend/src/styles.css` contains app glue only: the Figtree
  `@font-face` declarations, result-row relevance/borders, the mobile status
  strip, responsive touch/size tokens, settings-form width, the collapsible
  trigger, page-intro/figure/pager helpers, and focus overrides on public class
  names. Palette and component styling live in the theme; there are no
  `.astryx-*` selector hacks.

## 3. Palette — Soft Lavender

Source: Coolors palette “Soft Lavender”,
https://coolors.co/palette/22223b-4a4e69-9a8c98-c9ada7-f2e9e4.

| Role | Hex | Tokens |
|---|---|---|
| Ink / dark header / body text | `#22223B` | `--color-text-primary`, header background, `--color-relevance-text` |
| Primary action / focus | `#4A4E69` | `--color-accent`, control borders, focus outline, secondary text |
| Subtle rules / disabled | `#9A8C98` | `--color-border`, `--color-text-disabled` |
| Soft surface / selected navigation | `#C9ADA7` | `--color-neutral`, `--color-background-muted`, header selected, success surface |
| Page / card / figure background | `#F2E9E4` | body, surface, card, popover, report plot background |
| Relevance only | `#D4EDDA` | local `--color-relevance`, exact required background |

Success status deliberately uses the palette, not green: `--color-success`
and `--color-text-success` are `#4A4E69`/`#22223B`, and the success surface is
Almond Silk. The only green in the UI is the relevance surface. Error and
warning remain semantic colours for failures and incomplete-state warnings.

## 4. Components in use

| Area | Astryx components |
|---|---|
| App shell | `AppShell`, `Layout`, `LayoutContent`, `TopNav`, `TopNavHeading`, `TopNavItem`, `MobileNavToggle` |
| Layout | `VStack`, `HStack`, `Grid`, `StackItem`, `Section`, `Center` |
| Type | `Heading`, `Text`, `VisuallyHidden` |
| Actions | `Button` |
| Forms | `TextInput`, `NumberInput`, `Selector`, `CheckboxInput` |
| Content | `Card`, `EmptyState`, `Collapsible`, `MetadataList`, `MetadataListItem` |
| Data | `Table`, `List`, `Item` |
| Feedback | `Banner`, `ProgressBar`, `AlertDialog` |
| Navigation/flow | `Stepper`, `Step`, `TabList`, `Tab` |
| Links | `Link` |

The shell is `AppShell` + `TopNav`; there is no sidebar and no second sticky
seam. Admin navigation is top-nav plus a horizontal/vertical `Stepper` and a
two-tab workbench (`Index`, `Settings`). The admin workbench is a semantic
`role="tablist"` with `role="tab"`, `aria-selected`, roving focus, Arrow/Home/End
navigation and linked tab panels. The mobile drawer uses Astryx `MobileNavToggle`;
signed-in users get the visible hamburger, while guests have only Search and no
redundant one-item drawer.

## 5. Layout and responsive rules

- Max widths: admin 1400 px, authenticated/guest content 1280 px, auth column
  520 px; page padding is 16 px. `Section` content sets `paddingInline` so
  section content aligns with the page title and tab/stepper.
- Breakpoints: 600 px for header/status collapse and mobile status strip;
  900 px for larger control targets and header-item targets. The admin workflow
  switches to vertical `Stepper` at 700 px (43.75 rem) so all five steps remain
  visible at 360 px.
- At ≤900 px, Astryx size tokens (`--size-element-*`) and top-nav item/brand
  heights are set to 44 px (`--app-touch-target: 2.75rem`). Buttons, fields,
  tabs and the drawer meet the 44 px touch requirement; the collapsible
  “View stored results” trigger also has a 44 px target.
- Tables scroll internally; the page itself has no horizontal overflow at 360,
  768 or 1440 px. Result rows are flat full-width rows with token borders, not
  rounded cards.
- Passwords and other form fields use explicit labels. The only centred layout
  is the focused authentication column; data pages are left-aligned.

## 6. Visual and interaction rules applied

- Search results: rank, NEWID, title, score, classes and a highlighted snippet.
  Test-query rows use the relevance background and P@K; free-query rows use
  labelled relevance checkboxes. No badge is used for ordinary class metadata.
- Result list rows use a 1 px token border and square corners. Relevant rows use
  the required `#D4EDDA`; no additional green appears in the UI or figures.
- One primary action per surface: Search, Save settings, Generate indexes,
  Sign in/Create account. Secondary actions are quiet Beige/outline controls;
  destructive Delete is separated.
- Typography is Figtree (local variable font). Numeric tables use the monospace
  token with tabular figures; metrics use four decimals. The evaluation
  agreement shows four-decimal values and a compact scientific difference;
  zero difference is rendered `0`.
- The evaluation dashboard shows four charts, the 26-row summary, an explicit
  Q-nom vs Q-desc comparison, the trec_eval agreement table, and CSV/Markdown/
  JSON export links. Figures use two palette tones plus line styles/hatches, so
  they remain distinguishable without extra accents.
- No gradients, glassmorphism, emoji icons, huge hero, KPI strip, decorative
  icons, badge per element, or uniform rounded-card grid. Charts are images with
  a caption and alt text; data is also available in tables.

## 7. Accessibility and visual verification

Measured palette contrast:

| Pair | Ratio |
|---|---:|
| Space Indigo on Soft Cream | **12.91:1** |
| Dusky Grape on Soft Cream | **6.79:1** |
| White on Dusky Grape | **8.12:1** |
| Space Indigo on Almond Silk | **7.37:1** |
| Space Indigo on relevance `#D4EDDA` | **12.45:1** |
| Dusky Grape on relevance | **6.55:1** |
| Header-muted on dark header | **7.37:1** |
| Lilac Ash on Soft Cream | 2.67:1 (non-text rules/disabled only) |
| Almond Silk on Soft Cream | 1.75:1 (surface only, never text) |
| Dusky Grape on Almond Silk | 3.88:1 (not used for text) |

Final automated **axe-core** results: `docs/design/axe-after.json`, 27
page/viewport combinations (login, register, guest search, authenticated search,
profile, saved, admin index, admin settings, admin evaluation at 1440, 768 and
360), **0 violations** for WCAG 2.0/2.1 A/AA. The final Playwright run:
guest search, registration + login, free relevance marking, save/download/
reopen, 360 px mobile drawer, and the admin workbench/settings/evaluation all pass. The optional
admin case used real admin credentials via environment variables.

Keyboard paths verified in Chromium:

- Skip link → header brand/nav → search form; visible focus ring on cream and
  on the dark header (cream ring; drawer items use the accent ring).
- Test-query `Selector`: ArrowDown opens the listbox, ArrowDown/Enter selects.
- Search result relevance checkbox: Space toggles and the API updates the row.
- Admin tabs: Tab reaches the strip, ArrowRight/Left moves focus, Home/End
  reaches the ends, Enter/Space activates and `aria-selected`/panel visibility
  update. The table scroll region is focusable and ArrowLeft/Right scroll it.
- Mobile menu: Open navigation → Enter opens the drawer, Escape closes it;
  focus returns to the trigger.
- AlertDialog delete/search deletion is Astryx-managed with focus containment.

Screenshots: `docs/design/before/` is the pre-redesign UI at 360/768/1440;
`docs/design/after/` is the final React/Astryx UI at the same widths for login,
register, guest search, authenticated search, saved, profile, admin index and
admin settings, plus the admin evaluation dashboard. All images are viewport
captures at 1440x1000, 768x1000 and 360x900.

## 8. Known verification limits

- Live index generation/progress was not captured as a screenshot because it
  rewrites the committed index; the API/job path is covered by the backend tests
  and the progress UI only renders for queued/running jobs. The loaded corpus
  and existing index are shown in the final admin screenshot.
- `trec_eval` 10.0-rc4 was compiled locally at `/tmp/trec_eval/trec_eval`; the
  agreement table is written under the local, git-ignored `reports/`
  directory. A fresh checkout without the binary will show the explicit
  “not installed” row after the evaluation CLI is run.
- Automated browser verification is Chromium/Playwright. Firefox/Safari and a
  manual screen-reader pass were not run; the semantic roles and axe results are
  the evidence available. No analytics or external requests are present.
