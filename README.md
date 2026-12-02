# bridge-keyplan

Give it a railway plan DXF. It finds every bridge and composes one standard key plan per bridge: horizontal, chainage
left to right, exactly one bridge, with tracks, boundaries, the real curve, gradient before and after, levels and curve
details. Output is PNG, SVG, PDF and editable DXF, plus an index, a manifest and a review list.

Nothing is tied to one drawing. No layer name, bridge count, chainage or coordinate is built in. The words a drawing uses
live in a profile, and the sheet layout lives in `profiles/keyplan_template.json`.

## Run it

```bash
uv sync
uv run bridge-keyplan inspect  "drawing.dxf"          # what is in it, and what was not recognised
uv run bridge-keyplan export   "drawing.dxf" --out output
uv run bridge-keyplan serve    "drawing.dxf"          # review page on http://127.0.0.1:8791
uv run pytest -q
```

Useful export options: `--formats png,dxf`, `--only BR_75,BR_33`, `--theme dark`, `--replace`,
`--overrides corrections.json`, `--mode crop` (the raw cropped extract, for comparing against the source).

## What you get

```text
output/<drawing>_<hash>/
  keyplans/<bridge>/  <bridge>.png .svg .pdf .dxf, extract.json, trace.json
  index/              bridges.csv, bridges.json
  previews/           overview.png
  manifest.json       every output, its frame, checks and source hash
  review-report.json  what needs a person: uncertain items, failed exports, number gaps, unread label shapes
  overrides.json      your corrections, reapplied on every run
  audit-report.json   how the run stands: tiers, gaps, curves, how the engine did (written after every export)
  AUDIT.md            the same, to read
  section-review.json what the vision model read section by section, against the engine's reading
  curve-review.json   what it read in each curve box, against the engine's parse
```

## Is the run any good? The audit

```bash
uv run bridge-keyplan audit output/<drawing>_<hash>      # or the output folder: the newest run is taken
```

It reads the run's own files, not the drawing, so it works on the output of any drawing at any time. An export writes it
automatically (`AUDIT.md`, `audit-report.json`) and the review page shows it under **Audit**. It answers four questions:

1. **How many key plans can be trusted?** Each is put in one tier by its worst problem:
   *failed* (a hard check failed), *needs data* (nothing failed, but something is missing or doubtful), *ready to confirm*
   (every check passed; only inferred values such as station names wait for a person) and *confirmed* (a person confirmed
   them). The engine can reach "ready to confirm" on its own; "confirmed" is a person's act and is never claimed for them.
2. **What is missing?** Every gap with a plain title, how many bridges have it, which, and what to do. A consequence is told
   under its cause: a bridge with no track is one gap, not a dozen. A completeness score per key plan counts what the sheet
   needs and skips what does not apply (a straight track needs no curve table).
3. **Where are the curves?** How far the track turns across each sheet (straight, gentle curve, clear bend, sharp turn), which
   sheets carry a curve table, and every bend with no curve details. If the vision model has read the curve boxes, which
   bridges on a curve have their details confirmed and which are disputed.
4. **How well is the engine doing?** Three independent measures, each reported as what it is: the engine's own consistency
   (grade posts read complete, written grades that agree with the levels, curve boxes tied to a chainage range), agreement
   with the vision model's independent reading (structures, grade posts, curve points, curve boxes), and what the engine itself
   flagged. Agreement is between two readers, not proof that either is right: every difference is a place to look.

What counts as a gap and in what words is data (`profiles/audit.json`; `--rules` takes your own). The checks refresh when
you export again, so confirm values, then export, then audit.

## The key plan sheet

The default style follows the owner's reference key plan (BR.NO.544), not a cutout of the plan. The sheet is composed from
what the drawing says, in fixed places, with no scale (`SCALE -NTS`):

- **Tracks.** The existing track is black and solid, the proposed track red and dashed, each named on its own line
  (`℄ OF EXIST. TRACK`, `℄ OF PROP. TRACK`). Their separation is measured on the geometry and written as a red dimension.
- **One bridge symbol for every bridge type** (`symbol.py`): two bracket halves square to the track. The **black half is
  the existing bridge** and spans the existing track; the **red half is the proposed bridge** and runs from the proposed
  track outward; they meet in a small crossed joint. Nothing about span, material or structure type changes it. With
  only one kind of track present, only that half is drawn.
- **Label.** Red box at the top with a dash-dot leader down to the symbol; rows are tidied from the drawing's own text
  (never invented) and rows that belong to the proposal are red.
- **Stations** previous and next at the top corners with arrows, **north** box top right, **legend** bottom left.
- **Grade posts** (the L-section values read from the plan): sloped bar with the grade on either side and a stem carrying
  `CH:` and `RL`. Existing posts above the tracks, proposed below, previous on the left and next on the right. They stand
  in fixed places and are not to scale; the chainage written on them is the real one. If a post does not fit, the tracks
  and label are moved slightly and the sheet is tried again; a post that still does not fit is reported, never dropped
  silently.
- **Curve table** at the bottom right, only when the drawing describes a curve, and only the fields it wrote.
- **Railway boundary** as green dashed lines parallel to the tracks (`Parallel to the tracks`), or copied `As drawn in the
  plan`. A boundary mark such as `WR` can be written in the gaps; it is empty unless you set it.

Known limits: bridges in station yards and junctions (several diverging tracks) are drawn from the tracks that survive
cleaning and are flagged for review; km+m chainage format is not produced; the reference's colours for the symbol halves
are taken from its legend (proposed red, existing black), not from the picture, where they appear swapped.

## Editing a key plan

Open the review page and pick a bridge. Every value on the plan can be changed there: label rows (and which are red),
number, chainage, previous and next station with a note, grade posts and which to show, curve details, scale per view
(NTS by default), track names, railway boundary style and mark, and the measured track spacing. Each value shows where it came from: drawing, user, vlm,
or confirm when it needs a look. Your values are never replaced by a new reading.

Direction takes plain words: `reverse`, `north up`, `chainage increasing to the left`, `towards the east`, `rotate 10`.
Rules read them first; the vision model only reads what the rules can't. The sheet can be turned, never mirrored.

**Read with VLM** and **Check plan with VLM** send the bridge's crop (and the drawn plan) to the NVIDIA model. Its
answers appear as suggestions you accept or dismiss. Values the drawing does not contain are discarded.

Settings are saved to `keyplan-config.json` in the run folder, and export uses them.

## The DXF view

Above the map on the review page, **Overview | DXF** switches what the map shows. **DXF** is the drawing as the parser
read it, in the drawing's own coordinates: every line, polyline, arc, circle and text, each in its layer's colour, with a
grid labelled in drawing units and the cursor's X and Y at the bottom right. It shares the overview's pan and zoom, so the
bridge markers and the selected key plan's window stay in place on top of the drawing.

**Fit** frames the body of the drawing, **Extents** frames every object however far out it sits, and **Layers** opens the
layer list (a colour, a count and a tick each; layers switched off in the file start unticked) with switches for text, grid,
bridge markers and hatch outlines. The panel also says what the parser did not read (OLE objects, paper-space entities,
...), so a difference from what a CAD program shows has a reason.

Only what the window can show at its zoom is sent: objects smaller than a pixel wait until you zoom in, and a very dense
window keeps the biggest first. The chip at the bottom right says how many were drawn. Hatch fills are not drawn; the
rough outline the parser keeps of a hatch is shown only when asked for.

## Sheets: one L-section at a time

A drawing set often holds many sheets in one file (the one this was built on holds eight alignment-plan-and-long-section
sheets side by side). Cut one sheet out and the extractor works on that sheet alone:

```bash
uv run bridge-keyplan sheets "set.dxf"                        # the sheets found, by the number each writes on itself
uv run bridge-keyplan sheets "set.dxf" --sheet 1 --keyplans   # cut sheet 1 out, split it into parts, run the extractor on its plan
```

```text
output/sheets/<drawing>/sheet_1/
  sheet_1.dxf                 the sheet as a real DXF of its own: the drafter's entities, layers, styles and blocks
  part_<n>_<kind>.dxf         each part as a DXF of its own (plan, L-section, key plan, legend, notes, title block, table)
  all_sheets.png              every sheet found, numbered, the chosen one marked
  sheet_parts.png             the sheet with every item coloured by the part it belongs to, and each part outlined
  part_<n>_<kind>.png         each part on its own
  parts.json                  each part: its name, why it is called that, its box, how many items it holds
  keyplans/                   with --keyplans: the key plans, index and audit, made from the sheet's plan part
```

**Finding sheets.** A sheet is the repeated big frame with the most inside it, outermost where frames are nested; frames
drawn as one outline or as four lines both count. A drawing with no such frame is one sheet. The number is the one the
drawing writes for the sheet (`profiles/sheets.json` holds the pattern).

**Finding parts.** Everything visible inside a sheet's drawing area is thickened by 1.4 times the drawing's median text
height; what touches is one block, and a box drawn round things holds them. A long line that would join two real blocks
(an outline wrapped round several boxes) is held out of the grouping. Each block is then named from its layers (a block
made of profile layers is the L-section), its words (a heading may be spread out: "L E G E N D S") and its shape (ruled
cells with text are a table, a title block or a legend; linework that is not ruled is a plan), and `parts.json` says
which of those decided it. Every visible item lands in exactly one part, so nothing is lost and nothing counted twice.
The words are in `profiles/sheets.json`; nothing in the code names a drawing.

**Why the extractor reads the plan part.** A sheet's long section carries its own copy of every structure label and a
straight frame line those labels point at. Read as a whole, 53 of the 88 structures found across eight sheets were
anchored on that frame line, so their key plans were a bare straight track. Read from the plan part alone, every structure
anchors on the plan's track, and the bridges that pass every check except the grade posts rose from 10 to 36.

**Limits.** Boxes that share their edges stay one block (notes and a title block in one ruled row are "Notes · Title
block"). A key plan that touches the plan is carved out only if its own frame holds its heading. The extractor reads grade
posts from the plan; a sheet that carries its grades in the L-section, as this one does, shows `No grade post near the
bridge` until the L-section is read for them.

## Section-by-section reading by the vision model

```bash
uv run bridge-keyplan sections "drawing.dxf" --around BR_75        # the bridge's section and one each side
uv run bridge-keyplan sections "drawing.dxf" --from 20000 --to 26000
```

The line is cut into 300 m chainage sections, each drawn with chainage running to the right. For every section the model
gets the section in detail, the previous and next sections as context images, the text written there, the engine's own
reading to check, and what it found in the section before. Its answers are kept only when the drawing writes them and
when they are the right kind of thing: a curve point is not a bridge, a boundary mark is not a grade. Each section's reading
is set against the engine's (bridges, grade posts and which side each grade is on), stored in `section-review.json`, and
disagreements become suggestions on the affected bridges. Readings are cached, so a stopped run carries on where it left off, and `section-review.json` is kept as the walk goes.
Budget about a minute per section; `--workers 4` reads four unbroken stretches at once (memory passes between neighbours
inside a stretch and starts afresh where one ends), which cuts the wait to about a quarter. `--bridges` reads every section
that holds a bridge instead of every 300 m of the line.

```bash
uv run bridge-keyplan sections "drawing.dxf" --bridges --workers 4 --out output/v4      # then: audit
uv run bridge-keyplan sections "drawing.dxf" --curves-only --workers 4 --out output/v4  # every curve box
uv run bridge-keyplan sections "drawing.dxf" --curves-only --around BR_75               # the curves under one bridge
```

**Curve boxes** get their own close view: a box can stand far from the track, outside what a section view shows. The view is
turned so the box's text reads level and shows a little more than the engine reads, so a row the engine missed would show.
The model says which text rows make up the box; each row must be written in the drawing. Those rows are read with the
engine's own patterns and compared field by field (`curve-review.json`): a value that differs, or one only the model read,
is reported, and a bridge on that curve gets it as a suggestion to accept or dismiss.

In the page, **Read sections with VLM** reads the section before the bridge and then the bridge's own.

## A drawing with a different convention

1. Run `inspect`. The last section lists label shapes that carry a chainage but were not read as structures.
2. If bridges are hiding in there, copy the idea below into a JSON file and pass `--profile my.json`.

```json
{
  "name": "my-railway",
  "extend": {
    "identity_patterns": ["\\bSTRUKTUR\\s+(?P<id>\\d+)"],
    "chainage_patterns": [{"form": "value", "regex": "\\bPK\\s+(?P<value>\\d+)"}]
  }
}
```

`extend` adds to the defaults in `src/bridge_keyplan/profiles/default.json`; a top-level key replaces one.
Tuning values go under `"tuning"` and are mostly in text heights, because a drawing's units can't be trusted.

## Vision model (optional)

`export --ai` asks the NVIDIA NIM model about review items only, at about 45 s each. Put `NVIDIA_API_KEY` in `.env` (see
`.env.example`). It sends each review crop to NVIDIA. Its answer is shown as an opinion: it can't move geometry or
confirm a bridge, and rows or numbers that aren't in the drawing are dropped.

See `docs/ARCHITECTURE.md` for how it works and `docs/KEYPLAN_REPORT.md` for the audit and results.
