# Architecture

## Why it is built this way

Three facts about real corridor drawings shaped the design. All three were measured on a 419 MB drawing.

- **Size.** 94% of that file sat in two layers, and it has 1.16 M entities. Loading it as a DOM is not an option on
  8 GB, so a streaming reader builds a columnar model in about 14 s and 0.4 GB.
- **The header lies.** `$INSUNITS` said inches and the coordinates were metres. Scale is measured by comparing written
  chainages with distances between located bridges, and the median over 267 pairs was 0.9999994.
- **Text is in pieces.** One label was commonly three to five TEXT entities. Patterns only work after the rows are rebuilt.

## Flow

```text
DXF ─ dxfstream ─► model (geometry columns, texts, byte ranges)
                     │
         textlines ──┤ rows rebuilt from fragments
         network ────┤ alignments from connectivity and smoothness
         semantics ──┤ profile patterns read each row
         detect ─────┤ leader tracing → anchors → identity → scale → review status
                     ▼
              Bridge records ─ overrides (user corrections)
                     │
         frame ──────┤ oriented boundary per bridge
         subdoc ─────┤ small real DXF cut from the source bytes
         render ─────┤ PNG / SVG / PDF, clipped
         clip ───────┤ editable DXF, trimmed
         pipeline ───┘ batch, validation, manifest, reports
```

`vlm.py` (optional opinion) and `server.py` + `static/index.html` (review page) sit on top.

## Key decisions

**The leader decides where a bridge is.** A label is rarely at the bridge. The tracer starts from linework at the label
and walks connected entities to the track, and the foot on the track is the anchor. The same walk separates labels in a
fan, which sit one line pitch apart and can't be told apart by spacing.

**An alignment is found, not named.** Connected linework is grouped per layer and scored by length and by how sharply it
turns. Tracks turn at almost none of their joints; walls and land boundaries turn at most. The length floor also scales with
text height, because a straight leader is smooth too.

**Identity is number plus place.** Numbers repeat across lines, and a detail strip can repeat a bridge elsewhere on the
sheet. Same number with close chainage is one bridge, and the main view is primary. Same number at a different chainage
stays two records and is flagged. Every merge decision is written to `review-report.json`.

**Evidence is cross-checked.** From each bridge the tool walks along the track by the written chainage difference to its
neighbours and measures how far the walk lands from them. This flags typing errors and bad anchors without layer names.
Gaps in a running number sequence are reported as well.

**Extracts come from original bytes.** `subdoc.py` writes a small DXF from the source byte ranges: original handles, styles
and block definitions. Only blocks that window references keep their bodies.

**A key plan is composed, not cropped.** `roles.py` decides what each prim is, `engdata.py` reads gradient and curve facts,
and `keyplan.py` builds a `Sheet` of lines and texts on one template. `--mode crop` keeps the older extract. See
`KEYPLAN_REPORT.md`.

**Selecting, cropping and trimming are different things (crop mode).** Selection uses true geometry through the spatial index. Visual
output is clipped when drawn. The DXF is trimmed on the entities themselves: lines and polylines cut at the edge, bulges and
arcs stay arcs on the same circle, circles become arcs, crossing blocks are exploded and cut, hatches are intersected, text
stays whole or goes. Splines and ellipses are approximated when cut. Anything that can't be trimmed is kept whole and listed
in `clip.unclipped`. Output stays in source coordinates, so a DXF can be laid back over the master.

**AI gives opinions only.** Every coordinate, cut and file comes from the deterministic engine. The tool works fully with no
key.

## Traceability

Each DXF entity carries `KEYPLAN_TRACE` XDATA with its source handle, and `trace.json` maps source handles to output handles.
`manifest.json` records the source SHA-256, frame, checks and settings for each extract.

## Validation per extract

Frame checks: anchor, label and leader inside; readable text at the suggested scale; neighbours in view.
DXF checks after reopening the written file: zero audit errors, no LINE or LWPOLYLINE vertex outside the frame, expected
layers present. A failed extract is reported by name and does not stop the batch.

## Judging a run: audit, readings and curve boxes

Three modules, none of which changes a key plan on its own.

- `audit.py` reads a finished run folder (manifest, index, review report, section and curve readings, configuration) and
  writes `audit-report.json` and `AUDIT.md`. Every check in the manifest has a role from `profiles/audit.json` (hard, data,
  context, style, confirm); a failed hard check fails the key plan, a failed data check sends it to "needs data", and only
  confirm checks remain for a plan to be "ready to confirm". A check that is only a consequence of another (no track means no
  symbol, no posts, no boundary) is told under its cause. Derived gaps come from the sheet's recorded facts (how far the track
  turns, whether a curve table was drawn), from the engine's own review status, and from the independent readings.
- `readings.py` holds the light, pure summaries of those readings (agreement rates, curve box counts), so the audit needs no
  drawing and no model.
- `curveboxes.py` gives each curve data box its own close view, turned so its text reads level, because boxes stand far from
  the track, outside what a section view shows. The model names the rows that make up the box; each must be written in the
  drawing. They are read with the engine's own patterns and compared field by field. Boxes the engine parsed wrongly show up
  here: two boxes standing side by side with interleaved rows used to swap fields, and `engdata.read_curves` now gives each row
  to the nearest heading above it in whose column it stands.

A reading made before is found by where it was made (section, view, prompt, model) without drawing the pictures again, so a
run stopped by a sleeping laptop or a timeout carries on where it left off and retries only what failed.

## The DXF view

`dxfview.py` answers one question for the page: what is inside this window at this zoom. The parsed model is columnar
(vertices, one row per primitive), so one pass when the page first asks gives every primitive's bounding box, and a window
is a vectorised overlap test rather than a scan of geometry. What is found is cut to what the screen can show: primitives
smaller than a pixel are left out, polylines of more than a few vertices are thinned to about a third of a pixel
(Douglas-Peucker), single points appear only when zoomed in, and a window still over budget keeps the largest first
(`truncated` in the answer says so). Hatches are held back unless asked for, because the parser keeps only a rough boundary.

The answer is one binary block (`encode` and `decode`): a JSON header, the vertices as float32 relative to the window's
centre (so precision survives a drawing far from the origin), and the path offsets, ordered by colour so the page strokes
each colour once. A primitive's colour is its own index when it has one, else its layer's; very dark indices are lifted so
they show on the dark ground. The page builds one `Path2D` per colour and redraws it by changing the canvas transform alone,
so panning and zooming never loop over vertices; it asks again only when the view leaves the window it holds or the zoom
changes by about 40%. The overlay (bridge markers, the selected key plan's window) is the overview's own code.

`READ_KINDS` in `dxfstream.py` names the entity types `emit` turns into geometry or text; any other type is counted in the
inventory and shown as not read. Keep it in step with `emit`.

## Sheets and their parts

`sheets.py` finds the sheets of a drawing set and the parts of one sheet; `sheetviz.py` draws them. Both work from the
columnar model and `DxfView`'s bounding boxes, so they cost a few seconds on a million primitives.

- **Sheets.** Candidate frames are closed axis-aligned rectangles (one outline, or four lines that meet). Each is scored by
  what lies wholly inside it, frames are clustered by size, and the cluster of repeated frames with the most inside wins,
  preferring several sheets over one enclosure that holds them all. Nested borders collapse to the outermost; the
  innermost one that still holds the content is the drawing area.
- **Parts.** Visible primitives and texts in the drawing area (the frame, however drawn, is left out) are thickened with
  shapely and unioned; each connected piece is a block. Texts are oriented rectangles from their height, length and anchor.
  Closed boxes are filled, so what floats inside one is grouped with its frame. Long lines are held back and rejoin only if
  they touch fewer than two real blocks, so an outline round several boxes cannot fuse them. Specks join a block beside them
  or are dropped. Naming runs from strong evidence to weak: a key plan's heading and size, profile layers, ruled boxes with
  title-block, legend or notes words, long-section words, ruled cells with text, unruled linework. The evidence is kept on
  the part. All the thresholds are in `profiles/sheets.json`, scaled by the drawing's own text height.
- **Separating.** `entities_in` and `entities_by_part` choose top-level entities by where most of what they draw lies, and
  `write_dxf` cuts them from the source by byte range (`subdoc.py`), so the result is a real DXF with the drafter's own
  layers, styles and blocks. Re-reading a cut sheet gives exactly the primitives and texts its frame held.

- **Reading.** `bridge-keyplan sheets --keyplans` runs the extractor on the plan part's DXF, not on the whole sheet: the long
  section repeats the structure labels and holds a straight frame line the leaders can end on, which pulled most anchors off
  the track. Opening a whole sheet in the review page still detects on the whole sheet.

Hatches matter here: the parser used to take a hatch's seed point and pattern numbers as outline, which made hatches span
hundreds of thousands of units and cross every sheet. `_hatch_loops` reads only the boundary loops (lines, arcs, ellipses,
splines and polylines; clockwise arcs store complementary angles in DXF), and the model cache version moved to 2.

## Known limits

- Gradient comes from the grade posts drawn in the DXF. No separate longitudinal section file is read.
- It reads plan views. A drawing that is purely a longitudinal profile has no plan to extract.
- A structure with no label is found only when its symbol is on a layer the profile names.
- A label with no leader gets an estimated position and always goes to review.
- Bridges found only in a detail strip use that strip as their primary view.
- Text widths are estimated, so frames carry a margin. SHX fonts may fall back to a system font when rendering.
- MLEADER and 3D solids are kept or dropped by bounding box, not trimmed.
- Previews take seconds, not milliseconds, because they render real geometry.
- The API has no authentication. It binds to localhost, and the job and session state are in memory.
