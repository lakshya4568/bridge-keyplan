# Key plan revamp: audit and results

Measured on `Revised Working Plan Alignment (JRU_RDG) 4.dxf`, 297 structures.

## 1. What the previous version did not meet

| Requirement | Previous state |
|---|---|
| Horizontal, consistent layout | Not met. Default kept the drawing's own orientation, so plans were diagonal or vertical. |
| One bridge per plan | Not met. 206 of 297 plans had another bridge in frame. Only a warning was raised. |
| No markers | Not met. A magenta ring was added to every plan. |
| Standard template | Not met. Each plan was a crop with a title. |
| Gradient | Not done. Gradient posts were never read. |
| Elevation and height | Partly. Levels written in a label were read; none were shown as a table or related to the track. |
| Curve details | Not done. Curve boxes appeared only if they fell inside the crop. |
| Boundaries as a requirement | Not checked. |
| Annotation layout | Not done. Source text was kept where drafted. |
| Validation | Partly. Checked file integrity and frame contents, not engineering content or overlaps. |

## 2. Root causes

1. **Cropping was the wrong model.** Selection was by rectangle, so anything inside came along. No zoom setting could fix
   that. The fix was to compose each plan from classified geometry and read facts.
2. **Gradient and curves were never modelled.** The drawing holds them as grade posts and curve boxes. Nothing read them.
3. **Text kept its drafted position.** Labels fan around a route, so a horizontal sheet needs them set afresh.

## 3. What changed

| New module | Purpose |
|---|---|
| `engdata.py` | Reads grade posts, grade segments, curve boxes, curve points, stations |
| `roles.py` | Classifies linework as track, boundary or bridge symbol |
| `keyplan.py` | Composes a sheet: window, scale, geometry by role, all annotation |
| `sheetio.py` | Writes DXF, PNG, SVG, PDF; validates the written file and the engineering facts |
| `profiles/keyplan_template.json` | The reusable template: page, regions, text sizes, zoom, layers |

The crop route remains as `--mode crop`. Bridge detection is unchanged.

The template comes from the project's own key plans (Bridge No.7A, RUB 5A) and the three supplied references. No published
RDSO key plan standard was available, so none is claimed.

## 4. How isolation works

- Geometry reaches a sheet only through a role. Tracks and boundaries are shared; symbols belong to one bridge.
- A symbol prim is used only if it is nearer to this bridge's anchor than to any other. 171 neighbouring prims were skipped.
- Symbol layers are learned from the drawing: linework concentrated at located bridges (`bridge notation` 96%, `Abutment` 92%).
- All text is written fresh from this bridge's record, so another bridge's label can't carry over. The validator confirms
  it by reading the DXF for other bridge numbers.
- Strokes running across a sheet on a track-named layer are rejected: 305 across 34 plans. These included a neighbour's
  symbol on BR.NO.56, found by inspection.

## 5. Gradient, elevation and curvature

**Source.** Gradient comes from grade posts in this DXF. No separate longitudinal section file exists in this input.

**Grade posts.** Read by following lines: label, stem, apex, each arm, the text on that arm. 607 of 682 posts traced; 657
complete. A value can't come from a neighbouring post.

**Sequence.** A physical line is followed by value continuity, because written line names change along the route: one post's
forward value equals the next post's back value.

**Cross-checks.** 585 of 655 segments had both ends agreeing before level checks. Where posts disagree, written levels decide
only if they clearly back one value. Otherwise both values are printed with CHECK. Nothing is estimated to fill a gap.

**Levels.** Written levels are marked WRITTEN. RL at the bridge is interpolated between two written post levels, marked
DERIVED, with the sum stored in `extract.json`.

**Hand check, BR.NO.60 (CH 40681.354).** Source post: `F 151.31`, CH 40660 to 40940, RL 708.367 to 706.512. Plan shows the same.
Derived RL 708.226; manual calculation 708.2255.

**Curves.** A box is tied to its points when written length matches: 142 of 169 curves within 1 m. The other 27 are not shown.
Track geometry is drawn as it is in the source. Rotation changes the view, never the shape.

## 6. Orientation and zoom

- The sheet turns to the chord of the track through the bridge. Chainage rising right is verified on each plan.
- Window half-length starts at 180 m, or 3x bridge length if longer. It grows to at most 300 m when the bridge is on or near a curve.
- Scale is the largest from the template's list that fits the window and the corridor, then the window fills the page.
- Results: 1:1000 (181), 1:1250 (21), 1:1500 (65), 1:2000 (14), 1:2500 (10), 1:3000 (5), 1:4000 (1).

## 7. Validation results

| Result | Plans |
|---|---|
| Passed every check | **165** |
| Needs review | **125** |
| Failed | **7** |

Across all 297: 0 text overlaps, 0 clipped text, 0 DXF audit errors, 0 portrait sheets, 0 right-to-left sheets, 0 other bridge
numbers on a sheet. 44 plans use the template's bridge marker because no symbol was found at the anchor (informational).

## 8. Needing manual review

Plans can carry more than one reason.

| Reason | Plans | Meaning |
|---|---|---|
| Gradient posts disagree | 130 rows | Written values differ and levels don't settle it. Both are printed with CHECK. |
| Detection not confirmed | 54 | Bridge record already in the review queue |
| Change-point label left out | 20 | No space in the band; the value is kept in `extract.json` |
| No number written | 19 | Structures with no bridge number |
| No levels | 6 | No level found for this chainage |

**Failed, 7.** No gradient could be tied to these: `BR_35A`, `BR_41_CH343090`, `BR_59_CH280623`, and four unlabelled candidates.

## Vision model

Tested live with `nvidia/nemotron-3.5-super-vl-120b-a12b` on 3 review items, about 45 s each. Two gave usable answers. One
reply was invalid JSON and was handled as a failure. Not used for grades, which are read deterministically.

## Not verified

- Files have not been opened in AutoCAD.
- Only 1 bridge was hand-checked in full, and about 30 plans by eye.
- Only this drawing has been through the composed route.
- `SOURCE_DEFAULT_LAYER_CLUSTER` symbols (94) can be partial.
- North assumes the drawing's +Y.
