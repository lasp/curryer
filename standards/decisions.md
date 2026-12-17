# Decisions

Choices settled in curryer's reviews, for a reviewer to cite and not ask about again. Each is
provisional until a person confirms it.

### D-001 · Lunar geometry is a direction vector, not azimuth and elevation

_2026-09, pr-0186 · medley56 asked, changed as asked · status: **provisional**_

The Moon's position relative to an instrument is a unit vector in the instrument's
field-of-view frame, with its angular radius and distance. Callers derive any mission's
azimuth and elevation from it.

### D-002 · Geometry callers name the fields they want

_2026-10, pr-0188 · mmaclay asked, changed as asked · status: **provisional**_

The caller names the fields, and curryer computes only what they need. A mission's own set of
fields lives in that mission's code, not in curryer's defaults.

### D-003 · A replaced public name stays as a deprecated alias

_2025-12, pr-0089 · maxineofficial asked, changed as asked · status: **provisional**_

A renamed public function keeps its old name, marked deprecated, so that downstream code gets
time to move. How long an alias stays is not settled (#96).
