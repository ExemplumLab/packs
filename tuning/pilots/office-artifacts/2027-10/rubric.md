# Office Artifacts — Rubric v2027-10

Pilot pack for structured slide-deck editing. It measures whether a small model can make exact,
valid edits to an existing `.pptx` artifact through deterministic tools.

## Categories

- `content` — replace slide titles or body bullets from a written brief.
- `notes` — replace or clear speaker notes.
- `reorder` — move slides to a requested position while preserving content.
- `mixed` — combine content, notes, and slide-order operations.

## Scoring

A case passes when the final exported `deck.pptx` opens cleanly and its ordered slide titles,
body bullet lines, and speaker notes match the expected brief after whitespace normalization.
Missing, corrupt, or extra/missing slides fail. There is no LLM judge and no visual/aesthetic
scoring; layout quality and rendering are out of scope.

## Provenance and limits

All decks and briefs are synthetic and authored for this pilot. The environment exposes only
`list_slides`, `set_slide_text`, `set_notes`, and `move_slide`; no network, clock, or randomness.
Pilot content is unpublished and must not be trained on.
