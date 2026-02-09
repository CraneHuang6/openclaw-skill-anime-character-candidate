---
name: anime-character-candidate
description: Detect likely anime character candidates from a single anime screenshot or illustration using online reverse-image APIs. Use when the user asks to identify anime characters, find source links for anime images, run scene-level anime screenshot search (trace.moe), run source-level reverse search (SauceNAO with IQDB/ascii2d fallback), or return character candidates with confidence and evidence links.
---

# Anime Character Candidate

Identify anime character candidates from one image using online evidence-first routing.

## Quick Start

Run default auto mode:

```bash
python3 scripts/character_search.py --image /path/to/image.jpg --mode auto --topk 5
```

Run scene-only mode:

```bash
python3 scripts/character_search.py --image /path/to/image.jpg --mode scene_search --topk 5
```

Run source-only mode:

```bash
python3 scripts/character_search.py --image /path/to/image.jpg --mode source_search --topk 5
```

Run with policy controls:

```bash
python3 scripts/character_search.py \
  --image /path/to/image.jpg \
  --mode auto \
  --weak-evidence-policy abstain \
  --vision-fallback off \
  --cold-start-window-days 30
```

## Workflow

Follow this fixed flow:

1. Normalize input as local file path or URL.
2. Route by mode:
   - `scene_search`: call trace.moe only.
   - `source_search`: call SauceNAO, then fallback to IQDB, then optional ascii2d.
   - `auto`: run scene search and source search in parallel.
3. Enhance source hits:
   - Parse Danbooru links from reverse-image results.
   - Fetch Danbooru post JSON and extract `tag_string_character` and `tag_string_copyright`.
4. Build candidates:
   - Prefer direct character tags from Danbooru as strong evidence.
   - If no direct tag and trace.moe has AniList ID, fetch cast list from AniList and output conservative TopN candidates.
5. Run Result Arbitration Layer:
   - Classify trace/source confidence bands.
   - Decide `accepted` vs `abstained` vs `low_confidence_candidates`.
   - Enter cold-start mode for newly aired anime without direct tags.
6. Score candidates with a 0-100 confidence model.
7. Return JSON and a short Chinese summary.

## Output Contract

Return top-level JSON keys:

- `query`
- `route`
- `scene`
- `sources`
- `decision`
- `abstain_reason`
- `evidence_strength`
- `model_fallback`
- `candidates`
- `warnings`

Return each `candidates[*]` with:

- `name`
- `confidence`
- `confidence_level`
- `evidence_links`
- `evidence_types`
- `why`

## Confidence Policy

Use this policy:

1. Direct Danbooru character tags are strongest evidence.
2. Scene match and source similarity provide supporting evidence.
3. Compute final confidence as:
   - `final = clamp(direct_tag_score + source_score + scene_score + cross_source_bonus, 0, 100)`
4. Cap confidence at `69` when no direct character tag evidence exists.
5. Map levels as:
   - `0-39` -> `low`
   - `40-69` -> `medium`
   - `70-100` -> `high`

## Environment Variables

Use these env vars when needed:

- `SAUCENAO_API_KEY`: SauceNAO API key.
- `TRACE_MOE_API_KEY`: optional trace.moe key.
- `OPENAI_API_KEY`: optional; only required when `vision_fallback` is enabled.
- `A2D_ENABLED`: set `1/true/on` to enable ascii2d fallback.
- `REQUEST_TIMEOUT_SEC`: request timeout override.
- `TOPK_DEFAULT`: default candidate count.
- `VISION_FALLBACK_MODE`: override fallback mode (`off|auto|force`).
- `VISION_MODEL`: override vision model name.

For local convenience, the script auto-loads variables from:

- `~/.openclaw/credentials/anime-character-candidate.env`

## Quality Rules

Apply these quality rules:

1. Do not output high confidence without direct character tag evidence.
2. Preserve source evidence links and why-text for every candidate.
3. Keep fallback-visible warnings for rate limits, 403 blocks, and provider failures.
4. Do not fail hard when one provider fails; continue with fallback chain.
5. Default to abstain when evidence is weak (`trace < 0.75` or `source < 60` without direct tags).
6. Only output high confidence when direct booru character tags exist.

## Files

- `scripts/character_search.py`: main router and providers.
- `config.example.json`: runtime defaults and thresholds.
- `references/api-notes.md`: API endpoint notes and response fields.
