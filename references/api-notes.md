# API Notes

## trace.moe
- Endpoint: `https://api.trace.moe/search`
- Mode:
  - GET with `url=<image_url>&anilistInfo`
  - POST multipart with `image=@file` and `anilistInfo`
- Useful fields:
  - `result[*].anilist.id`
  - `result[*].anilist.title`
  - `result[*].episode`
  - `result[*].from`, `result[*].to`, `result[*].at`
  - `result[*].similarity`
  - `result[*].video`, `result[*].image`

## SauceNAO
- Endpoint: `https://saucenao.com/search.php`
- Key params:
  - `output_type=2`
  - `api_key=<SAUCENAO_API_KEY>`
  - `numres=<n>`
  - `url=<image_url>` or multipart `file=@file`
- Useful fields:
  - `header.short_remaining`, `header.long_remaining`
  - `results[*].header.similarity`
  - `results[*].header.index_name`
  - `results[*].data.ext_urls`

## IQDB
- Endpoint: `https://iqdb.org/`
- Request:
  - multipart `file=@file` or form `url=<image_url>`
- Response:
  - HTML page; parse "Possible match" blocks and `% similarity` text.

## Danbooru
- Post endpoint: `https://danbooru.donmai.us/posts/<id>.json`
- Useful fields:
  - `tag_string_character`
  - `tag_string_copyright`
  - `tag_string_artist`
  - `source`

## AniList GraphQL
- Endpoint: `https://graphql.anilist.co`
- Query by anime media ID to fetch cast list.
- Useful fields:
  - `Media(id:<id>, type:ANIME).characters.nodes[].name.full`
  - `Media(...).characters.nodes[].name.native`
