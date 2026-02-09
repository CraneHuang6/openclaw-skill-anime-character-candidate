#!/usr/bin/env python3

import argparse
import base64
import concurrent.futures
import copy
import datetime
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qs, quote, urlparse

import requests
from bs4 import BeautifulSoup


SKILL_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = SKILL_ROOT / "config.json"
DEFAULT_ENV_FILE = Path.home() / ".openclaw" / "credentials" / "anime-character-candidate.env"
URL_RE = re.compile(r"^https?://", re.IGNORECASE)
DANBOORU_POST_RE = re.compile(
    r"https?://(?:www\.)?danbooru\.donmai\.us/(?:posts|post/show)/(\d+)",
    re.IGNORECASE,
)
YANDE_POST_RE = re.compile(r"^/post/show/(\d+)$", re.IGNORECASE)
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


DEFAULT_CONFIG: Dict[str, Any] = {
    "request": {
        "timeout_seconds": 20,
        "max_attempts": 3,
        "backoff_base_seconds": 1.0,
    },
    "defaults": {
        "topk": 5,
        "user_agent": "anime-character-candidate/1.0",
    },
    "providers": {
        "trace_moe": {"enabled": True, "max_matches": 5},
        "saucenao": {"enabled": True, "numres": 8, "min_similarity": 45.0},
        "iqdb": {"enabled": True, "min_similarity": 35.0, "max_hits": 8},
        "ascii2d": {"enabled": False, "max_hits": 5},
        "anilist": {"enabled": True, "cast_limit": 20},
        "danbooru": {"enabled": True, "max_posts": 8},
        "yande": {"enabled": True, "max_posts": 5, "max_tag_checks": 40},
        "gelbooru": {"enabled": True, "max_posts": 5},
    },
    "policy": {
        "trace_high": 0.90,
        "trace_mid": 0.75,
        "source_high": 80.0,
        "source_mid": 60.0,
        "require_title_agreement": True,
        "require_consensus_providers": 1,
        "cold_start_window_days": 30,
        "weak_evidence_policy": "abstain",
    },
    "vision_fallback": {
        "mode": "off",
        "model": "gpt-4.1-mini",
        "max_confidence": 55,
        "timeout_seconds": 25,
    },
}


class RequestClient:
    def __init__(self, timeout: float, max_attempts: int, backoff_base: float, user_agent: str):
        self.timeout = timeout
        self.max_attempts = max(1, int(max_attempts))
        self.backoff_base = max(0.0, float(backoff_base))
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent})

    def request(self, method: str, url: str, retry_statuses: Optional[Set[int]] = None, **kwargs: Any) -> requests.Response:
        statuses = RETRYABLE_STATUS if retry_statuses is None else retry_statuses
        last_error: Optional[Exception] = None

        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self.session.request(method=method, url=url, timeout=self.timeout, **kwargs)
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self.max_attempts:
                    raise
                time.sleep(self.backoff_base * (2 ** (attempt - 1)))
                continue

            if response.status_code in statuses and attempt < self.max_attempts:
                time.sleep(self.backoff_base * (2 ** (attempt - 1)))
                continue

            return response

        if last_error:
            raise last_error
        raise RuntimeError("request failed without response")


class QueryInput:
    def __init__(self, raw: str, is_url: bool, resolved: str, file_name: Optional[str], file_bytes: Optional[bytes]):
        self.raw = raw
        self.is_url = is_url
        self.resolved = resolved
        self.file_name = file_name
        self.file_bytes = file_bytes


def deep_merge(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in update.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def to_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on", "y"}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def confidence_level(confidence: int) -> str:
    if confidence <= 39:
        return "low"
    if confidence <= 69:
        return "medium"
    return "high"


def is_url(value: str) -> bool:
    return bool(URL_RE.match(value))


def canonical_url(url: str) -> str:
    if not url:
        return url
    if url.startswith("//"):
        return f"https:{url}"
    return url


def humanize_tag(tag: str) -> str:
    text = tag.replace("_", " ").strip()
    words = []
    for token in text.split():
        if token.islower() and token.isalpha():
            words.append(token.capitalize())
        else:
            words.append(token)
    return " ".join(words)


def candidate_key(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def choose_title(data: Dict[str, Any]) -> Optional[str]:
    for key in ("title", "eng_name", "material", "source", "created_at"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def parse_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def load_runtime_env() -> None:
    env_file_raw = os.getenv("ANIME_CHARACTER_CANDIDATE_ENV_FILE")
    env_file = Path(env_file_raw).expanduser() if env_file_raw else DEFAULT_ENV_FILE
    if not env_file.exists() or not env_file.is_file():
        return

    allowed_keys = {
        "SAUCENAO_API_KEY",
        "TRACE_MOE_API_KEY",
        "OPENAI_API_KEY",
        "A2D_ENABLED",
        "REQUEST_TIMEOUT_SEC",
        "TOPK_DEFAULT",
        "VISION_FALLBACK_MODE",
        "VISION_MODEL",
    }

    try:
        with env_file.open("r", encoding="utf-8") as f:
            for line in f:
                item = line.strip()
                if not item or item.startswith("#"):
                    continue
                if item.startswith("export "):
                    item = item[len("export ") :].strip()
                if "=" not in item:
                    continue
                key, value = item.split("=", 1)
                key = key.strip()
                if key not in allowed_keys:
                    continue
                value = value.strip().strip("\"").strip("'")
                if key and key not in os.environ and value:
                    os.environ[key] = value
    except OSError:
        return


def load_config() -> Dict[str, Any]:
    config = copy.deepcopy(DEFAULT_CONFIG)

    if CONFIG_PATH.exists():
        try:
            with CONFIG_PATH.open("r", encoding="utf-8") as f:
                user_config = json.load(f)
            if isinstance(user_config, dict):
                deep_merge(config, user_config)
        except (OSError, json.JSONDecodeError):
            pass

    timeout_env = os.getenv("REQUEST_TIMEOUT_SEC")
    if timeout_env:
        config["request"]["timeout_seconds"] = parse_float(timeout_env, config["request"]["timeout_seconds"])

    topk_env = os.getenv("TOPK_DEFAULT")
    if topk_env:
        config["defaults"]["topk"] = max(1, parse_int(topk_env, config["defaults"]["topk"]))

    a2d_env = os.getenv("A2D_ENABLED")
    if a2d_env:
        config["providers"]["ascii2d"]["enabled"] = to_bool(a2d_env)

    vision_mode_env = os.getenv("VISION_FALLBACK_MODE")
    if vision_mode_env in {"off", "auto", "force"}:
        config["vision_fallback"]["mode"] = vision_mode_env

    vision_model_env = os.getenv("VISION_MODEL")
    if vision_model_env:
        config["vision_fallback"]["model"] = vision_model_env.strip()

    return config


def normalize_input(image_value: str) -> QueryInput:
    if is_url(image_value):
        return QueryInput(raw=image_value, is_url=True, resolved=image_value, file_name=None, file_bytes=None)

    file_path = Path(image_value).expanduser().resolve()
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"image file not found: {file_path}")

    file_bytes = file_path.read_bytes()
    if not file_bytes:
        raise ValueError(f"image file is empty: {file_path}")

    return QueryInput(
        raw=image_value,
        is_url=False,
        resolved=str(file_path),
        file_name=file_path.name,
        file_bytes=file_bytes,
    )


def trace_scene_search(query: QueryInput, config: Dict[str, Any], client: RequestClient) -> Tuple[Dict[str, Any], List[str]]:
    warnings: List[str] = []
    provider_cfg = config["providers"]["trace_moe"]

    if not provider_cfg.get("enabled", True):
        return {
            "provider": "trace.moe",
            "status": "skipped",
            "reason": "disabled",
        }, warnings

    headers: Dict[str, str] = {}
    trace_key = os.getenv("TRACE_MOE_API_KEY")
    if trace_key:
        headers["x-trace-key"] = trace_key

    params = {"anilistInfo": ""}
    endpoint = "https://api.trace.moe/search"

    try:
        if query.is_url:
            params["url"] = query.resolved
            response = client.request("GET", endpoint, params=params, headers=headers)
        else:
            files = {"image": (query.file_name or "image.jpg", query.file_bytes or b"", "application/octet-stream")}
            response = client.request("POST", endpoint, params=params, files=files, headers=headers)
    except requests.RequestException as exc:
        return {
            "provider": "trace.moe",
            "status": "error",
            "reason": "network_error",
            "detail": str(exc),
        }, warnings

    if response.status_code != 200:
        status_reason = "error"
        if response.status_code == 429:
            status_reason = "rate_limited"
        elif response.status_code == 402:
            status_reason = "quota_or_concurrency_limit"
        warnings.append(f"trace.moe status={response.status_code}")
        return {
            "provider": "trace.moe",
            "status": status_reason,
            "http_status": response.status_code,
        }, warnings

    try:
        payload = response.json()
    except json.JSONDecodeError:
        warnings.append("trace.moe returned non-JSON response")
        return {
            "provider": "trace.moe",
            "status": "error",
            "reason": "invalid_json",
        }, warnings

    results = payload.get("result") or []
    if not results:
        return {
            "provider": "trace.moe",
            "status": "no_match",
            "frame_count": payload.get("frameCount"),
        }, warnings

    max_matches = max(1, parse_int(provider_cfg.get("max_matches"), 5))
    matches: List[Dict[str, Any]] = []

    for item in results[:max_matches]:
        anilist = item.get("anilist")
        anilist_id: Optional[int] = None
        anilist_title: Optional[str] = None

        if isinstance(anilist, dict):
            anilist_id = parse_int(anilist.get("id"), 0) or None
            titles = anilist.get("title") or {}
            if isinstance(titles, dict):
                anilist_title = titles.get("romaji") or titles.get("native") or titles.get("english")
        elif isinstance(anilist, int):
            anilist_id = anilist

        similarity = parse_float(item.get("similarity"), 0.0)
        matches.append(
            {
                "anilist_id": anilist_id,
                "anilist_title": anilist_title,
                "episode": item.get("episode"),
                "from": item.get("from"),
                "to": item.get("to"),
                "at": item.get("at"),
                "similarity": round(similarity, 6),
                "preview": {
                    "video": item.get("video"),
                    "image": item.get("image"),
                },
            }
        )

    top = matches[0]
    return {
        "provider": "trace.moe",
        "status": "ok",
        "frame_count": payload.get("frameCount"),
        "anilist_id": top.get("anilist_id"),
        "anilist_title": top.get("anilist_title"),
        "episode": top.get("episode"),
        "from": top.get("from"),
        "to": top.get("to"),
        "at": top.get("at"),
        "similarity": top.get("similarity"),
        "preview": top.get("preview"),
        "matches": matches,
    }, warnings


def saucenao_source_search(query: QueryInput, config: Dict[str, Any], client: RequestClient) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[str]]:
    warnings: List[str] = []
    provider_cfg = config["providers"]["saucenao"]

    if not provider_cfg.get("enabled", True):
        record = {"provider": "saucenao", "status": "skipped", "reason": "disabled", "hit_count": 0, "hits": []}
        return record, [], warnings

    api_key = os.getenv("SAUCENAO_API_KEY")
    if not api_key:
        record = {"provider": "saucenao", "status": "skipped", "reason": "missing_api_key", "hit_count": 0, "hits": []}
        warnings.append("SauceNAO skipped: missing SAUCENAO_API_KEY")
        return record, [], warnings

    params = {
        "output_type": 2,
        "api_key": api_key,
        "numres": max(1, parse_int(provider_cfg.get("numres"), 8)),
    }

    try:
        if query.is_url:
            params["url"] = query.resolved
            response = client.request("POST", "https://saucenao.com/search.php", params=params)
        else:
            files = {"file": (query.file_name or "image.jpg", query.file_bytes or b"", "application/octet-stream")}
            response = client.request("POST", "https://saucenao.com/search.php", params=params, files=files)
    except requests.RequestException as exc:
        record = {
            "provider": "saucenao",
            "status": "error",
            "reason": "network_error",
            "detail": str(exc),
            "hit_count": 0,
            "hits": [],
        }
        return record, [], warnings

    if response.status_code == 403:
        warnings.append("SauceNAO blocked or invalid key (403), fallback to IQDB")
        return {
            "provider": "saucenao",
            "status": "blocked_or_invalid_key",
            "http_status": 403,
            "hit_count": 0,
            "hits": [],
        }, [], warnings

    if response.status_code == 429:
        warnings.append("SauceNAO rate limited (429), fallback to IQDB")
        return {
            "provider": "saucenao",
            "status": "rate_limited",
            "http_status": 429,
            "hit_count": 0,
            "hits": [],
        }, [], warnings

    if response.status_code != 200:
        warnings.append(f"SauceNAO status={response.status_code}, fallback to IQDB")
        return {
            "provider": "saucenao",
            "status": "error",
            "http_status": response.status_code,
            "hit_count": 0,
            "hits": [],
        }, [], warnings

    try:
        payload = response.json()
    except json.JSONDecodeError:
        warnings.append("SauceNAO returned non-JSON response")
        return {
            "provider": "saucenao",
            "status": "error",
            "reason": "invalid_json",
            "hit_count": 0,
            "hits": [],
        }, [], warnings

    header = payload.get("header") or {}
    min_similarity = parse_float(provider_cfg.get("min_similarity"), 45.0)
    hits: List[Dict[str, Any]] = []

    for item in payload.get("results") or []:
        item_header = item.get("header") or {}
        item_data = item.get("data") or {}
        similarity = parse_float(item_header.get("similarity"), 0.0)

        if similarity < min_similarity:
            continue

        urls = [canonical_url(url) for url in (item_data.get("ext_urls") or []) if isinstance(url, str)]
        hit = {
            "provider": "saucenao",
            "service": item_header.get("index_name"),
            "similarity": round(similarity, 2),
            "score": round(clamp(similarity, 0.0, 100.0), 2),
            "title": choose_title(item_data),
            "urls": urls,
            "thumbnail": item_header.get("thumbnail"),
        }
        hit["danbooru_post_ids"] = sorted(set(extract_danbooru_post_ids(urls)))
        hit["yande_post_ids"] = sorted(set(extract_yande_post_ids(urls)))
        hit["gelbooru_post_ids"] = sorted(set(extract_gelbooru_post_ids(urls)))
        hits.append(hit)

    hits.sort(key=lambda h: h.get("score") or 0.0, reverse=True)
    status = "ok" if hits else "no_match"

    record = {
        "provider": "saucenao",
        "status": status,
        "limits": {
            "short_remaining": header.get("short_remaining"),
            "long_remaining": header.get("long_remaining"),
        },
        "hit_count": len(hits),
        "hits": hits,
    }
    return record, hits, warnings


def extract_danbooru_post_ids(urls: List[str]) -> List[int]:
    ids: List[int] = []
    for url in urls:
        normalized = canonical_url(url)
        match = DANBOORU_POST_RE.search(normalized)
        if match:
            ids.append(parse_int(match.group(1), 0))
    return [post_id for post_id in ids if post_id > 0]


def extract_yande_post_ids(urls: List[str]) -> List[int]:
    ids: List[int] = []
    for url in urls:
        normalized = canonical_url(url)
        parsed = urlparse(normalized)
        if not parsed.netloc.lower().endswith("yande.re"):
            continue
        match = YANDE_POST_RE.match(parsed.path or "")
        if match:
            ids.append(parse_int(match.group(1), 0))
    return [post_id for post_id in ids if post_id > 0]


def extract_gelbooru_post_ids(urls: List[str]) -> List[int]:
    ids: List[int] = []
    for url in urls:
        normalized = canonical_url(url)
        parsed = urlparse(normalized)
        if "gelbooru.com" not in parsed.netloc.lower():
            continue
        params = parse_qs(parsed.query)
        if (params.get("page", [""])[0] == "post") and (params.get("s", [""])[0] == "view"):
            ids.append(parse_int(params.get("id", ["0"])[0], 0))
    return [post_id for post_id in ids if post_id > 0]


def normalize_title_text(value: str) -> str:
    text = value.strip().lower()
    text = text.replace("_", " ")
    text = re.sub(r"[^a-z0-9\u3040-\u30ff\u3400-\u9fff\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def similarity_band(value: float, high: float, mid: float) -> str:
    if value >= high:
        return "high"
    if value >= mid:
        return "mid"
    return "low"


def iqdb_source_search(query: QueryInput, config: Dict[str, Any], client: RequestClient) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[str]]:
    warnings: List[str] = []
    provider_cfg = config["providers"]["iqdb"]

    if not provider_cfg.get("enabled", True):
        record = {"provider": "iqdb", "status": "skipped", "reason": "disabled", "hit_count": 0, "hits": []}
        return record, [], warnings

    data: Optional[Dict[str, str]] = None
    files: Optional[Dict[str, Tuple[str, bytes, str]]] = None

    if query.is_url:
        data = {"url": query.resolved}
    else:
        files = {"file": (query.file_name or "image.jpg", query.file_bytes or b"", "application/octet-stream")}

    try:
        response = client.request("POST", "https://iqdb.org/", data=data, files=files)
    except requests.RequestException as exc:
        record = {
            "provider": "iqdb",
            "status": "error",
            "reason": "network_error",
            "detail": str(exc),
            "hit_count": 0,
            "hits": [],
        }
        return record, [], warnings

    if response.status_code != 200:
        status = "error"
        if response.status_code == 429:
            status = "rate_limited"
        record = {
            "provider": "iqdb",
            "status": status,
            "http_status": response.status_code,
            "hit_count": 0,
            "hits": [],
        }
        warnings.append(f"IQDB status={response.status_code}")
        return record, [], warnings

    html = response.text
    soup = BeautifulSoup(html, "lxml")

    min_similarity = parse_float(provider_cfg.get("min_similarity"), 35.0)
    max_hits = max(1, parse_int(provider_cfg.get("max_hits"), 8))
    seen_urls: Set[str] = set()
    hits: List[Dict[str, Any]] = []

    for table in soup.select("div.pages table"):
        text = " ".join(table.stripped_strings)
        match = re.search(r"(\d+(?:\.\d+)?)%\s*similarity", text, flags=re.IGNORECASE)
        if not match:
            continue

        similarity = parse_float(match.group(1), 0.0)
        if similarity < min_similarity:
            continue

        anchor = table.find("a", href=True)
        if not anchor:
            continue

        link = canonical_url(anchor.get("href", "").strip())
        if not link:
            continue

        if link in seen_urls:
            continue
        seen_urls.add(link)

        img = table.find("img")
        title = None
        if img is not None:
            title = img.get("title") or img.get("alt")

        service = "iqdb"
        for td in table.find_all("td"):
            td_text = td.get_text(" ", strip=True)
            if any(keyword in td_text.lower() for keyword in ["danbooru", "gelbooru", "konachan", "yande", "sankaku", "anime-pictures", "zerochan", "e-shuushuu"]):
                service = td_text
                break

        hit = {
            "provider": "iqdb",
            "service": service,
            "similarity": round(similarity, 2),
            "score": round(clamp(similarity, 0.0, 100.0), 2),
            "title": title,
            "urls": [link],
            "thumbnail": None,
        }
        hit["danbooru_post_ids"] = sorted(set(extract_danbooru_post_ids(hit["urls"])))
        hit["yande_post_ids"] = sorted(set(extract_yande_post_ids(hit["urls"])))
        hit["gelbooru_post_ids"] = sorted(set(extract_gelbooru_post_ids(hit["urls"])))
        hits.append(hit)

        if len(hits) >= max_hits:
            break

    hits.sort(key=lambda h: h.get("score") or 0.0, reverse=True)
    status = "ok" if hits else "no_match"
    record = {
        "provider": "iqdb",
        "status": status,
        "hit_count": len(hits),
        "hits": hits,
    }
    return record, hits, warnings


def ascii2d_source_search(query: QueryInput, config: Dict[str, Any], client: RequestClient) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[str]]:
    warnings: List[str] = []
    provider_cfg = config["providers"]["ascii2d"]

    if not provider_cfg.get("enabled", False):
        record = {"provider": "ascii2d", "status": "skipped", "reason": "disabled", "hit_count": 0, "hits": []}
        return record, [], warnings

    if not query.is_url:
        record = {
            "provider": "ascii2d",
            "status": "skipped",
            "reason": "url_only_fallback",
            "hit_count": 0,
            "hits": [],
        }
        return record, [], warnings

    search_url = f"https://ascii2d.net/search/url/{quote(query.resolved, safe='')}"

    try:
        response = client.request("GET", search_url)
    except requests.RequestException as exc:
        record = {
            "provider": "ascii2d",
            "status": "error",
            "reason": "network_error",
            "detail": str(exc),
            "hit_count": 0,
            "hits": [],
        }
        return record, [], warnings

    if response.status_code == 403:
        warnings.append("ascii2d blocked (403)")
        record = {
            "provider": "ascii2d",
            "status": "blocked",
            "http_status": 403,
            "hit_count": 0,
            "hits": [],
        }
        return record, [], warnings

    if response.status_code != 200:
        record = {
            "provider": "ascii2d",
            "status": "error",
            "http_status": response.status_code,
            "hit_count": 0,
            "hits": [],
        }
        warnings.append(f"ascii2d status={response.status_code}")
        return record, [], warnings

    soup = BeautifulSoup(response.text, "lxml")
    links: List[str] = []
    max_hits = max(1, parse_int(provider_cfg.get("max_hits"), 5))

    for anchor in soup.select("a[href]"):
        href = canonical_url(anchor.get("href", "").strip())
        if not href:
            continue
        if "ascii2d.net" in href:
            continue
        if href.startswith("javascript:"):
            continue
        if href in links:
            continue
        links.append(href)
        if len(links) >= max_hits:
            break

    hits: List[Dict[str, Any]] = []
    for idx, link in enumerate(links):
        pseudo_score = max(15.0, 35.0 - idx * 3.0)
        hit = {
            "provider": "ascii2d",
            "service": "ascii2d",
            "similarity": None,
            "score": round(pseudo_score, 2),
            "title": None,
            "urls": [link],
            "thumbnail": None,
        }
        hit["danbooru_post_ids"] = sorted(set(extract_danbooru_post_ids(hit["urls"])))
        hit["yande_post_ids"] = sorted(set(extract_yande_post_ids(hit["urls"])))
        hit["gelbooru_post_ids"] = sorted(set(extract_gelbooru_post_ids(hit["urls"])))
        hits.append(hit)

    status = "ok" if hits else "no_match"
    record = {
        "provider": "ascii2d",
        "status": status,
        "hit_count": len(hits),
        "hits": hits,
    }
    return record, hits, warnings


def source_search(query: QueryInput, config: Dict[str, Any], client: RequestClient) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, str]], List[str]]:
    warnings: List[str] = []
    all_hits: List[Dict[str, Any]] = []
    providers: List[Dict[str, Any]] = []
    fallbacks: List[Dict[str, str]] = []

    sauce_record, sauce_hits, sauce_warnings = saucenao_source_search(query, config, client)
    warnings.extend(sauce_warnings)
    providers.append(sauce_record)
    all_hits.extend(sauce_hits)

    need_iqdb = len(sauce_hits) == 0
    if need_iqdb:
        reason = sauce_record.get("status", "unknown")
        fallbacks.append({"from": "saucenao", "to": "iqdb", "reason": reason})
        iqdb_record, iqdb_hits, iqdb_warnings = iqdb_source_search(query, config, client)
        warnings.extend(iqdb_warnings)
        providers.append(iqdb_record)
        all_hits.extend(iqdb_hits)
    else:
        providers.append({"provider": "iqdb", "status": "skipped", "reason": "not_needed", "hit_count": 0, "hits": []})

    ascii_enabled = bool(config["providers"]["ascii2d"].get("enabled", False))
    need_ascii = ascii_enabled and len(all_hits) == 0

    if need_ascii:
        prev_status = providers[-1].get("status", "unknown")
        fallbacks.append({"from": "iqdb", "to": "ascii2d", "reason": prev_status})
        ascii_record, ascii_hits, ascii_warnings = ascii2d_source_search(query, config, client)
        warnings.extend(ascii_warnings)
        providers.append(ascii_record)
        all_hits.extend(ascii_hits)
    else:
        status = "skipped"
        reason = "disabled" if not ascii_enabled else "not_needed"
        providers.append({"provider": "ascii2d", "status": status, "reason": reason, "hit_count": 0, "hits": []})

    all_hits.sort(key=lambda h: h.get("score") or 0.0, reverse=True)

    sources = {
        "providers": providers,
        "best_hits": all_hits,
    }
    return sources, all_hits, fallbacks, warnings


def fetch_danbooru_posts(source_hits: List[Dict[str, Any]], config: Dict[str, Any], client: RequestClient) -> Tuple[List[Dict[str, Any]], List[str]]:
    warnings: List[str] = []
    if not config["providers"]["danbooru"].get("enabled", True):
        return [], warnings

    post_to_similarities: Dict[int, List[float]] = {}
    post_to_links: Dict[int, Set[str]] = {}

    for hit in source_hits:
        score = parse_float(hit.get("score"), 0.0)
        for post_id in hit.get("danbooru_post_ids") or []:
            if post_id <= 0:
                continue
            post_to_similarities.setdefault(post_id, []).append(score)
            for url in hit.get("urls") or []:
                post_to_links.setdefault(post_id, set()).add(canonical_url(url))

    max_posts = max(1, parse_int(config["providers"]["danbooru"].get("max_posts"), 8))
    post_ids = sorted(post_to_similarities.keys())[:max_posts]
    posts: List[Dict[str, Any]] = []

    for post_id in post_ids:
        endpoint = f"https://danbooru.donmai.us/posts/{post_id}.json"
        try:
            response = client.request("GET", endpoint)
        except requests.RequestException as exc:
            warnings.append(f"Danbooru request failed for post {post_id}: {exc}")
            continue

        if response.status_code != 200:
            warnings.append(f"Danbooru status={response.status_code} for post {post_id}")
            continue

        try:
            payload = response.json()
        except json.JSONDecodeError:
            warnings.append(f"Danbooru invalid JSON for post {post_id}")
            continue

        character_tags = [tag for tag in (payload.get("tag_string_character") or "").split() if tag]
        copyright_tags = [tag for tag in (payload.get("tag_string_copyright") or "").split() if tag]

        posts.append(
            {
                "source_kind": "danbooru",
                "post_id": post_id,
                "post_url": f"https://danbooru.donmai.us/posts/{post_id}",
                "character_tags": character_tags,
                "copyright_tags": copyright_tags,
                "artist_tags": [tag for tag in (payload.get("tag_string_artist") or "").split() if tag],
                "max_source_similarity": max(post_to_similarities.get(post_id, [0.0])),
                "linked_source_urls": sorted(post_to_links.get(post_id, set())),
            }
        )

    return posts, warnings


def fetch_yande_posts(source_hits: List[Dict[str, Any]], config: Dict[str, Any], client: RequestClient) -> Tuple[List[Dict[str, Any]], List[str]]:
    warnings: List[str] = []
    provider_cfg = config["providers"].get("yande", {})
    if not provider_cfg.get("enabled", True):
        return [], warnings

    post_to_similarities: Dict[int, List[float]] = {}
    post_to_links: Dict[int, Set[str]] = {}
    for hit in source_hits:
        score = parse_float(hit.get("score"), 0.0)
        for post_id in hit.get("yande_post_ids") or []:
            if post_id <= 0:
                continue
            post_to_similarities.setdefault(post_id, []).append(score)
            for url in hit.get("urls") or []:
                post_to_links.setdefault(post_id, set()).add(canonical_url(url))

    max_posts = max(1, parse_int(provider_cfg.get("max_posts"), 5))
    max_tag_checks = max(1, parse_int(provider_cfg.get("max_tag_checks"), 40))
    post_ids = sorted(post_to_similarities.keys())[:max_posts]

    tag_type_cache: Dict[str, int] = {}
    records: List[Dict[str, Any]] = []

    for post_id in post_ids:
        endpoint = f"https://yande.re/post.json?tags=id:{post_id}&limit=1"
        try:
            response = client.request("GET", endpoint)
        except requests.RequestException as exc:
            warnings.append(f"yande request failed for post {post_id}: {exc}")
            continue

        if response.status_code != 200:
            warnings.append(f"yande status={response.status_code} for post {post_id}")
            continue

        try:
            payload = response.json()
        except json.JSONDecodeError:
            warnings.append(f"yande invalid JSON for post {post_id}")
            continue

        if not isinstance(payload, list) or not payload:
            continue

        post = payload[0] or {}
        tags_raw = str(post.get("tags") or "").split()
        if not tags_raw:
            continue

        character_tags: List[str] = []
        copyright_tags: List[str] = []

        for idx, token in enumerate(tags_raw):
            if idx >= max_tag_checks:
                break
            if token in tag_type_cache:
                tag_type = tag_type_cache[token]
            else:
                tag_type = -1
                tag_endpoint = f"https://yande.re/tag.json?name={quote(token, safe='')}"
                try:
                    tag_resp = client.request("GET", tag_endpoint)
                    if tag_resp.status_code == 200:
                        tag_data = tag_resp.json()
                        if isinstance(tag_data, list):
                            for entry in tag_data:
                                if entry.get("name") == token:
                                    tag_type = parse_int(entry.get("type"), -1)
                                    break
                except (requests.RequestException, json.JSONDecodeError):
                    tag_type = -1
                tag_type_cache[token] = tag_type

            if tag_type == 4:
                character_tags.append(token)
            elif tag_type == 3:
                copyright_tags.append(token)

        if not character_tags:
            continue

        records.append(
            {
                "source_kind": "yande",
                "post_id": post_id,
                "post_url": f"https://yande.re/post/show/{post_id}",
                "character_tags": sorted(set(character_tags)),
                "copyright_tags": sorted(set(copyright_tags)),
                "artist_tags": [],
                "max_source_similarity": max(post_to_similarities.get(post_id, [0.0])),
                "linked_source_urls": sorted(post_to_links.get(post_id, set())),
            }
        )

    return records, warnings


def fetch_gelbooru_posts(source_hits: List[Dict[str, Any]], config: Dict[str, Any], client: RequestClient) -> Tuple[List[Dict[str, Any]], List[str]]:
    warnings: List[str] = []
    provider_cfg = config["providers"].get("gelbooru", {})
    if not provider_cfg.get("enabled", True):
        return [], warnings

    post_to_similarities: Dict[int, List[float]] = {}
    post_to_links: Dict[int, Set[str]] = {}
    for hit in source_hits:
        score = parse_float(hit.get("score"), 0.0)
        for post_id in hit.get("gelbooru_post_ids") or []:
            if post_id <= 0:
                continue
            post_to_similarities.setdefault(post_id, []).append(score)
            for url in hit.get("urls") or []:
                post_to_links.setdefault(post_id, set()).add(canonical_url(url))

    max_posts = max(1, parse_int(provider_cfg.get("max_posts"), 5))
    post_ids = sorted(post_to_similarities.keys())[:max_posts]
    records: List[Dict[str, Any]] = []

    for post_id in post_ids:
        endpoint = f"https://gelbooru.com/index.php?page=post&s=view&id={post_id}"
        try:
            response = client.request("GET", endpoint)
        except requests.RequestException as exc:
            warnings.append(f"gelbooru request failed for post {post_id}: {exc}")
            continue

        if response.status_code != 200:
            warnings.append(f"gelbooru status={response.status_code} for post {post_id}")
            continue

        soup = BeautifulSoup(response.text, "lxml")
        character_tags: List[str] = []
        copyright_tags: List[str] = []

        for li in soup.select("li.tag-type-character a"):
            text = li.get_text(" ", strip=True)
            if text and text != "?":
                character_tags.append(text.replace(" ", "_"))

        for li in soup.select("li.tag-type-copyright a"):
            text = li.get_text(" ", strip=True)
            if text and text != "?":
                copyright_tags.append(text.replace(" ", "_"))

        if not character_tags:
            continue

        records.append(
            {
                "source_kind": "gelbooru",
                "post_id": post_id,
                "post_url": endpoint,
                "character_tags": sorted(set(character_tags)),
                "copyright_tags": sorted(set(copyright_tags)),
                "artist_tags": [],
                "max_source_similarity": max(post_to_similarities.get(post_id, [0.0])),
                "linked_source_urls": sorted(post_to_links.get(post_id, set())),
            }
        )

    return records, warnings


def fetch_strong_tag_evidence(source_hits: List[Dict[str, Any]], config: Dict[str, Any], client: RequestClient) -> Tuple[List[Dict[str, Any]], List[str]]:
    warnings: List[str] = []
    strong_records: List[Dict[str, Any]] = []

    danbooru_posts, danbooru_warnings = fetch_danbooru_posts(source_hits, config, client)
    warnings.extend(danbooru_warnings)
    strong_records.extend(danbooru_posts)

    yande_posts, yande_warnings = fetch_yande_posts(source_hits, config, client)
    warnings.extend(yande_warnings)
    strong_records.extend(yande_posts)

    gelbooru_posts, gelbooru_warnings = fetch_gelbooru_posts(source_hits, config, client)
    warnings.extend(gelbooru_warnings)
    strong_records.extend(gelbooru_posts)

    return strong_records, warnings


def fetch_anilist_cast(anilist_id: int, cast_limit: int, client: RequestClient) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if anilist_id <= 0:
        return [], "invalid_anilist_id"

    query = """
    query($id:Int,$perPage:Int){
      Media(id:$id,type:ANIME){
        id
        siteUrl
        title{romaji native english}
        characters(sort:ROLE,page:1,perPage:$perPage){
          nodes{
            name{full native}
            image{large}
          }
        }
      }
    }
    """

    payload = {
        "query": query,
        "variables": {"id": anilist_id, "perPage": max(1, cast_limit)},
    }

    try:
        response = client.request(
            "POST",
            "https://graphql.anilist.co",
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload, ensure_ascii=False),
        )
    except requests.RequestException as exc:
        return [], f"anilist_network_error:{exc}"

    if response.status_code != 200:
        return [], f"anilist_status_{response.status_code}"

    try:
        data = response.json()
    except json.JSONDecodeError:
        return [], "anilist_invalid_json"

    media = ((data.get("data") or {}).get("Media") or {})
    characters = (((media.get("characters") or {}).get("nodes")) or [])
    cast: List[Dict[str, Any]] = []

    for node in characters:
        name = node.get("name") or {}
        full_name = (name.get("full") or "").strip()
        native_name = (name.get("native") or "").strip()
        if not full_name and not native_name:
            continue

        cast.append(
            {
                "name_full": full_name or native_name,
                "name_native": native_name or None,
                "image": (node.get("image") or {}).get("large"),
                "media_site_url": media.get("siteUrl") or f"https://anilist.co/anime/{anilist_id}",
                "media_title": (media.get("title") or {}).get("romaji")
                or (media.get("title") or {}).get("native")
                or (media.get("title") or {}).get("english"),
            }
        )

    return cast, None


def fetch_anilist_meta(anilist_id: int, client: RequestClient) -> Tuple[Dict[str, Any], Optional[str]]:
    if anilist_id <= 0:
        return {}, "invalid_anilist_id"

    query = """
    query($id:Int){
      Media(id:$id,type:ANIME){
        id
        siteUrl
        status
        seasonYear
        title{romaji native english}
        startDate{year month day}
      }
    }
    """

    payload = {
        "query": query,
        "variables": {"id": anilist_id},
    }

    try:
        response = client.request(
            "POST",
            "https://graphql.anilist.co",
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload, ensure_ascii=False),
        )
    except requests.RequestException as exc:
        return {}, f"anilist_meta_network_error:{exc}"

    if response.status_code != 200:
        return {}, f"anilist_meta_status_{response.status_code}"

    try:
        data = response.json()
    except json.JSONDecodeError:
        return {}, "anilist_meta_invalid_json"

    media = ((data.get("data") or {}).get("Media") or {})
    if not media:
        return {}, "anilist_meta_empty"

    title = (media.get("title") or {}).get("romaji") or (media.get("title") or {}).get("native") or (media.get("title") or {}).get("english")
    start_date = media.get("startDate") or {}
    year = parse_int(start_date.get("year"), 0)
    month = parse_int(start_date.get("month"), 0)
    day = parse_int(start_date.get("day"), 0)

    start_date_iso = None
    try:
        if year > 0 and month > 0 and day > 0:
            start_date_iso = datetime.date(year, month, day).isoformat()
    except ValueError:
        start_date_iso = None

    return {
        "anilist_id": parse_int(media.get("id"), 0),
        "title": title,
        "site_url": media.get("siteUrl") or f"https://anilist.co/anime/{anilist_id}",
        "status": media.get("status"),
        "season_year": parse_int(media.get("seasonYear"), 0) or None,
        "start_date": start_date_iso,
    }, None


def build_direct_candidates(
    strong_tag_records: List[Dict[str, Any]],
    scene: Dict[str, Any],
    source_hits: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    by_tag: Dict[str, Dict[str, Any]] = {}

    provider_set = {hit.get("provider") for hit in source_hits if hit.get("provider")}
    provider_count = len(provider_set)
    scene_similarity_pct = parse_float(scene.get("similarity"), 0.0) * 100.0 if scene.get("status") == "ok" else 0.0

    for post in strong_tag_records:
        post_url = post.get("post_url")
        source_urls = post.get("linked_source_urls") or []
        max_source_similarity = parse_float(post.get("max_source_similarity"), 0.0)
        source_kind = str(post.get("source_kind") or "source")
        evidence_type = f"{source_kind}_character_tag"

        for raw_tag in post.get("character_tags") or []:
            key = candidate_key(raw_tag)
            if key not in by_tag:
                by_tag[key] = {
                    "raw_tag": raw_tag,
                    "display_name": humanize_tag(raw_tag),
                    "post_urls": set(),
                    "source_urls": set(),
                    "evidence_types": set([evidence_type, "reverse_source"]),
                    "copyright_tags": set(),
                    "max_source_similarity": 0.0,
                }

            entry = by_tag[key]
            entry["evidence_types"].add(evidence_type)
            if post_url:
                entry["post_urls"].add(post_url)
            for url in source_urls:
                entry["source_urls"].add(url)
            for copyright_tag in post.get("copyright_tags") or []:
                entry["copyright_tags"].add(copyright_tag)
            entry["max_source_similarity"] = max(entry["max_source_similarity"], max_source_similarity)

    candidates: List[Dict[str, Any]] = []

    for entry in by_tag.values():
        post_count = max(1, len(entry["post_urls"]))
        direct_tag_score = 72.0 + min(8.0, (post_count - 1) * 2.0)
        source_score = min(15.0, entry["max_source_similarity"] * 0.15)
        scene_score = min(10.0, scene_similarity_pct * 0.10)
        cross_source_bonus = 5.0 if provider_count >= 2 else 0.0

        confidence = int(round(clamp(direct_tag_score + source_score + scene_score + cross_source_bonus, 0.0, 100.0)))
        confidence = max(confidence, 70)

        evidence_links = sorted(entry["post_urls"] | entry["source_urls"])[:12]
        copyright_list = sorted(entry["copyright_tags"])
        why = (
            f"Danbooru 角色标签直接命中 {post_count} 个帖子，来源相似度最高 {entry['max_source_similarity']:.1f}%"
            f"，因此给出高置信候选。"
        )
        if copyright_list:
            why += f" 关联作品标签: {', '.join(copyright_list[:3])}。"

        candidates.append(
            {
                "name": entry["display_name"],
                "confidence": confidence,
                "confidence_level": confidence_level(confidence),
                "evidence_links": evidence_links,
                "evidence_types": sorted(entry["evidence_types"]),
                "why": why,
            }
        )

    candidates.sort(key=lambda x: x["confidence"], reverse=True)
    return candidates


def build_scene_candidates(
    scene: Dict[str, Any],
    source_hits: List[Dict[str, Any]],
    config: Dict[str, Any],
    client: RequestClient,
    topk: int,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    warnings: List[str] = []
    if scene.get("status") != "ok":
        return [], warnings

    if not config["providers"]["anilist"].get("enabled", True):
        return [], warnings

    cast_limit = max(1, parse_int(config["providers"]["anilist"].get("cast_limit"), 20))
    scene_candidates: List[Dict[str, Any]] = []
    if scene.get("anilist_id"):
        scene_candidates.append(
            {
                "anilist_id": scene.get("anilist_id"),
                "anilist_title": scene.get("anilist_title"),
                "similarity": scene.get("similarity"),
                "preview": scene.get("preview") or {},
            }
        )

    for match in scene.get("matches") or []:
        match_id = parse_int(match.get("anilist_id"), 0)
        if match_id <= 0:
            continue
        scene_candidates.append(
            {
                "anilist_id": match_id,
                "anilist_title": match.get("anilist_title"),
                "similarity": match.get("similarity"),
                "preview": match.get("preview") or {},
            }
        )

    # Deduplicate anime IDs while preserving order, then try best matches first.
    unique_scene_candidates: List[Dict[str, Any]] = []
    seen_ids: Set[int] = set()
    for item in scene_candidates:
        item_id = parse_int(item.get("anilist_id"), 0)
        if item_id <= 0 or item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        unique_scene_candidates.append(item)

    if not unique_scene_candidates:
        return [], warnings

    selected: Optional[Dict[str, Any]] = None
    cast: List[Dict[str, Any]] = []
    fallback_try_limit = min(3, len(unique_scene_candidates))

    for idx in range(fallback_try_limit):
        candidate_scene = unique_scene_candidates[idx]
        candidate_id = parse_int(candidate_scene.get("anilist_id"), 0)
        fetched_cast, cast_error = fetch_anilist_cast(candidate_id, cast_limit, client)
        if cast_error:
            warnings.append(cast_error)
        if fetched_cast:
            selected = candidate_scene
            cast = fetched_cast
            if idx > 0:
                warnings.append(
                    f"scene_cast_fallback_used: selected_anilist_id={candidate_id}"
                )
            break

    if not cast or selected is None:
        return [], warnings

    anilist_id = parse_int(selected.get("anilist_id"), 0)
    selected_similarity = parse_float(selected.get("similarity"), 0.0)
    selected_preview = selected.get("preview") or {}

    max_source_similarity = 0.0
    source_provider_set = set()
    for hit in source_hits:
        max_source_similarity = max(max_source_similarity, parse_float(hit.get("score"), 0.0))
        if hit.get("provider"):
            source_provider_set.add(hit.get("provider"))

    scene_similarity_pct = selected_similarity * 100.0
    scene_image = selected_preview.get("image")
    scene_video = selected_preview.get("video")
    media_url_default = f"https://anilist.co/anime/{anilist_id}"

    candidates: List[Dict[str, Any]] = []

    for idx, person in enumerate(cast[: max(topk, 1)]):
        rank_bonus = max(0.0, 14.0 - idx * 2.0)
        scene_score = min(35.0, scene_similarity_pct * 0.35)
        source_score = min(20.0, max_source_similarity * 0.20)
        cross_source_bonus = 4.0 if len(source_provider_set) >= 2 else 0.0

        confidence_raw = scene_score + source_score + rank_bonus + cross_source_bonus
        confidence = int(round(min(69.0, clamp(confidence_raw, 0.0, 100.0))))

        evidence_links = [person.get("media_site_url") or media_url_default]
        if scene_image:
            evidence_links.append(scene_image)
        if scene_video:
            evidence_links.append(scene_video)
        if person.get("image"):
            evidence_links.append(person["image"])

        display_name = person.get("name_full") or person.get("name_native") or "Unknown"
        why = (
            f"基于 trace.moe 场景匹配（相似度 {scene_similarity_pct:.1f}%）与 AniList 角色表保守推断，"
            f"当前缺少直接角色标签证据，因此置信度上限限定为 69。"
        )

        candidates.append(
            {
                "name": display_name,
                "confidence": confidence,
                "confidence_level": confidence_level(confidence),
                "evidence_links": list(dict.fromkeys([url for url in evidence_links if url])),
                "evidence_types": sorted(set(["scene_match", "anilist_cast"] + (["reverse_source"] if max_source_similarity > 0 else []))),
                "why": why,
            }
        )

    candidates.sort(key=lambda x: x["confidence"], reverse=True)
    return candidates, warnings


def merge_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}

    for candidate in candidates:
        key = candidate_key(candidate.get("name", ""))
        if not key:
            continue

        if key not in merged:
            merged[key] = {
                "name": candidate.get("name", ""),
                "confidence": parse_int(candidate.get("confidence"), 0),
                "confidence_level": candidate.get("confidence_level", "low"),
                "evidence_links": list(candidate.get("evidence_links") or []),
                "evidence_types": list(candidate.get("evidence_types") or []),
                "why": candidate.get("why", ""),
            }
            continue

        existing = merged[key]
        existing["confidence"] = max(parse_int(existing.get("confidence"), 0), parse_int(candidate.get("confidence"), 0))
        existing["confidence_level"] = confidence_level(parse_int(existing["confidence"], 0))

        links = list(existing.get("evidence_links") or []) + list(candidate.get("evidence_links") or [])
        types = list(existing.get("evidence_types") or []) + list(candidate.get("evidence_types") or [])

        existing["evidence_links"] = list(dict.fromkeys([link for link in links if link]))[:12]
        existing["evidence_types"] = sorted(set([item for item in types if item]))

        if candidate.get("why") and candidate.get("why") not in existing.get("why", ""):
            if existing.get("why"):
                existing["why"] = f"{existing['why']} {candidate['why']}"
            else:
                existing["why"] = candidate["why"]

    merged_list = list(merged.values())
    merged_list.sort(key=lambda x: x["confidence"], reverse=True)
    return merged_list


def collect_source_titles(source_hits: List[Dict[str, Any]], strong_records: List[Dict[str, Any]]) -> List[str]:
    titles: List[str] = []
    for hit in source_hits:
        title = hit.get("title")
        if isinstance(title, str) and title.strip():
            titles.append(title.strip())
    for record in strong_records:
        for value in record.get("copyright_tags") or []:
            if isinstance(value, str) and value.strip():
                titles.append(value.strip())
    return titles


def estimate_title_agreement(scene_title: Optional[str], source_titles: List[str]) -> bool:
    if not scene_title:
        return True
    if not source_titles:
        return True

    scene_norm = normalize_title_text(scene_title)
    if not scene_norm:
        return True
    scene_tokens = [token for token in scene_norm.split() if len(token) >= 3]

    for raw in source_titles:
        source_norm = normalize_title_text(raw)
        if not source_norm:
            continue
        if scene_norm in source_norm or source_norm in scene_norm:
            return True
        overlap = 0
        for token in scene_tokens:
            if token in source_norm:
                overlap += 1
        if overlap >= 2:
            return True
    return False


def is_cold_start(start_date_iso: Optional[str], cold_start_window_days: int) -> bool:
    if not start_date_iso:
        return False
    try:
        start_date = datetime.date.fromisoformat(start_date_iso)
    except ValueError:
        return False
    delta_days = (datetime.date.today() - start_date).days
    return 0 <= delta_days < max(0, cold_start_window_days)


def compute_evidence_strength(
    scene: Dict[str, Any],
    source_hits: List[Dict[str, Any]],
    strong_records: List[Dict[str, Any]],
    policy: Dict[str, Any],
    anilist_meta: Dict[str, Any],
) -> Dict[str, Any]:
    direct_tag_count = 0
    for item in strong_records:
        direct_tag_count += len(item.get("character_tags") or [])

    max_scene_similarity = 0.0
    if scene.get("status") == "ok":
        max_scene_similarity = parse_float(scene.get("similarity"), 0.0)

    max_source_similarity = 0.0
    provider_consensus_set: Set[str] = set()
    source_mid = parse_float(policy.get("source_mid"), 60.0)
    for hit in source_hits:
        score = parse_float(hit.get("score"), 0.0)
        max_source_similarity = max(max_source_similarity, score)
        if score >= source_mid and hit.get("provider"):
            provider_consensus_set.add(str(hit.get("provider")))

    scene_title = str(scene.get("anilist_title") or anilist_meta.get("title") or "").strip() or None
    source_titles = collect_source_titles(source_hits, strong_records)
    title_agreement = estimate_title_agreement(scene_title, source_titles)

    cold_start = is_cold_start(anilist_meta.get("start_date"), parse_int(policy.get("cold_start_window_days"), 30))

    trace_high = parse_float(policy.get("trace_high"), 0.90)
    trace_mid = parse_float(policy.get("trace_mid"), 0.75)
    source_high = parse_float(policy.get("source_high"), 80.0)

    return {
        "direct_tag_count": direct_tag_count,
        "max_scene_similarity": round(max_scene_similarity, 6),
        "max_scene_similarity_pct": round(max_scene_similarity * 100.0, 2),
        "max_source_similarity": round(max_source_similarity, 2),
        "provider_consensus": len(provider_consensus_set),
        "title_agreement": bool(title_agreement),
        "cold_start": bool(cold_start),
        "scene_band": similarity_band(max_scene_similarity, trace_high, trace_mid),
        "source_band": similarity_band(max_source_similarity, source_high, source_mid),
    }


def arbitrate_decision(
    evidence_strength: Dict[str, Any],
    policy: Dict[str, Any],
    weak_evidence_policy: str,
) -> Tuple[str, Optional[str]]:
    if parse_int(evidence_strength.get("direct_tag_count"), 0) > 0:
        return "accepted", None

    reasons: List[str] = []
    scene_band = evidence_strength.get("scene_band")
    source_band = evidence_strength.get("source_band")
    title_agreement = bool(evidence_strength.get("title_agreement"))
    provider_consensus = parse_int(evidence_strength.get("provider_consensus"), 0)
    require_title_agreement = bool(policy.get("require_title_agreement", True))
    require_consensus = max(0, parse_int(policy.get("require_consensus_providers"), 1))
    cold_start = bool(evidence_strength.get("cold_start"))

    if scene_band == "low":
        reasons.append("weak_scene_match")
    if source_band == "low":
        reasons.append("weak_source_match")
    if require_title_agreement and not title_agreement:
        reasons.append("cross_source_conflict")
    if provider_consensus < require_consensus:
        reasons.append("insufficient_evidence")
    if cold_start:
        reasons.insert(0, "new_show_lag_risk")

    if reasons:
        if weak_evidence_policy == "topn_low":
            return "low_confidence_candidates", reasons[0]
        return "abstained", reasons[0]

    return "accepted", None


def enforce_low_confidence(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    adjusted: List[Dict[str, Any]] = []
    for item in candidates:
        low_conf = min(parse_int(item.get("confidence"), 0), 39)
        entry = dict(item)
        entry["confidence"] = max(0, low_conf)
        entry["confidence_level"] = "low"
        why = str(entry.get("why") or "").strip()
        disclaimer = "当前证据不足，仅供参考。"
        if disclaimer not in why:
            entry["why"] = f"{why} {disclaimer}".strip()
        adjusted.append(entry)
    adjusted.sort(key=lambda x: x.get("confidence", 0), reverse=True)
    return adjusted


def guess_image_mime(path_value: str) -> str:
    lower = path_value.lower()
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith(".webp"):
        return "image/webp"
    if lower.endswith(".gif"):
        return "image/gif"
    return "image/jpeg"


def run_vision_model_fallback(
    query: QueryInput,
    topk: int,
    vision_mode: str,
    vision_model: str,
    confidence_cap: int,
    timeout_seconds: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[str]]:
    warnings: List[str] = []
    info: Dict[str, Any] = {
        "used": False,
        "provider": "openai",
        "model": vision_model,
        "confidence_cap": confidence_cap,
        "error": None,
    }

    if vision_mode == "off":
        return [], info, warnings

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        info["error"] = "missing_openai_api_key"
        warnings.append("vision_fallback skipped: missing OPENAI_API_KEY")
        return [], info, warnings

    if query.is_url:
        image_ref = query.resolved
    else:
        mime = guess_image_mime(query.file_name or query.resolved)
        encoded = base64.b64encode(query.file_bytes or b"").decode("ascii")
        image_ref = f"data:{mime};base64,{encoded}"

    schema = {
        "type": "object",
        "properties": {
            "candidates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "confidence": {"type": "number"},
                        "why": {"type": "string"},
                    },
                    "required": ["name", "confidence", "why"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["candidates"],
        "additionalProperties": False,
    }

    prompt = (
        "你是动漫角色识别助手。当前检索证据不足，请给出最多 "
        f"{topk} 个低置信角色候选（仅供参考）。"
        "不要给确定结论。confidence 取 0-100。"
    )

    payload = {
        "model": vision_model,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": image_ref},
                ],
            }
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "anime_candidates",
                "schema": schema,
                "strict": True,
            }
        },
        "max_output_tokens": 300,
    }

    try:
        response = requests.post(
            "https://api.openai.com/v1/responses",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            data=json.dumps(payload, ensure_ascii=False),
            timeout=timeout_seconds,
        )
    except requests.RequestException as exc:
        info["error"] = f"request_error:{exc}"
        return [], info, warnings

    if response.status_code != 200:
        info["error"] = f"status_{response.status_code}"
        return [], info, warnings

    try:
        data = response.json()
    except json.JSONDecodeError:
        info["error"] = "invalid_json"
        return [], info, warnings

    raw_text = data.get("output_text")
    if not raw_text:
        texts: List[str] = []
        for output_item in data.get("output") or []:
            for content_item in output_item.get("content") or []:
                if isinstance(content_item, dict):
                    text_value = content_item.get("text")
                    if isinstance(text_value, str) and text_value.strip():
                        texts.append(text_value)
        raw_text = texts[0] if texts else None

    if not raw_text:
        info["error"] = "empty_output"
        return [], info, warnings

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        info["error"] = "output_not_json"
        return [], info, warnings

    model_candidates = parsed.get("candidates") if isinstance(parsed, dict) else None
    if not isinstance(model_candidates, list):
        info["error"] = "schema_mismatch"
        return [], info, warnings

    candidates: List[Dict[str, Any]] = []
    for item in model_candidates[: max(1, topk)]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        conf = int(round(clamp(parse_float(item.get("confidence"), 0.0), 0.0, float(confidence_cap))))
        why = str(item.get("why") or "").strip()
        if "模型推断" not in why:
            why = f"{why} 模型推断，非索引证据，仅供参考。".strip()
        candidates.append(
            {
                "name": name,
                "confidence": conf,
                "confidence_level": confidence_level(conf),
                "evidence_links": [query.resolved],
                "evidence_types": ["vision_model_inference"],
                "why": why,
            }
        )

    info["used"] = True
    return candidates, info, warnings


def build_summary_lines(result: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    candidates = result.get("candidates") or []
    warnings = result.get("warnings") or []
    decision = result.get("decision") or "accepted"
    abstain_reason = result.get("abstain_reason")

    if decision == "abstained":
        lines.append("识别完成：当前证据不足，已执行保守拒答。")
        if abstain_reason:
            lines.append(f"拒答原因：{abstain_reason}。")
    elif candidates:
        top = candidates[0]
        lines.append(f"识别完成：共 {len(candidates)} 个角色候选，最高为 {top['name']}（{top['confidence']} / {top['confidence_level']}）。")
    else:
        lines.append("识别完成：未得到可用角色候选。")

    scene = result.get("scene") or {}
    if scene.get("status") == "ok":
        similarity_pct = parse_float(scene.get("similarity"), 0.0) * 100.0
        lines.append(
            f"场景检索：{scene.get('anilist_title') or scene.get('anilist_id') or '未知作品'}，"
            f"episode={scene.get('episode')}，scene similarity={similarity_pct:.1f}%。"
        )
    else:
        lines.append(f"场景检索：{scene.get('status', 'skipped')}。")

    providers = ((result.get("sources") or {}).get("providers") or [])
    if providers:
        provider_text = ", ".join([f"{p.get('provider')}:{p.get('status')}" for p in providers])
        lines.append(f"来源检索链路：{provider_text}。")

    evidence = result.get("evidence_strength") or {}
    if evidence:
        lines.append(
            f"证据概览：direct_tag={evidence.get('direct_tag_count')}，scene={evidence.get('max_scene_similarity_pct')}%，source={evidence.get('max_source_similarity')}。"
        )

    if warnings:
        lines.append(f"告警：{warnings[0]}")

    return lines[:4]


def build_error_output(query_value: str, mode: str, error: str) -> Dict[str, Any]:
    return {
        "query": {
            "input": query_value,
            "type": "unknown",
            "resolved": query_value,
        },
        "route": {
            "mode": mode,
            "parallel": mode == "auto",
            "scene_provider": "trace.moe",
            "source_chain": ["saucenao", "iqdb", "ascii2d"],
            "fallbacks": [],
        },
        "scene": {
            "provider": "trace.moe",
            "status": "skipped",
        },
        "sources": {
            "providers": [],
            "best_hits": [],
        },
        "decision": "abstained",
        "abstain_reason": "insufficient_evidence",
        "evidence_strength": {
            "direct_tag_count": 0,
            "max_scene_similarity": 0.0,
            "max_scene_similarity_pct": 0.0,
            "max_source_similarity": 0.0,
            "provider_consensus": 0,
            "title_agreement": True,
            "cold_start": False,
            "scene_band": "low",
            "source_band": "low",
        },
        "model_fallback": {
            "used": False,
            "provider": "openai",
            "model": None,
            "confidence_cap": None,
            "error": None,
        },
        "candidates": [],
        "warnings": [error],
    }


def run(
    mode: str,
    query: QueryInput,
    topk: int,
    config: Dict[str, Any],
    client: RequestClient,
    weak_evidence_policy: str,
    vision_fallback_mode: str,
    cold_start_window_days: int,
) -> Dict[str, Any]:
    warnings: List[str] = []
    fallbacks: List[Dict[str, str]] = []

    scene_result: Dict[str, Any] = {"provider": "trace.moe", "status": "skipped"}
    sources: Dict[str, Any] = {"providers": [], "best_hits": []}
    source_hits: List[Dict[str, Any]] = []

    if mode == "auto":
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            future_scene = executor.submit(trace_scene_search, query, config, client)
            future_source = executor.submit(source_search, query, config, client)

            try:
                scene_result, scene_warnings = future_scene.result()
                warnings.extend(scene_warnings)
            except Exception as exc:  # pragma: no cover
                warnings.append(f"scene_search_failed:{exc}")
                scene_result = {"provider": "trace.moe", "status": "error", "reason": "exception"}

            try:
                sources, source_hits, fallbacks, source_warnings = future_source.result()
                warnings.extend(source_warnings)
            except Exception as exc:  # pragma: no cover
                warnings.append(f"source_search_failed:{exc}")
                sources = {"providers": [], "best_hits": []}
                source_hits = []

    elif mode == "scene_search":
        scene_result, scene_warnings = trace_scene_search(query, config, client)
        warnings.extend(scene_warnings)
        sources = {
            "providers": [
                {"provider": "saucenao", "status": "skipped", "reason": "mode_scene_search", "hit_count": 0, "hits": []},
                {"provider": "iqdb", "status": "skipped", "reason": "mode_scene_search", "hit_count": 0, "hits": []},
                {"provider": "ascii2d", "status": "skipped", "reason": "mode_scene_search", "hit_count": 0, "hits": []},
            ],
            "best_hits": [],
        }

    elif mode == "source_search":
        sources, source_hits, fallbacks, source_warnings = source_search(query, config, client)
        warnings.extend(source_warnings)
        scene_result = {"provider": "trace.moe", "status": "skipped", "reason": "mode_source_search"}

    else:
        raise ValueError(f"unsupported mode: {mode}")

    strong_records, strong_warnings = fetch_strong_tag_evidence(source_hits, config, client)
    warnings.extend(strong_warnings)

    direct_candidates = build_direct_candidates(strong_records, scene_result, source_hits)
    candidates = direct_candidates
    scene_candidates: List[Dict[str, Any]] = []

    if not candidates:
        scene_candidates, scene_candidate_warnings = build_scene_candidates(scene_result, source_hits, config, client, topk)
        warnings.extend(scene_candidate_warnings)
        candidates = scene_candidates

    anilist_meta: Dict[str, Any] = {}
    anilist_id = parse_int(scene_result.get("anilist_id"), 0)
    if anilist_id > 0:
        anilist_meta, anilist_meta_error = fetch_anilist_meta(anilist_id, client)
        if anilist_meta_error:
            warnings.append(anilist_meta_error)
        elif anilist_meta:
            scene_result["anilist_meta"] = anilist_meta

    policy = copy.deepcopy(config.get("policy") or {})
    policy["cold_start_window_days"] = max(0, cold_start_window_days)
    evidence_strength = compute_evidence_strength(scene_result, source_hits, strong_records, policy, anilist_meta)
    decision, abstain_reason = arbitrate_decision(evidence_strength, policy, weak_evidence_policy)

    if decision == "accepted":
        candidates = direct_candidates if direct_candidates else scene_candidates
    elif decision == "low_confidence_candidates":
        base_candidates = scene_candidates if scene_candidates else candidates
        candidates = enforce_low_confidence(base_candidates)
    else:
        candidates = []

    if decision in {"accepted", "low_confidence_candidates"} and not candidates:
        decision = "abstained"
        abstain_reason = abstain_reason or "insufficient_evidence"

    vision_cfg = config.get("vision_fallback") or {}
    vision_model = str(vision_cfg.get("model") or "gpt-4.1-mini")
    vision_conf_cap = max(1, parse_int(vision_cfg.get("max_confidence"), 55))
    vision_timeout = parse_float(vision_cfg.get("timeout_seconds"), 25.0)
    model_fallback_info: Dict[str, Any] = {
        "used": False,
        "provider": "openai",
        "model": vision_model,
        "confidence_cap": vision_conf_cap,
        "error": None,
    }

    if decision == "abstained" and vision_fallback_mode in {"auto", "force"}:
        model_candidates, model_info, model_warnings = run_vision_model_fallback(
            query=query,
            topk=topk,
            vision_mode=vision_fallback_mode,
            vision_model=vision_model,
            confidence_cap=vision_conf_cap,
            timeout_seconds=vision_timeout,
        )
        warnings.extend(model_warnings)
        model_fallback_info = model_info
        if model_info.get("used") and model_candidates:
            decision = "model_fallback"
            candidates = model_candidates

    merged = merge_candidates(candidates)
    merged = merged[: max(1, topk)]

    for candidate in merged:
        candidate["confidence"] = int(clamp(parse_int(candidate.get("confidence"), 0), 0, 100))
        candidate["confidence_level"] = confidence_level(candidate["confidence"])

    result = {
        "query": {
            "input": query.raw,
            "type": "url" if query.is_url else "file",
            "resolved": query.resolved,
        },
        "route": {
            "mode": mode,
            "parallel": mode == "auto",
            "scene_provider": "trace.moe",
            "source_chain": ["saucenao", "iqdb", "ascii2d"],
            "fallbacks": fallbacks,
            "weak_evidence_policy": weak_evidence_policy,
            "vision_fallback_mode": vision_fallback_mode,
        },
        "scene": scene_result,
        "sources": sources,
        "decision": decision,
        "abstain_reason": abstain_reason,
        "evidence_strength": evidence_strength,
        "model_fallback": model_fallback_info,
        "candidates": merged,
        "warnings": list(dict.fromkeys([warning for warning in warnings if warning])),
    }

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Anime character candidate search via trace.moe + reverse image engines")
    parser.add_argument("--image", required=True, help="Local image path or image URL")
    parser.add_argument("--mode", choices=["auto", "scene_search", "source_search"], default="auto")
    parser.add_argument("--topk", type=int, default=None, help="Top-K candidates to return")
    parser.add_argument("--weak-evidence-policy", choices=["abstain", "topn_low"], default=None)
    parser.add_argument("--vision-fallback", choices=["off", "auto", "force"], default=None)
    parser.add_argument("--cold-start-window-days", type=int, default=None)
    parser.add_argument("--json-only", action="store_true", help="Print JSON only")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_runtime_env()
    config = load_config()

    topk = args.topk if args.topk is not None else max(1, parse_int(config["defaults"].get("topk"), 5))
    default_policy = str((config.get("policy") or {}).get("weak_evidence_policy") or "abstain")
    weak_evidence_policy = args.weak_evidence_policy or default_policy
    if weak_evidence_policy not in {"abstain", "topn_low"}:
        weak_evidence_policy = "abstain"

    default_vision_mode = str((config.get("vision_fallback") or {}).get("mode") or "off")
    vision_fallback_mode = args.vision_fallback or default_vision_mode
    if vision_fallback_mode not in {"off", "auto", "force"}:
        vision_fallback_mode = "off"

    default_cold_start_days = parse_int((config.get("policy") or {}).get("cold_start_window_days"), 30)
    cold_start_window_days = args.cold_start_window_days if args.cold_start_window_days is not None else default_cold_start_days
    cold_start_window_days = max(0, cold_start_window_days)

    user_agent = str(config["defaults"].get("user_agent") or "anime-character-candidate/1.0")
    timeout = parse_float(config["request"].get("timeout_seconds"), 20.0)
    max_attempts = parse_int(config["request"].get("max_attempts"), 3)
    backoff_base = parse_float(config["request"].get("backoff_base_seconds"), 1.0)

    client = RequestClient(timeout=timeout, max_attempts=max_attempts, backoff_base=backoff_base, user_agent=user_agent)

    try:
        query = normalize_input(args.image)
        result = run(
            mode=args.mode,
            query=query,
            topk=topk,
            config=config,
            client=client,
            weak_evidence_policy=weak_evidence_policy,
            vision_fallback_mode=vision_fallback_mode,
            cold_start_window_days=cold_start_window_days,
        )
    except Exception as exc:
        result = build_error_output(args.image, args.mode, str(exc))

    print(json.dumps(result, ensure_ascii=False, indent=2))

    if not args.json_only:
        lines = build_summary_lines(result)
        if lines:
            print("\n摘要:")
            for line in lines:
                print(f"- {line}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
