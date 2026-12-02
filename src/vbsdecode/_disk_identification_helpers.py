from __future__ import annotations

import re
from collections.abc import Sequence

from .adfw_identification import (
    AdfwIndex,
    AdfwMatch,
    compute_adfw_track_signatures,
    load_or_build_adfw_index,
)
from .amigados_verify import UNKNOWN_DISK_LABEL, normalize_disk_label
from .console_colors import _paint
from .constants import SECTORS_PER_TRACK
from .floppy_restore import ChecksumTrackVariant, DecodedSector

_ADFW_BASE_SIMILARITY_THRESHOLD = 0.55
_ADFW_AMBIGUITY_TOP_MATCH_LIMIT = 15
_ADFW_SCENE_SPLIT = " - "
_ADFW_NUMERIC_PREFIX_PATTERN = re.compile(r"^\d+$")
# A space-separated number is a catalog prefix ("379 yogi-greatescape") unless a
# parenthesised TOSEC field follows, as in the numeric title "1869 (1993)(Max Design)".
_ADFW_CATALOG_PREFIX_PATTERN = re.compile(r"^\d{2,}(?:[_-]+|\s+(?!\())")
_ADFW_DISK_SUFFIX_PATTERN = re.compile(r"\s*-\s*(?:dysk[_\s]*(\d+)|(\d+)\s*dysk)\s*$", re.IGNORECASE)
_ADFW_WORD_PATTERN = re.compile(r"[A-Za-z]+")
_ADFW_CATALOG_ACRONYMS = frozenset({"adf", "aga", "cd", "cd32", "ecs", "hd", "ks", "ntsc", "ocs", "pal", "pd"})
# TOSEC-style descriptions carry a parenthesised release year, e.g. "(1994)" or
# "(1993-04-05)" (and "(19xx)" when the year is unknown). Technical aliases only
# ever carry disk-count parentheses such as "(2-3)" or numeric ids like "(1069)".
_ADFW_TOSEC_YEAR_PATTERN = re.compile(r"\((?:19|20)(?:\d\d|xx)")
# Hash dump tags such as "[63113C79]" identify a specific dump and add no
# descriptive value, so they are dropped from the emitted label.
_ADFW_HASH_TAG_PATTERN = re.compile(r"\s*\[[0-9A-Fa-f]{8}\]")
# A TOSEC-like description sitting at most this far (in ratio points) below the
# top alias is treated as the same disk and promoted over the alias.
_ADFW_DESCRIPTIVE_RATIO_MARGIN = 0.15
_ADFW_CLOSE_DESCRIPTIVE_TRACK_GAP = 3
_ADFW_PREVIOUS_TITLE_PREFIX_LENGTH = 8
# When this many distinct descriptive titles tie near the top ratio, the disk is
# a near-empty image (e.g. a save disk) that matches many unrelated games equally,
# so the similarity result is non-discriminative and is not trusted for a label.
_ADFW_AMBIGUOUS_DESCRIPTIVE_TITLES = 3


def _serialize_tosec_match(match) -> dict[str, object]:
    return {
        "game_name": match.game_name,
        "rom_name": match.rom_name,
        "source_dat": match.source_dat,
    }


def _serialize_adfw_match(match: AdfwMatch) -> dict[str, object]:
    return {
        "name": match.name,
        "matched_tracks": match.matched_tracks,
        "total_tracks": match.total_tracks,
        "similarity_ratio": match.similarity_ratio,
        "match_method": match.match_method,
    }


def _append_adfw_tag_suffix(label: str, tag: str) -> str:
    if not label:
        return tag
    separator = "" if label.endswith(("]", ")")) else " "
    return f"{label}{separator}{tag}"


def _format_adfw_similarity_percent(similarity_ratio: float) -> str:
    return f"{similarity_ratio * 100:.1f}%"


def _split_adfw_scene_segments(candidate: str) -> list[str]:
    segments: list[str] = []
    bracket_depth = 0
    paren_depth = 0
    segment_start = 0
    index = 0

    while index < len(candidate):
        char = candidate[index]
        if char == "[":
            bracket_depth += 1
        elif char == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif char == "(":
            paren_depth += 1
        elif char == ")" and paren_depth > 0:
            paren_depth -= 1

        if bracket_depth == 0 and paren_depth == 0 and candidate.startswith(_ADFW_SCENE_SPLIT, index):
            segments.append(candidate[segment_start:index].strip())
            index += len(_ADFW_SCENE_SPLIT)
            segment_start = index
            continue
        index += 1

    segments.append(candidate[segment_start:].strip())
    return [segment for segment in segments if segment]


def _strip_adfw_scene_prefix(candidate: str, *, removable_prefixes: Sequence[str] = ()) -> str:
    segments = _split_adfw_scene_segments(candidate)
    if len(segments) < 2:
        return candidate

    known_prefixes = set(removable_prefixes)
    if known_prefixes:
        for end in range(len(segments) - 1, 0, -1):
            prefix = _ADFW_SCENE_SPLIT.join(segments[:end])
            if prefix in known_prefixes:
                return _ADFW_SCENE_SPLIT.join(segments[end:])

    if _ADFW_NUMERIC_PREFIX_PATTERN.fullmatch(segments[0]):
        return _ADFW_SCENE_SPLIT.join(segments[1:])

    return candidate


def _strip_adfw_catalog_prefix(candidate: str) -> tuple[str, bool]:
    match = _ADFW_CATALOG_PREFIX_PATTERN.match(candidate)
    if match is None:
        return candidate, False
    stripped = candidate[match.end() :].strip(" _-")
    return stripped or candidate, bool(stripped)


def _rewrite_adfw_disk_suffix(candidate: str) -> str:
    match = _ADFW_DISK_SUFFIX_PATTERN.search(candidate)
    if match is None:
        return candidate
    disk_number = match.group(1) or match.group(2)
    return f"{candidate[: match.start()].rstrip()} (Disk {int(disk_number)})"


def _format_adfw_catalog_words(candidate: str) -> str:
    candidate = candidate.replace("_", " ")

    def replace_word(match: re.Match[str]) -> str:
        word = match.group(0)
        word_key = word.casefold()
        if word_key in _ADFW_CATALOG_ACRONYMS:
            return word.upper()
        if len(word) == 1:
            return word.upper()
        return word[:1].upper() + word[1:].lower()

    return _ADFW_WORD_PATTERN.sub(replace_word, candidate)


def _clean_adfw_candidate_name(name: object, *, removable_prefixes: Sequence[str] = ()) -> str | None:
    if not isinstance(name, str):
        return None
    candidate = name.strip()
    candidate = _strip_adfw_scene_prefix(candidate, removable_prefixes=removable_prefixes)
    is_descriptive = _is_descriptive_adfw_label(candidate)
    had_catalog_prefix = False
    if not is_descriptive:
        candidate, had_catalog_prefix = _strip_adfw_catalog_prefix(candidate)
    candidate = _ADFW_HASH_TAG_PATTERN.sub("", candidate)
    if not is_descriptive:
        candidate = _rewrite_adfw_disk_suffix(candidate)
        if had_catalog_prefix or "_" in candidate:
            candidate = _format_adfw_catalog_words(candidate)
    candidate = " ".join(candidate.split()).strip(" -")
    normalized = normalize_disk_label(candidate)
    if normalized == UNKNOWN_DISK_LABEL:
        fallback = normalize_disk_label(name)
        return None if fallback == UNKNOWN_DISK_LABEL else fallback
    return normalized


def _is_descriptive_adfw_label(label: str | None) -> bool:
    """A descriptive (TOSEC-like) label carries a parenthesised release year.

    This distinguishes a real description from a technical alias (e.g. "SILENTB",
    "tp2", "2989 - Reunion (4-6)") that shares the same similarity ratio.
    """
    return bool(label) and _ADFW_TOSEC_YEAR_PATTERN.search(label) is not None


def _is_catalog_disk_label(label: str | None) -> bool:
    return bool(label) and not _is_descriptive_adfw_label(label) and "(Disk " in label


def _adfw_display_label_rank_key(label: str) -> tuple[int, int, int, int]:
    words = _ADFW_WORD_PATTERN.findall(label)
    lowercase_word_count = sum(1 for word in words if word[:1].islower())
    uppercase_long_word_count = sum(1 for word in words if len(word) > 3 and word.isupper())
    acronym_word_count = sum(1 for word in words if len(word) > 1 and word.isupper())
    return (label.count("_"), lowercase_word_count, uppercase_long_word_count, -acronym_word_count)


def _adfw_cleaned_label_rank_key(label: str) -> tuple[int, ...]:
    is_descriptive = _is_descriptive_adfw_label(label)
    if is_descriptive:
        return (0, -label.count("("), *_adfw_display_label_rank_key(label), -len(label))
    has_readable_word = any(len(word) >= 3 and not word.isupper() for word in _ADFW_WORD_PATTERN.findall(label))
    return (1, -int(has_readable_word), *_adfw_display_label_rank_key(label), -len(label))


def _cleaned_adfw_match_label(
    match: AdfwMatch,
    *,
    removable_prefixes: Sequence[str] = (),
) -> str | None:
    label = _clean_adfw_candidate_name(match.name, removable_prefixes=removable_prefixes)
    if label is None or label == UNKNOWN_DISK_LABEL:
        return None
    return label


def _adfw_ratio_matches(value: float, target: float) -> bool:
    return abs(value - target) < 1e-12


def _select_within_top_adfw_group(
    matches: Sequence[AdfwMatch],
    *,
    removable_prefixes: Sequence[str] = (),
    previous_backup_label: str | None = None,
) -> tuple[AdfwMatch, ...]:
    """Promote the best label candidate for payload selection."""
    matches = tuple(matches)
    if len(matches) <= 1:
        return matches
    best_ratio = matches[0].similarity_ratio
    close_descriptive_match = _find_close_descriptive_adfw_match(
        matches,
        removable_prefixes=removable_prefixes,
        previous_backup_label=previous_backup_label,
    )
    top_group_candidates: list[tuple[tuple[int, ...], int, AdfwMatch, str]] = []
    descriptive_match: AdfwMatch | None = None
    for index, match in enumerate(matches):
        if best_ratio - match.similarity_ratio > _ADFW_DESCRIPTIVE_RATIO_MARGIN:
            break
        cleaned = _cleaned_adfw_match_label(match, removable_prefixes=removable_prefixes)
        if cleaned is None:
            continue
        rank_key = _adfw_cleaned_label_rank_key(cleaned)
        if _adfw_ratio_matches(match.similarity_ratio, best_ratio):
            top_group_candidates.append((rank_key, index, match, cleaned))
        if descriptive_match is None and _is_descriptive_adfw_label(cleaned):
            descriptive_match = match

    selected_match: AdfwMatch | None = None
    top_group_choice = min(top_group_candidates) if top_group_candidates else None
    top_group_label = top_group_choice[3] if top_group_choice is not None else None
    prefer_top_group = top_group_label is not None and best_ratio >= 1.0 and _is_catalog_disk_label(top_group_label)
    if close_descriptive_match is not None:
        selected_match = close_descriptive_match
    elif descriptive_match is not None and not prefer_top_group:
        selected_match = descriptive_match
    elif top_group_choice is not None:
        selected_match = top_group_choice[2]
    if selected_match is None or selected_match == matches[0]:
        return matches
    return (selected_match, *(match for match in matches if match != selected_match))


def _adfw_descriptive_base_title(label: str) -> str | None:
    """The title portion of a descriptive label, i.e. the text before the year."""
    match = _ADFW_TOSEC_YEAR_PATTERN.search(label)
    if match is None:
        return None
    return label[: match.start()].strip().casefold() or None


def _adfw_comparison_title(label: str | None) -> str | None:
    if not label:
        return None
    normalized = normalize_disk_label(label)
    if normalized == UNKNOWN_DISK_LABEL:
        return None
    descriptive_title = _adfw_descriptive_base_title(normalized)
    if descriptive_title is not None:
        return "".join(char for char in descriptive_title if char.isalnum())
    without_tags = re.sub(r"\s*\[[^\]]+\]", "", normalized)
    without_disk_suffix = re.split(
        r"\s+(?:\(|-)\s*(?:disk|dysk|side)\b",
        without_tags,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    comparison_title = "".join(char for char in without_disk_suffix.casefold() if char.isalnum())
    return comparison_title or None


def _adfw_titles_agree(left: str, right: str) -> bool:
    left_title = _adfw_comparison_title(left)
    right_title = _adfw_comparison_title(right)
    if left_title is None or right_title is None:
        return False
    if left_title == right_title:
        return True
    shorter_title = min(left_title, right_title, key=len)
    longer_title = max(left_title, right_title, key=len)
    return len(shorter_title) >= _ADFW_PREVIOUS_TITLE_PREFIX_LENGTH and longer_title.startswith(shorter_title)


def _find_close_descriptive_adfw_match(
    matches: Sequence[AdfwMatch],
    *,
    removable_prefixes: Sequence[str] = (),
    previous_backup_label: str | None = None,
) -> AdfwMatch | None:
    if not matches:
        return None
    best_match = matches[0]
    best_label = _cleaned_adfw_match_label(best_match, removable_prefixes=removable_prefixes)
    if _is_descriptive_adfw_label(best_label):
        return None
    if any(
        match.matched_tracks == best_match.matched_tracks
        and _is_descriptive_adfw_label(_cleaned_adfw_match_label(match, removable_prefixes=removable_prefixes))
        for match in matches[1:]
    ):
        return None
    for match in matches[1:]:
        track_gap = best_match.matched_tracks - match.matched_tracks
        if not 1 <= track_gap <= _ADFW_CLOSE_DESCRIPTIVE_TRACK_GAP:
            continue
        cleaned = _cleaned_adfw_match_label(match, removable_prefixes=removable_prefixes)
        if not _is_descriptive_adfw_label(cleaned):
            continue
        if previous_backup_label is not None and not _adfw_titles_agree(cleaned, previous_backup_label):
            continue
        return match
    return None


def _is_ambiguous_adfw_top_group(
    matches: Sequence[AdfwMatch],
    *,
    removable_prefixes: Sequence[str] = (),
) -> bool:
    """Whether the near-top descriptive matches point at many different titles.

    A near-empty image (save/utility disk) matches dozens of unrelated games at
    the same ratio; when their descriptive titles disagree, the similarity signal
    cannot be trusted to name the disk.
    """
    if not matches:
        return False
    best_ratio = matches[0].similarity_ratio
    titles: set[str] = set()
    for match in matches:
        if best_ratio - match.similarity_ratio > _ADFW_DESCRIPTIVE_RATIO_MARGIN:
            break
        cleaned = _clean_adfw_candidate_name(match.name, removable_prefixes=removable_prefixes)
        if cleaned is None:
            continue
        title = _adfw_descriptive_base_title(cleaned)
        if title is not None:
            titles.add(title)
    return len(titles) >= _ADFW_AMBIGUOUS_DESCRIPTIVE_TITLES


def _disk_identification_payload(
    adf_md5: str,
    *,
    adf_crc32: int | None = None,
    tosec_matches=(),
    adfw_matches: tuple[AdfwMatch, ...] = (),
    adfw_prefixes: Sequence[str] = (),
    rootblock_disk_name: str | None = None,
    previous_backup_label: str | None = None,
) -> dict[str, object] | None:
    if not tosec_matches and not adfw_matches:
        return None
    payload: dict[str, object] = {"md5": adf_md5}
    if adf_crc32 is not None:
        payload["adf_crc32"] = f"{adf_crc32:08x}"
    if tosec_matches:
        serialized_tosec_matches = [_serialize_tosec_match(match) for match in tosec_matches]
        payload["match_count"] = len(serialized_tosec_matches)
        payload["matches"] = serialized_tosec_matches
        payload["tosec"] = {
            "match_count": len(serialized_tosec_matches),
            "matches": serialized_tosec_matches,
        }
        payload["selected_source"] = "tosec"
    if adfw_matches:
        close_descriptive_match = _find_close_descriptive_adfw_match(
            adfw_matches,
            removable_prefixes=adfw_prefixes,
            previous_backup_label=previous_backup_label,
        )
        ambiguous_top_group = _is_ambiguous_adfw_top_group(adfw_matches, removable_prefixes=adfw_prefixes)
        rootblock_label = normalize_disk_label(rootblock_disk_name)
        adfw_matches = _select_within_top_adfw_group(
            adfw_matches,
            removable_prefixes=adfw_prefixes,
            previous_backup_label=previous_backup_label,
        )
        serialized_adfw_matches = [_serialize_adfw_match(match) for match in adfw_matches[:5]]
        adfw_payload = {
            "similar_match_count": len(adfw_matches),
            "best_match": serialized_adfw_matches[0],
            "similar_matches": serialized_adfw_matches,
        }
        exact_match = next(
            (match for match in adfw_matches if match.match_method in ("crc32", "doscopy", "bamcopy")),
            None,
        )
        if exact_match is not None and exact_match != adfw_matches[0]:
            adfw_payload["exact_match"] = _serialize_adfw_match(exact_match)
        payload["adfw"] = adfw_payload
        if (
            exact_match is None
            and ambiguous_top_group
            and close_descriptive_match is None
            and rootblock_label != UNKNOWN_DISK_LABEL
        ):
            # Non-discriminative match: trust the disk's own rootblock name and
            # emit no ADF-W similarity (so no "[ADF-W xx%]" tag is attached).
            if "selected_source" not in payload:
                payload["selected_source"] = "rootblock"
            payload["selected_label"] = rootblock_label
        else:
            if "selected_source" not in payload:
                payload["selected_source"] = "adfw"
            best_match_name = _clean_adfw_candidate_name(
                serialized_adfw_matches[0].get("name"),
                removable_prefixes=adfw_prefixes,
            )
            if best_match_name != UNKNOWN_DISK_LABEL:
                payload["selected_label"] = best_match_name
            payload["selected_similarity_ratio"] = (
                exact_match.similarity_ratio
                if exact_match is not None
                else serialized_adfw_matches[0]["similarity_ratio"]
            )
    selected_label = _disk_identification_label(payload)
    if selected_label is not None:
        payload["selected_label"] = selected_label
    return payload


def _disk_identification_label(payload: dict[str, object] | None) -> str | None:
    if not payload:
        return None
    selected_label = normalize_disk_label(payload.get("selected_label"))
    if selected_label != UNKNOWN_DISK_LABEL:
        return selected_label
    matches = payload.get("matches")
    if not isinstance(matches, list) or not matches:
        adfw = payload.get("adfw")
        if not isinstance(adfw, dict):
            return None
        best_match = adfw.get("best_match")
        if not isinstance(best_match, dict):
            return None
        best_name = normalize_disk_label(best_match.get("name"))
        if best_name != UNKNOWN_DISK_LABEL:
            return best_name
        return None
    first_match = matches[0]
    if isinstance(first_match, dict):
        game_name = normalize_disk_label(first_match.get("game_name"))
        if game_name != UNKNOWN_DISK_LABEL:
            return game_name
        rom_name = normalize_disk_label(first_match.get("rom_name"))
        if rom_name != UNKNOWN_DISK_LABEL:
            return rom_name
    return None


def _disk_identification_output_label(payload: dict[str, object] | None) -> str | None:
    label = _disk_identification_label(payload)
    if label is None or not payload:
        return label
    if payload.get("selected_source") == "tosec":
        return _append_adfw_tag_suffix(label, "[TOSEC]")
    if payload.get("selected_source") != "adfw":
        return label
    adfw = payload.get("adfw")
    if not isinstance(adfw, dict):
        return label
    best_match = adfw.get("best_match")
    if not isinstance(best_match, dict):
        return label
    identification_match = adfw.get("exact_match", best_match)
    match_method = identification_match.get("match_method") if isinstance(identification_match, dict) else None
    if match_method in ("doscopy", "bamcopy"):
        existing_methods = re.findall(r"\[m ([^\]]+)\]", label, flags=re.IGNORECASE)
        if not any(match_method in re.split(r"[\s,]+", methods.casefold()) for methods in existing_methods):
            label = _append_adfw_tag_suffix(label, f"[m {match_method}]")
    similarity_ratio = float(payload.get("selected_similarity_ratio") or best_match.get("similarity_ratio") or 0.0)
    if similarity_ratio >= 1.0:
        return _append_adfw_tag_suffix(label, "[ADF-W]")
    return _append_adfw_tag_suffix(label, f"[ADF-W {similarity_ratio * 100:.1f}%]")


def _format_disk_identification_summary(payload: dict[str, object] | None) -> str | None:
    if not payload:
        return None
    label = _disk_identification_label(payload)
    if label is None:
        return None
    source = payload.get("selected_source")
    if source == "adfw":
        adfw = payload.get("adfw")
        if isinstance(adfw, dict):
            best_match = adfw.get("best_match")
            if isinstance(best_match, dict):
                similarity_ratio = float(
                    payload.get("selected_similarity_ratio") or best_match.get("similarity_ratio") or 0.0
                )
                return f"{label} [{_format_adfw_similarity_percent(similarity_ratio)}]"
    return label


def _format_adfw_candidate_line(match: AdfwMatch) -> str:
    ratio = _format_adfw_similarity_percent(match.similarity_ratio)
    details = f"{match.matched_tracks}/{match.total_tracks} tracks"
    return f"{match.name} [{ratio}, {details}]"


def _print_adfw_top_candidates(matches: Sequence[AdfwMatch], *, limit: int = 100, paint=_paint) -> None:
    top_matches = matches[:limit]
    if not top_matches:
        return
    print(f"  ADF-W Top {len(top_matches)}:")
    for index, match in enumerate(top_matches, start=1):
        print(f"    {index}. {paint(_format_adfw_candidate_line(match), 'track')}")


def _effective_adfw_similarity_threshold(
    *,
    correct_tracks: int,
    bad_tracks: int,
    base_threshold: float = _ADFW_BASE_SIMILARITY_THRESHOLD,
) -> float:
    total_tracks = correct_tracks + bad_tracks
    if total_tracks <= 0:
        return base_threshold
    return base_threshold * (correct_tracks / total_tracks)


def _top_adfw_similarity_group(
    matches: Sequence[AdfwMatch],
    *,
    limit: int = _ADFW_AMBIGUITY_TOP_MATCH_LIMIT,
) -> tuple[AdfwMatch, ...]:
    top_matches = tuple(matches[:limit])
    if not top_matches:
        return ()
    best_ratio = top_matches[0].similarity_ratio
    return tuple(match for match in top_matches if abs(match.similarity_ratio - best_ratio) < 1e-12)


def _adfw_signature_blobs_for_matches(
    matches: Sequence[AdfwMatch],
    *,
    index: AdfwIndex | None = None,
    load_adfw_index=load_or_build_adfw_index,
) -> tuple[bytes, ...]:
    if not matches:
        return ()
    active_index = index if index is not None else load_adfw_index()
    signature_blobs: list[bytes] = []
    seen_disk_ids: set[int] = set()
    for match in matches:
        if match.disk_id in seen_disk_ids:
            continue
        seen_disk_ids.add(match.disk_id)
        signature_blob = active_index.disk_signatures_np[match.disk_id].astype(">u2", copy=False).tobytes()
        signature_blobs.append(signature_blob)
    return tuple(signature_blobs)


def _expected_adfw_track_signatures(signature_blobs: Sequence[bytes], *, track_nr: int) -> set[int]:
    signature_offset = track_nr * 2
    expected_signatures: set[int] = set()
    for signature_blob in signature_blobs:
        if signature_offset + 2 > len(signature_blob):
            continue
        expected_signatures.add((signature_blob[signature_offset] << 8) | signature_blob[signature_offset + 1])
    return expected_signatures


def _track_signature_for_disk_state(
    adf_data: bytes | bytearray,
    *,
    track_nr: int,
    sectors: Sequence[DecodedSector] | None = None,
    compute_track_signatures=compute_adfw_track_signatures,
) -> int | None:
    adf_sector_size = 512
    track_size = SECTORS_PER_TRACK * adf_sector_size
    track_offset = track_nr * track_size
    track_bytes = bytearray(adf_data[track_offset : track_offset + track_size])
    if len(track_bytes) != track_size:
        return None

    if sectors is not None:
        for sector in sectors:
            if 0 <= sector.sector_nr < SECTORS_PER_TRACK:
                sector_offset = sector.sector_nr * adf_sector_size
                track_bytes[sector_offset : sector_offset + adf_sector_size] = sector.payload

    signatures = compute_track_signatures(bytes(track_bytes))
    if not signatures:
        return None
    return signatures[0].crc16


def _apply_track_variant_to_disk_state(
    adf_data: bytearray,
    raw_tracks_by_track_nr: dict[int, bytes],
    *,
    track_nr: int,
    variant: ChecksumTrackVariant,
) -> None:
    adf_sector_size = 512
    raw_tracks_by_track_nr[track_nr] = variant.raw_track
    base_offset = track_nr * SECTORS_PER_TRACK * adf_sector_size
    for sector in variant.sectors:
        if 0 <= sector.sector_nr < SECTORS_PER_TRACK:
            sector_offset = base_offset + sector.sector_nr * adf_sector_size
            adf_data[sector_offset : sector_offset + adf_sector_size] = sector.payload


def _format_track_position(track_nr: int) -> str:
    return f"T{track_nr // 2:02d}.{track_nr % 2}"


def _resolve_ambiguity_tracks_with_adfw(
    *,
    adf_data: bytearray,
    raw_tracks_by_track_nr: dict[int, bytes],
    ambiguity_variants_by_track: dict[int, tuple[ChecksumTrackVariant, ...]],
    adfw_top_matches: Sequence[AdfwMatch],
    adfw_index: AdfwIndex | None = None,
    compute_track_signatures=compute_adfw_track_signatures,
    load_adfw_index=load_or_build_adfw_index,
) -> tuple[dict[int, tuple[ChecksumTrackVariant, ...]], tuple[str, ...]]:
    if not ambiguity_variants_by_track or not adfw_top_matches:
        return ambiguity_variants_by_track, ()

    signature_blobs = _adfw_signature_blobs_for_matches(
        adfw_top_matches,
        index=adfw_index,
        load_adfw_index=load_adfw_index,
    )
    if not signature_blobs:
        return ambiguity_variants_by_track, ()

    remaining_variants = dict(ambiguity_variants_by_track)
    resolution_messages: list[str] = []

    for track_nr in sorted(tuple(remaining_variants)):
        expected_signatures = _expected_adfw_track_signatures(signature_blobs, track_nr=track_nr)
        if not expected_signatures:
            continue

        matching_options: list[tuple[str, int | None]] = []
        selected_signature = _track_signature_for_disk_state(
            adf_data,
            track_nr=track_nr,
            compute_track_signatures=compute_track_signatures,
        )
        if selected_signature in expected_signatures:
            matching_options.append(("selected", None))

        for variant_index, variant in enumerate(remaining_variants[track_nr], start=1):
            variant_signature = _track_signature_for_disk_state(
                adf_data,
                track_nr=track_nr,
                sectors=variant.sectors,
                compute_track_signatures=compute_track_signatures,
            )
            if variant_signature in expected_signatures:
                matching_options.append(("variant", variant_index))

        if len(matching_options) != 1:
            continue

        match_kind, variant_index = matching_options[0]
        track_label = _format_track_position(track_nr)
        if match_kind == "selected":
            resolution_messages.append(f"{track_label}: kept selected track (ADF-W signature match)")
            del remaining_variants[track_nr]
            continue

        chosen_variant = remaining_variants[track_nr][variant_index - 1]
        _apply_track_variant_to_disk_state(
            adf_data,
            raw_tracks_by_track_nr,
            track_nr=track_nr,
            variant=chosen_variant,
        )
        resolution_messages.append(f"{track_label}: selected ambiguity variant {variant_index} via ADF-W signature")
        del remaining_variants[track_nr]

    return remaining_variants, tuple(resolution_messages)
