from __future__ import annotations

from ._disk_identification_helpers import _disk_identification_payload
from .adfw_identification import AdfIdentificationMetadata, AdfwIndex, identify_adf_with_adfw_metadata
from .disk_identification import TosecIndex, identify_adf_by_md5


def _filter_adfw_matches_by_threshold(adfw_matches, *, similarity_threshold: float):
    if similarity_threshold <= 0.0:
        return tuple(adfw_matches)
    return tuple(match for match in adfw_matches if match.similarity_ratio > similarity_threshold)


def build_disk_identification_from_metadata(
    metadata: AdfIdentificationMetadata,
    *,
    tosec_index: TosecIndex | None = None,
    adfw_index: AdfwIndex | None = None,
    similarity_threshold: float = 0.55,
):
    tosec_matches = identify_adf_by_md5(metadata.md5_hex, index=tosec_index)
    if tosec_matches:
        return _disk_identification_payload(
            metadata.md5_hex,
            adf_crc32=metadata.adf_crc32,
            tosec_matches=tosec_matches,
            rootblock_disk_name=metadata.rootblock_disk_name,
        )

    full_adfw_matches = identify_adf_with_adfw_metadata(
        metadata,
        index=adfw_index,
        similarity_threshold=0.0,
        include_similarity_matches_for_exact=True,
    )
    considered_adfw_matches = _filter_adfw_matches_by_threshold(
        full_adfw_matches,
        similarity_threshold=similarity_threshold,
    )
    return _disk_identification_payload(
        metadata.md5_hex,
        adf_crc32=metadata.adf_crc32,
        adfw_matches=considered_adfw_matches,
        adfw_prefixes=getattr(adfw_index, "frequent_prefixes", ()),
        rootblock_disk_name=metadata.rootblock_disk_name,
    )


def identify_adf_name_from_metadata(
    metadata: AdfIdentificationMetadata,
    *,
    tosec_index: TosecIndex | None = None,
    adfw_index: AdfwIndex | None = None,
    similarity_threshold: float = 0.55,
):
    return build_disk_identification_from_metadata(
        metadata,
        tosec_index=tosec_index,
        adfw_index=adfw_index,
        similarity_threshold=similarity_threshold,
    )
