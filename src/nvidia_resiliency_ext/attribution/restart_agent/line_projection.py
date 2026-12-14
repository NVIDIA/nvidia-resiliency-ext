# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How much of a log line the patterns are allowed to read.

A leaf module on purpose: ``LogLine`` exposes this as ``match_text``, and the
pattern modules read it, so it has to sit below both and import nothing from
the package.
"""

from __future__ import annotations

#: Past this length a line is matched on its ends rather than whole. See
#: ``projected_for_matching``, and ``LogLine.match_text`` which exposes it. The threshold is far above
#: any line a log writes a sentence at a time: two production corpora put the
#: 99.9th percentile at 1.3KB, and a 148,670-line Megatron log has a longest
#: line of 1,950 bytes, so nothing either of them emits is projected.
_MATCH_PROJECTION_THRESHOLD = 8192
_MATCH_PROJECTION_HEAD = 4096
_MATCH_PROJECTION_TAIL = 4096
#: Stands between the two ends so a projected line cannot read as contiguous,
#: and so a match cannot be formed across the join.
_MATCH_PROJECTION_MARKER = " ... [line projected for matching] ... "


def projected_for_matching(text: str) -> str:
    """The part of a line the patterns are run against.

    Every line is normally matched whole, because a log line is short. A
    framework that serializes a config dict, a rank list or a tensor repr onto
    one line breaks that assumption: one production log carries a single
    9.7MB line holding 65% of the file.

    Matching it whole is quadratic in practice rather than merely large. The
    cheap ``_contains_any`` guards that reject most patterns on a normal line
    all *pass* on a line that long, because it contains nearly every trigger
    term by coincidence, so the full battery of 92 patterns runs against
    megabytes. Measured end to end, one such line took evidence assembly from
    under a second to 331s, which overran the analysis deadline and left the
    model stage no budget at all.

    So a line past the threshold is matched on its head and its tail instead
    of its middle. Both ends are kept because they carry different things: the
    head has the prefix that says what the line is, and the tail has anything
    appended at the end of a long record. On the production log this is exact
    - every field of the L0A selection summary is identical to matching the
    line whole, including the high-signal count that head-only truncation
    moves.

    This bounds what is *matched*, never what is stored: the line keeps its
    full text, so line identity, context windows and citations are unaffected.

    Returns ``text`` itself when nothing is projected, so a caller can tell
    the two apart by identity.
    """

    if len(text) <= _MATCH_PROJECTION_THRESHOLD:
        return text
    return text[:_MATCH_PROJECTION_HEAD] + _MATCH_PROJECTION_MARKER + text[-_MATCH_PROJECTION_TAIL:]
