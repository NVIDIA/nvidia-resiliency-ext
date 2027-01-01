# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small retry helper."""

import time
from itertools import count
from typing import Iterator, Optional


def retry_with_delay(delay_ms: int, max_retries: Optional[int] = None) -> Iterator[int]:
    """Yield the attempt number (0, 1, 2, ...), sleeping ``delay_ms`` before each retry.

    The first attempt starts at once. After ``max_retries`` retries the loop ends;
    ``None`` means no limit.
    """
    for attempt in count():
        if max_retries is not None and attempt > max_retries:
            break
        if attempt >= 1:
            time.sleep(delay_ms / 1e3)
        yield attempt
