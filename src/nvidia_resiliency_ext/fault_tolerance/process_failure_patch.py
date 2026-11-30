# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Monkey patch for PyTorch's ProcessFailure so that an unreadable worker error file
does not crash the launcher.

A worker whose entrypoint is decorated with torchelastic's ``@record`` writes its
exception to ``$TORCHELASTIC_ERROR_FILE`` with a plain ``open(file, "w")`` followed by
``json.dump``. If the worker dies between the two (e.g. the NCCL watchdog calls
``std::abort()`` while ``@record`` is handling the exception), the file is left empty
or truncated. When the launcher polls its workers, ``ProcessFailure.__post_init__``
parses that file and re-raises the parse error, which ends the launcher on a healthy
node.

With this patch, an error file that cannot be parsed is treated like a missing one:
the failure is recorded from the worker's exit code or signal, without its traceback.

Usage:
    from nvidia_resiliency_ext.fault_tolerance.process_failure_patch import (
        apply_process_failure_patch,
    )
    apply_process_failure_patch()
"""

import logging
from typing import Callable, Optional

from torch.distributed.elastic.multiprocessing.errors import ProcessFailure

from nvidia_resiliency_ext.shared_utils.log_manager import LogConfig

logger = logging.getLogger(LogConfig.name)

# torch's ProcessFailure.__post_init__, set when the patch is applied.
_original_post_init: Optional[Callable[[ProcessFailure], None]] = None


def _post_init_tolerating_bad_error_file(self: ProcessFailure) -> None:
    try:
        _original_post_init(self)
    except Exception as e:
        logger.warning(
            "Unreadable error file %s of local_rank %s (pid %s, exitcode %s): %r. "
            "Recording the failure without the worker's error details.",
            self.error_file,
            self.local_rank,
            self.pid,
            self.exitcode,
            e,
        )
        self._set_no_reply_file()
        if self.exitcode < 0:
            self.message = (
                f"Signal {-self.exitcode} ({self.signal_name()}) received by PID {self.pid}"
            )
        else:
            self.message = f"Exited with code {self.exitcode}; error file was unreadable"


def apply_process_failure_patch() -> None:
    """Make ProcessFailure treat an unreadable worker error file as a missing one.

    Applying it more than once has no further effect.
    """
    global _original_post_init

    if ProcessFailure.__post_init__ is _post_init_tolerating_bad_error_file:
        return
    _original_post_init = ProcessFailure.__post_init__
    ProcessFailure.__post_init__ = _post_init_tolerating_bad_error_file
    logger.debug("Applied ProcessFailure patch for unreadable worker error files")
