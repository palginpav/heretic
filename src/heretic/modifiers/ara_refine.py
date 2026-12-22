# SPDX-License-Identifier: AGPL-3.0-or-later

from typing import Literal

from .ara_accel import AcceleratedSettings, FastARA


class RefineSettings(AcceleratedSettings):
    # Historical observations use the original dense, magnitude-preserving loss.
    dense_row_norms: Literal[True] = True
    preserve_row_magnitudes: Literal[True] = True


class RefineARA(FastARA):
    settings: RefineSettings

    @property
    def modifier_name(self) -> str:
        return "Arbitrary-Rank Ablation (ARA-refine)"
