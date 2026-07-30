"""Admission ablation switches for the two-gate validation experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class AdmissionPolicy:
    """One admission condition, including the paper's gate ablations.

    A disabled gate still executes so that its verdict reaches the audit trail
    as a suppressed reason; only its power to block activation is removed.
    ``require_preservation`` is different in kind: it withholds the preservation
    cases themselves, so the preservation half of paper Eq.(4) is genuinely
    absent rather than merely unenforced.
    """

    contract_gate: bool = True
    replay_gate: bool = True
    require_preservation: bool = True

    @property
    def bypassed_checks(self) -> tuple[str, ...]:
        checks = []
        if not self.contract_gate:
            checks.append("contract")
        if not self.replay_gate:
            checks.append("replay")
        if not self.require_preservation:
            checks.append("preservation")
        return tuple(checks)

    @property
    def fingerprint(self) -> str:
        """Stable identifier recorded alongside admission decisions."""

        return json.dumps(
            {
                "contract_gate": self.contract_gate,
                "replay_gate": self.replay_gate,
                "require_preservation": self.require_preservation,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )


DEFAULT_ADMISSION_POLICY = AdmissionPolicy()
