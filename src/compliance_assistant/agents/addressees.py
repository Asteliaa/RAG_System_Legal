"""Who an obligation binds. A gap analysis checks the client's own policies, so duties that
the regulation places on supervisors (competent authorities, the ECB, the ESAs, Member
States, the Commission) are reported separately instead of as "missing" controls."""

from __future__ import annotations

import re

_AUTHORITY = re.compile(
    r"\b("
    r"competent authorit(y|ies)|supervisory authorit(y|ies)|resolution authorit(y|ies)"
    r"|member states?|commission|ecb|european central bank|eba|esma|eiopa|esas?"
    r"|european supervisory authorit(y|ies)|enisa|joint committee|lead overseer"
    r"|oversight forum|joint examination team|national central banks?|escb"
    r"|european system of central banks|single point of contact|csirts?"
    r")\b",
    re.IGNORECASE,
)
# Regulated parties that may be named next to an authority ("report to the competent
# authority"); if one of these is the subject, the duty is the entity's own.
_ENTITY = re.compile(
    r"\b(financial entit(y|ies)|credit institutions?|investment firms?|payment institutions?"
    r"|insurance|crypto-asset service providers?|casps?|issuers?|offerors?"
    r"|ict third-party service providers?|management body|entities)\b",
    re.IGNORECASE,
)


def is_authority_duty(actor: str) -> bool:
    """True when the bound actor is a public authority rather than a regulated entity."""
    actor = (actor or "").strip()
    if not actor:
        return False
    entity = _ENTITY.search(actor)
    authority = _AUTHORITY.search(actor)
    if authority and entity:
        return authority.start() < entity.start()  # the earlier name is the subject
    return bool(authority)
