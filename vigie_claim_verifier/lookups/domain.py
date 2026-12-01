"""Domain registration date through RDAP: an infrastructure signal, never a label on its own."""

from datetime import date

import httpx

from ..errors import VerifierError
from ..net import get

RDAP_URL = "https://rdap.org/domain/{domain}"
YOUNG_DAYS = 180


def registration_date(client: httpx.Client, domain: str) -> date | None:
    """When the domain was registered, from its registry's RDAP record, or None if unstated."""
    data = get(client, RDAP_URL.format(domain=domain), f"RDAP for {domain}").json()
    for event in data.get("events", []):
        if event.get("eventAction") == "registration" and event.get("eventDate"):
            try:
                return date.fromisoformat(event["eventDate"][:10])
            except ValueError as exc:
                raise VerifierError("rdap_bad_date", f"RDAP for {domain}: unreadable date") from exc
    return None


def age_sentence(domain: str, registered: date, reference: date, reference_label: str) -> str:
    days = (reference - registered).days
    young = " (less than six months)" if 0 <= days < YOUNG_DAYS else ""
    return (f"{domain} was registered on {registered.isoformat()}, "
            f"{days} days before {reference_label}{young}.")
