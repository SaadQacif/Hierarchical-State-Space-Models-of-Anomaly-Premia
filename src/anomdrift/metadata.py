"""Publication metadata of the Open Source Asset Pricing predictors.

The file is fetched at run time and never stored in the repository.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

COMMIT = "9f053398c4995651d822e90d81526d0644c6f3e5"
URL = f"https://raw.githubusercontent.com/OpenSourceAP/CrossSection/{COMMIT}/SignalDoc.csv"
SHA256 = "0ceb11020c2138c2477b732948beaac2e67ccaad8428753e3a79af2bb5ea0178"


def signal_doc(folder: str | Path = "data") -> pd.DataFrame:
    """The 212 predictors with category, sample years and publication year."""
    path = Path(folder) / "SignalDoc.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as reply:
            path.write_bytes(reply.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{path} has SHA-256 {digest}, expected {SHA256}")
    table = pd.read_csv(path)
    table = table[table["Cat.Signal"] == "Predictor"].sort_values("Acronym")
    out = pd.DataFrame(
        {
            "acronym": table["Acronym"].to_numpy(),
            "category": table["Cat.Economic"].to_numpy(),
            "sample_start": table["SampleStartYear"].astype(int).to_numpy(),
            "sample_end": table["SampleEndYear"].astype(int).to_numpy(),
            "published": table["Year"].astype(int).to_numpy(),
        }
    )
    out["cluster"] = cluster_codes(out["category"].to_numpy())
    return out


def cluster_codes(category) -> list[int]:
    """One code per economic category; each anomaly filed under "other" is its own cluster."""
    codes: dict[str, int] = {}
    out = []
    for i, name in enumerate(category):
        key = f"other-{i}" if name == "other" else str(name)
        out.append(codes.setdefault(key, len(codes)))
    return out
