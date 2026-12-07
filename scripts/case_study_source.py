"""Resolve and verify the archived or metadata-scrubbed case-study source."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_HASHES = {
    ROOT / "originals/cappadocia_original.jpeg":
        "69086e4521e80fddc740d577eef7cdde4bb64fcaa50c8c6130848d818c8afb3b",
    ROOT / "article/visuals/cappadocia_public.jpg":
        "4ae07cb14c7fe9321e571306dde8b236b220c95aff1747f53a5c1881564bc2b2",
}


def case_study_source():
    """Prefer the historical input when present; otherwise use the public copy."""
    for path, expected in SOURCE_HASHES.items():
        if path.is_file():
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected SHA-256 for {path.name}")
            return path
    raise FileNotFoundError("The archived and public case-study images are absent.")
