"""Complete Spanish Consonant-Vowel (CV) Syllabic Curriculum.

Defines all 89 canonical syllables (5 pure vowels + 16 consonant families + Y)
organized into 4 progressive tiers, each with its physical 220ms two-phase
acoustic reference and high-contrast 64x64 visual flashcard.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from sensory_motor.retina import render_flashcard
from sensory_motor.vocal_tract import VocalTractSynthesizer

VOWELS = ["a", "e", "i", "o", "u"]

# (tier, consonant_class, manner, place, [syllable_for_a, e, i, o, u])
SYLLABLE_FAMILIES: List[Tuple[int, str, int, int, List[str]]] = [
    # Tier 1: Pure Vowels
    (1, "VOWEL", 0, 0, ["A", "E", "I", "O", "U"]),
    # Tier 2: Labials & Labiodentals
    (2, "M", 1, 0, ["MA", "ME", "MI", "MO", "MU"]),
    (2, "P", 2, 0, ["PA", "PE", "PI", "PO", "PU"]),
    (2, "B", 3, 0, ["BA", "BE", "BI", "BO", "BU"]),
    (2, "F", 4, 0, ["FA", "FE", "FI", "FO", "FU"]),
    # Tier 3: Alveolars, Tap & Trill
    (3, "T", 2, 1, ["TA", "TE", "TI", "TO", "TU"]),
    (3, "D", 3, 1, ["DA", "DE", "DI", "DO", "DU"]),
    (3, "N", 1, 1, ["NA", "NE", "NI", "NO", "NU"]),
    (3, "S", 4, 1, ["SA", "SE", "SI", "SO", "SU"]),
    (3, "L", 5, 0, ["LA", "LE", "LI", "LO", "LU"]),
    (3, "R", 5, 1, ["RA", "RE", "RI", "RO", "RU"]),
    (3, "RR", 5, 2, ["RRA", "RRE", "RRI", "RRO", "RRU"]),
    # Tier 4: Velars, Palatals & Affricates
    (4, "K", 2, 2, ["CA", "QUE", "QUI", "CO", "CU"]),
    (4, "G", 3, 2, ["GA", "GUE", "GUI", "GO", "GU"]),
    (4, "J", 4, 2, ["JA", "JE", "JI", "JO", "JU"]),
    (4, "Ñ", 1, 2, ["ÑA", "ÑE", "ÑI", "ÑO", "ÑU"]),
    (4, "CH", 4, 2, ["CHA", "CHE", "CHI", "CHO", "CHU"]),
    (4, "Y", 4, 2, ["YA", "YE", "YO", "YU"]),
]


@dataclass
class SyllableSpec:
    """One canonical CV syllable or vowel with target acoustic & visual representations."""

    text: str
    tier: int
    consonant_class: str
    manner: int
    place: int
    vowel: str
    target_audio: np.ndarray
    flashcard: np.ndarray


def build_syllable_curriculum(
    vocal_tract: VocalTractSynthesizer,
    duration_ms: float = 220.0,
    dt_ms: float = 4.0,
) -> List[SyllableSpec]:
    """Generate the complete 89-item Spanish CV syllabic curriculum."""
    items: List[SyllableSpec] = []
    for tier, c_class, manner, place, texts in SYLLABLE_FAMILIES:
        v_list = ["a", "e", "o", "u"] if c_class == "Y" else VOWELS
        for text, vowel in zip(texts, v_list):
            audio = vocal_tract.synthesize_syllable_reference(
                manner=manner,
                place=place,
                vowel=vowel,
                duration_ms=duration_ms,
                dt_ms=dt_ms,
            )
            card = render_flashcard(text, size=64, augment=False)
            items.append(
                SyllableSpec(
                    text=text,
                    tier=tier,
                    consonant_class=c_class,
                    manner=manner,
                    place=place,
                    vowel=vowel,
                    target_audio=audio,
                    flashcard=card,
                )
            )
    return items


def group_by_tier(items: List[SyllableSpec]) -> Dict[int, List[SyllableSpec]]:
    tiers: Dict[int, List[SyllableSpec]] = {}
    for item in items:
        tiers.setdefault(item.tier, []).append(item)
    return tiers
