"""Expanded Spanish Grammatical Lexicon, Phonetic Decomposer & Sentence Curriculum (`core/lexicon.py`).

Pure algorithmic Spanish grapheme-to-articulatory-gesture decomposition (ZERO external TTS/ASR/LLMs):
- 4 interacting cortical pools (Pool A: 12, Pool B: 18, Pool C: 20, Pool D: 14) + connectors = 67 unique words.
- Automatic CV/CVC `word_to_gestures(word)` decomposer for any Spanish word.
- 120+ diverse Spanish conversational sentences for `--auto-sentence-curriculum`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from sensory_motor.vocal_tract import ArticulatoryGesture

# 4 Interacting Cortical Pools
POOL_A_SUBJECTS_OPENERS: List[str] = [
    "YO", "TU", "EL", "NOSOTROS", "ESTO", "AQUI", "AHORA", "HOLA", "OYE", "MIRA", "CLARO", "BUENO",
]
POOL_B_VERBS_STATES: List[str] = [
    "ESTOY", "SOY", "QUIERO", "VEO", "ESCUCHO", "SIENTO", "TENGO", "PUEDO", "VOY",
    "BUSCO", "APRENDO", "HABLO", "PIENSO", "ENTIENDO", "NECESITO", "ME_GUSTA", "ES", "HAY",
]
POOL_C_OBJECTS_NOUNS: List[str] = [
    "AGUA", "LUZ", "VOZ", "PALABRAS", "MUNDO", "CASA", "CAMINO", "TIEMPO", "VIDA", "MENTE",
    "IDEA", "MUSICA", "SILENCIO", "PERSONA", "AMIGO", "COSA", "SONIDO", "IMAGEN", "TODO", "ALGO",
]
POOL_D_MODIFIERS_CLOSERS: List[str] = [
    "BIEN", "AQUI", "CONTIGO", "AHORA", "NUEVO", "CLARO", "FUERTE", "TRANQUILO",
    "MUCHO", "POCO", "VERDAD", "SIEMPRE", "TAMBIEN", "MAS",
]
CONNECTOR_WORDS: List[str] = ["SI", "NO", "EN", "UNA", "LO", "QUE", "CON", "TUYA"]

LEXICON_POOLS: Dict[str, List[str]] = {
    "A": POOL_A_SUBJECTS_OPENERS,
    "B": POOL_B_VERBS_STATES,
    "C": POOL_C_OBJECTS_NOUNS,
    "D": POOL_D_MODIFIERS_CLOSERS,
}

# Deduplicated master lexicon (67 unique Spanish words)
ALL_LEXICON_WORDS: List[str] = list(
    dict.fromkeys(
        POOL_A_SUBJECTS_OPENERS
        + POOL_B_VERBS_STATES
        + POOL_C_OBJECTS_NOUNS
        + POOL_D_MODIFIERS_CLOSERS
        + CONNECTOR_WORDS
    )
)

WORD_TO_POOL: Dict[str, str] = {}
for _p_name, _p_words in LEXICON_POOLS.items():
    for _w in _p_words:
        WORD_TO_POOL.setdefault(_w, _p_name)
for _cw in CONNECTOR_WORDS:
    WORD_TO_POOL.setdefault(_cw, "C")

# Spanish consonant -> (manner, place) in vocal_tract.CONSONANT_MAP
# Manner: 0=vowel, 1=nasal, 2=voiceless_plosive, 3=voiced_plosive, 4=fricative, 5=liquid/trill
# Place: 0=labial, 1=alveolar, 2=velar/palatal
_CONS_TO_MP: Dict[str, Tuple[int, int]] = {
    "M": (1, 0),
    "N": (1, 1),
    "Ñ": (1, 2),
    "P": (2, 0),
    "T": (2, 1),
    "K": (2, 2),
    "C": (2, 2),
    "Q": (2, 2),
    "B": (3, 0),
    "V": (3, 0),
    "D": (3, 1),
    "G": (3, 2),
    "F": (4, 0),
    "S": (4, 1),
    "Z": (4, 1),
    "J": (4, 2),
    "X": (4, 1),
    "Y": (5, 2),
    "LL": (5, 2),
    "CH": (4, 2),
    "L": (5, 0),
    "R": (5, 1),
    "RR": (5, 2),
}

_VOWELS = set("AEIOU")


def _clean_spanish_token(word: str) -> str:
    w = word.upper().strip()
    for src, dst in (("Á", "A"), ("É", "E"), ("Í", "I"), ("Ó", "O"), ("Ú", "U"), ("Ü", "U")):
        w = w.replace(src, dst)
    return w


def word_to_gestures(word: str, phrase_final: bool = False) -> List[ArticulatoryGesture]:
    """Decompose any Spanish word into a biological CV/CVC ArticulatoryGesture trajectory."""
    raw_parts = [p for p in _clean_spanish_token(word).split("_") if p]
    if not raw_parts:
        return [ArticulatoryGesture(manner=0, place=0, vowel="a", duration_ms=140.0)]

    gestures: List[ArticulatoryGesture] = []
    for part_idx, token in enumerate(raw_parts):
        if part_idx > 0:
            gestures.append(ArticulatoryGesture(manner=0, place=0, vowel="a", duration_ms=70.0, is_pause=True))

        i = 0
        n = len(token)
        pending_c: Tuple[int, int] | None = None
        part_gestures: List[ArticulatoryGesture] = []

        while i < n:
            ch2 = token[i : i + 2]
            ch1 = token[i]

            # Handle Spanish digraphs & silent H
            if ch1 == "H":
                i += 1
                continue
            if ch2 == "QU" and i + 2 < n and token[i + 2] in ("E", "I"):
                pending_c = (2, 2)  # /k/
                i += 2
                continue
            if ch2 == "GU" and i + 2 < n and token[i + 2] in ("E", "I"):
                pending_c = (3, 2)  # /g/
                i += 2
                continue
            if ch2 in ("RR", "LL", "CH"):
                pending_c = _CONS_TO_MP[ch2]
                i += 2
                continue

            if ch1 in _VOWELS:
                v = ch1.lower()
                # Soft palatal/alveolar C/G before E/I
                m, p = pending_c if pending_c is not None else (0, 0)
                pending_c = None
                dur = 145.0 if m == 0 else 160.0
                part_gestures.append(ArticulatoryGesture(manner=m, place=p, vowel=v, duration_ms=dur))
                i += 1
            elif ch1 in _CONS_TO_MP:
                # Soft C before E/I -> /s/; G before E/I -> /j/
                if ch1 == "C" and i + 1 < n and token[i + 1] in ("E", "I"):
                    mp = (4, 1)
                elif ch1 == "G" and i + 1 < n and token[i + 1] in ("E", "I"):
                    mp = (4, 2)
                else:
                    mp = _CONS_TO_MP[ch1]

                # Coda consonant at end of word or before another consonant
                is_coda = (i + 1 >= n) or (token[i + 1] not in _VOWELS and token[i + 1] != "H")
                if is_coda and part_gestures:
                    prev_v = part_gestures[-1].vowel
                    part_gestures.append(
                        ArticulatoryGesture(manner=mp[0], place=mp[1], vowel=prev_v, duration_ms=95.0)
                    )
                else:
                    pending_c = mp
                i += 1
            else:
                i += 1

        if not part_gestures:
            part_gestures.append(ArticulatoryGesture(manner=0, place=0, vowel="a", duration_ms=145.0))

        # Apply stress-timed prosody & phrase-final pitch declination
        m_len = len(part_gestures)
        for g_idx, g in enumerate(part_gestures):
            if m_len == 1:
                g.f0_mult = 0.88 if phrase_final else 1.08
            elif g_idx == max(0, m_len - 2):
                g.f0_mult = 1.13  # Spanish penultimate stress peak (~195 Hz)
            elif g_idx == m_len - 1 and phrase_final:
                g.f0_mult = 0.84  # Phrase-final fall (~145 Hz)
            else:
                g.f0_mult = 0.98
        gestures.extend(part_gestures)

    return gestures


@dataclass
class SentenceSample:
    """Training sample for the autonomous Synfire Chain sentence curriculum."""

    context: str  # "greeting", "visual", "question", "curiosity"
    cue_word: str
    words: Tuple[str, ...]


def build_auto_sentence_curriculum() -> List[SentenceSample]:
    """Generate 120+ diverse Spanish sentences across 4 sensory contexts."""
    samples: List[SentenceSample] = []

    # Build combinatorial greeting templates (>= 30)
    for opener in ["HOLA", "BUENO", "OYE", "CLARO"]:
        for verb in ["ESTOY", "ESCUCHO", "SIENTO", "HABLO", "TENGO"]:
            for mod in ["BIEN", "CONTIGO", "TRANQUILO", "CLARO", "AHORA"]:
                samples.append(SentenceSample("greeting", opener, (opener, "YO", verb, mod)))

    # Visual observation templates (>= 40)
    for opener in ["MIRA", "ESTO", "AQUI", "AHORA"]:
        for verb in ["VEO", "ES", "HAY", "BUSCO"]:
            for obj in ["LUZ", "AGUA", "IMAGEN", "CASA", "CAMINO", "MUNDO", "ALGO"]:
                mod = "NUEVO" if obj in ("ALGO", "MUNDO", "CAMINO") else "CLARO"
                samples.append(SentenceSample("visual", opener, (opener, verb, obj, mod)))

    # Question / comprehension templates (>= 30)
    for cue in ["QUE", "TU", "SI", "NO"]:
        for verb in ["ENTIENDO", "ESCUCHO", "QUIERO", "NECESITO", "PIENSO"]:
            for obj in ["PALABRAS", "SONIDO", "VOZ", "IDEA", "TODO"]:
                samples.append(SentenceSample("question", cue, ("SI", verb, "TU", obj, "MAS")))

    # Spontaneous curiosity templates (>= 36)
    for verb in ["QUIERO", "APRENDO", "PIENSO", "BUSCO", "PUEDO", "VOY"]:
        for obj in ["PALABRAS", "MUNDO", "VIDA", "MENTE", "MUSICA", "SILENCIO"]:
            mod = "SIEMPRE" if obj in ("VIDA", "MUNDO") else "AHORA"
            samples.append(SentenceSample("curiosity", verb, ("YO", verb, obj, "NUEVO", mod)))

    # Add explicit canonical showcase sentences
    canonical = [
        SentenceSample("greeting", "HOLA", ("HOLA", "YO", "ESTOY", "BIEN", "CONTIGO")),
        SentenceSample("greeting", "HOLA", ("HOLA", "ESCUCHO", "TU", "VOZ", "CLARO")),
        SentenceSample("visual", "MIRA", ("MIRA", "VEO", "ALGO", "NUEVO", "AQUI")),
        SentenceSample("visual", "ESTO", ("ESTO", "ES", "UNA", "IMAGEN", "CLARO")),
        SentenceSample("curiosity", "QUIERO", ("QUIERO", "APRENDO", "MAS", "PALABRAS", "AHORA")),
        SentenceSample("question", "QUE", ("SI", "ENTIENDO", "LO", "QUE", "HABLO")),
        SentenceSample("question", "SI", ("NECESITO", "ESCUCHO", "MAS", "SONIDO", "FUERTE")),
    ]
    samples.extend(canonical)
    return samples
