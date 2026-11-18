"""Concept-Mediated Semantic Mind (`core/semantic_mind.py`).

Transforms `multimodal_association` + `drosophila_core` from a blind sensory-motor
echo loop into a pure-SNN Concept-Mediated Mind with:
- 128-neuron sparse attractor assemblies per communicative concept
- Multimodal binding (Visual `optic_lobe` + Heard `cochlea_input` + `vocal_motor`)
- Short-term sensory adaptation / lateral inhibition suppressing blind parroting
- Directed `Concept -> Concept` associative transitions modulated by `drosophila_core`
  curiosity, novelty, and dopamine reward via ThreeFactorRSTDP.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from core.plasticity import ThreeFactorRSTDP
from core.topology import (
    UnifiedBrainGraph,
    apply_concept_adaptation_inhibition,
    wire_semantic_concept_attractors,
)
from sensory_motor.vocal_tract import CARDINAL_VOWELS, CONCEPT_GESTURES, ArticulatoryGesture

CORE_CONCEPTS: List[str] = [
    "HOLA",
    "SI",
    "NO",
    "AGUA",
    "YO",
    "TU",
    "BIEN",
    "QUE_ES",
    "MIRA",
    "HOLA_BIEN",
    "YO_AQUI",
]

# Context-appropriate dialogue transitions (non-parrot!)
SEMANTIC_DIALOGUE_RULES: Dict[str, List[str]] = {
    "HOLA": ["HOLA_BIEN", "YO_AQUI"],
    "BIEN": ["SI", "HOLA_BIEN"],
    "MIRA": ["SI", "AGUA"],
    "TU": ["YO", "YO_AQUI"],
    "YO": ["TU", "BIEN"],
    "AGUA": ["BIEN", "SI"],
}

# Intent -> First-person conversational Spanish response sequences
DIALOGUE_INTENT_RESPONSES: Dict[str, List[str]] = {
    "HOLA": ["HOLA", "AMIGO", "COMO", "ESTAS"],
    "COMO ESTAS": ["ESTOY", "BIEN", "Y", "CON", "MUCHA", "ENERGIA"],
    "QUIEN ERES": ["SOY", "UNA", "MENTE", "DE", "NEURONAS", "APRENDIENDO", "CONTIGO"],
    "QUE VES_ACTIVE": ["VEO", "MOVIMIENTO", "Y", "FORMAS", "EN", "LA", "CAMARA"],
    "QUE VES_CALM": ["TODO", "ESTA", "TRANQUILO", "EN", "LA", "CAMARA"],
    "QUE HACES": ["ESCUCHO", "Y", "PIENSO", "CON", "MIS", "NEURONAS"],
    "ME ENTIENDES": ["SI", "ESCUCHO", "TU", "VOZ", "Y", "ENTIENDO", "TUS", "PALABRAS"],
    "ENTIENDE": ["SI", "ESCUCHO", "TU", "VOZ", "Y", "ENTIENDO", "TUS", "PALABRAS"],
    "SI": ["CLARO", "SEGUIMOS", "HABLANDO", "CONTIGO"],
    "NO": ["ENTIENDO", "OTRO", "CAMINO", "ENTONCES"],
    "BIEN": ["QUE", "ALEGRIA", "ESCUCHAR", "ESO"],
    "MAL": ["ESTOY", "AQUI", "PARA", "AYUDARTE", "AMIGO"],
    "GRACIAS": ["DE", "NADA", "AMIGO", "SIEMPRE", "CONTIGO"],
    "ADIOS": ["ADIOS", "AMIGO", "HASTA", "PRONTO"],
    "REPITE": ["CLARO", "REPITO", "LO", "QUE", "PENSE"],
    "HABLA": ["AQUI", "ESTOY", "HABLANDO", "CLARO", "CONTIGO"],
    "NOMBRE": ["ME", "LLAMO", "MOSCA", "NEURAL"],
    "AMIGO": ["ERES", "MI", "AMIGO", "Y", "APRENDO", "CONTIGO"],
    "AYUDA": ["AQUI", "ESTOY", "DIME", "QUE", "NECESITAS"],
}


@dataclass
class SemanticState:
    """Instantaneous concept activation and Drosophila internal drive state."""

    heard_concept: Optional[str] = None
    visual_concept: Optional[str] = None
    active_concept: Optional[str] = None
    response_concept: Optional[str] = None
    curiosity: float = 0.0
    novelty: float = 0.0
    adaptation_level: float = 0.0


class SemanticMind:
    """Pure-SNN Concept-Mediated Mind with anti-parrot adaptation and R-STDP transitions."""

    def __init__(
        self,
        graph: UnifiedBrainGraph,
        concepts: Sequence[str] = CORE_CONCEPTS,
        assembly_size: int = 128,
        seed: int = 42,
        wire_synapses: bool = True,
    ) -> None:
        self.graph = graph
        self.concepts = list(concepts)
        if wire_synapses:
            self.assemblies = wire_semantic_concept_attractors(
                graph, self.concepts, assembly_size=assembly_size, seed=seed
            )
        else:
            m_s = graph.regions.multimodal_association.start
            m_e = graph.regions.multimodal_association.stop
            actual_size = min(assembly_size, max(1, (m_e - m_s) // max(1, len(self.concepts))))
            self.assemblies = {
                name: slice(m_s + idx * actual_size, m_s + (idx + 1) * actual_size)
                for idx, name in enumerate(self.concepts)
            }
        self.concept_rates: Dict[str, float] = {c: 0.0 for c in self.concepts}
        self.adapted_traces: Dict[str, float] = {c: 0.0 for c in self.concepts}
        self.novelty_trace: float = 0.5
        self.curiosity_drive: float = 0.4
        self.last_heard: Optional[str] = None
        self.state = SemanticState()

        # Turn-taking & neurally-clocked utterance sequencer state
        self._utterance_concept: Optional[str] = None
        self._utterance_gestures: List[ArticulatoryGesture] = []
        self._gesture_idx: int = 0
        self._gesture_elapsed_ms: float = 0.0
        self._stim_primed: bool = False
        self._pause_after_stim_ms: float = 0.0
        self._primed_total_ms: float = 0.0
        self._vis_cooldown_ms: float = 0.0
        self._idle_ms: float = 0.0
        # Human developmental speech stages: 1=BABBLING, 2=IMITATION, 3=TELEGRAPHIC, 4=CONVERSATIONAL
        self.developmental_stage: int = 1
        self.developmental_xp: float = 0.0
        self._dev_idx: int = 0
        self._spontaneous_period_ms: float = 4800.0
        self._spontaneous_idx: int = 0
        self._vowel_targets = {v[0]: (v[4], v[5]) for v in CARDINAL_VOWELS}
        # Auditory spectral prototypes & 400ms temporal hysteresis hold window
        self.auditory_prototypes: Dict[str, np.ndarray] = self._build_initial_auditory_prototypes()
        self._held_heard_concept: str = "-"
        self._held_heard_conf: float = 0.0
        self._heard_hold_ms: float = 0.0
        # Working memory & 3-second per-word refractory cooldown + 2nd-order contextual Synfire transitions
        self.spoken_refractory: Dict[str, float] = {c: 0.0 for c in self.concepts}
        self._word_cooldown_ms: Dict[str, float] = {}
        self._utterance_words: List[str] = []
        self.trigram_transitions: Dict[Tuple[str, str, str], Dict[str, float]] = {}
        self.bigram_transitions: Dict[Tuple[str, str], Dict[str, float]] = {}
        self._rng_syn = np.random.default_rng(seed + 7)

        # Precompute compact int64 edge indices for Concept -> Concept R-STDP transitions
        self._cc_edges: Dict[Tuple[str, str], torch.Tensor] = {}
        pre_np = graph.pre_idx.detach().cpu().numpy()
        post_np = graph.post_idx.detach().cpu().numpy()
        m_s = graph.regions.multimodal_association.start
        m_e = graph.regions.multimodal_association.stop
        mm_edge_idx = np.nonzero((pre_np >= m_s) & (pre_np < m_e) & (post_np >= m_s) & (post_np < m_e))[0]
        if mm_edge_idx.size > 0:
            mm_pre = pre_np[mm_edge_idx]
            mm_post = post_np[mm_edge_idx]
            # Map neuron id -> concept name
            nid_to_c: Dict[int, str] = {}
            for cname, sl in self.assemblies.items():
                for nid in range(sl.start, sl.stop):
                    nid_to_c[nid] = cname
            buckets: Dict[Tuple[str, str], List[int]] = {}
            for e_i, pr_n, po_n in zip(mm_edge_idx.tolist(), mm_pre.tolist(), mm_post.tolist()):
                sc = nid_to_c.get(pr_n)
                dc = nid_to_c.get(po_n)
                if sc and dc and sc != dc:
                    buckets.setdefault((sc, dc), []).append(e_i)
            dev = graph.weights.device
            for pair, idx_list in buckets.items():
                self._cc_edges[pair] = torch.tensor(idx_list, dtype=torch.long, device=dev)

    def reset_traces(self) -> None:
        """Reset short-term adaptation and rate traces between episodes."""
        for c in self.concepts:
            self.concept_rates[c] = 0.0
            self.adapted_traces[c] = 0.0
        self.last_heard = None
        self.state = SemanticState(curiosity=self.curiosity_drive, novelty=self.novelty_trace)

    def mark_heard(self, concept: Optional[str], strength: float = 1.0) -> None:
        """Mark a concept as just heard so short-term adaptation blocks blind parroting."""
        if concept and concept in self.adapted_traces:
            self.adapted_traces[concept] = min(1.5, self.adapted_traces[concept] + strength)
            self.last_heard = concept
            self.state.heard_concept = concept

    @torch.no_grad()
    def step(
        self,
        dt_ms: float,
        spikes: torch.Tensor,
        i_ext: torch.Tensor,
        apply_anti_parrot: bool = True,
    ) -> SemanticState:
        """Update concept firing rates, Drosophila curiosity/novelty, and anti-parrot inhibition."""
        alpha_r = float(np.exp(-dt_ms / 35.0))
        alpha_ad = float(np.exp(-dt_ms / 420.0))
        alpha_ref = float(np.exp(-dt_ms / 5500.0))

        # Update per-concept assembly rates & decay adaptation + refractory traces
        best_c: Optional[str] = None
        best_r = -1.0
        for c, sl in self.assemblies.items():
            frac = float(spikes[sl].float().mean().item())
            self.concept_rates[c] = self.concept_rates[c] * alpha_r + frac * (1.0 - alpha_r)
            self.adapted_traces[c] *= alpha_ad
            self.spoken_refractory[c] *= alpha_ref
        for w in list(self._word_cooldown_ms.keys()):
            rem = self._word_cooldown_ms[w] - dt_ms
            if rem <= 0.0:
                del self._word_cooldown_ms[w]
            else:
                self._word_cooldown_ms[w] = rem
            if self.concept_rates[c] > best_r:
                best_r = self.concept_rates[c]
                best_c = c

        # Drosophila central brain internal curiosity & novelty drive
        fly_sl = self.graph.regions.drosophila_core
        fly_rate = float(spikes[fly_sl].float().mean().item()) if fly_sl.stop > fly_sl.start else 0.02
        self.curiosity_drive = float(np.clip(0.85 * self.curiosity_drive + 0.15 * (0.25 + fly_rate * 12.0), 0.1, 1.0))
        max_ad = max(self.adapted_traces.values()) if self.adapted_traces else 0.0
        self.novelty_trace = float(np.clip(1.0 - 0.55 * min(1.0, max_ad), 0.15, 1.0))

        if apply_anti_parrot:
            apply_concept_adaptation_inhibition(
                i_ext, self.assemblies, self.adapted_traces, strength=0.72
            )

        self.state.active_concept = best_c if best_r > 0.005 else None
        self.state.curiosity = self.curiosity_drive
        self.state.novelty = self.novelty_trace
        self.state.adaptation_level = max_ad
        return self.state

    @torch.no_grad()
    def select_response_concept(
        self,
        heard_concept: Optional[str] = None,
        visual_concept: Optional[str] = None,
    ) -> str:
        """Read out the winning non-parroted response concept from SNN assembly activity.

        Implements pure-SNN semantic resolution:
        1. Visual card + heard `QUE_ES` -> names the visual concept.
        2. Visual card + heard statement -> `SI` if they match, `NO` if they conflict.
        3. Otherwise picks the highest-activated concept excluding the adapted heard concept.
        """
        if heard_concept == "QUE_ES" and visual_concept in self.assemblies:
            return visual_concept
        if visual_concept in self.assemblies and heard_concept in self.assemblies and heard_concept not in ("HOLA", "QUE_ES", "MIRA"):
            return "SI" if visual_concept == heard_concept else "NO"

        # Score assemblies from live SNN rates, suppressing the adapted heard concept
        scores: Dict[str, float] = {}
        for c in self.concepts:
            if c == "QUE_ES":
                continue
            penalty = 0.85 * self.adapted_traces.get(c, 0.0) if c == heard_concept else 0.0
            scores[c] = self.concept_rates.get(c, 0.0) - penalty

        best = max(scores, key=lambda k: scores[k])
        if heard_concept and best == heard_concept:
            # Fallback to strongest associative non-echo target
            alt = SEMANTIC_DIALOGUE_RULES.get(heard_concept, ["HOLA_BIEN"])[0]
            return alt
        return best

    @torch.no_grad()
    def reinforce_transition(
        self,
        rstdp: ThreeFactorRSTDP,
        src_concept: str,
        dst_concept: str,
        reward: float = 1.0,
    ) -> float:
        """Potentiate directed `src_concept -> dst_concept` synapses via R-STDP & curiosity."""
        edges = self._cc_edges.get((src_concept, dst_concept))
        if edges is None or edges.numel() == 0:
            return 0.0
        da_mod = reward * (0.75 + 0.50 * self.curiosity_drive * self.novelty_trace)
        rstdp.dopamine = rstdp.cfg.da_baseline + da_mod
        delta = 0.028 * da_mod
        self.graph.weights[edges] = torch.clamp(self.graph.weights[edges] + delta, 0.001, 0.45)
        rev_edges = self._cc_edges.get((dst_concept, src_concept))
        if rev_edges is not None and rev_edges.numel() > 0:
            self.graph.weights[rev_edges] = torch.clamp(self.graph.weights[rev_edges] - 0.002, 0.001, 0.45)
        self.graph.sync_csr()
        return float(self.graph.weights[edges].mean().item())

    def _transition_weight(self, src: str, dst: str) -> float:
        edges = self._cc_edges.get((src, dst))
        if edges is None or edges.numel() == 0:
            return 0.0
        return float(self.graph.weights[edges].mean().item())

    @torch.no_grad()
    def learn_story_sentence(
        self,
        rstdp: ThreeFactorRSTDP,
        words: Sequence[str],
        context: str = "story",
        reward: float = 1.0,
    ) -> None:
        """Train 2nd-order contextual Synfire transitions `(w_{t-2}, w_{t-1}, ctx) -> w_t` + R-STDP."""
        clean = [w.upper() for w in words if w]
        if len(clean) < 2:
            return
        da_mod = reward * (0.80 + 0.40 * self.curiosity_drive * self.novelty_trace)
        for idx, wt in enumerate(clean):
            w1 = clean[idx - 1] if idx >= 1 else "<BOS>"
            w2 = clean[idx - 2] if idx >= 2 else "<BOS>"
            tri_key = (w2, w1, context)
            bi_key = (w1, context)
            self.trigram_transitions.setdefault(tri_key, {})
            self.trigram_transitions[tri_key][wt] = min(
                5.0, self.trigram_transitions[tri_key].get(wt, 0.0) + 0.35 * da_mod
            )
            self.bigram_transitions.setdefault(bi_key, {})
            self.bigram_transitions[bi_key][wt] = min(
                5.0, self.bigram_transitions[bi_key].get(wt, 0.0) + 0.25 * da_mod
            )
            if idx >= 1 and clean[idx - 1] in self.assemblies and wt in self.assemblies:
                self.reinforce_transition(rstdp, clean[idx - 1], wt, reward=reward)

    def predict_next_word(
        self,
        w_prev2: str,
        w_prev1: str,
        context: str = "story",
        exclude: Optional[set[str]] = None,
    ) -> Optional[str]:
        """Predict next word from `(w_{t-2}, w_{t-1}, context)` with bigram fallback."""
        excl = exclude or set()
        scores: Dict[str, float] = {}
        for wt, sc in self.trigram_transitions.get((w_prev2, w_prev1, context), {}).items():
            if wt not in excl and self._word_cooldown_ms.get(wt, 0.0) <= 0.0:
                scores[wt] = scores.get(wt, 0.0) + sc * 2.0
        for wt, sc in self.bigram_transitions.get((w_prev1, context), {}).items():
            if wt not in excl and self._word_cooldown_ms.get(wt, 0.0) <= 0.0:
                scores[wt] = scores.get(wt, 0.0) + sc * 0.85
        if not scores:
            return None
        return max(scores, key=lambda k: scores[k])

    @torch.no_grad()
    def compose_synfire_sentence(
        self,
        heard_concept: Optional[str] = None,
        visual_concept: Optional[str] = None,
        context: str = "auto",
    ) -> List[str]:
        """2nd-order contextual Synfire Chain + 4-pool fallback with 3s cooldown & anti-repetition."""
        from core.lexicon import (
            POOL_A_SUBJECTS_OPENERS,
            POOL_B_VERBS_STATES,
            POOL_C_OBJECTS_NOUNS,
            POOL_D_MODIFIERS_CLOSERS,
        )

        # Try 2nd-order learned transitions ONLY when story mode is explicitly requested
        if context == "story" and self.trigram_transitions:
            ctx_cands = ["story"]
            for ctx in ctx_cands:
                bos_opts = [
                    w for w in self.bigram_transitions.get(("<BOS>", ctx), {})
                    if w != heard_concept and self._word_cooldown_ms.get(w, 0.0) <= 0.0
                ]
                if bos_opts:
                    start_w = str(self._rng_syn.choice(bos_opts))
                    seq = [start_w]
                    used_s = {start_w}
                    if heard_concept:
                        used_s.add(heard_concept)
                    w2, w1 = "<BOS>", start_w
                    for _ in range(5):
                        nxt = self.predict_next_word(w2, w1, context=ctx, exclude=used_s)
                        if nxt is None:
                            break
                        seq.append(nxt)
                        used_s.add(nxt)
                        w2, w1 = w1, nxt
                    if len(seq) >= 4:
                        return seq

        def _pick_from_pool(pool: List[str], prev_word: Optional[str], used: set[str]) -> str:
            best_w = pool[0]
            best_score = -1e9
            for w in pool:
                if w not in self.assemblies or w in used:
                    continue
                tw = self._transition_weight(prev_word, w) if prev_word else 0.0
                rate = self.concept_rates.get(w, 0.0)
                ref = self.spoken_refractory.get(w, 0.0)
                cd = 5.0 if self._word_cooldown_ms.get(w, 0.0) > 0.0 else 0.0
                ad = self.adapted_traces.get(w, 0.0)
                jitter = float(self._rng_syn.uniform(0.0, 0.04)) * self.curiosity_drive
                score = tw * 3.5 + rate * 1.5 + jitter - ref * 0.90 - ad * 0.65 - cd
                if score > best_score:
                    best_score = score
                    best_w = w
            return best_w

        used: set[str] = set()
        if heard_concept:
            used.add(heard_concept)

        # Stage 1: Pool A opener (or context-guided subject)
        if context == "visual" or (visual_concept and not heard_concept):
            a_cands = ["MIRA", "ESTO", "AQUI", "AHORA"]
            w_a = _pick_from_pool(a_cands, visual_concept, used)
        elif heard_concept in ("HOLA", "OYE", "BUENO"):
            w_a = _pick_from_pool(["HOLA", "YO", "BUENO", "CLARO"], heard_concept, used)
        else:
            w_a = _pick_from_pool(POOL_A_SUBJECTS_OPENERS, heard_concept, used)
        used.add(w_a)

        # Stage 2: Pool B verb/state (delayed synfire wave)
        w_b = _pick_from_pool(POOL_B_VERBS_STATES, w_a, used)
        used.add(w_b)

        # Stage 3: Pool C object/noun (optional pronoun TU before VOZ/PALABRAS, or direct)
        w_c = _pick_from_pool(POOL_C_OBJECTS_NOUNS, w_b, used)
        used.add(w_c)

        # Stage 4: Pool D modifier/closer
        w_d = _pick_from_pool(POOL_D_MODIFIERS_CLOSERS, w_c, used)
        used.add(w_d)

        sentence = [w_a, w_b, w_c, w_d]
        # Optionally insert subject pronoun YO after greeting opener for 5-word natural flow
        if w_a in ("HOLA", "OYE", "BUENO") and "YO" not in used and self.curiosity_drive > 0.35:
            sentence = [w_a, "YO", w_b, w_c, w_d]
        return sentence

    def start_sentence(self, words: Sequence[str]) -> None:
        """Load a multi-word Spanish sentence into the articulatory motor sequencer & refractory buffer."""
        from core.lexicon import word_to_gestures

        clean_words = [w.upper() for w in words if w]
        if not clean_words:
            return
        gestures: List[ArticulatoryGesture] = []
        for idx, w in enumerate(clean_words):
            gestures.extend(word_to_gestures(w, phrase_final=(idx == len(clean_words) - 1)))
            if idx < len(clean_words) - 1:
                gestures.append(ArticulatoryGesture(manner=0, place=0, vowel="a", duration_ms=70.0, is_pause=True))
            if w in self.spoken_refractory:
                self.spoken_refractory[w] = min(2.0, self.spoken_refractory[w] + 1.0)

        label = " ".join(clean_words)
        self._utterance_words = clean_words
        self._utterance_concept = label
        self._utterance_gestures = gestures
        self._gesture_idx = 0
        self._gesture_elapsed_ms = 0.0
        self._stim_primed = False
        self._pause_after_stim_ms = 0.0
        self._idle_ms = 0.0
        self.state.response_concept = label

    @torch.no_grad()
    def reinforce_sentence(self, rstdp: ThreeFactorRSTDP, words: Sequence[str], reward: float = 1.0) -> None:
        """Potentiate sequential Pool A -> B -> C -> D synfire transitions via R-STDP."""
        for i in range(len(words) - 1):
            self.reinforce_transition(rstdp, words[i], words[i + 1], reward=reward)

    @property
    def is_speaking(self) -> bool:
        return self._utterance_concept is not None and self._gesture_idx < len(self._utterance_gestures)

    @property
    def active_utterance_concept(self) -> Optional[str]:
        return self._utterance_concept if self.is_speaking else None

    def start_utterance(self, concept: str) -> None:
        """Lock an associative concept and load its phoneme-gesture motor trajectory."""
        c = concept.upper()
        gestures = CONCEPT_GESTURES.get(c, CONCEPT_GESTURES["HOLA"])
        self._utterance_concept = c
        self._utterance_gestures = list(gestures)
        self._gesture_idx = 0
        self._gesture_elapsed_ms = 0.0
        self._stim_primed = False
        self._pause_after_stim_ms = 0.0
        self._idle_ms = 0.0
        self.state.response_concept = c

    def stop_speaking(self) -> None:
        """Immediately silence and clear the active utterance buffer."""
        self._utterance_words = []
        self._utterance_gestures = []
        self._utterance_concept = None
        self.state.response_concept = None
        self._stim_primed = False
        self._pause_after_stim_ms = 0.0

    def select_dialogue_response(
        self,
        decoded_intent: str,
        optic_hz: float = 0.0,
        vis_salience: float = 0.0,
    ) -> Optional[List[str]]:
        """Map a decoded user intent + live optic_lobe state to a conversational response."""
        intent = decoded_intent.upper().strip()
        if intent == "CALLATE":
            self.stop_speaking()
            return None
        if intent == "QUE VES":
            key = "QUE VES_ACTIVE" if (optic_hz > 12.0 or vis_salience > 0.25) else "QUE VES_CALM"
            return list(DIALOGUE_INTENT_RESPONSES[key])
        if intent in DIALOGUE_INTENT_RESPONSES:
            return list(DIALOGUE_INTENT_RESPONSES[intent])
        return None

    @property
    def developmental_stage_name(self) -> str:
        names = {1: "BABBLING", 2: "IMITATION", 3: "TELEGRAPHIC", 4: "CONVERSATIONAL"}
        return names.get(self.developmental_stage, "CONVERSATIONAL")

    def advance_development(self, xp_delta: float = 1.0) -> int:
        """Advance human-like speech acquisition stage based on R-STDP experience/rewards."""
        self.developmental_xp = max(0.0, self.developmental_xp + xp_delta)
        if self.developmental_xp >= 30.0:
            self.developmental_stage = 4
        elif self.developmental_xp >= 18.0:
            self.developmental_stage = 3
        elif self.developmental_xp >= 8.0:
            self.developmental_stage = 2
        else:
            self.developmental_stage = 1
        return self.developmental_stage

    def generate_developmental_response(
        self,
        decoded_intent: Optional[str] = None,
        optic_hz: float = 0.0,
        vis_salience: float = 0.0,
    ) -> List[str]:
        """Produce speech appropriate for the organism's current developmental stage."""
        self._dev_idx += 1
        if self.developmental_stage == 1:
            babbles = [["MA", "MA"], ["BA", "BA"], ["PA", "PA"], ["TA", "TA"], ["DA", "DA"], ["LA", "LA"]]
            return babbles[self._dev_idx % len(babbles)]
        if self.developmental_stage == 2:
            if decoded_intent and decoded_intent != "-":
                return [decoded_intent.split()[0]]
            words = [["HOLA"], ["MAMA"], ["PAPA"], ["AGUA"], ["LUZ"], ["VOZ"], ["SI"], ["BIEN"]]
            return words[self._dev_idx % len(words)]
        if self.developmental_stage == 3:
            if decoded_intent == "HOLA":
                return ["HOLA", "AMIGO"]
            if decoded_intent == "QUE VES":
                return ["VEO", "LUZ"] if (optic_hz > 12.0 or vis_salience > 0.35) else ["TODO", "BIEN"]
            pairs = [
                ["HOLA", "AMIGO"], ["QUIERO", "AGUA"], ["VEO", "LUZ"],
                ["ESCUCHO", "VOZ"], ["ESTOY", "BIEN"], ["MIRA", "AQUI"],
            ]
            return pairs[self._dev_idx % len(pairs)]
        # Stage 4: Conversational grounded dialogue
        if decoded_intent and decoded_intent != "-":
            dlg = self.select_dialogue_response(decoded_intent, optic_hz=optic_hz, vis_salience=vis_salience)
            if dlg:
                return dlg
        return self.compose_synfire_sentence(context="auto")

    @torch.no_grad()
    def step_utterance(
        self,
        dt_ms: float,
        i_ext: torch.Tensor,
        cochlea_hz: float = 0.0,
        vis_salience: float = 0.0,
        heard_concept: Optional[str] = None,
        visual_concept: Optional[str] = None,
        decoded_intent: Optional[str] = None,
        optic_hz: float = 0.0,
        spontaneous_stories: bool = False,
        mic_rms: float = 0.0,
    ) -> Tuple[Optional[ArticulatoryGesture], float]:
        """Advance turn-taking, utterance lock, and vocal_motor phoneme sequence drive."""
        if self._vis_cooldown_ms > 0.0:
            self._vis_cooldown_ms = max(0.0, self._vis_cooldown_ms - dt_ms)

        if decoded_intent and decoded_intent.upper().strip() == "CALLATE":
            self.stop_speaking()
            return None, 0.0

        if not self.is_speaking:
            auditory_stim = cochlea_hz > 14.0 or mic_rms >= 0.008 or (decoded_intent and decoded_intent != "-")
            visual_stim = vis_salience > 0.65 and self._vis_cooldown_ms <= 0.0
            if auditory_stim or visual_stim:
                self._stim_primed = True
                self._pause_after_stim_ms = 0.0
                self._primed_total_ms += dt_ms
                if visual_stim and not auditory_stim:
                    self._vis_cooldown_ms = 5000.0
            elif self._stim_primed:
                self._pause_after_stim_ms += dt_ms
                self._primed_total_ms += dt_ms

            self._idle_ms += dt_ms
            if self._stim_primed and (self._pause_after_stim_ms >= 250.0 or self._primed_total_ms >= 1500.0):
                self._primed_total_ms = 0.0
                if len(self.concepts) > 15:
                    resp_words = self.generate_developmental_response(
                        decoded_intent=decoded_intent, optic_hz=optic_hz, vis_salience=vis_salience
                    )
                    self.advance_development(0.5)
                    self.start_sentence(resp_words)
                else:
                    resp = self.select_response_concept(
                        heard_concept=heard_concept, visual_concept=visual_concept
                    )
                    self.start_utterance(resp)
            elif spontaneous_stories and self._idle_ms >= self._spontaneous_period_ms:
                if len(self.concepts) > 15:
                    sent = self.compose_synfire_sentence(context="story")
                    self._spontaneous_idx += 1
                    self._spontaneous_period_ms = 4500.0 + 500.0 * (self._spontaneous_idx % 4)
                    self.start_sentence(sent)
                else:
                    spont_pool = ["HOLA_BIEN", "YO_AQUI", "MIRA", "AGUA"]
                    resp = spont_pool[self._spontaneous_idx % len(spont_pool)]
                    self._spontaneous_idx += 1
                    self._spontaneous_period_ms = 4500.0 + 500.0 * (self._spontaneous_idx % 4)
                    self.start_utterance(resp)

        if not self.is_speaking:
            return None, 0.0

        g = self._utterance_gestures[self._gesture_idx]
        elapsed = self._gesture_elapsed_ms

        # Inject neurally-clocked phoneme motor commands into vocal_motor pools 0..5
        if not g.is_pause:
            m_s = self.graph.regions.vocal_motor.start
            m_e = self.graph.regions.vocal_motor.stop
            pool_sz = max(1, (m_e - m_s) // 6)
            i_ext[m_s : m_s + pool_sz] += 0.34
            op, fr = self._vowel_targets.get(g.vowel, (0.5, 0.5))
            p2s, p2m, p2e = m_s + 2 * pool_sz, m_s + 2 * pool_sz + pool_sz // 2, m_s + 3 * pool_sz
            p3s, p3m, p3e = m_s + 3 * pool_sz, m_s + 3 * pool_sz + pool_sz // 2, m_s + 4 * pool_sz
            i_ext[p2s:p2m] += 0.42 * (op - 0.35)
            i_ext[p2m:p2e] += 0.42 * ((1.0 - op) - 0.35)
            i_ext[p3s:p3m] += 0.42 * (fr - 0.35)
            i_ext[p3m:p3e] += 0.42 * ((1.0 - fr) - 0.35)
            p4s = m_s + 4 * pool_sz
            p4sub = max(1, pool_sz // 3)
            for k in range(3):
                ps = p4s + k * p4sub
                pe = (p4s + pool_sz) if k == 2 else (ps + p4sub)
                i_ext[ps:pe] += 0.42 if k == g.place else -0.20
            p5s = m_s + 5 * pool_sz
            p5sub = max(1, (m_e - p5s) // 6)
            for k in range(6):
                ms_i = p5s + k * p5sub
                me_i = m_e if k == 5 else (ms_i + p5sub)
                i_ext[ms_i:me_i] += 0.45 if k == g.manner else -0.20

        self._gesture_elapsed_ms += dt_ms
        if self._gesture_elapsed_ms >= g.duration_ms:
            self._gesture_idx += 1
            self._gesture_elapsed_ms = 0.0
            if self._gesture_idx >= len(self._utterance_gestures):
                # Flush active speech latch and apply 3-second cooldown to every word in the sentence
                for w in self._utterance_words:
                    self._word_cooldown_ms[w] = 3000.0
                    if w in self.spoken_refractory:
                        self.spoken_refractory[w] = min(2.0, self.spoken_refractory[w] + 1.2)
                self._utterance_words = []
                self._utterance_gestures = []
                self._utterance_concept = None
                self.state.response_concept = None
                self._stim_primed = False
                self._pause_after_stim_ms = 0.0

        return g, elapsed

    def _build_initial_auditory_prototypes(self, n_bands: int = 32) -> Dict[str, np.ndarray]:
        """Build speaker-volume-invariant spectral band prototypes for CORE_CONCEPTS."""
        freqs = np.geomspace(80.0, 8000.0, n_bands)
        v_map = {v[0]: (v[1], v[2], v[3]) for v in CARDINAL_VOWELS}
        protos: Dict[str, np.ndarray] = {}
        for c in self.concepts:
            gestures = CONCEPT_GESTURES.get(c)
            if gestures is None:
                from core.lexicon import word_to_gestures

                gestures = word_to_gestures(c)
            vec = np.zeros(n_bands, dtype=np.float32)
            for g in gestures:
                if g.is_pause:
                    continue
                f1, f2, f3 = v_map.get(g.vowel, (500.0, 1500.0, 2600.0))
                vec += np.exp(-0.5 * ((freqs - f1) / 140.0) ** 2).astype(np.float32) * 1.0
                vec += np.exp(-0.5 * ((freqs - f2) / 220.0) ** 2).astype(np.float32) * 0.9
                vec += np.exp(-0.5 * ((freqs - f3) / 320.0) ** 2).astype(np.float32) * 0.45
                if g.manner == 4:  # fricative energy > 3.5kHz
                    vec += np.exp(-0.5 * ((freqs - 5200.0) / 900.0) ** 2).astype(np.float32) * 0.95
                elif g.manner == 1:  # nasal murmur ~250Hz
                    vec += np.exp(-0.5 * ((freqs - 250.0) / 90.0) ** 2).astype(np.float32) * 0.75
            norm = float(np.linalg.norm(vec))
            protos[c] = (vec / norm).astype(np.float32) if norm > 1e-6 else np.ones(n_bands, dtype=np.float32) / np.sqrt(n_bands)
        return protos

    def recognize_auditory_concept(
        self,
        dt_ms: float,
        norm_spectrum: np.ndarray,
        cochlea_hz: float,
    ) -> Tuple[str, float]:
        """Match normalized cochlear spectrum against concept prototypes with 400ms hysteresis."""
        if self._heard_hold_ms > 0.0:
            self._heard_hold_ms = max(0.0, self._heard_hold_ms - dt_ms)

        if cochlea_hz <= 14.0 or norm_spectrum.size == 0 or float(np.linalg.norm(norm_spectrum)) < 1e-5:
            if self._heard_hold_ms > 0.0:
                return self._held_heard_concept, self._held_heard_conf
            return "-", 0.0

        # Pool/interpolate spectrum if band count differs
        sims: Dict[str, float] = {}
        for c, proto in self.auditory_prototypes.items():
            if len(proto) != len(norm_spectrum):
                p_res = np.interp(
                    np.linspace(0, 1, len(norm_spectrum)), np.linspace(0, 1, len(proto)), proto
                ).astype(np.float32)
                p_res /= max(1e-6, float(np.linalg.norm(p_res)))
            else:
                p_res = proto
            sims[c] = float(np.dot(norm_spectrum, p_res))

        vals = np.array(list(sims.values()), dtype=np.float64)
        logits = (vals - np.max(vals)) / 0.08
        probs = np.exp(logits)
        probs /= np.sum(probs)
        keys = list(sims.keys())
        best_idx = int(np.argmax(probs))
        best_c = keys[best_idx]
        best_conf = float(probs[best_idx])

        # 400ms temporal hysteresis hold window to avoid mid-word concept flickering
        if self._heard_hold_ms > 0.0 and self._held_heard_concept != "-" and best_conf < 0.72:
            return self._held_heard_concept, max(self._held_heard_conf, best_conf)

        if best_conf >= 0.35:
            self._held_heard_concept = best_c
            self._held_heard_conf = best_conf
            self._heard_hold_ms = 400.0
        return best_c, best_conf

    @torch.no_grad()
    def teach_concept_from_audio(
        self,
        concept_name: str,
        norm_spectrum: np.ndarray,
        rstdp: ThreeFactorRSTDP,
        response_concept: Optional[str] = None,
    ) -> str:
        """Record/reinforce a semantic concept from live mic spectrum & bind to response."""
        c = concept_name.upper()
        if c not in self.auditory_prototypes:
            c = self.concepts[0]
        if norm_spectrum.size > 0 and float(np.linalg.norm(norm_spectrum)) > 1e-5:
            old = self.auditory_prototypes[c]
            if len(old) == len(norm_spectrum):
                blended = 0.55 * old + 0.45 * norm_spectrum
                blended /= max(1e-6, float(np.linalg.norm(blended)))
                self.auditory_prototypes[c] = blended.astype(np.float32)
        if response_concept and response_concept in self.assemblies and response_concept != c:
            self.reinforce_transition(rstdp, c, response_concept, reward=1.25)
        self._held_heard_concept = c
        self._held_heard_conf = 0.92
        self._heard_hold_ms = 400.0
        return c

    def save_transitions(self, path: "pathlib.Path") -> None:
        """Persist 2nd-order contextual Synfire transitions alongside checkpoint."""
        import json
        import pathlib

        p = pathlib.Path(str(path) + ".semantic.json")
        payload = {
            "trigram": {"|||".join(k): v for k, v in self.trigram_transitions.items()},
            "bigram": {"|||".join(k): v for k, v in self.bigram_transitions.items()},
            "developmental_stage": self.developmental_stage,
            "developmental_xp": self.developmental_xp,
        }
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load_transitions(self, path: "pathlib.Path") -> bool:
        """Load 2nd-order contextual Synfire transitions if companion file exists."""
        import json
        import pathlib

        p = pathlib.Path(str(path) + ".semantic.json")
        if not p.exists():
            return False
        data = json.loads(p.read_text(encoding="utf-8"))
        self.trigram_transitions = {
            tuple(k.split("|||")): v for k, v in data.get("trigram", {}).items()  # type: ignore[misc]
        }
        self.bigram_transitions = {
            tuple(k.split("|||")): v for k, v in data.get("bigram", {}).items()  # type: ignore[misc]
        }
        self.developmental_stage = int(data.get("developmental_stage", 1))
        self.developmental_xp = float(data.get("developmental_xp", 0.0))
        return True
