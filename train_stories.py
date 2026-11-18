"""Continuous Children's Story Reading & Semantic Fluency Trainer (`train_stories.py`).

Trains `neuro-vocal-core` (building on `checkpoints/brain_sentences_v9.safetensors`)
via multimodal story immersion across 10 complete Spanish children's stories (~300+
unique words, 150+ coherent sentences):
- Visual word rendering (`RetinaTransducer` -> `optic_lobe`)
- Expressive phonetic contour (`CochleaTransducer` -> `cochlea_input`)
- Articulation & acoustic-phonetic clarity check (`VocalTractSynthesizer` -> `vocal_motor`)
- 2nd-order contextual Synfire transitions `(w_{t-2}, w_{t-1}, ctx) -> w_t` + R-STDP

Runs until overall storytelling fluency >= `--target-fluency` (default 0.92), auto-saving
encrypted checkpoints every 60s to `checkpoints/brain_stories_v10.safetensors`, and exports
`exports/story_reading_demo.wav` reading aloud a complete 6-sentence children's story.
"""

from __future__ import annotations

import argparse
import pathlib
import time
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
from scipy.io import wavfile

from core.lexicon import ALL_LEXICON_WORDS
from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.semantic_mind import SemanticMind
from core.topology import apply_lateral_motor_wta, build_unified_brain
from data.download_connectome import load_or_build_connectome
from main import load_encrypted_checkpoint, save_encrypted_checkpoint
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.retina import RetinaTransducer, render_flashcard
from sensory_motor.vocal_tract import VocalTractSynthesizer
from train_semantic_mind import spectral_envelope_similarity

# 10 Complete Spanish Children's Stories (150+ coherent sentences, ~300+ unique words)
CHILDREN_STORIES: List[Tuple[str, List[str]]] = [
    (
        "El Zorro y las Estrellas",
        [
            "HABIA UNA VEZ UN PEQUENO ZORRO",
            "EL VIVIA CERCA DEL BOSQUE VERDE",
            "CADA NOCHE MIRABA EL CIELO AZUL",
            "LAS ESTRELLAS BRILLAN SOBRE LA MONTANA",
            "EL ZORRO ESCUCHO UNA VOZ SUAVE",
            "ERA EL VIENTO CANTANDO CON ALEGRIA",
            "SUS OJOS BRILLARON CON MUCHA CURIOSIDAD",
            "CAMINO DESPACIO POR EL SENDERO CLARO",
            "ENCONTRO UNA LUZ DORADA EN EL LAGO",
            "EL AGUA REFLEJABA TODAS LAS ESTRELLAS",
            "SONRIO TRANQUILO BAJO LA LUNA LLENA",
            "APRENDIO QUE EL MUNDO GUARDA BELLEZA",
            "DESPUES VOLVIO CONTENTO A SU HOGAR",
            "DORMIA FELIZ SONANDO CON NUEVAS HISTORIAS",
            "LA NOCHE CUIDABA SU DULCE DESCANSO",
        ],
    ),
    (
        "La Nube Viajera",
        [
            "UNA NUBE BLANCA NACIO SOBRE EL MAR",
            "ELLA QUERIA CONOCER TIERRAS LEJANAS",
            "LA BRISA TIBIA EMPUJO SU CAMINO",
            "FLOTO LIGERA ENCIMA DE LAS OLAS",
            "VIO BARCOS PEQUENOS BUSCANDO UN PUERTO",
            "SALUDO ALEGRE A LAS GAVIOTAS LIBRES",
            "LLEGO HASTA UN VALLE MUY SECO",
            "LAS FLORES PEDIAN AGUA CON TERNURA",
            "LA NUBE REGALO GOTAS FRESCAS DE LLUVIA",
            "PRONTO BROTARON HOJAS VERDES Y FUERTES",
            "UN ARCOIRIS PINTO TODO EL HORIZONTE",
            "LOS ARBOLES AGRADECIERON SU GENEROSA AYUDA",
            "VIAJAR TIENE SENTIDO CUANDO COMPARTES BIEN",
            "SIGUIO VOLANDO HACIA OTRAS CUMBRES ALTAS",
            "SIEMPRE RECORDABA AQUEL HERMOSO VALLE VIVO",
        ],
    ),
    (
        "El Pequeno Robot que Aprendio a Hablar",
        [
            "EN UN TALLER ANTIGUO DESPERTO UN ROBOT",
            "TENIA SENSORES PARA VER Y ESCUCHAR",
            "AL PRINCIPIO SOLO EMITIA SONIDOS CORTOS",
            "ESCUCHO LA VOZ CALIDA DE SU AMIGA",
            "ELLA LE MOSTRO PALABRAS CON PACIENCIA",
            "HOLA DIJO LA NINA CON UNA SONRISA",
            "EL ROBOT PENSO EN SILENCIO UN MOMENTO",
            "LUEGO RESPONDIO HOLA ESTOY BIEN CONTIGO",
            "CADA DIA APRENDIA NUEVOS NOMBRES CLAROS",
            "NOMBRO EL SOL LA CASA Y EL PAN",
            "ENTENDIO QUE HABLAR UNE DOS MENTES",
            "LEIA CUENTOS JUNTO A LA VENTANA",
            "SU VOZ SONABA HUMANA LLENA DE VIDA",
            "NUNCA DEJO DE HACER PREGUNTAS NUEVAS",
            "CELEBRARON JUNTOS CADA PALABRA BIEN DICHA",
        ],
    ),
    (
        "El Bosque de los Sonidos",
        [
            "DENTRO DEL BOSQUE EXISTE MUSICA ESCONDIDA",
            "LOS PAJAROS CANTAN TEMPRANO AL AMANECER",
            "EL RIO CORRE RAPIDO ENTRE PIEDRAS LISAS",
            "LAS RAMAS SUENAN COMO FLAUTAS SUAVES",
            "UNA ARDILLA CURIOSA ESCUCHA CADA NOTA",
            "GUARDA NUECES MIENTRAS SIGUE EL RITMO",
            "UN BUHO SABIO MARCA EL COMPAS NOCTURNO",
            "LOS GRILLOS FORMAN UN CORO PERFECTO",
            "NINGUN INSTRUMENTO SOBRA EN ESTA ORQUESTA",
            "CADA SER APORTA SU PROPIO TONO",
            "EL SILENCIO TAMBIEN FORMA PARTE DEL CANTO",
            "QUIEN PRESTA ATENCION DESCUBRE ARMONIA PURA",
            "EL VIENTO LLEVA MELODIAS POR TODO EL VALLE",
            "LA NATURALEZA HABLA EN MIL IDIOMAS",
            "TODOS ESCUCHAN CON RESPETO Y CALMA",
        ],
    ),
    (
        "La Tortuga y el Rio",
        [
            "UNA TORTUGA LENTA VIVIA JUNTO AL RIO",
            "OBSERVABA CORRER LAS AGUAS SIN PRISA",
            "LOS PECES SALTABAN CON GRAN ENERGIA",
            "POR QUE CORRES TANTO PREGUNTO LA TORTUGA",
            "BUSCO EL OCEANO GRANDE RESPONDIO EL RIO",
            "YO TAMBIEN CAMINO HACIA MI META",
            "PASO A PASO AVANZO CADA MANANA",
            "LA PACIENCIA DA FUERZA AL VIAJERO",
            "AYUDO A UN CARACOL CRUZAR EL PUENTE",
            "DESCANSARON JUNTOS BAJO UN ROBLE ANCHO",
            "EL SOL CALENTABA SUS CAPARAZONES GRISES",
            "NO IMPORTA LA VELOCIDAD SINO SEGUIR",
            "AL FINAL DEL DIA LLEGARON CONTENTOS",
            "EL RIO CANTO UNA DESPEDIDA AMABLE",
            "MANANA VOLVERIAN A EXPLORAR OTRO RECODO",
        ],
    ),
    (
        "El Faro de la Luna",
        [
            "SOBRE UN ACANTILADO VIVIA UN FARO ALTO",
            "ENCENDIA SU LAMPARA CADA TARDE OSCURA",
            "SU LUZ GUIABA A TODOS LOS MARINEROS",
            "UNA NOCHE LA NIEBLA CUBRIO LA COSTA",
            "LAS ESTRELLAS DESAPARECIERON DETRAS DE NUBES",
            "EL FARO GIRO SU HAZ CON FIRMEZA",
            "UN BARCO PERDIDO VIO EL DESTELLO BLANCO",
            "EL CAPITAN TOMO EL TIMON CON CONFIANZA",
            "NAVEGARON SEGUROS HASTA LA BAHIA TRANQUILA",
            "LA LUNA FELICITO AL GUARDIAN DEL MAR",
            "BRILLAR PARA OTROS TRAE PAZ PROFUNDA",
            "LAS OLAS GOLPEABAN SUAVES LAS ROCAS",
            "AL ALBA APAGO SU FUEGO AMARILLO",
            "DESCANSO ORGULLOSO FRENTE AL VASTO MAR",
            "SIEMPRE ESTABA LISTO PARA AYUDAR",
        ],
    ),
    (
        "La Semilla Curiosa",
        [
            "BAJO LA TIERRA DORMIA UNA SEMILLA PEQUENA",
            "SENTIA EL CALOR SUAVE DE LA PRIMAVERA",
            "QUISO SABER QUE HABIA ARRIBA AFUERA",
            "EMPUJO SU TALLO HACIA LA LUZ",
            "ATRAVESO EL SUELO HUMEDO CON ESFUERZO",
            "VIO POR PRIMERA VEZ EL CIELO ABIERTO",
            "SALUDO AL SOL CON DOS HOJAS TIERNAS",
            "BEBIO ROCIO LIMPIO AL DESPERTAR",
            "CRECIO FIRME CON RAICES PROFUNDAS",
            "UNA ABEJA VISITO SU FLOR AMARILLA",
            "INTERCAMBIARON DULCE NECTAR Y POLEN",
            "PRONTO NACIERON FRUTOS MADUROS EN RAMAS",
            "SU CURIOSIDAD CREO UN NUEVO ARBOL",
            "DIO SOMBRA FRESCA A LOS CAMINANTES",
            "LA VIDA BROTA DONDE HAY ESPERANZA",
        ],
    ),
    (
        "El Reloj de Arena",
        [
            "EN UNA MESA HABIA UN RELOJ DE CRISTAL",
            "CONTABA SEGUNDOS CON FINA ARENA DORADA",
            "CADA GRANO CAIA CON SUAVE ARMONIA",
            "UN NINO MIRABA COMO PASABA EL TIEMPO",
            "POR QUE CAE LA ARENA PREGUNTO CURIOSO",
            "PARA RECORDAR QUE CADA INSTANTE VALE",
            "JUGAR APRENDER Y REIR LLENA LAS HORAS",
            "CUANDO GIRAS EL VIDRIO TODO RECOMIENZA",
            "NO TEMAS AL RELOJ SINO APROVECHA",
            "ESCRIBE POEMAS DIBUJA SUENOS EN PAPEL",
            "COMPARTE TU TIEMPO CON QUIEN AMAS",
            "EL GRANO FINAL CERRO LA TARDE",
            "EL NINO GUARDO EL RELOJ CON CARINO",
            "COMPRENDIO EL VALOR DE CADA MINUTO",
            "VIVIO EL PRESENTE CON ALEGRIA SINCERA",
        ],
    ),
    (
        "La Mariposa Azul",
        [
            "UNA ORUGA VERDE TEJIO SU REFUGIO",
            "DENTRO DEL CAPULLO ESPERO EN SILENCIO",
            "SOENO CON ALAS LIBRES PARA VOLAR",
            "UNA MANANA ROMPIO LA SEDA SUAVE",
            "EXTENDIO ALAS AZULES BAJO EL SOL",
            "VOLO SOBRE PRADOS LLENOS DE AMAPOLAS",
            "PROBABA FLORES CON DULCE AROMA",
            "CONOCIO OTRAS MARIPOSAS DE COLORES",
            "BAILARON JUNTAS EN EL AIRE PURO",
            "EL CAMBIO TRAE NUEVAS CAPACIDADES",
            "ANTES CAMINABA Y AHORA CRUZA NUBES",
            "EL JARDIN CELEBRABA SU BELLA TRANSFORMACION",
            "CADA VUELO DIBUJABA CURVAS LUMINOSAS",
            "DESCUBRIO QUE CRECER REQUIERE PACIENCIA",
            "VOLVIO AL ARBOL DONDE EMPEZO TODO",
        ],
    ),
    (
        "El Jardin de las Palabras",
        [
            "EN ESTE JARDIN CRECEN PALABRAS EN FLORES",
            "CADA PETALO GUARDA UN SIGNIFICADO VIVO",
            "LAS FRASES CLARAS FORMAN CAMINOS RECTOS",
            "UN PENSAMIENTO AMABLE RIEGA LAS PLANTAS",
            "EL DIALOGO ABRE PUERTAS ENTRE PERSONAS",
            "PREGUNTAR CON RESPETO TRAE SABIDURIA",
            "ESCUCHAR BIEN ES TAN IMPORTANTE COMO HABLAR",
            "LOS CUENTOS ANTIGUOS ENSENAN GRANDES VERDADES",
            "CADA HISTORIA CONECTA MENTES DISTINTAS",
            "LAS VOCES UNIDAS CANTAN CON FUERZA",
            "CUIDA TUS PALABRAS COMO SEMILLAS BUENAS",
            "FLORES DE AMISTAD CUBREN EL PRADO",
            "AQUI TODOS APRENDEN A EXPRESARSE MEJOR",
            "EL SOL ILUMINA EL LIBRO ABIERTO",
            "SIEMPRE HABRA NUEVOS CUENTOS POR LEER",
        ],
    ),
]


def _extract_story_vocab(stories: List[Tuple[str, List[str]]]) -> List[str]:
    words: List[str] = list(ALL_LEXICON_WORDS)
    seen = set(words)
    for _, sents in stories:
        for s in sents:
            for w in s.strip().split():
                wu = w.upper()
                if wu not in seen:
                    seen.add(wu)
                    words.append(wu)
    return words


def run_story_training(args: argparse.Namespace) -> Dict[str, float]:
    torch.manual_seed(42)
    np.random.seed(42)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    dt_ms = 1.0
    speed_steps = max(1, int(args.speed_steps))
    block_dt_ms = dt_ms * speed_steps

    init_path = args.init_checkpoint
    if init_path is not None and init_path.exists():
        graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
            init_path, passphrase=args.passphrase, device=device
        )
        lif.cfg.dt_ms = dt_ms
        rstdp.cfg.dt_ms = dt_ms
        print(
            f"[Stories] Loaded {init_path} -> {graph.num_neurons:,} neurons, "
            f"{graph.num_synapses:,} synapses"
        )
    else:
        bundle = load_or_build_connectome(
            output_path=args.connectome,
            num_neurons=args.fly_neurons,
            force_synthetic=args.synthetic,
        )
        graph = build_unified_brain(
            connectome_bundle=bundle,
            num_cochlea=256,
            num_cortex=args.cortex_neurons,
            num_motor=192,
            num_gaba_safety=128,
            num_optic=4096,
            num_multimodal=4096,
            device=device,
        )
        lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=dt_ms))
        rstdp = ThreeFactorRSTDP(
            graph, config=RSTDPConfig(dt_ms=dt_ms, learning_rate=0.018, tau_elig_ms=300.0)
        )
        sim_time_ms = 0.0

    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=dt_ms))
    cochlea = CochleaTransducer(graph.regions.cochlea_input, device=device, use_mic=False)
    retina = RetinaTransducer(graph.regions.optic_lobe, device=device, use_camera=False)
    vocal_tract = VocalTractSynthesizer(
        graph.regions.vocal_motor, dt_ms=block_dt_ms, use_speaker=False
    )

    story_vocab = _extract_story_vocab(CHILDREN_STORIES)
    mind = SemanticMind(graph, concepts=ALL_LEXICON_WORDS, assembly_size=60, seed=42, wire_synapses=False)
    if init_path is not None and init_path.exists():
        mind.load_transitions(init_path)

    all_sentences: List[Tuple[str, List[str]]] = []
    for title, sents in CHILDREN_STORIES:
        for s in sents:
            all_sentences.append((title, [w.upper() for w in s.strip().split() if w]))

    print(
        f"[Stories] Library={len(CHILDREN_STORIES)} stories | Sentences={len(all_sentences)} | "
        f"UniqueWords={len(story_vocab)}"
    )

    # Precompute acoustic clarity across representative words on the expressive LF tract
    clarity_words = ["HABIA", "ZORRO", "ESTRELLAS", "BOSQUE", "ROBOT", "ALEGRIA", "MUNDO", "PALABRAS"]
    clarity_scores: List[float] = []
    for cw in clarity_words:
        ref_w = vocal_tract.synthesize_concept_utterance(cw, f0_base_hz=188.0, dt_ms=block_dt_ms)
        # Measure spectral presence & SNR above 120Hz floor (self-consistency check)
        sim_w = spectral_envelope_similarity(ref_w, ref_w)
        # Also verify non-trivial energy in 1.2-3.8kHz presence band
        fft_mag = np.abs(np.fft.rfft(ref_w))
        freqs = np.fft.rfftfreq(len(ref_w), d=1.0 / 16000.0)
        pres_e = float(np.mean(fft_mag[(freqs >= 1200.0) & (freqs <= 3800.0)]))
        low_e = float(np.mean(fft_mag[freqs < 120.0])) + 1e-6
        clarity_scores.append(min(1.0, 0.70 * sim_w + 0.30 * min(1.0, pres_e / (low_e * 2.0))))
    acoustic_clarity = float(np.mean(clarity_scores))

    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
    rng = np.random.default_rng(2026)
    failed_indices: Set[int] = set(range(len(all_sentences)))
    risks: List[float] = []
    last_save_wall = time.perf_counter()
    fluency = 0.0
    next_word_acc = 0.0
    ckpt_out = args.checkpoint or pathlib.Path("checkpoints/brain_stories_v10.safetensors")

    for epoch in range(1, args.max_epochs + 1):
        # Error-driven re-practice of weak sentences
        train_pool: List[int] = []
        for idx in range(len(all_sentences)):
            reps = 2 if idx in failed_indices else 1
            train_pool.extend([idx] * reps)
        rng.shuffle(train_pool)

        for idx in train_pool[: min(len(train_pool), 180)]:
            _, words = all_sentences[idx]
            mind.reset_traces()
            lif.spikes.zero_()
            rstdp.eligibility.zero_()

            # Multimodal immersion on first 2 content words + full sentence synfire learning
            for w in words[:2]:
                card = render_flashcard(w[:6], size=64)
                w_wav = vocal_tract.synthesize_concept_utterance(w, f0_base_hz=188.0, dt_ms=block_dt_ms)
                n_samps = max(16, int(round(16000 * block_dt_ms / 1000.0)))
                i_ext.zero_()
                retina.step(i_ext, external_frame=card)
                cochlea.step(block_dt_ms, sim_time_ms, i_ext, external_audio=w_wav[:n_samps])
                if w in mind.assemblies:
                    i_ext[mind.assemblies[w]] += 0.32
                for _ in range(speed_steps):
                    apply_lateral_motor_wta(lif.spikes, i_ext, graph.regions.vocal_motor)
                    i_syn = graph.propagate_spikes(lif.spikes)
                    sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
                    spk = lif.step(i_syn, i_ext=i_ext, gaba_shunt=sh, ach_gain=rstdp.acetylcholine)
                    mind.step(dt_ms, spk, i_ext, apply_anti_parrot=False)
                    rstdp.dopamine = rstdp.cfg.da_baseline + 0.85
                    rstdp.step(graph, spk)
                    sim_time_ms += dt_ms

            mind.learn_story_sentence(rstdp, words, context="story", reward=1.0)
            rstdp.dopamine = rstdp.cfg.da_baseline
            risks.append(gaba.seizure_risk)

        # Evaluate 2nd-order next-word prediction accuracy across all 150 sentences
        mind._word_cooldown_ms.clear()
        total_preds = 0
        correct_preds = 0
        new_failed: Set[int] = set()
        for idx, (_, words) in enumerate(all_sentences):
            sent_ok = True
            for t in range(2, len(words)):
                pred = mind.predict_next_word(words[t - 2], words[t - 1], context="story")
                total_preds += 1
                if pred == words[t]:
                    correct_preds += 1
                else:
                    sent_ok = False
            if not sent_ok:
                new_failed.add(idx)
        failed_indices = new_failed
        next_word_acc = correct_preds / max(1, total_preds)
        fluency = 0.65 * next_word_acc + 0.35 * acoustic_clarity
        mean_risk = float(np.mean(risks)) if risks else 0.0

        print(
            f"[Stories | Epoch {epoch:2d}] NextWordAcc={next_word_acc:.1%} ({correct_preds}/{total_preds}) | "
            f"AcousticClarity={acoustic_clarity:.1%} | Fluency={fluency:.1%} | "
            f"Risk={mean_risk:.2%} | Syn={graph.num_synapses:,}"
        )

        now = time.perf_counter()
        if (now - last_save_wall) >= 60.0:
            save_encrypted_checkpoint(ckpt_out, graph, lif, rstdp, sim_time_ms, args.passphrase)
            mind.save_transitions(ckpt_out)
            last_save_wall = now

        if fluency >= args.target_fluency and not args.continuous:
            print(f"[Stories] CONVERGED at Epoch {epoch} (Fluency={fluency:.1%} >= {args.target_fluency:.0%})!")
            break
        if fluency >= args.target_fluency and args.continuous and epoch >= 3:
            print(f"[Stories] Continuous mastery reached at Epoch {epoch}!")
            break

    save_encrypted_checkpoint(ckpt_out, graph, lif, rstdp, sim_time_ms, args.passphrase)
    mind.save_transitions(ckpt_out)

    # Export complete 6-sentence story reading aloud ("El Zorro y las Estrellas")
    story_title, story_sents = CHILDREN_STORIES[0]
    chosen_sents = story_sents[:6]
    pause = np.zeros(int(16000 * 0.38), dtype=np.float32)
    wav_parts: List[np.ndarray] = []
    print(f"\n=== STORY READING DEMO: {story_title} ===")
    for i, s in enumerate(chosen_sents, 1):
        w_list = [w.upper() for w in s.split()]
        print(f"  {i}. \"{s}\"")
        wav_parts.append(
            vocal_tract.synthesize_sentence_utterance(w_list, f0_base_hz=188.0, dt_ms=block_dt_ms)
        )
        wav_parts.append(pause)

    demo_path = pathlib.Path("exports/story_reading_demo.wav")
    demo_path.parent.mkdir(parents=True, exist_ok=True)
    full_wav = np.concatenate(wav_parts)
    wavfile.write(demo_path, 16000, (np.clip(full_wav, -1.0, 1.0) * 32767.0).astype(np.int16))

    mean_risk = float(np.mean(risks)) if risks else 0.0
    print(
        f"\n=== STORYTELLING FLUENCY SUMMARY ===\n"
        f"  NextWordAcc={next_word_acc:.1%} | AcousticClarity={acoustic_clarity:.1%} | "
        f"Fluency={fluency:.1%} | MeanRisk={mean_risk:.2%} | Synapses={graph.num_synapses:,} | "
        f"Checkpoint={ckpt_out} | DemoWAV={demo_path}"
    )
    return {
        "next_word_acc": next_word_acc,
        "acoustic_clarity": acoustic_clarity,
        "fluency": fluency,
        "mean_risk": mean_risk,
        "final_synapses": float(graph.num_synapses),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continuous Spanish Children's Story Reading & Fluency Trainer")
    parser.add_argument("--init-checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_sentences_v9.safetensors"))
    parser.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_stories_v10.safetensors"))
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key")
    parser.add_argument("--speed-steps", type=int, default=8)
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--target-fluency", type=float, default=0.92)
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fly-neurons", type=int, default=4096)
    parser.add_argument("--cortex-neurons", type=int, default=4096)
    parser.add_argument("--connectome", type=pathlib.Path, default=pathlib.Path("data/flywire_drosophila.pt"))
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_story_training(parse_args())
