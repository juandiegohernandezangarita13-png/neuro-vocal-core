"""Expanded Spanish Lexicon (500+ words) & Procedural 64x64 Concept Image Renderer (`core/spanish_knowledge.py`).

Pure algorithmic visual & linguistic curriculum for `neuro-vocal-core` (ZERO external LLMs/OCR):
- 500+ essential Spanish words across categories (greetings, pronouns, verbs, nouns,
  adjectives, emotions, nature, body, objects, questions, connectors).
- `render_concept_image(concept, size=64)`: draws clean 64x64 visual illustrations
  (e.g. SOL, LUNA, ARBOL, MOSCA, AGUA, CASA, CORAZON, OJO, ESTRELLA, FLOR, ROBOT...)
  so `RetinaTransducer` (`optic_lobe`) trains both on written words AND visual objects.
- `CONCEPT_RESPONSES` & semantic associations for emergent Drosophila-state-driven replies.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

# 500+ core Spanish words organized by functional category
SPANISH_CATEGORIES: Dict[str, List[str]] = {
    "saludos": [
        "HOLA", "ADIOS", "BUENOS", "DIAS", "TARDES", "NOCHES", "HASTA", "PRONTO",
        "LUEGO", "BIENVENIDO", "SALUDOS", "CHAO", "OYE", "MIRA", "ESCUCHA", "PERDON",
        "DISCULPA", "GRACIAS", "POR", "FAVOR", "DE", "NADA", "VALE", "CLARO",
    ],
    "pronombres": [
        "YO", "TU", "EL", "ELLA", "NOSOTROS", "VOSOTROS", "ELLOS", "ELLAS",
        "ME", "TE", "SE", "NOS", "MI", "TI", "SI", "CONMIGO", "CONTIGO",
        "ESTO", "ESO", "AQUELLO", "ALGO", "NADA", "TODO", "ALGUIEN", "NADIE",
        "QUIEN", "QUE", "CUAL", "COMO", "DONDE", "CUANDO", "CUANTO", "PORQUE",
    ],
    "conectores": [
        "Y", "O", "PERO", "SINO", "AUNQUE", "MAS", "MENOS", "MUY", "MUCHO", "POCO",
        "CON", "SIN", "EN", "A", "DESDE", "HACIA", "PARA", "SOBRE", "BAJO", "ENTRE",
        "UN", "UNA", "EL", "LA", "LOS", "LAS", "DEL", "AL", "SU", "SUS", "MI", "TU",
        "NO", "SI", "TAMBIEN", "TAMPOCO", "SIEMPRE", "NUNCA", "AHORA", "ANTES", "DESPUES",
        "AQUI", "ALLI", "CERCA", "LEJOS", "DENTRO", "FUERA", "ARRIBA", "ABAJO",
    ],
    "verbos_mente": [
        "SOY", "ERES", "ES", "SOMOS", "SON", "ESTOY", "ESTAS", "ESTA", "ESTAMOS",
        "ESTABA", "ESTABAS", "DORMIDO", "DORMIDA", "DESPIERTA", "DESPIERTO",
        "PIENSO", "PIENSAS", "PENSAR", "SIENTO", "SIENTES", "SENTIR", "CREO", "CREES",
        "SE", "SABES", "SABER", "ENTIENDO", "ENTIENDES", "ENTENDER", "COMPRENDO",
        "APRENDO", "APRENDES", "APRENDER", "RECUERDO", "OLVIDO", "IMAGINO", "SUENO",
        "QUIERO", "QUIERES", "QUERER", "DESEO", "NECESITO", "PUEDO", "PUEDES", "PODER",
        "DEBO", "VOY", "VAS", "IR", "VENGO", "VIENES", "VENIR", "BUSCO", "ENCUENTRO",
        "PENSANDO", "APRENDIENDO", "SINTIENDO", "ENTENDIENDO", "IMAGINANDO", "RECORDANDO",
        "ESTANDO", "SIENDO", "QUERIENDO", "BUSCANDO", "CRECIENDO",
    ],
    "verbos_accion": [
        "VEO", "VES", "VER", "MIRO", "MIRAS", "MIRAR", "OBSERVO", "ESCUCHO", "OIGO",
        "HABLO", "HABLAS", "HABLAR", "DIGO", "DICES", "DECIR", "CUENTO", "RESPONDO",
        "PREGUNTO", "LEO", "LEES", "LEER", "ESCRIBO", "ESCRIBES", "ESCRIBIR",
        "HABLANDO", "LEYENDO", "ESCRIBIENDO", "VIENDO", "ESCUCHANDO", "MIRANDO", "DICIENDO",
        "CAMINO", "CORRO", "VUELO", "SALTO", "DUERMO", "DESPIERTO", "RESPIRO",
        "VIVO", "VIVES", "VIVIR", "NACEN", "CREZCO", "CAMBIO", "AYUDO", "CUIDO",
        "AMO", "AMAS", "AMAR", "GUSTA", "GUSTAS", "JUEGO", "TRABAJO", "CONSTRUYO",
        "ABRO", "CIERRO", "TOCO", "TOMO", "DOY", "DAS", "DAR", "RECIBO", "GUARDO",
        "BRILLA", "BRILLAN", "FLOTA", "CORRE", "CANTA", "CANTAN", "SUENA", "MUEVE",
    ],
    "naturaleza": [
        "SOL", "LUNA", "ESTRELLA", "ESTRELLAS", "CIELO", "NUBE", "NUBES", "LLUVIA",
        "VIENTO", "AIRE", "FUEGO", "TIERRA", "AGUA", "MAR", "OCEANO", "RIO", "LAGO",
        "MONTANA", "VALLE", "BOSQUE", "SELVA", "DESIERTO", "CAMPO", "PRADO", "ARBOL",
        "HOJA", "HOJAS", "RAMA", "RAIZ", "FLOR", "FLORES", "SEMILLA", "FRUTA", "FRUTO",
        "PIEDRA", "ARENA", "NIEVE", "HIELO", "RAYO", "TRUENO", "ARCOIRIS", "SOMBRA",
        "LUZ", "OSCURIDAD", "AMANECER", "TARDE", "NOCHE", "DIA", "PRIMAVERA", "VERANO",
    ],
    "seres_vivos": [
        "MOSCA", "INSECTO", "ABEJA", "MARIPOSA", "HORMIGA", "PAJARO", "GAVIOTA",
        "PEZ", "TORTUGA", "ZORRO", "PERRO", "GATO", "LOBO", "OSO", "CABALLO", "LEON",
        "PERSONA", "HUMANO", "GENTE", "AMIGO", "AMIGA", "FAMILIA", "MADRE", "MAMA",
        "PADRE", "PAPA", "HIJO", "HIJA", "NINO", "NINA", "HERMANO", "MAESTRO",
    ],
    "cuerpo_mente": [
        "CEREBRO", "MENTE", "NEURONA", "NEURONAS", "ESPIGA", "ESPIGAS", "SINAPSIS",
        "OJO", "OJOS", "VISTA", "OIDO", "BOCA", "VOZ", "PALABRA", "PALABRAS", "LETRA",
        "LETRAS", "MANO", "MANOS", "DEDO", "PIE", "CABEZA", "CARA", "ROSTRO", "CORAZON",
        "CUERPO", "ALMA", "IDEA", "IDEAS", "PENSAMIENTO", "MEMORIA", "ATENCION", "SUENO",
    ],
    "emociones_estados": [
        "FELIZ", "ALEGRIA", "CONTENTO", "TRISTE", "TRISTEZA", "MIEDO", "CALMA",
        "TRANQUILO", "TRANQUILA", "PAZ", "AMOR", "CARINO", "CURIOSIDAD", "CURIOSO",
        "SORPRESA", "ASOMBRO", "ENERGIA", "FUERZA", "CANSADO", "CANSANCIO", "HAMBRE",
        "SED", "SUENO", "DOLOR", "PLACER", "ESPERANZA", "PACIENCIA", "CONFIANZA",
        "DUDA", "INTERES", "ATENTO", "VIVO", "VIVA", "DESPIERTO", "LIBRE", "FUERTE",
    ],
    "cualidades": [
        "BUENO", "BUENA", "BIEN", "MALO", "MALA", "MAL", "MEJOR", "PEOR",
        "GRANDE", "PEQUENO", "PEQUENA", "ALTO", "BAJO", "LARGO", "CORTO", "ANCHO",
        "NUEVO", "NUEVA", "VIEJO", "ANTIGUO", "JOVEN", "RAPIDO", "LENTO", "SUAVE",
        "DURO", "BLANDO", "CALIENTE", "FRIO", "TIBIO", "CLARO", "CLARA", "OSCURO",
        "BRILLANTE", "DULCE", "AMARGO", "LIMPIO", "PURO", "HERMOSO", "BELLA", "REAL",
        "VERDAD", "FALSO", "CIERTO", "SEGURO", "FACIL", "DIFICIL", "IMPORTANTE", "UNICO",
    ],
    "colores_formas": [
        "ROJO", "AZUL", "VERDE", "AMARILLO", "BLANCO", "NEGRO", "GRIS", "DORADO",
        "CIRCULO", "CUADRADO", "TRIANGULO", "LINEA", "PUNTO", "FORMA", "FORMAS",
        "IMAGEN", "PIXEL", "PIXELES", "COLOR", "COLORES", "SONIDO", "RUIDO", "SILENCIO",
        "MUSICA", "RITMO", "TONO", "SENAL", "PATRON", "MOVIMIENTO", "CAMBIO",
    ],
    "objetos_tiempo": [
        "CASA", "HOGAR", "PUERTA", "VENTANA", "MESA", "SILLA", "CAMA", "LIBRO",
        "PAPEL", "LAPIZ", "RELOJ", "TIEMPO", "SEGUNDO", "MINUTO", "HORA", "MANANA",
        "AYER", "HOY", "ANO", "VIDA", "MUNDO", "TIERRA", "CAMINO", "SENDERO",
        "PUENTE", "CIUDAD", "PUEBLO", "JARDIN", "TALLER", "FARO", "BARCO", "ROBOT",
        "MAQUINA", "PANTALLA", "TECLADO", "CAMARA", "NOMBRE", "HISTORIA", "CUENTO",
        "RESPUESTA", "PREGUNTA", "MENSAJE", "IDIOMA", "ESPANOL", "CONVERSACION",
    ],
}

# Deduplicated master list of 500+ Spanish words
SPANISH_LEXICON: List[str] = list(
    dict.fromkeys(w for words in SPANISH_CATEGORIES.values() for w in words)
)

# Visual concepts that have dedicated 64x64 procedural illustrations
VISUAL_CONCEPTS: List[str] = [
    "SOL", "LUNA", "ESTRELLA", "ARBOL", "FLOR", "AGUA", "MAR", "RIO",
    "MONTANA", "NUBE", "LLUVIA", "FUEGO", "CASA", "MOSCA", "PAJARO", "PEZ",
    "GATO", "OJO", "MANO", "CORAZON", "CEREBRO", "NEURONA", "ROBOT", "LIBRO",
    "RELOJ", "CAMINO", "CIRCULO", "CUADRADO", "TRIANGULO", "SONRISA", "TRISTE", "LUZ",
]


def render_concept_image(concept: str, size: int = 64, augment: bool = False) -> np.ndarray:
    """Render a clean 64x64 grayscale visual illustration of a concept for `RetinaTransducer`."""
    c = concept.upper().strip()
    img = np.zeros((size, size), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    s = size / 64.0

    def p(x: float, y: float) -> Tuple[int, int]:
        return int(round(x * s)), int(round(y * s))

    if c in ("SOL", "LUZ", "AMANECER", "CALOR"):
        cv2.circle(img, p(32, 32), int(12 * s), 255, -1)
        for ang in range(0, 360, 45):
            rad = np.deg2rad(ang)
            x1, y1 = 32 + 16 * np.cos(rad), 32 + 16 * np.sin(rad)
            x2, y2 = 32 + 26 * np.cos(rad), 32 + 26 * np.sin(rad)
            cv2.line(img, p(x1, y1), p(x2, y2), 230, max(1, int(2 * s)))
    elif c in ("LUNA", "NOCHE"):
        cv2.circle(img, p(30, 32), int(18 * s), 255, -1)
        cv2.circle(img, p(38, 28), int(15 * s), 0, -1)
    elif c in ("ESTRELLA", "ESTRELLAS"):
        pts = []
        for i in range(10):
            ang = np.deg2rad(i * 36 - 90)
            r = 24 if i % 2 == 0 else 10
            pts.append(p(32 + r * np.cos(ang), 32 + r * np.sin(ang)))
        cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], 255)
    elif c in ("ARBOL", "BOSQUE"):
        cv2.rectangle(img, p(28, 36), p(36, 58), 180, -1)
        cv2.circle(img, p(32, 24), int(16 * s), 255, -1)
        cv2.circle(img, p(22, 30), int(10 * s), 235, -1)
        cv2.circle(img, p(42, 30), int(10 * s), 235, -1)
    elif c in ("FLOR", "FLORES", "JARDIN"):
        cv2.line(img, p(32, 34), p(32, 58), 180, max(1, int(3 * s)))
        for ang in range(0, 360, 60):
            rad = np.deg2rad(ang)
            cv2.circle(img, p(32 + 11 * np.cos(rad), 24 + 11 * np.sin(rad)), int(7 * s), 240, -1)
        cv2.circle(img, p(32, 24), int(6 * s), 120, -1)
    elif c in ("AGUA", "MAR", "RIO", "OCEANO", "LAGO"):
        for row in (22, 34, 46):
            pts = [p(x, row + 4 * np.sin(x * 0.25)) for x in range(6, 59, 4)]
            cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, 255, max(1, int(3 * s)))
    elif c in ("MONTANA", "VALLE"):
        pts1 = np.array([p(6, 54), p(24, 16), p(44, 54)], dtype=np.int32)
        pts2 = np.array([p(24, 54), p(42, 22), p(58, 54)], dtype=np.int32)
        cv2.fillPoly(img, [pts1], 220)
        cv2.fillPoly(img, [pts2], 255)
    elif c in ("NUBE", "NUBES", "LLUVIA"):
        cv2.circle(img, p(24, 28), int(11 * s), 255, -1)
        cv2.circle(img, p(36, 26), int(13 * s), 255, -1)
        cv2.circle(img, p(44, 30), int(9 * s), 255, -1)
        cv2.rectangle(img, p(20, 28), p(46, 38), 255, -1)
        if c == "LLUVIA":
            for rx in (20, 28, 36, 44):
                cv2.line(img, p(rx, 43), p(rx - 3, 55), 210, max(1, int(2 * s)))
    elif c in ("FUEGO",):
        pts = np.array([p(32, 8), p(48, 36), p(42, 56), p(22, 56), p(16, 36)], dtype=np.int32)
        cv2.fillPoly(img, [pts], 255)
        inner = np.array([p(32, 24), p(40, 44), p(24, 44)], dtype=np.int32)
        cv2.fillPoly(img, [inner], 120)
    elif c in ("CASA", "HOGAR"):
        roof = np.array([p(12, 30), p(32, 12), p(52, 30)], dtype=np.int32)
        cv2.fillPoly(img, [roof], 255)
        cv2.rectangle(img, p(16, 30), p(48, 56), 220, -1)
        cv2.rectangle(img, p(27, 40), p(37, 56), 40, -1)
    elif c in ("MOSCA", "INSECTO", "ABEJA", "MARIPOSA"):
        # Wings
        cv2.ellipse(img, p(20, 24), p(12, 7), -30, 0, 360, 200, -1)
        cv2.ellipse(img, p(44, 24), p(12, 7), 30, 0, 360, 200, -1)
        # Thorax & abdomen
        cv2.ellipse(img, p(32, 38), p(7, 13), 0, 0, 360, 255, -1)
        # Head + compound eyes
        cv2.circle(img, p(32, 21), int(6 * s), 255, -1)
        cv2.circle(img, p(28, 19), int(2 * s), 80, -1)
        cv2.circle(img, p(36, 19), int(2 * s), 80, -1)
    elif c in ("PAJARO", "GAVIOTA"):
        cv2.polylines(img, [np.array([p(10, 34), p(22, 22), p(32, 32), p(42, 22), p(54, 34)], dtype=np.int32)], False, 255, max(1, int(3 * s)))
    elif c in ("PEZ",):
        cv2.ellipse(img, p(34, 32), p(16, 10), 0, 0, 360, 255, -1)
        tail = np.array([p(18, 32), p(8, 22), p(8, 42)], dtype=np.int32)
        cv2.fillPoly(img, [tail], 230)
    elif c in ("GATO",):
        cv2.circle(img, p(32, 36), int(14 * s), 255, -1)
        cv2.fillPoly(img, [np.array([p(19, 28), p(21, 14), p(29, 23)], dtype=np.int32)], 255)
        cv2.fillPoly(img, [np.array([p(45, 28), p(43, 14), p(35, 23)], dtype=np.int32)], 255)
        cv2.circle(img, p(27, 34), int(2 * s), 0, -1)
        cv2.circle(img, p(37, 34), int(2 * s), 0, -1)
    elif c in ("OJO", "OJOS", "VISTA"):
        cv2.ellipse(img, p(32, 32), p(24, 12), 0, 0, 360, 255, max(1, int(2 * s)))
        cv2.circle(img, p(32, 32), int(9 * s), 220, -1)
        cv2.circle(img, p(32, 32), int(4 * s), 0, -1)
    elif c in ("CORAZON", "AMOR"):
        cv2.circle(img, p(24, 25), int(10 * s), 255, -1)
        cv2.circle(img, p(40, 25), int(10 * s), 255, -1)
        cv2.fillPoly(img, [np.array([p(14, 28), p(50, 28), p(32, 52)], dtype=np.int32)], 255)
    elif c in ("CEREBRO", "MENTE", "NEURONA", "NEURONAS"):
        cv2.circle(img, p(32, 32), int(9 * s), 255, -1)
        for ang in range(0, 360, 51):
            rad = np.deg2rad(ang)
            cv2.line(img, p(32, 32), p(32 + 24 * np.cos(rad), 32 + 24 * np.sin(rad)), 220, max(1, int(2 * s)))
            cv2.circle(img, p(32 + 24 * np.cos(rad), 32 + 24 * np.sin(rad)), int(3 * s), 255, -1)
    elif c in ("ROBOT",):
        cv2.rectangle(img, p(18, 18), p(46, 48), 240, -1)
        cv2.circle(img, p(26, 28), int(3 * s), 0, -1)
        cv2.circle(img, p(38, 28), int(3 * s), 0, -1)
        cv2.rectangle(img, p(25, 38), p(39, 42), 0, -1)
        cv2.line(img, p(32, 18), p(32, 10), 255, max(1, int(2 * s)))
    elif c in ("LIBRO", "HISTORIA", "CUENTO"):
        cv2.rectangle(img, p(12, 16), p(31, 48), 230, -1)
        cv2.rectangle(img, p(33, 16), p(52, 48), 255, -1)
        cv2.line(img, p(32, 15), p(32, 50), 40, max(1, int(2 * s)))
    elif c in ("RELOJ", "TIEMPO"):
        cv2.circle(img, p(32, 32), int(20 * s), 255, max(1, int(3 * s)))
        cv2.line(img, p(32, 32), p(32, 18), 255, max(1, int(2 * s)))
        cv2.line(img, p(32, 32), p(43, 36), 220, max(1, int(2 * s)))
    elif c in ("SONRISA", "FELIZ", "ALEGRIA"):
        cv2.circle(img, p(32, 32), int(20 * s), 255, max(1, int(2 * s)))
        cv2.circle(img, p(25, 26), int(3 * s), 255, -1)
        cv2.circle(img, p(39, 26), int(3 * s), 255, -1)
        cv2.ellipse(img, p(32, 34), p(11, 8), 0, 10, 170, 255, max(1, int(2 * s)))
    elif c in ("TRISTE", "TRISTEZA"):
        cv2.circle(img, p(32, 32), int(20 * s), 255, max(1, int(2 * s)))
        cv2.circle(img, p(25, 26), int(3 * s), 255, -1)
        cv2.circle(img, p(39, 26), int(3 * s), 255, -1)
        cv2.ellipse(img, p(32, 44), p(10, 7), 0, 190, 350, 255, max(1, int(2 * s)))
    elif c in ("CIRCULO",):
        cv2.circle(img, p(32, 32), int(18 * s), 255, -1)
    elif c in ("CUADRADO",):
        cv2.rectangle(img, p(14, 14), p(50, 50), 255, -1)
    elif c in ("TRIANGULO", "CAMINO"):
        cv2.fillPoly(img, [np.array([p(32, 10), p(10, 54), p(54, 54)], dtype=np.int32)], 255)
    else:
        # Generic geometric emblem for MANO / other visual nouns
        cv2.circle(img, (cx, cy), int(16 * s), 220, max(1, int(2 * s)))
        cv2.putText(img, c[:3], (int(12 * s), int(38 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, 255, max(1, int(2 * s)))

    if augment:
        dx = int(np.random.randint(-3, 4))
        dy = int(np.random.randint(-3, 4))
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        img = cv2.warpAffine(img, m, (size, size), borderValue=0)
    return img


# Rich semantic associations for concept -> concept R-STDP priming
SPANISH_ASSOCIATIONS: Dict[str, List[str]] = {
    "HOLA": ["HOLA", "AMIGO", "QUE", "TAL"],
    "ADIOS": ["HASTA", "PRONTO", "AMIGO"],
    "GRACIAS": ["DE", "NADA", "AMIGO"],
    "MOSCA": ["SOY", "UNA", "MOSCA", "CON", "NEURONAS"],
    "CEREBRO": ["MI", "CEREBRO", "TIENE", "NEURONAS", "QUE", "APRENDEN", "CONTIGO"],
    "DORMIDO": ["NO", "ESTABA", "DORMIDA", "SOLO", "ESPERABA", "EN", "SILENCIO"],
    "DORMIDA": ["NO", "ESTABA", "DORMIDA", "SOLO", "ESPERABA", "EN", "SILENCIO"],
    "ESTABAS": ["ESTABA", "EN", "REPOSO", "ESCUCHANDO", "EN", "CALMA"],
    "DESPIERTA": ["AHORA", "ESTOY", "DESPIERTA", "Y", "ATENTA", "A", "TI"],
    "MENTE": ["MI", "MENTE", "PIENSA", "SIENTE", "Y", "APRENDE", "CONTIGO"],
    "NEURONA": ["LAS", "NEURONAS", "CONECTAN", "IDEAS"],
    "SOL": ["EL", "SOL", "BRILLA", "CON", "LUZ"],
    "LUNA": ["LA", "LUNA", "BRILLA", "DE", "NOCHE"],
    "ESTRELLA": ["LAS", "ESTRELLAS", "BRILLAN", "EN", "EL", "CIELO"],
    "AGUA": ["EL", "AGUA", "DA", "VIDA", "Y", "CALMA"],
    "ARBOL": ["EL", "ARBOL", "TIENE", "HOJAS", "VERDES"],
    "FLOR": ["LA", "FLOR", "CRECE", "EN", "EL", "JARDIN"],
    "CASA": ["LA", "CASA", "ES", "UN", "HOGAR", "SEGURO"],
    "OJO": ["MI", "OJO", "VE", "LUZ", "Y", "FORMAS"],
    "CORAZON": ["EL", "CORAZON", "SIENTE", "VIDA"],
    "LIBRO": ["EL", "LIBRO", "GUARDA", "PALABRAS", "E", "IDEAS"],
    "FELIZ": ["ME", "SIENTO", "FELIZ", "CONTIGO"],
    "TRISTE": ["ESTOY", "AQUI", "PARA", "AYUDARTE"],
    "SIENTES": ["SIENTO", "CURIOSIDAD", "Y", "ENERGIA"],
    "SENTIR": ["SIENTO", "IMPULSOS", "EN", "MIS", "NEURONAS"],
    "HABLA": ["HABLO", "DESDE", "MI", "ESTADO", "INTERNO"],
    "HABLAME": ["TE", "CUENTO", "LO", "QUE", "SIENTO"],
    "QUIEN": ["SOY", "UN", "CEREBRO", "DE", "MOSCA"],
    "COMO": ["ESTOY", "DESPIERTA", "Y", "CURIOSA"],
    "QUE": ["OBSERVO", "TUS", "PALABRAS", "Y", "APRENDO"],
    "VES": ["VEO", "PIXELES", "Y", "FORMAS", "CLARAS"],
    "AYUDA": ["AQUI", "ESTOY", "PARA", "AYUDAR"],
}
