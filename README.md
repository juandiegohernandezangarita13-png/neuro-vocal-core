# Neuro-Vocal-Core (Drosophila Connectome + Pure Anatomical Speech & Auditory SNN)

Pure spiking neural network (SNN) grafting human-inspired auditory and articulatory speech circuits directly onto the *Drosophila* connectome (`LIF` + `Dale's Law` + `GABA safety` + `3-Factor R-STDP`, zero LLMs, zero canned dialogue templates, zero hardcoded word lists).

## Anatomical Regions (`core/topology.py`)
1. `drosophila_core`: Central Complex & Mushroom Bodies (internal drives, novelty, +DA gating)
2. `cochlea_input` -> `auditory_cortex_a1`: 64-band Gammatone cochlea projecting tonotopically onto A1 columns with Mexican-hat lateral inhibition
3. `wernicke_area`: Temporal sequence integration & emergent auditory-phonetic attractors
4. `arcuate_fasciculus`: Bidirectional axonal bundle (`wernicke_area` <-> `broca_area`) enabling auditory-motor mirroring & efference copy
5. `broca_area`: 8-stage hierarchical articulatory sequence generator
6. `motor_cortex_m1` -> `sensory_motor/vocal_tract.py`: Threshold-gated continuous neuromuscular control of glottal voicing, `F0`, `F1`, `F2`, `F3`, and aspiration (silent at rest)
7. `gaba_safety`: Global divisive/inhibitory seizure-safety circuit

## Electrophysiological Testing (`neuro_lab.py`)
Tests Stage 1 (`Ear -> A1 -> Wernicke`), Stage 2 (`Wernicke -> Arcuate -> Broca`), and Stage 3 (`Broca -> M1 -> Vocal Tract`), consolidating `active_tracts`, `weight_deltas`, and `top_potentiated_neuron_ids` into `checkpoints/brain_anatomical_v1.safetensors`:
```powershell
.venv\Scripts\python.exe neuro_lab.py --checkpoint checkpoints/brain_anatomical_v1.safetensors --export-wav exports/anatomical_stage3_vocalization.wav
```

## Live Anatomical Neural Monitor (`main.py`)
Runs the unified SNN connectome in real time with the microphone and vocal tract, displaying live firing rates (`Hz`) and synaptic weight growth (`ΔW`) per anatomical region:
```powershell
.venv\Scripts\python.exe main.py --checkpoint checkpoints/brain_anatomical_v1.safetensors --save-on-exit
```

## Test Suite
```powershell
.venv\Scripts\python.exe -m pytest -v
```
