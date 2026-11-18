# Neuro-Vocal-Core (Drosophila-Inspired Pure-SNN Reading & Writing Brain)

Pure Spiking Neural Network (SNN) visual reading, object recognition, and character-by-character typing engine inspired by the *Drosophila* connectome (`9,376` LIF neurons, zero LLMs, zero OCR).

## Architecture
- **Retina (`sensory_motor/retina.py`)**: 64x64 pixel neuromorphic retina feeding `optic_lobe` spikes.
- **Drosophila Core + Association (`core/topology.py`, `core/physics.py`, `core/safety_gaba.py`, `core/plasticity.py`)**: LIF neurons, GABAergic seizure-safety gating, APL common-mode inhibition, and Three-Factor R-STDP.
- **28-Pool Motor Keyboard (`sensory_motor/motor_keyboard.py`)**: Winner-Take-All character pools (`A-Z`, `SPACE`, `END_OF_UTTERANCE`) typing responses letter-by-letter.

## Quickstart
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe chat_visual.py --checkpoint checkpoints/brain_conversational_v4.safetensors --save-on-exit
```

## Training & Tests
```powershell
.venv\Scripts\python.exe -u mentor_conversation.py --checkpoint checkpoints/brain_conversational_v4.safetensors
.venv\Scripts\python.exe -m pytest tests/test_read_write.py -v
```
