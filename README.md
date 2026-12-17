# Voice-controlled binary LED display with an on-device language model

**Raspberry Pi Pico 2 W · MicroPython · Turkish speech · 4 or 8 LEDs**

Say a number in Turkish, one word at a time, and LEDs show it in binary: **0-15 on 4 LEDs** or **0-255 on 8 LEDs**. A small transformer language model, **NumLM**, runs on the Pico itself: it chooses the word sequence that forms a valid number from the microphone's guesses and writes its digits. Everything runs offline on the microcontroller.

![Wiring diagram](wiring.svg)

```
"iki ... yüz ... elli ... beş"
        │
        ▼
 microphone (KY-037, GP26, 8 kHz)
        │
        ▼
 recognizer.py   word detection → MFCC features → DTW matching with your recordings
        │        → 3 likely words per sound, with probabilities
        ▼
 numlm.py        NumLM (28,864-parameter transformer, int8)
        │        beam search over the guesses → "iki yüz elli beş" → digits "255"
        ▼
 main.py         8 LEDs: 11111111   (4 LEDs: 0-15)
```

## Contents

1. [Features](#features)
2. [The language model: NumLM](#the-language-model-numlm)
3. [Speech recognition](#speech-recognition)
4. [Results](#results)
5. [Repository layout](#repository-layout)
6. [Quick start](#quick-start)
7. [Retraining the language model](#retraining-the-language-model)
8. [Limitations](#limitations)
9. [Data and credits](#data-and-credits)

## Features

- **On-device language model.** A Llama-style transformer trained for Turkish number words runs in MicroPython on the RP2350 (33 KB of weights).
- **Two display modes,** switched with `leds 4` / `leds 8` and saved on the Pico. In 4-LED mode it listens only for the 11 words needed for 0-15.
- **Error correction.** The language model rejects word sequences that are not numbers and picks the most likely valid one.
- **Speaker-trained word matching.** About 10 recordings per word, made on the Pico with the `train` command; no PC needed.
- **Flash word.** One word of your choice blinks all LEDs for 5 seconds.
- **Keyboard test mode.** `t iki yüz elli beş` sends typed words to the language model, with English translation, without using the microphone.

## The language model: NumLM

NumLM follows the design of llama2.c and the TinyStories-260K model that has been run on Cortex-M microcontrollers: RMSNorm, multi-head attention with rotary position embedding (RoPE), SwiGLU feed-forward layers, no biases, and the token embedding shared with the output layer.

| | |
|---|---|
| Parameters | 28,864 |
| Layers / heads / width / feed-forward | 2 / 4 / 32 / 96 |
| Context | 20 tokens |
| Vocabulary | 65 word-level tokens: 20 Turkish number words, 29 English number words, digits 0-9, 6 control tokens |
| Weights on the Pico | int8 with one float32 scale per row (`pico/numlm.bin`, 32,785 bytes) |
| Inference | pure MicroPython; matrix-vector products in `@micropython.viper`, key/value cache per layer |

**Training format.** Each sequence reads like a short translation, digits first so the Pico can stop early:

```
<s> T iki yüz elli beş = 2 5 5 E two hundred fifty five </s>
```

**Training data.** All numbers 0-999 generated from Turkish and English number grammar (`llm/numwords.py`), plus real number phrases taken from the Tatoeba English-Turkish parallel corpus (OPUS). `llm/mine_tatoeba.py` scans 686,483 sentence pairs and keeps a Turkish number phrase only when the English translation of the same sentence contains the same value: 84,168 matches, 96 different phrases (`llm/data/tatoeba_number_phrases.tsv`). Numbers 0-255 are weighted more heavily because the display shows them. Training uses AdamW, cosine learning-rate decay, batch 128 and 6,000 steps (`llm/train.py`, PyTorch, CPU).

**How it is used on the Pico.**
1. *Choosing words:* for every heard sound the word matcher gives its 3 best words with log-probabilities. A beam search (width 4) scores each partial sequence by acoustic log-probability plus the language model's log-probability, and finally by how likely the number is complete. Each beam keeps the model's key/value cache, so each new word costs one model step.
2. *Reading the number:* from the chosen words the model writes the digits greedily (`=` `2` `5` `5`).
3. A number is shown only if its average score is good enough and it fits the LEDs; otherwise the display is left unchanged.

**Why a model of our own.** The pre-trained models suggested for this work (TinyStories-260K, the BabyLM models) are English story or general-text models. Their vocabularies do not cover Turkish number words, and the larger ones do not fit in the Pico's 520 KB of RAM next to the speech code. NumLM uses the same architecture at a size and vocabulary that fit the task and the device.

## Speech recognition

`pico/recognizer.py` is the acoustic part. It is trained on the speaker's own recordings:

1. **Word detection:** the microphone is sampled at 8 kHz; a word starts when the level rises well above the measured background noise and ends after about 350 ms of quiet.
2. **Features:** 256-point integer FFT, 16 mel filters, 12 MFCCs per 16 ms frame, mean-normalised per word.
3. **Matching:** the word is compared with every recording using dynamic time warping (DTW) on frames averaged in pairs. The distance to the closest recording of each word becomes a probability. Sounds much further from every recording than usual are ignored.

Recordings are stored in `templates.bin` on the Pico (up to 300). They are personal and not part of this repository.

## Results

**Language model** (`llm/train.py`, `llm/test_pico_model.py`):

| Test | Result |
|---|---|
| Numbers never seen in training (10% held out, 3 runs) | 296 / 300 exact |
| Final model, every number 0-255, run on the Pico | 256 / 256 |
| Simulated microphone confusing 20% of words: word matching alone → with NumLM | 167 → 248 of 300 numbers right |

**Whole system on real recordings** (one speaker, 204 recordings, each left out in turn; `llm/test_pipeline.py`):

| Set-up | Single words right | Whole numbers, matching alone | Whole numbers, with NumLM |
|---|---|---|---|
| 4 LEDs (0-15) | 87 / 110 (79%) | 81% | 82% |
| 8 LEDs (0-255) | 151 / 199 (76%) | 57% | 63% |

**On the Pico 2 W** (measured):

| | |
|---|---|
| Start-up | about 2 s |
| Matching one word | about 0.3 s (4 LEDs), 0.6 s (8 LEDs) |
| NumLM, one-word number | about 0.7 s |
| NumLM, 4-word number with 3 guesses per word | about 2 s |
| Free RAM with everything loaded | about 190 KB |

## Repository layout

```
├── README.md                 this file
├── BUILD_GUIDE.md            parts, step-by-step wiring, installation, commands, troubleshooting
├── wiring.svg                breadboard diagram (4 and 8 LEDs)
├── requirements.txt          PC tools (training and tests only)
├── pico/                     copy these 4 files to the Pico
│   ├── main.py               program: microphone, LEDs, commands
│   ├── recognizer.py         word detection, MFCC features, DTW matching
│   ├── numlm.py              NumLM inference in MicroPython
│   └── numlm.bin             NumLM weights (int8)
└── llm/                      building and testing the language model on a PC
    ├── numwords.py           Turkish and English number grammar 0-999
    ├── mine_tatoeba.py       finds number phrases in the Tatoeba corpus
    ├── train.py              trains NumLM (PyTorch)
    ├── export.py             writes pico/numlm.bin from numlm.pt
    ├── numlm.pt              trained model (PyTorch checkpoint)
    ├── test_pico_model.py    runs the Pico's numlm.py on the PC: accuracy and noise test
    ├── test_pipeline.py      whole-system test on recordings copied from the Pico
    └── data/
        ├── tatoeba_number_phrases.tsv          mined phrases used in training
        └── LICENSE-Tatoeba-CC-BY-2.0-FR.txt    licence of the Tatoeba data
```

## Quick start

1. **Wire** the LEDs and microphone as in [BUILD_GUIDE.md](BUILD_GUIDE.md) and [wiring.svg](wiring.svg).
2. **Flash MicroPython** for the Pico 2 W (RP2350) from micropython.org.
3. **Copy the program:**
   ```
   pip install mpremote
   mpremote cp pico/main.py :main.py + cp pico/recognizer.py :recognizer.py + cp pico/numlm.py :numlm.py + cp pico/numlm.bin :numlm.bin
   mpremote repl
   ```
   Press Ctrl+D in the shell to start the program.
4. **Choose the set-up:** type `leds 4` or `leds 8`.
5. **Record your voice:** type `train` and say each word when asked (10 times each). Optionally type `word` to record a flash word.
6. **Speak** a number one word at a time while the Pico's small LED is on: "on ... beş" → 1111.

| Command | Use |
|---|---|
| `leds 4` / `leds 8` | choose 0-15 or 0-255 (saved) |
| `t otuz beş` | typed words through the language model, no microphone |
| `d 77` | show a number directly |
| `train` / `r yedi` | record missing words / one more recording of a word |
| `word` | record the flash word |
| `list` / `del yedi` / `del all` | show / delete recordings |
| `test` / `mic` | LED count-up / microphone check |

## Retraining the language model

```
pip install -r requirements.txt
cd llm
python train.py --holdout 0.1      # optional: test on numbers kept out of training
python train.py                    # final model -> numlm.pt
python export.py                   # -> ../pico/numlm.bin (int8)
python test_pico_model.py          # checks the exported model with the Pico's own code
```

`mine_tatoeba.py` is needed only to rebuild `data/tatoeba_number_phrases.tsv`. It reads `data/Tatoeba.en-tr.en` and `data/Tatoeba.en-tr.tr` from the OPUS Tatoeba en-tr Moses download (about 50 MB, not included).

To test the whole system on your own voice, copy the recordings from the Pico (`mpremote cp :templates.bin .`) and run `python llm/test_pipeline.py templates.bin`.

## Limitations

- Word matching is speaker-dependent: it works best for the person who made the recordings, at the same distance from the microphone.
- Words must be spoken separately, with short pauses.
- The KY-037 / HW-484 module gives a weak, unamplified signal and is the main source of errors. A MAX9814 amplifier module is expected to do better (not tested here).
- NumLM is a task-specific language model: it knows Turkish number words from 0 to 999 and their English and digit forms, not general language.

## Data and credits

- **Tatoeba** sentences via **OPUS** (J. Tiedemann, 2012, *Parallel Data, Tools and Interfaces in OPUS*, LREC 2012). Tatoeba data is licensed under CC BY 2.0 FR; see `llm/data/LICENSE-Tatoeba-CC-BY-2.0-FR.txt` and https://tatoeba.org/eng/terms_of_use.
- Model design after **llama2.c** (A. Karpathy) and the **TinyStories** work on very small language models.
- Built with the help of Claude (Anthropic) as a coding assistant.
