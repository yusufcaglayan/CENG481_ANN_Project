"""Web demo:  python app.py --model runs/crnn/fold0/model.pt   (in Colab it prints a public link)"""
import argparse
import os
import tempfile

import gradio as gr

from gtab.common import SR
from gtab.export import ascii_tab, musicxml
from gtab.synth import render
from transcribe import transcribe

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--share", action="store_true")
ARGS = ap.parse_args()


def run(audio_path, decoder, lam):
    notes, bpm = transcribe(audio_path, ARGS.model, lam=lam, decoder=decoder)
    tmp = tempfile.mkdtemp()
    xml = os.path.join(tmp, "transcription.musicxml")
    open(xml, "w").write(musicxml(notes, bpm))
    return ascii_tab(notes, bpm), (SR, render(notes)), xml


demo = gr.Interface(
    fn=run,
    inputs=[gr.Audio(type="filepath", label="Guitar recording"),
            gr.Radio(["viterbi", "argmax"], value="viterbi", label="Decoder"),
            gr.Slider(0, 5, value=1.0, step=0.1, label="Hand-movement penalty (lambda)")],
    outputs=[gr.Textbox(label="Tablature", lines=20, elem_classes="mono"),
             gr.Audio(label="Tab played back"),
             gr.File(label="MusicXML (open in MuseScore)")],
    title="Polyphonic Guitar Transcription to Tablature",
    css=".mono textarea {font-family: monospace !important}",
)
demo.launch(share=ARGS.share)
