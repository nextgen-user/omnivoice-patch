

import os
from urllib.request import url2pathname
from urllib.parse import urlparse
from omnivoice_triton import create_runner
import soundfile as sf

# 1. Initialize the optimized Hybrid runner
runner = create_runner("hybrid")
runner.load_model()

# 2. Parse and resolve the cloned voice URI
ref_audio_uri = "file:///home/vaibhav/Downloads/tts(2).wav"
ref_audio_path = url2pathname(urlparse(ref_audio_uri).path)

print(f"Resolved reference audio path: {ref_audio_path}")

# 3. Define sample speeches utilizing all requested tags:
# [laughter], [sigh], [confirmation-en], [question-en], [question-ah], [question-oh], 
# [question-ei], [question-yi], [surprise-ah], [surprise-oh], [surprise-wa], [surprise-yo], 
# [dissatisfaction-hnn]
sample_speeches = {
    "laughter_sigh": (
        "[laughter] That was so funny! [sigh] I need to catch my breath."
    ),
    "confirmation_question": (
        "Is this the correct configuration? [question-en] [confirmation-en] Yes, that's it."
    ),
    "questions": (
        "Wait, what's going on here? [question-ah] Oh! [question-oh] Really? [question-ei] Are you sure? [question-yi]"
    ),
    "surprise": (
        "[surprise-ah] Wow, look at that! [surprise-oh] Oh my goodness! [surprise-wa] Amazing! [surprise-yo] That is brilliant!"
    ),
    "dissatisfaction": (
        "[dissatisfaction-hnn] I really don't think this is going to work out."
    ),
}

# 4. Generate speech for each sample prompt
for name, text in sample_speeches.items():
    print(f"\nGenerating speech for: {name}")
    print(f"Text: '{text}'")
    
    result = runner.generate_voice_clone(
        text=text,
        ref_audio=ref_audio_path,
        ref_text="",  # Transcription is not strictly required
    )
    
    output_filename = f"output_{name}.wav"
    sf.write(output_filename, result["audio"], result["sample_rate"])
    print(f"Saved to {output_filename} (Duration: {len(result['audio'])/result['sample_rate']:.2f}s, Time: {result['time_s']:.2f}s)")

# 5. Clean up and unload model
runner.unload_model()