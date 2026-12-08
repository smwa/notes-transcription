from pathlib import Path
from os import environ
from time import sleep
from tempfile import NamedTemporaryFile
import subprocess

import torch
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

print("Starting v5")

search_path = Path(environ.get('SEARCH_PATH', '/files'))
wait_time = int(environ.get('INTERVAL', '1800'))
file_extensions = environ.get('FILE_EXTENSIONS', 'mp3')
target_file_extension = environ.get('TARGET_FILE_EXTENSION', 'md')
enable_denoise = True
denoised_suffix = environ.get('DENOISED_SUFFIX', 'denoised.wav')
denoised_file_infix = '.denoised.'
file_extensions = [".{}".format(f) for f in file_extensions.split(',')]
MODEL_ID = 'CohereLabs/cohere-transcribe-2.0-nano'
language = environ.get('TRANSCRIBE_LANGUAGE', 'en')
paragraph_pause_seconds = float(environ.get('PARAGRAPH_PAUSE_SECONDS', '2.0'))
paragraph_max_sentences = int(environ.get('PARAGRAPH_MAX_SENTENCES', '8'))
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_ID, device_map='cpu')

if enable_denoise:
    from df.enhance import enhance, init_df, load_audio, save_audio
    df_model, df_state, _ = init_df()

DENOISE_CHUNK_SECONDS = int(environ.get('DENOISE_CHUNK_SECONDS', '30'))

def denoise(audio_file_path, denoised_file_path):
    with NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        tmp_path = tmp.name
    try:
        subprocess.run(
            ['ffmpeg', '-i', audio_file_path, '-ar', str(df_state.sr()), '-ac', '1', '-y', tmp_path],
            check=True, capture_output=True
        )
        audio, _ = load_audio(tmp_path, sr=df_state.sr())
        chunk_size = df_state.sr() * DENOISE_CHUNK_SECONDS
        chunks = audio.split(chunk_size, dim=-1)
        enhanced_chunks = []
        with torch.no_grad():
            for chunk in chunks:
                enhanced_chunks.append(enhance(df_model, df_state, chunk))
        enhanced = torch.cat(enhanced_chunks, dim=-1)
        del chunks, enhanced_chunks
        save_audio(denoised_file_path, enhanced, df_state.sr())
    finally:
        Path(tmp_path).unlink(missing_ok=True)

def convert_wav_to_mp3(wav_path):
    mp3_path = wav_path.with_suffix('.mp3')
    subprocess.run(
        ['ffmpeg', '-i', str(wav_path), '-q:a', '2', '-y', str(mp3_path)],
        check=True, capture_output=True
    )
    wav_path.unlink()

SENTENCE_ENDINGS = ('.', '?', '!', '."', '?"', '!"')

def format_timestamp(seconds):
    seconds = int(seconds)
    return '{:02d}:{:02d}:{:02d}'.format(seconds // 3600, seconds % 3600 // 60, seconds % 60)

def group_into_paragraphs(words):
    """Group timed words into paragraphs of (start_seconds, text).

    A new paragraph starts at a sentence boundary that is followed by a pause of
    at least paragraph_pause_seconds, or once a paragraph reaches
    paragraph_max_sentences sentences."""
    paragraphs = []
    current = []
    start = None
    sentences = 0
    previous_end = None
    for word in words:
        text = word['text'].strip()
        if not text:
            continue
        word_start, word_end = word['timestamp']
        ended_sentence = bool(current) and current[-1].endswith(SENTENCE_ENDINGS)
        paused = previous_end is not None and word_start - previous_end >= paragraph_pause_seconds
        if current and ended_sentence and (paused or sentences >= paragraph_max_sentences):
            paragraphs.append((start, ' '.join(current)))
            current = []
            sentences = 0
        if not current:
            start = word_start
        current.append(text)
        if text.endswith(SENTENCE_ENDINGS):
            sentences += 1
        previous_end = word_end
    if current:
        paragraphs.append((start, ' '.join(current)))
    return paragraphs

def timed_words(alignment):
    """The aligned words, with any words the aligner could not time put back in
    place, each given the end time of the word before it, so no text is lost."""
    if alignment['alignment_error']:
        print("Alignment warning: {}".format(alignment['alignment_error']))
    words = list(alignment['chunks'])
    for unaligned in sorted(alignment['unaligned_words'], key=lambda w: w['index']):
        index = min(unaligned['index'], len(words))
        previous_end = words[index - 1]['timestamp'][1] if index > 0 else 0.0
        words.insert(index, {'text': unaligned['text'], 'timestamp': (previous_end, previous_end)})
    return words

def transcribe(audio_file_path, target_file_path):
    inputs = processor.apply_transcription_request(audio_file_path, language=language)
    inputs = inputs.to(model.device, dtype=model.dtype)
    with torch.no_grad():
        outputs = model.generate(**inputs, return_alignment_logits=True)
    transcripts = processor.decode(outputs.sequences, skip_special_tokens=True)
    alignment = processor.align_word_timestamps(
        transcripts,
        outputs.alignment_logits,
        inputs['attention_mask'],
        language=language,
        audio_chunk_index=inputs['audio_chunk_index'],
    )[0]

    with open(target_file_path, 'w') as f:
        for start, text in group_into_paragraphs(timed_words(alignment)):
            f.write('**[{}]** {}\n\n'.format(format_timestamp(start), text))

while True:
    for wav_file in search_path.glob('**/*.wav'):
        if not wav_file.is_file():
            continue
        print("Converting {} to mp3".format(wav_file))
        convert_wav_to_mp3(wav_file)

    for extension in file_extensions:
        files = search_path.glob('**/*{}'.format(extension))
        for file in files:
            if not file.is_file():
                print("not file")
                continue
            file.resolve()
            source_file_path = str(file)

            if denoised_file_infix in file.name:
                continue

            if enable_denoise:
                denoised_file_path = '{}.{}'.format(source_file_path, denoised_suffix)
                if not Path(denoised_file_path).exists() and not Path(denoised_file_path).with_suffix('.mp3').exists():
                    print("Denoising {}".format(source_file_path))
                    denoise(source_file_path, denoised_file_path)

            target_file_path = '{}.{}'.format(source_file_path, target_file_extension)
            if Path(target_file_path).exists():
                continue
            print("Transcribing {}".format(source_file_path))
            transcribe(source_file_path, target_file_path)

    sleep(wait_time)
