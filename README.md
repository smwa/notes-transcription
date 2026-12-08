`docker run -e INTERVAL=3600 -e SEARCH_PATH=/files -e "FILE_EXTENSIONS=mp3,mp4" -v /home/test/notes:/files smwa/notes-transcription:latest`

Everything runs on the CPU. Transcription uses [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano). Transcripts are verbatim (filler words such as "uh" are kept) and written as paragraphs, each starting with a `**[HH:MM:SS]**` timestamp.

Optional settings:

- `TRANSCRIBE_LANGUAGE` (default `en`): one of ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh.
- `PARAGRAPH_PAUSE_SECONDS` (default `2.0`): a pause at least this long after a sentence starts a new paragraph.
- `PARAGRAPH_MAX_SENTENCES` (default `8`): a paragraph this many sentences long is broken at the next sentence end.
