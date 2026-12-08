FROM python:3.12
WORKDIR /usr/src/app
RUN apt update && apt install -y rustc cargo ffmpeg libsndfile1 git
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq;m='CohereLabs/cohere-transcribe-2.0-nano';AutoProcessor.from_pretrained(m);AutoModelForSpeechSeq2Seq.from_pretrained(m)"
RUN python -c "from df.enhance import init_df;init_df()"
COPY *.py .
CMD [ "python", "-u", "./index.py" ]
