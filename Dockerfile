FROM python:3.10-slim

# 1. 시스템 의존성 및 wget 설치 (대용량 DB 다운로드용)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

# 2. requirements.txt 복사
COPY ./requirements.txt /code/requirements.txt

# 3. 파이썬 기본 pip 업그레이드 및 CPU 전용 PyTorch 선설치
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# 4. 나머지 패키지 설치
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

COPY . .

# 5. 허깅페이스 데이터셋 레포지토리에서 완성본 DB 직접 다운로드
RUN wget -O /code/spotify_features.db https://huggingface.co/datasets/subiin7777/Spotify-dataset/resolve/main/spotify_features.db

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
