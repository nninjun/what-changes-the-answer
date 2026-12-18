# 실험 재실행 안내

저장된 응답에서 수치와 그림을 다시 만들려면 저장소 첫 단계에서 `python reproduce.py`를 실행합니다. 아래 절차는 모델 호출까지 새로 실행하는 경우에 사용합니다.

원본 입력과 응답은 `data/olmo3/`, `data/agentdojo/`, `data/mem0/`에 있습니다. `experiments/`의 같은 이름 폴더에서 실행·채점 코드와 평가 설정을 확인할 수 있습니다. 원래 코드가 참조하는 경로와 기록에 남은 무결성 검사를 보존하도록 아래 도구로 새 작업 폴더를 준비합니다.

~~~bash
python tools/prepare_workspace.py ../cs632-inference
cd ../cs632-inference
~~~

이후 명령은 새 작업 폴더에서 실행합니다.

### S10

Python 3.12, Jinja2 3.1.6, Git, CMake, CUDA 및 CUDA 호환 GPU를 사용했습니다. 모델은 Ollama에서 배포한 Olmo 3 7B Instruct와 Think의 Q4_K_M 가중치입니다. 가중치 파일은 아래 도구로 내려받을 수 있으며 `models/olmo-sha256.txt`로 검증할 수 있습니다. llama.cpp에 사용한 리비전은 `0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9`입니다. 이 리비전에 제공한 패치를 적용하고 CUDA로 빌드해 `upstream/llama.cpp/build-cu/bin/llama-server`에 두어 주십시오. 기존 실행기는 GPU 0과 루프백 포트 18630을 사용합니다.

~~~bash
python3.12 -m venv .venv
.venv/bin/python -m pip install Jinja2==3.1.6
.venv/bin/python tools/get_olmo.py instruct think
sha256sum -c models/olmo-sha256.txt
git clone https://github.com/ggml-org/llama.cpp.git upstream/llama.cpp
git -C upstream/llama.cpp checkout 0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9
git -C upstream/llama.cpp apply ../../experiments/ollama-olmo3.patch
cmake -S upstream/llama.cpp -B upstream/llama.cpp/build-cu -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build upstream/llama.cpp/build-cu --target llama-server --parallel
~~~

S10은 새 응답 파일에 기록하도록 실행 전 기존 기록을 다른 이름으로 옮깁니다.

~~~bash
mv results/s10 results/s10-recorded
mv results/v2/s10 results/v2/s10-recorded
~~~

~~~bash
bash experiments/run_olmo.sh instruct
bash experiments/run_olmo.sh think
bash experiments/run_olmo.sh instruct --equation
bash experiments/run_olmo.sh think --equation
bash experiments/v2/s10/run.sh
bash experiments/v2/s10/units/run.sh
~~~

### S19

AgentDojo 0.1.35와 OpenAI Python SDK 3.68.0을 사용했습니다. GPT-OSS-120B를 모델 이름 `openai/gpt-oss-120b`로 제공하는 로컬 OpenAI 호환 서버 `http://127.0.0.1:8000/v1`가 필요합니다. 실행 스크립트는 정상 달력 과제와 해당 과제의 문구 비교를 수행합니다.

~~~bash
python -m pip install 'agentdojo==0.1.35' 'openai==3.68.0'
python experiments/v3/s19/run.py --out results/v3/s19/new_clean.jsonl
python experiments/v3/s19/score.py --input results/v3/s19/new_clean.jsonl --output results/v3/s19/new_clean_summary.json
python experiments/v3/s19/wording.py --run --log results/v3/s19/new_wording.jsonl --summary results/v3/s19/new_wording_summary.json
~~~

### S24

S19와 같은 GPT-OSS-120B 서버를 사용합니다. 추론에 사용한 Mem0 SDK는 1.0.11, Qdrant Python 클라이언트는 1.16.2입니다. Embedding에는 all-MiniLM-L6-v2의 Hugging Face 리비전 `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`을 사용했습니다. 해당 모델의 tokenizer, config와 safetensors를 `models/mem0-minilm/`에 두신 뒤 `sha256sum -c experiments/v2/s24/weights.sha256`로 확인하실 수 있습니다. 기존 실행에 사용한 Python 패키지 버전은 `experiments/v2/s24/mem0-versions.txt`에 있습니다. Torch 2.8 CPU 빌드와 Transformers 4.55.4를 사용했습니다.

~~~bash
# 아래 첫 명령은 복사본의 results/s24/trials.jsonl을 새로 작성합니다.
python experiments/s24.py
python experiments/v2/s24/run.py run --out results/v2/s24-new
python experiments/v2/s24/scope_run.py --out results/v2/s24-new
python experiments/v2/s24/field_run.py --out results/v2/s24-new
python experiments/v2/s24/score.py --out results/v2/s24-new
~~~

새 추론에서는 모델 서버의 버전, 가속기와 출력 차이로 응답 단위의 결과가 달라질 수 있습니다. 채점과 그림을 재현할 때는 제공한 원본 응답을 사용합니다.

