# HA Concentration Classifier Web

CSV waveform -> first echo (75–86 us) -> 33 features -> saved Random Forest -> HA 0/1/2/3% prediction.

## Windows에서 실행
1. Python이 설치되어 있어야 합니다.
2. `run_windows.bat`을 더블클릭합니다.
3. 설치가 끝나고 서버가 실행되면 브라우저에서 `http://127.0.0.1:5000`을 엽니다.
4. CSV를 드래그앤드롭하거나 `+` 버튼으로 선택합니다.

## 수동 실행
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

브라우저: http://127.0.0.1:5000

## 중요한 점
- 모델은 `models/random_forest_first_echo.joblib`을 사용합니다.
- 모델 학습 당시와 같은 33개 feature 계산을 그대로 사용합니다.
- 모델 bundle에 저장된 첫 반사파 구간(현재 75–86 us)을 자동으로 사용합니다.
- CSV에서 시간 열/신호 열을 자동 추론합니다.
- 서버에서 업로드 파일을 디스크에 저장하지 않고 메모리에서 분석합니다.
- 모델이 scikit-learn 1.9.0으로 저장되어 있어 requirements도 1.9.0으로 고정했습니다.

## CSV 조건
최소 두 개의 숫자 열이 필요합니다.
- 시간(time) 열
- 전압/신호(signal/voltage/amplitude 등) 열

열 이름이 달라도 시간은 단조 증가 성향, 신호는 변동성이 큰 열을 이용해 자동 추론합니다.
