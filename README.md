# DotFlow · 점자 OCR 재학습 서버

인하대학교 컴퓨터공학과 3인 팀 캡스톤디자인 프로젝트 DotFlow(2024.08–12)의 **재학습 서버** 저장소입니다. 사용자에게 결과를 돌려주는 추론 API는 [BrailleOCR_model](https://github.com/vego00/BrailleOCR_model)에 있습니다.

- **수상**: 2024 인하대학교 SW중심대학 캡스톤디자인 성과발표회 우수상 (SW융합대학장상, 2024.12.17)
- **상세 정리**: [배기헌 포트폴리오 (Notion)](https://baegiheon.notion.site/39b96199efb380d7aa4bc0557cc98a01)

## 프로젝트 개요

사진으로 찍은 한국어 점자 이미지를 검출하고 텍스트로 점역해, 비시각장애인과 저시력자도 점자 문서를 확인할 수 있도록 돕는 시스템입니다.

1. 입력 이미지에서 RetinaNet으로 점자 셀 영역 검출
2. 검출된 점자 패턴을 한국어 점자 규칙으로 변환
3. 후처리 및 API 응답 반환

이 저장소는 그중 모델을 다시 학습하는 부분을 맡습니다. `POST /train`을 받으면 S3와 DocumentDB에서 기존 모델과 학습·검증 목록을 내려받아 학습을 실행합니다.

## 출처

점자 검출 코드(`OCR/` 아래 RetinaNet, 점자 유틸리티, 데이터 로더, 학습 스크립트)는 공개 프로젝트 [Angelina Braille Reader](https://github.com/IlyaOvodov/AngelinaReader)를 바탕으로 합니다. 팀은 이 코드를 한국어 점자 데이터에 맞춰 조정하고, 학습과 추론을 API로 감싸 AWS에 배포했습니다.

## 저장소 구조

| 경로 | 설명 |
| --- | --- |
| `run.py` | Flask 재학습 서버 (`POST /train`, Swagger 문서) |
| `OCR/model/` | RetinaNet 생성·학습·검증·추론 (`train.py`, `validate_retinanet.py`, `infer_retinanet.py`) |
| `OCR/pytorch_retinanet/`, `OCR/ovotools/` | RetinaNet 구현과 학습 보조 도구 (Angelina Braille Reader에서 가져옴) |
| `OCR/braille_utils/` | 점자 셀 매핑, 점역 유틸리티 |
| `OCR/data_utils/` | 데이터 로더, 라벨 검사, 크기 통계 |
| `OCR/local_config.py`, `OCR/weights/` | 경로 설정, 가중치 위치 |
| `api.py`, `list.py` | 초기 학습 API 초안과 학습 목록 생성 스크립트. `api.py`가 불러오는 `validate`, `model_log`, `config` 모듈은 이 저장소에 없어 그대로는 실행되지 않음 |
| `.github/workflows/deploy.yml`, `appspec.yml`, `scripts/` | GitHub Actions에서 AWS CodeDeploy로 배포하는 구성 |
| `requirements.txt` | Python 의존성 |

## 기술 스택

- **Model**: Python, PyTorch, RetinaNet (Angelina Braille Reader 기반)
- **Serving & Deploy**: Flask, flasgger, AWS S3·DocumentDB, AWS CodeDeploy, GitHub Actions

## 담당 역할 (3인 팀)

- **배기헌**: 점자책 학습 자료 확보, 라벨 수정 도구 제작, 점자 셀 배열에 맞춘 RetinaNet 앵커 조정
- **팀 성과**: 점역 API 배포, 2024 캡스톤디자인 성과발표회 우수상 수상
