# DotFlow · 점자 OCR 및 점역 API

인하대학교 컴퓨터공학과 3인 팀 캡스톤디자인 프로젝트(2024.08–12)의 **점자 검출(RetinaNet) 및 점역 API** 저장소입니다.

- **수상**: 2024 인하대학교 SW중심대학 캡스톤디자인 성과발표회 우수상 (SW융합대학장상, 2024.12.17)
- **상세 정리**: [배기헌 포트폴리오 (Notion)](https://baegiheon.notion.site/39b96199efb380d7aa4bc0557cc98a01)

## 프로젝트 개요

사진으로 찍은 한국어 점자 이미지를 검출하고 텍스트로 점역해, 비시각장애인과 저시력자도 점자 문서를 확인할 수 있도록 돕는 시스템입니다.

1. 입력 이미지에서 RetinaNet으로 점자 셀 영역 검출
2. 검출된 점자 패턴을 한국어 점자 규칙으로 변환
3. 후처리 및 API 응답 반환

## 저장소 구조

| 경로 | 설명 |
| --- | --- |
| `OCR/pytorch_retinanet/` | RetinaNet 모델·앵커·손실 함수 구현 |
| `OCR/braille_utils/` | 점자 셀 매핑 및 점역 유틸리티 |
| `OCR/data_utils/` | 학습·추론용 데이터 로더 및 전처리 |
| `OCR/model/`, `OCR/weights/` | 추론 모델 래퍼 및 가중치 경로 |
| `OCR/local_config.py` | 로컬 경로·환경 설정 |
| `api.py`, `run.py` | 점역 추론 API 엔트리포인트 |
| `scripts/`, `appspec.yml` | AWS CodeDeploy 배포 스크립트 (`before_install.sh`, `after_install.sh`, `start_server.sh`, `stop_server.sh`) |
| `requirements.txt` | Python 의존성 목록 |

## 기술 스택

- **Model**: Python, PyTorch, RetinaNet
- **Serving & Deploy**: Python API, AWS CodeDeploy (`appspec.yml`), GitHub Actions

## 담당 역할 (3인 팀)

- **배기헌**: 점자책 학습 자료 확보, 라벨 수정 도구 제작, 점자 셀 배열에 맞춘 RetinaNet 앵커 조정
- **팀 성과**: 점역 API 배포, 2024 캡스톤디자인 성과발표회 우수상 수상
