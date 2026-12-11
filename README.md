# WrapFit Rig

**한국어** | [English](README.en.md) | [日本語](README.ja.md) | [中文](README.zh-CN.md)

Transfer a source rig's body skinning to a humanoid GLB. Get an editable Blender rig and one baked glTF animation. Windows x64, Python, Blender and local C++ tools are required. Assets are supplied separately.

[![WrapFit Rig 데모 영상 미리보기](docs/media/preview.gif)](docs/media/wrapfit_rig_promo.mp4)

[전체 영상 보기 (46초, MP4 · 소리 포함)](docs/media/wrapfit_rig_promo.mp4) — 데모 모델: [Rain v4](https://studio.blender.org/characters/rain/v4/) (Blender Studio, CC BY 4.0), Anime female base model by minimoku

## 에이전트에게 맡기기

이 폴더를 열고 에이전트에 아래 한 줄을 보내세요.

> WrapFit으로 source_rig.blend의 스키닝을 avatar.glb에 옮겨 줘. Blender와 GLB 둘 다 만들고 결과를 확인해 줘.

[에이전트 안내](AGENTS.md)와 [선택 설치용 스킬](skills/wrapfit-rig/SKILL.md)을 포함합니다. 스킬 설치 없이도 아래 명령을 쓸 수 있습니다.

## 준비

1. 스키닝을 가져올 Z-up 사람형 원본 리그를 준비합니다(`.blend`, `.fbx`, `.glb`, `.gltf`). 표준 사람형 본 이름은 자동으로 맞추며, 웨이트가 있는 나머지 변형 본은 `COR-` 보조 본으로, 원본 아마추어 드라이버가 연결된 셰이프 키는 자세 보정 키로 함께 옮깁니다. 파일 경로는 `--source` 또는 `WRAPFIT_SOURCE`로 지정합니다(자동 매핑을 덮어쓰려면 `--map map.json`). Blender Rigify 및 Auto-Rig Pro(`.blend`) 리그는 자동으로 FK 모드로 전환해 컨트롤 본(`upper_arm_fk`/`c_arm_fk`, `forearm_fk`/`c_forearm_fk`, `thigh_fk`/`c_thigh_fk`, `shin_fk`/`c_leg_fk`, 척추·목·머리·손가락 등)을 직접 구동하므로, 컨트롤/MCH 기반 보조 본·트위스트 본·자세 보정 키도 그대로 살아 움직입니다(얼굴 변형 본 웨이트는 `Head`로 합치고 얼굴 표정 드라이버는 제외합니다). 예전 이름인 `--rain`, `WRAPFIT_RAIN`과 타깃 옆·이 폴더의 `Rain_v4.blend` 자동 탐색도 그대로 지원하며, [Blender Studio Rain v4](https://studio.blender.org/characters/rain/v4/)는 기존 전용 컨트롤 경로와 크레딧을 유지합니다.
2. 타깃은 미터 단위로 서 있는 정면(+Z) T/A 자세의 GLB입니다. 손가락과 양다리가 구분되고 몸이 한 메시 오브젝트에 이어져야 합니다. 머리, 머리카락과 옷은 별도 오브젝트여도 됩니다. 삼각형과 텍스처를 내장하고 상위 오브젝트 변환은 적용하세요. Draco, 외부 URI, 뼈에 직접 연결된 장식은 지원하지 않습니다.
3. Windows x64에서 Blender와 독립 Python을 사용합니다. 검증 환경은 Blender 5.2.1 LTS, Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0입니다. 이 버전은 시험 환경 기록입니다. 기존 환경을 쓸 때는 먼저 아래 점검을 실행하세요. 새 가상 환경을 준비할 때만 `python -m pip install -r requirements.txt`를 사용하세요.
4. 첫 실행은 Visual Studio의 MSVC x64 C++ 도구와 Windows SDK로 포함된 [Pinocchio 소스](landmarks/native/NOTICE.md)를 빌드합니다. 사용자 캐시는 `MOTIONROOM_RIG_NATIVE_CACHE`로 지정할 수 있습니다. 직접 빌드한 호환 EXE와 같은 폴더의 DLL을 사용하려면 `MOTIONROOM_RIG_EMBEDDING_EXE`를 지정하세요. 컴파일러나 모델을 자동 다운로드하지 않습니다.

## 실행

PowerShell에서 Blender가 PATH에 없다면 각 명령에 `--blender "경로/blender.exe"`를 추가하거나 환경 변수 `BLENDER`를 설정하세요.

```powershell
python rig.py --doctor
python rig.py --target "avatar.glb" --source "source_rig.blend" --out "results/avatar"
```

기본으로 **보조 본과 포즈 보정 셰이프 키가 모두 켜집니다**. 다음 옵션을 위 명령에 붙이세요. 출력 폴더는 비어 있어야 합니다.

| 원하는 결과 | 추가 옵션 | 타깃 본 / 보정 키 (Rain v4 예) |
|---|---|---|
| 둘 다 사용 | 생략 또는 `--helpers --shape-keys` | 90 / 71 |
| 셰이프 키만 사용 | `--no-helpers` | 68 / 71 |
| 보조 본만 사용 | `--no-shape-keys` | 90 / 0 |
| 기본 스키닝 | `--no-helpers --no-shape-keys` | 68 / 0 |

보조 본을 끄면 `COR-` 보조 본의 웨이트를 각 본이 따라 움직이는 부모 본으로 합칩니다. 팔과 다리의 분할 본 및 손가락은 원본 리그 구성대로 유지합니다. 셰이프 키 옵션은 원본 리그에서 옮길 포즈 보정 키에만 적용합니다. 기존 얼굴 표정은 유지합니다. 보조 본이나 보정 키가 있는 원본 리그에서는 Blender 파일에 구동용 원본 참조 리그가 숨겨집니다. GLB에는 타깃 스킨만 내보냅니다.

- 몸 스키닝을 비교할 때는 `--body-only`를 붙이세요. 선택한 몸 오브젝트 하나만 출력합니다. 몸과 의상이 하나의 메시로 합쳐져 있으면 먼저 몸을 별도 오브젝트로 분리하세요. 원본 리그도 헐렁한 의상보다 맨몸(또는 타깃과 비슷한 체형)일 때 어깨와 관절 위치가 가장 정확합니다.
- 원본 리그의 자동 본 매핑을 덮어쓰려면 `--map map.json`에 `{"UpperArm.L": "원본본이름", ...}`(또는 반대 방향) 형식의 JSON을 넘깁니다.
- 몸이 잘못 선택되면 `--body "Body"`로 Blender에서 가져온 몸 오브젝트 이름을 지정하세요. 기본 선택은 수직 길이가 가장 긴 메시입니다. -Z를 향한 GLB에는 `--flip`을 사용하세요.
- `rig.blend`에서 WrapFit 아마추어의 포즈를 편집하세요. 기본 0–60프레임은 관절 확인용 동작입니다. 액션을 해제하고 모든 포즈 변환을 지우면 기준 자세로 돌아갑니다.
- `rig.glb`에는 본과 모프가 같은 클립에 구워집니다. 새 동작에 대한 실시간 드라이버는 Blender에서 동작합니다. GLB의 음수 보정은 기준 형상을 이동해 0~1로 재표현합니다. 원래 값은 glb_weight_ranges의 [최솟값, 배율]을 사용해 복원합니다. 여러 웨이트 세트를 지원하는 뷰어를 사용하세요.
- `report.json`에 기준 자세 이동량(mm), 무릎 축과 대응 단면 높이(m), 표면 거리, 관절 및 키 수와 내보낸 트랙 검사가 기록됩니다. `consensus=false`이면 단면과 윤곽이 어긋나 기존 윤곽 축을 유지한 경우입니다. 단면 오차는 해부학적 정답과의 오차를 뜻하지 않습니다.
- 고급 입력 `--motion clip.npz`에는 `names`(원본 리그에서 대응한 유니코드 본 이름 목록), `rotation`(F×N×3×3, Blender Z-up 월드 기준 원본 리그 레스트 대비 회전), `translation`(F×3, 타깃 스케일 루트 이동 m), `fps`(정수)가 필요합니다. 임의의 모션 GLB는 이 형식에 해당하지 않습니다.

## Blender 애드온으로 관절 고치기

결과 리그의 관절 위치를 Blender 안에서 직접 옮기고 다시 맞출 때 씁니다. 지금 열어 둔 파일 안에서 끝나고, 다른 파일로 갈아타지 않습니다.

1. 한 번만 설치합니다. 이 폴더에서 실행하면 폴더 전체가 애드온에 들어가므로 따로 폴더를 지정하지 않습니다.

   ```powershell
   blender --command extension build --source-dir . --output-dir .
   blender --command extension install-file -r user_default --enable wrapfit_rig-1.0.0.zip
   ```

2. 3D 뷰 사이드바(N)의 WrapFit 탭 > 설정의 **원본 리그 파일**에 원본 리그 파일을 고르고 **준비 확인**을 누릅니다. Python, 필요한 꾸러미, 컴파일러가 있는지 알려 줍니다.
3. **새 리그 만들기**에서 씬의 메시를 고르거나 GLB 파일을 지정하고 **리그 만들기**를 누릅니다. 단계 이름과 남은 시간이 보이고, 끝나면 결과가 지금 씬에 "WrapFit 이름" 컬렉션으로 들어옵니다.
4. **관절 옮기기**를 누르면 몸의 관절이 이름 붙은 점으로 보입니다(머리, 어깨, 팔꿈치, 무릎…). 점을 눌러 고르고 화살표로 옮깁니다. 손가락 관절은 **손가락 관절도 보기**를 켜면 나옵니다. 고른 점은 흰색, 옮긴 점은 주황색입니다. 좌우 대칭이 기본으로 켜져 있습니다. 옮긴 관절과 옮긴 거리(mm)가 패널에 나오고, **되돌리기**는 고른 관절을 자동으로 잡힌 자리로 돌립니다.
5. **다시 맞추기**를 누르면 옮긴 관절은 놓은 자리에, 나머지 관절은 있던 자리에 두고 웨이트와 보정을 다시 계산해 씬의 리그를 바꿉니다. 쓰던 액션과 리그를 가리키던 연결은 새 리그로 넘어갑니다. 직접 칠한 웨이트와 고친 보정 키는 넘어오지 않습니다.
6. **이전 결과로**는 바로 앞 결과를 다시 들입니다.

결과는 설정의 결과 폴더(기본은 대상 파일 옆 `wrapfit_results`) 아래 실행마다 새 폴더로 남고, 캐릭터마다 최근 몇 개만 남깁니다(설정에서 개수 변경). 취소하면 만들다 만 폴더는 지웁니다. 같은 원본 리그 파일과 같은 캐릭터로 다시 돌릴 때는 결과 폴더의 `cache` 에 둔 추출 자료를 다시 씁니다. GLB 는 만들기 옵션에서 켤 때만 내보냅니다. 명령줄의 `--joints`, `--cache`, `--no-glb` 는 애드온이 이 과정에서 쓰는 내부 입력입니다.

## 처리 범위

입력 GLB에서 스킨·관절·기존 애니메이션을 제외한 사본을 만든 후 Blender로 읽습니다. 형상으로 손가락을 포함한 랜드마크를 찾고 RBF 초기화와 WrapFit 표면 등록을 진행합니다. 거리, 법선, 인접한 대응점의 급격한 변화로 신뢰도가 낮은 정점을 가려 주변에서 웨이트와 변위를 함께 보간합니다. 셰이프 키는 마스크와 상대 키를 반영하고 주변 표면의 회전과 크기에 맞게 옮깁니다.

A 자세 입력은 표면 등록 **전에** 타깃 자체의 상완·아래팔을 원본 리그의 T 자세 방향으로 올립니다. 이때 타깃의 원래 본과 웨이트는 제거된 상태입니다. 팔과 몸통을 경계 조건으로 삼아 어깨 표면을 변형하고, 그 T 자세에서 리그를 맞춥니다. 첫 맞춤으로 얻은 상완·아래팔 관절을 회전 중심으로 삼아 한 번 더 올리고 다시 맞추므로 A 자세 입력은 표면 등록을 두 번 거칩니다. `target_rest_pose`에는 양팔의 회전량과 회전 중심이 기록됩니다. 최종 애니메이션의 관통 검사는 별도로 실시해야 합니다.

바인드 자세는 T이고, 올린 표면이 바인드 형상으로 남습니다. 완성된 리그의 팔을 올린 회전의 역으로 내린 자세에서, 보조 본과 보정 키를 포함한 실제 스키닝을 정점마다 거꾸로 풀어 입력 표면과의 차이를 구합니다. 보정 키를 켠 결과는 이 차이를 팔마다 `Source_InputPose.L`, `Source_InputPose.R`(Rain 원본은 `Rain_InputPose.L`, `Rain_InputPose.R`) 키로 담고, 팔이 입력 방향으로 내려간 만큼 켭니다. 그래서 팔을 그 각도로 내리면 입력한 A 자세 표면이 그대로 나옵니다. `--no-shape-keys` 결과에는 이 차이를 담을 곳이 없습니다. 바인드 형상에 넣으면 다른 모든 자세의 어깨가 틀어지므로 넣지 않고, A 자세는 스키닝이 내는 만큼만 재현합니다. `input_shape.restored`가 `false`이고 `residual_mm`이 그 자세에서 입력 표면과 벌어진 최대 거리입니다. 보정 키를 끄거나 모프를 버리는 소비자에서도 A 자세가 같은 만큼 달라집니다.

어깨 윗면은 관절 주위의 회전도 고려합니다. 양쪽 어깨에서 각각 원래 표면 삼각형의 늘어남과 줄어듦을 최소화하도록 회전과 이동을 섞습니다. `target_rest_pose.Left.rotation_blend`와 `Right.rotation_blend`는 이때 선택한 비율입니다. 목 둘레가 열려 있으면 두 몸에서 모두 연속으로 관측되는 단면까지만 굴곡을 비교합니다. 이 경우 해당 프로필의 `partial_profile`이 `true`입니다.

무릎은 다리 윤곽, 독립 랜드마크, 전사한 단면이 국소 반경 안에서 일치할 때만 축과 단면을 조정합니다. 삼각형 방향이 뒤집히는 조정은 거부합니다. 보조 본과 드라이버는 타깃의 실제 기본 자세에서 기준을 다시 잡습니다. 원본 리그의 기본 비활성 키 중 Thigh_Fwd 양쪽은 활성화하며 나머지 비활성 키는 GLB에서 값 0을 유지합니다.

어깨는 양쪽 겨드랑이의 오목한 단면과 상완 반경으로 회전축을 추정합니다. A에서 T로 올린 어깨 윗면은 목이 시작되는 경사와 상완을 양 끝으로 삼고, 여러 앞뒤 깊이에서 원본 리그의 T 자세 윤곽을 참고해 중간 굴곡을 조정합니다. 양 끝의 높이와 타깃의 팔 길이를 유지합니다. 표면 단면을 검출하기 어려운 쪽은 해당 수정을 건너뜁니다. `shoulder_position`과 `target_rest_pose`의 `shoulder_profile`에서 적용 여부와 측정값을 확인할 수 있습니다. 원본 리그에서 몸과 머리가 만나는 부분은 목 표면과, 몸 리그의 영향을 받는 웨이트를 함께 읽습니다.

의상은 주변 몸 웨이트를 참조합니다. 옷 충돌, 천 시뮬레이션, 헤어 물리, 얼굴 리깅, 손발 접촉 보정은 포함하지 않습니다. 비인간형, 몸이 생략된 의상 일체형, 손가락이 붙은 모델은 랜드마크 추출에 실패할 수 있습니다. 검증 후에도 움직이는 실루엣을 확인하세요.

[구성요소 고지와 크레딧](NOTICE.md) · [라이선스](LICENSE)

## Star History

<a href="https://www.star-history.com/#criel2019/wrapfit-rig&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=criel2019/wrapfit-rig&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=criel2019/wrapfit-rig&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=criel2019/wrapfit-rig&type=Date" />
 </picture>
</a>
