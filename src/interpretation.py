from .statistics import finite

DISCLAIMER = ("본 프로그램은 연구·교육 목적의 개인 위장관 증상 분석 및 자기관리 의사결정 지원 도구이며, "
              "과민성대장증후군 또는 기타 질환을 진단하거나 의사의 진료를 대체하지 않습니다. "
              "입력한 기록에서 나타난 통계적 연관성을 기반으로 정보를 제공합니다. 통계적 연관성은 인과관계를 의미하지 않습니다. "
              "지속되거나 심한 증상 또는 위험신호가 있으면 의료진의 평가가 필요합니다.")

ROLES = [
    ("보조 생물학 실험", "Biological / mechanistic background",
     "제빵효모의 기질 이용과 기체 생성 차이를 살펴봅니다. 사람의 장내 미생물군과는 다르며, 실험값을 개인 예측식에 넣지 않습니다."),
    ("전교생 장건강 조사", "Population-level reference",
     "같은 시점에 응답한 학생들 사이의 차이를 보여줍니다. 집단에서 관찰된 관련성만으로 한 개인의 일별 변화를 설명할 수 없습니다."),
    ("개인별 21일 기록", "Personalized longitudinal prediction",
     "각자의 평소 수준에서 벗어난 정도와 증상의 관련성을 살핍니다. 두 사람의 기록은 따로 분석하고, 시간순 예측오차로 각자의 모형을 선택합니다."),
]


def stress_change(metrics):
    a, b = [(metrics.get(key) or {}).get("rmse") for key in ("A", "B")]
    if not finite(a) or not finite(b) or min(a, b) < 0:
        return "비교할 RMSE가 부족합니다."
    if a == b:
        return "스트레스 추가 전후 RMSE가 같습니다."
    direction = "감소" if b < a else "증가"
    return f"스트레스 추가 시 RMSE {abs(b - a):.6f} {direction}"


def selection_text(scores, selected):
    if not selected:
        return "유효한 검증 결과가 없습니다."
    if len(scores) < 2:
        return "한 모형만 평가할 수 있어 모형 간 우열을 판단할 수 없습니다."
    tied = [row for row in scores.values() if row["rmse"] == scores[selected]["rmse"]]
    if len(tied) > 1:
        if sum(row.get("mae") == scores[selected].get("mae") for row in tied) > 1:
            return "최소 RMSE와 MAE가 같아 동점 모형 중 변수가 적은 모형을 선택했습니다."
        return "최소 RMSE가 같아 MAE가 더 작은 모형을 선택했습니다."
    if selected == "A":
        return ("현재 기록에서는 FODMAP과 방귀 횟수만 사용한 모형이 스트레스 정보를 "
                "추가한 모형보다 미래 복부팽만을 더 정확하게 예측했습니다.")
    if selected == "B" and "A" in scores:
        return ("현재 기록에서는 스트레스를 추가한 뒤 미래 복부팽만 예측오차가 감소했습니다. "
                "스트레스가 이 개인의 증상 예측에 추가적인 정보를 제공했습니다.")
    if selected == "C":
        return ("방귀 횟수와 스트레스의 상호작용을 포함한 모형의 미래 예측오차가 가장 낮았습니다. "
                "표본이 작아 상호작용의 안정성을 추가 자료에서 재검증할 필요가 있습니다.")
    return f"평가할 수 있는 모형 중 Model {selected}의 RMSE가 가장 낮았습니다."


PREDICTION_NOTES = (
    "본 예측은 개인의 반복 관찰자료에서 학습한 통계적 조건부 예측입니다. FODMAP 섭취량이나 스트레스를 실제로 변화시켰을 때 나타날 인과적 효과를 의미하지 않습니다.",
    DISCLAIMER,
)
WHAT_IF_NOTE = ("현재 관찰자료의 회귀관계를 이용한 조건부 예상값입니다. 식이나 스트레스를 바꾸면 실제 증상이 "
                "같은 크기로 변한다고 볼 수 없으며 인과효과를 의미하지 않습니다.")
CLIP_NOTE = "선형회귀 예측값이 척도 범위를 벗어나 표시값을 0~10으로 제한했습니다."
EXTRAPOLATION_NOTE = "점선 또는 음영 밖의 영역은 해당 개인의 실제 기록범위를 벗어난 외삽 예측입니다. 해석에 주의해야 합니다."


def scenario_note(values):
    difference = values[-1] - values[0]
    if abs(difference) < 1e-8:
        return "현재 조건에서 스트레스 입력에 따른 모형의 복부팽만 원값 차이가 거의 없습니다."
    direction = "낮은" if difference > 0 else "높은"
    return f"현재 모델에서는 스트레스 점수가 낮은 입력조건에서 더 {direction} 복부팽만 값이 예측됩니다."
