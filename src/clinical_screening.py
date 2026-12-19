"""Educational screens, independent of the forecasting models. No diagnostic score."""

from dataclasses import dataclass

FLAGS = {
    "bleeding": "혈변 또는 흑색변", "weight": "원인 불명의 체중 감소",
    "anemia": "빈혈 또는 철분결핍 진단", "night": "잠을 깨우는 지속적인 야간 증상",
    "fever": "발열", "vomiting": "반복적인 구토",
    "acute": "최근 갑자기 시작되어 지속되는 심한 증상",
    "family": "대장암·염증성장질환 등 주요 위장관질환 가족력",
    "dehydration": "심한 탈수 의심 (소변이 매우 줄거나 지속적인 어지럼 등)",
}
HABITS = ("불규칙한 식사", "빠른 식사", "수분 부족", "수면 부족", "잦은 과식",
          "잦은 외식", "스트레스 관리 어려움", "변의를 자주 참거나 불규칙한 배변습관")
ALERT = "현재 기록에서는 자가관리만으로 판단하기보다 의료기관 평가를 우선하는 것이 안전합니다."
EMERGENCY = ("갑작스러운 심한 복통, 많은 출혈·검고 끈적한 변, 토혈, 실신·혼란, 호흡 곤란이 있으면 "
             "기록을 기다리지 말고 즉시 응급실이나 현지 응급전화(한국 119)를 이용하세요.")
ADULT = "성인"
MINOR = "소아·청소년"
UNKNOWN = "미확인"
UNREVIEWED = "위험신호 미확인"


@dataclass(frozen=True)
class Screen:
    flags: tuple = ()
    reviewed: bool = False
    habits: tuple = ()
    age: str = UNKNOWN
    pain: float | None = None
    bloating: float | None = None
    impact: str = UNKNOWN
    persistent: bool = False


def safety(screen):
    if screen.flags or screen.impact == "일상생활이 어려움" or max(screen.pain or 0, screen.bloating or 0) >= 8:
        return "의료기관 평가 우선"
    if screen.persistent:
        return "지속 증상 상담 우선"
    return "확인한 위험신호 없음" if screen.reviewed else UNREVIEWED


def safety_text(screen):
    level = safety(screen)
    if level == "의료기관 평가 우선":
        urgent = set(screen.flags) & {"bleeding", "acute", "dehydration", "vomiting", "fever"}
        prompt = ("지체 없이 의료진에게 연락해 긴급 평가를 받으세요." if urgent or
                  (screen.pain or 0) >= 8 else "의료진에게 증상과 병력을 알려 평가받으세요.")
        return ALERT + " " + prompt + " " + EMERGENCY
    if screen.persistent:
        return "증상이 지속되거나 반복되면 먼저 의료진과 상담하세요. " + EMERGENCY
    if not screen.reviewed:
        return "현재 장 건강 상태 평가에서 위험신호를 먼저 확인하세요."
    return ""


def symptom_screen(age, months, pain_days, related, constipation=None):
    """Rome IV symptom subset only. None is distinct from an explicit negative."""
    if age not in (ADULT, MINOR) or months is None or pain_days is None or None in related:
        return "문진 미완료"
    if age == MINOR and constipation is None:
        return "문진 미완료"
    if age == ADULT:
        possible = months >= 6 and pain_days >= 1 and sum(related) >= 2
    else:
        possible = months >= 2 and pain_days >= 4 and any(related) and constipation in ("없음", "복통 지속")
    if possible:
        return "증상기준 충족 가능성"
    if pain_days > 0 and (any(related) or months > 0):
        return "부분 충족"
    return "현재 자료로는 충족하지 않음"


def bowel_pattern(frame):
    # A diary contains one representative type per day, not every stool.
    values = frame.loc[frame.bowel_movement > 0, "bristol"]
    n = len(values)
    hard, loose = int((values <= 2).sum()), int((values >= 6).sum())
    labels = {(True, False): "변비 우세", (False, True): "설사 우세",
              (True, True): "혼합형", (False, False): "뚜렷한 우세 없음"}
    label = labels[hard > n / 4, loose > n / 4] if n >= 3 else "자료 부족"
    return dict(label=label, days=n, hard=hard, loose=loose)


def consultation_options(screen, bowel, pattern, symptomatic):
    if safety_text(screen):
        return [safety_text(screen)]
    if screen.age != ADULT:
        return ["연령에 맞는 평가와 상담이 필요합니다. 소아·청소년은 보호자와 함께 소아청소년과에 문의하세요."]
    options = []
    if bowel == "변비 우세":
        options.append("변비 관련 상담 · 수용성 식이섬유와 변비 치료용 처방약 계열의 적합성을 의료진에게 물어볼 수 있습니다.")
    if bowel == "설사 우세":
        options.append("설사 관련 상담 · 원인 평가와 설사 증상 조절 치료에 관해 의료진과 상의할 수 있습니다.")
    if bowel == "혼합형":
        options.append("단단한 변과 묽은 변이 모두 기록됐습니다. 시기별 증상과 복용 중인 약을 의료진에게 알려 주세요.")
    if symptomatic:
        options.append("복통·팽만 상담 · 일부 성인에서 쓰이는 페퍼민트 오일 등 비처방 선택지의 적합성과 부작용을 의료진 또는 약사에게 문의할 수 있습니다.")
    if pattern in ("스트레스 관련 장–뇌 패턴", "상호작용 패턴", "혼합 패턴"):
        options.append("장–뇌 행동치료 · 인지행동치료(CBT), 장 지향 최면치료, 수면·스트레스 관리에 대해 상의할 수 있습니다. "
                       "통증이 지속된다면 신경조절제의 적합성은 의료진이 판단합니다.")
    options.append("증상이 지속되면 의료진과 적절성을 상담하십시오.")
    return options
