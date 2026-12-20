"""Deterministic, non-diagnostic interpretation of a validated personal forecast."""

from dataclasses import asdict
from .clinical_screening import FLAGS, bowel_pattern, consultation_options, safety, safety_text
from .models import FEATURES
from .personal import AUTO, OBSERVED, PAIRS, forecast
from .statistics import finite, spearman
from .validation import best_model

FOOD = "식이·가스 관련 패턴"
STRESS = "스트레스 관련 장–뇌 패턴"
MIXED = "혼합 패턴"
INTERACTION = "상호작용 패턴"
UNCLEAR = "불명확/자료부족"
CLOSE = "모형 간 차이가 작아 현재 최적모형 선택의 안정성이 낮습니다."
SHORT = "기록이 짧거나 검증이 7회 미만이라 패턴 결론을 보류합니다."
RULES = ("앱의 탐색 규칙 · 최소 21일과 검증 7회, 세 모형의 결과가 필요합니다. 1·2위 RMSE 차이가 "
         "0.05점 미만이거나 2위의 5% 미만이면 판단을 보류합니다. 식이–가스 ρ 0.6 이상, 가스–팽만 ρ 0.4 이상, "
         "스트레스–팽만 ρ 0.6 이상을 각각 확인합니다. 관련 변수가 앞·뒤 절반에서 방향이 바뀌거나 계산되지 않으면 "
         "해당 경로의 해석을 보류합니다. B의 추가 기여는 A 대비 RMSE 10% 이상 감소와 MAE 개선을 함께 봅니다. "
         "C는 B보다 RMSE가 10% 이상 낮고 MAE도 낮으며 검증일 절반 초과에서 절대오차가 줄어야 합니다. "
         "임상 기준이나 통계적 유의성 검정이 아닙니다.")


def _decrease(old, new):
    if finite(old) and old > 0 and finite(new):
        return 100 * (old - new) / old
    return None


def reliability(scores, details, days):
    best = best_model(scores)
    ranked = sorted(s["rmse"] for s in scores.values() if finite(s.get("rmse")))
    gap = ranked[1] - ranked[0] if len(ranked) > 1 else None
    folds = len(details.get(best, []))
    warnings = []
    if days < 15:
        warnings.append("14일까지는 시간순 검증과 예측을 제공하지 않습니다.")
    if days < 21 or folds < 7:
        warnings.append(SHORT)
    if len(ranked) != 3 or any(len(details.get(m, [])) != folds for m in FEATURES):
        warnings.append("세 모형의 동일한 기간 검증 결과가 부족합니다.")
    if gap is not None and gap < max(.05, .05 * ranked[1]):
        warnings.append(CLOSE)
    stability = ("비교 보류" if best is None or len(ranked) < 2 else "낮음" if warnings else
                 "추가 관찰 권장" if days < 30 else "비교 자료 확보")
    return dict(best=best, gap=gap, folds=folds, stability=stability, warnings=warnings)


def axis_evidence(report, quality, models):
    """Describe a selected validation mode without fitting or re-ranking any model."""
    rhos = {symptom: report["spearman"][f"스트레스 · {symptom}"]["rho"]
            for symptom in ("복부팽만", "복통")}
    high = [name for name, rho in rhos.items() if finite(rho) and rho >= .6]
    best = quality["best"]
    baseline = models["A"]["rmse"]
    improves = (best in ("B", "C") and finite(baseline)
                and models[best]["rmse"] < baseline)
    return dict(rhos=rhos, high=high, improves=improves,
                linked=bool(high and improves and not quality["warnings"]))


def axis_explanation(e):
    axis, best = e["axis"], e["best"]
    if e["stability"] in ("낮음", "비교 보류"):
        return "검증 횟수나 모형 간 차이, 비교 가능한 자료가 충분하지 않아 장-뇌 관련 해석을 보류합니다."
    if best == "A":
        return "Model A에서 오차가 가장 작았습니다. 이 기간에는 식이·가스 정보가 상대적으로 유용했습니다."
    if not axis["improves"]:
        return "Model A 대비 시간순 예측오차 감소가 확인되지 않았습니다."
    message = "현재 개인자료에서는 스트레스 정보가 복부팽만 예측에 추가적인 가치를 보입니다."
    if best == "C" and finite(e["interaction_beta"]) and abs(e["interaction_beta"]) > 1e-10:
        message += " 스트레스 수준에 따라 방귀 횟수와 팽만의 관계가 달라질 가능성이 있습니다."
    if axis["linked"]:
        message += (" 스트레스와 " + "·".join(axis["high"]) +
                    "의 높은 양의 상관도 관찰돼 장-뇌 상호작용이 증상 변화와 관련될 가능성이 있습니다.")
    else:
        message += " 모형 순위만으로 장-뇌 관련 패턴을 판단하기 어렵습니다."
    return message


def _evidence(record, mode):
    rep, df = record.report, record.frame
    scores, details, errors = record.validations.get(mode, ({}, {}, {}))
    quality = reliability(scores, details, len(df))
    models = {}
    for m in FEATURES:
        fit = rep["fit"].get(m, {})
        metrics = scores.get(m, {})
        models[m] = {k: metrics.get(k) for k in ("rmse", "mae")}
        models[m].update(adj_r2=fit.get("adj_r2"), aic=fit.get("aic"))
    rho = [rep["spearman"][name]["rho"] for name in PAIRS]
    halves = []
    for x, y in (("fodmap", "flatulence"), ("flatulence", "bloating"), ("stress", "bloating")):
        halves.append([spearman(section[x], section[y])["rho"]
                       for section in (df.iloc[:len(df)//2], df.iloc[len(df)//2:])])
    irr = ((rep["poisson"] or {}).get("coefficients", {}).get("centered_fodmap") or {}).get("irr")
    wins = 0
    if "B" in details and "C" in details:
        b, c = details["B"], details["C"]
        if c.day.equals(b.day):
            wins = int((c.absolute_error < b.absolute_error).sum())
    term = rep["fit"].get("C", {}).get("coefficients", {}).get("centered_flatulence:centered_stress", {})
    a, b, c = (models[m]["rmse"] for m in FEATURES)
    return dict(**quality, axis=axis_evidence(rep, quality, models), days=len(df), method=mode, models=models, rho=rho, halves=halves, irr=irr,
                b_gain=_decrease(a, b), c_gain=_decrease(b, c), interaction_wins=wins,
                interaction_beta=term.get("beta"), errors=errors)


def _classify(e):
    if e["warnings"]:
        return UNCLEAR
    a, b, c = (e["models"][m] for m in FEATURES)
    if any(not finite(row[k]) for row in (a, b, c) for k in ("mae", "adj_r2", "aic")):
        e["warnings"].append("전체 기간 적합도 또는 MAE를 확인할 수 없습니다.")
        return UNCLEAR
    # Compare the nested models holding the validation input mode fixed.
    if (e["best"] == "C" and (e["c_gain"] or 0) >= 10 and c["mae"] < b["mae"]
            and e["interaction_wins"] > e["folds"] / 2 and finite(e["interaction_beta"])
            and abs(e["interaction_beta"]) > 1e-10):
        return INTERACTION
    stable = [finite(r) and r >= limit and all(finite(x) and x > 0 for x in parts)
              for r, limit, parts in zip(e["rho"], (.6, .4, .6), e["halves"])]
    diet = stable[0] and stable[1] and finite(e["irr"]) and e["irr"] > 1
    stress = stable[2] and (e["b_gain"] or 0) >= 10 and b["mae"] < a["mae"]
    if diet and stress and abs(e["rho"][1] - e["rho"][2]) <= .20:
        return MIXED
    if stress and e["best"] == "B":
        return STRESS
    if diet and e["best"] == "A" and a["mae"] <= min(b["mae"], c["mae"]):
        return FOOD
    e["warnings"].append("상관의 크기·시기별 방향 또는 오차 개선이 한 패턴을 일관되게 지지하지 않습니다.")
    return UNCLEAR


def _actions(pattern, status, screen):
    medical = safety_text(screen)
    if medical:
        return medical, None
    diet = ("식사 시간·양과 FODMAP이 높은 식품을 기록해 증상과 반복해서 겹치는지 확인하세요. "
            "식품군 전체의 장기 제한은 피하세요.")
    stress = "수면 시간과 스트레스 사건, 활동량을 증상과 나란히 기록하세요. 식이 제한을 늘릴 근거는 부족합니다."
    if status["over"]:
        diet = "과식한 끼니의 양과 시점을 먼저 표시하세요. " + diet
    fd, sd = status["food_delta"], status["stress_delta"]
    gas = status["gas_pct"] or 0
    diet_high = fd >= 1 or gas >= 20 or status["over"]
    stress_high = sd >= 1
    habit = f"생활습관에서 선택한 ‘{screen.habits[0]}’이 있는 날과 없는 날을 비교하세요." if screen.habits else None
    if pattern == MIXED:
        return (stress, diet) if stress_high and (not diet_high or sd > fd) else (diet, stress)
    if pattern == INTERACTION:
        return ("방귀 횟수가 비슷했던 날끼리 스트레스와 팽만 점수를 비교하세요.",
                stress if stress_high else diet if diet_high else habit)
    if pattern == STRESS:
        return (stress if stress_high else "스트레스가 평소와 다른 날에도 팽만 점수를 함께 기록하세요.", habit)
    if pattern == FOOD:
        return (diet if diet_high else "오늘 식사량과 방귀 횟수를 기록하고 팽만이 심했던 날과 비교하세요.", habit)
    return ("특정 원인이나 식품을 정하지 말고 같은 기준으로 식사·스트레스와 증상을 더 기록하세요.", habit)


def recommend(record, screen, food, stress, over, observed=None):
    mode = AUTO if observed is None else OBSERVED
    e = _evidence(record, mode)
    best = e["best"]
    warnings = e["warnings"]
    prediction = None
    if record.profile:
        try:
            prediction = forecast(record.profile, food, stress, over, observed)
        except (ValueError, OverflowError):
            warnings.append("이 조건은 예측 범위를 벗어나 계산을 보류합니다.")
    gas = prediction["gas"] if prediction else observed
    score = prediction["predictions"][best]["score"] if best and prediction else None
    if score is None:
        warnings.append("이 방식의 최적모형으로 예상 팽만을 계산할 수 없습니다.")
    pattern = _classify(e)
    if prediction and prediction["outside"]:
        warnings.append("입력값이 개인 관찰범위를 벗어났습니다. 외삽 예측에 주의하세요.")
    if best and all(finite(v["aic"]) and finite(v["adj_r2"]) for v in e["models"].values()):
        fit = e["models"]
        if (fit[best]["aic"] > min(v["aic"] for v in fit.values()) or
                fit[best]["adj_r2"] < max(v["adj_r2"] for v in fit.values())):
            warnings.append("전체 자료의 적합도 순위와 시간순 예측 순위가 다릅니다. 선택은 검증 오차를 따릅니다.")
    means = {k: v["mean"] for k, v in record.report["descriptive"].items()}
    bowel = bowel_pattern(record.frame)
    pct = 100 * (gas / means["flatulence"] - 1) if finite(gas) and means["flatulence"] > 0 else None
    status = dict(food=food, stress=stress, over=over, food_delta=food-means["fodmap"],
                  stress_delta=stress-means["stress"], gas=gas, gas_pct=pct, predicted_bloating=score,
                  bowel=bowel, screening=asdict(screen), bloating_mean=means["bloating"])
    primary, secondary = _actions(pattern, status, screen)
    linked = e["axis"]["linked"]
    if not safety_text(screen):
        if linked and pattern != MIXED:
            primary = ("추가적인 식이 제한보다 수면 시간, 스트레스 상황, 활동량과 증상 변화를 우선 기록하세요. "
                       "일상생활에 지장이 계속되면 의료진과 상담하세요.")
            if pattern == INTERACTION:
                secondary = "방귀 횟수가 비슷한 날끼리 스트레스와 복부팽만을 비교하세요."
        if bowel["label"] == "변비 우세":
            secondary = primary
            primary = ("규칙적으로 식사하고 수분을 충분히 섭취하며 무리 없는 활동을 이어가세요. "
                       "수용성 식이섬유는 개인에게 맞는지 확인하세요.")
    followup = "한 가지 조치를 선택하고 3일 또는 7일간 같은 척도로 기록해 전후 변화를 비교하세요."
    if safety_text(screen):
        followup = "문진·진료를 우선하고 기록 때문에 평가를 미루지 마세요."
    elif score is not None and score > means["bloating"]:
        followup = ("예상 팽만이 평소보다 높습니다. 이후 실제 팽만 점수와 발생 시각을 적고 예측과 비교하세요. "
                    "증상이 심하거나 지속되면 추적 기간을 기다리지 말고 의료진과 상담하세요.")
    reasons = []
    if screen.flags:
        reasons.append("확인한 위험신호 · " + ", ".join(FLAGS[k] for k in screen.flags))
    elif safety_text(screen):
        reasons.append(safety(screen))
    if best:
        reasons.append(f"Model {best} 선택 · 검증 {e['folds']}회, 최저 RMSE {e['models'][best]['rmse']:.6f}점. "
                       "동점은 MAE, 다음은 단순한 모형 순입니다.")
    if pattern == INTERACTION:
        reasons.append(f"C에서 상호작용을 추가한 뒤 B보다 절대오차가 작은 날이 {e['interaction_wins']}일이며 "
                       f"RMSE가 {e['c_gain']:.1f}% 감소했습니다.")
    if pattern in (STRESS, MIXED):
        reasons.append(f"스트레스와 팽만의 양의 관련성이 반복되고 B에서 A보다 RMSE가 {e['b_gain']:.1f}% 줄었습니다.")
    if pattern in (FOOD, MIXED):
        reasons.append("식이와 방귀, 방귀와 팽만이 두 기간 모두 같은 방향으로 움직였고 FODMAP IRR이 1보다 높습니다.")
    if pattern == UNCLEAR:
        reasons.append("현재 자료만으로 우세한 요인을 구분하기 어렵습니다.")
    reasons.append(f"개인평균 대비 FODMAP {status['food_delta']:+.1f}점, 스트레스 {status['stress_delta']:+.1f}점" +
                   (f", {'예상' if observed is None else '실제'} 방귀 {pct:+.1f}%" if finite(pct) else "") +
                   (" · 과식 조건" if over else ""))
    if score is not None:
        reasons.append(f"예상 팽만은 개인평균 대비 {score-means['bloating']:+.1f}점입니다.")
        if screen.bloating is not None:
            reasons.append(f"현재 입력한 팽만은 {screen.bloating:.1f}점입니다. 예상값과 차이가 있어도 현재 느끼는 증상을 우선하세요.")
    if not safety_text(screen) and pattern == MIXED:
        reasons.append("두 경로가 함께 관찰돼 오늘의 평균 대비 차이와 과식 여부로 기록 순서를 정했습니다.")
    if not safety_text(screen) and screen.habits and secondary and screen.habits[0] in secondary:
        reasons.append(f"생활습관 문진에서 ‘{screen.habits[0]}’을 선택했습니다.")
    symptoms = any((v or 0) > 0 for v in (screen.pain, screen.bloating))
    return dict(current_status=status, safety_level=safety(screen), dominant_pattern=pattern,
                primary_recommendation=primary, secondary_recommendation=secondary,
                reasoning=reasons, supporting_statistics=e,
                medical_consultation_options=consultation_options(screen, bowel["label"], pattern, symptoms or linked),
                uncertainty_warning=warnings, followup_plan=followup)
