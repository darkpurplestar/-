"""Synthetic diaries only. Regression and recommendation assertions on actual expanding folds."""
from copy import deepcopy
from datetime import timedelta
from dataclasses import replace

import pytest

from src.clinical_screening import ALERT, FLAGS, MINOR, symptom_screen
from src.recommendation import CLOSE, FOOD, INTERACTION, MIXED, STRESS, UNCLEAR, SHORT
from src.followup import Plan, append_diary, compare
from src.personal import AUTO, OBSERVED, forecast

import numpy as np
import pandas as pd
from src.upload import dated_records
from src.followup import analyze
from src.recommendation import recommend
from src.clinical_screening import Screen,ADULT

def example(kind, n=35):
    rng = np.random.default_rng(108)
    food = rng.integers(2, 17, n)
    stress = rng.integers(1, 10, n)
    over = np.arange(n) % 2
    gas = np.rint(np.exp(1.65 + .075*food + .12*over) + rng.normal(0, .8, n)).astype(int)
    noise = rng.normal(0, .15, n)
    x, z = gas-11, stress-5
    y = 4.5 + noise
    if kind == "diet":
        y += .45*x + np.where(np.arange(n) < 14, .45*z, -.15*z)
    if kind == "stress":
        y += .8*z + .07*x
    if kind == "both":
        y += .49*z + .35*x
    if kind == "interaction":
        y += .17*z*x + .15*x
    if kind == "close":
        y += .3*x
    if kind in ("stress", "both"):
        y += np.where(np.arange(n) < 14, .07*x*z, -.02*x*z)
    df = pd.DataFrame(dict(date=pd.date_range("2025-01-01", periods=n), fodmap_total=food,
                           flatulence=gas, bloating=y.clip(0, 10), pain=np.abs(z), stress=stress,
                           overeating=over, bowel_movement=np.ones(n), bristol=4))
    return dated_records(df)


READY = Screen(age=ADULT, reviewed=True)


@pytest.fixture(scope="module")
def records():
    return {kind: analyze(example(kind)) for kind in ("diet", "stress", "both", "interaction", "close")}


@pytest.mark.parametrize("kind, best, expected", [
    ("diet", "A", FOOD), ("stress", "B", STRESS), ("interaction", "C", INTERACTION),
    ("both", "B", MIXED), ("close", "A", UNCLEAR)])
def test_patterns_and_justification(records, kind, best, expected):
    record = records[kind]
    r = recommend(record, READY, 12, 7, 1)
    assert set(r) == {"current_status", "safety_level", "dominant_pattern", "primary_recommendation",
                      "secondary_recommendation", "reasoning", "supporting_statistics",
                      "medical_consultation_options", "uncertainty_warning", "followup_plan"}
    assert r["dominant_pattern"] == expected
    assert r == recommend(record, READY, 12, 7, 1)
    e = r["supporting_statistics"]
    assert e["best"] == best and e["days"] == 35 and e["folds"] == 21
    assert e["models"][best]["rmse"] == min(v["rmse"] for v in e["models"].values())
    assert r["current_status"]["predicted_bloating"] == forecast(record.profile, 12, 7, 1)["predictions"][best]["score"]
    assert any("RMSE" in s for s in r["reasoning"])
    if kind == "close":
        assert CLOSE in r["uncertainty_warning"] and "더 기록" in r["primary_recommendation"]
    elif kind == "interaction":
        assert e["interaction_wins"] > e["folds"]/2 and e["c_gain"] > 10
    elif kind == "stress":
        assert e["b_gain"] > 10 and any("CBT" in x for x in r["medical_consultation_options"])


@pytest.mark.parametrize("flag", list(FLAGS))
def test_every_flag_overrides_recommendations(records, flag):
    r = recommend(records["stress"], replace(READY, flags=(flag,)), 10, 9, 1)
    assert r["safety_level"] == "의료기관 평가 우선" and ALERT in r["primary_recommendation"]
    assert FLAGS[flag] in r["reasoning"][0]
    assert r["secondary_recommendation"] is None
    assert not any("페퍼민트" in s or "CBT" in s for s in r["medical_consultation_options"])
    assert r["supporting_statistics"]["best"] == "B" and r["dominant_pattern"] == STRESS
    assert "진료" in r["followup_plan"]


@pytest.mark.parametrize("n", [1, 3, 10, 14, 15, 20])
def test_small_sample(n):
    r = recommend(analyze(example("diet", n)), READY, 10, 4, 0)
    assert r["dominant_pattern"] == UNCLEAR and SHORT in r["uncertainty_warning"]
    assert r["supporting_statistics"]["folds"] == max(0, n-14)
    assert (r["current_status"]["predicted_bloating"] is None) == (n <= 14)


@pytest.mark.parametrize("codes, bowel, topic", [([1, 2], "변비 우세", "수용성"),
                                                   ([6, 7], "설사 우세", "설사"),
                                                   ([2, 6], "혼합형", "단단한 변")])
def test_bowel_options(records, codes, bowel, topic):
    original = records["diet"]
    df = original.frame.copy()
    df.loc[:9, "bristol"] = codes * 5
    df.loc[10:, "bowel_movement"] = 0
    r = recommend(replace(original, frame=df), READY, 10, 5, 0)
    assert r["current_status"]["bowel"]["label"] == bowel
    assert r["current_status"]["bowel"]["days"] == 10
    assert topic in r["medical_consultation_options"][0]


def test_high_food_low_stress(records):
    r = recommend(records["diet"], READY, 16, 1, 1)
    assert "과식" in r["primary_recommendation"] and "식품" in r["primary_recommendation"]
    assert r["current_status"]["food_delta"] > 1 and r["current_status"]["stress_delta"] < 0
    assert r["current_status"]["gas_pct"] > 20


def test_high_stress_typical_food_and_gas(records):
    record = records["stress"]
    r = recommend(record, READY, record.frame.fodmap.mean(), 9, 0)
    assert abs(r["current_status"]["gas_pct"]) < 20
    assert "수면" in r["primary_recommendation"] and "식이 제한" in r["primary_recommendation"]
    assert "실제 팽만" in r["followup_plan"]


def test_mixed_priority(records):
    r = recommend(records["both"], READY, 16, 8, 0)
    assert r["dominant_pattern"] == MIXED
    assert "식사" in r["primary_recommendation"] and "수면" in r["secondary_recommendation"]
    other = recommend(records["both"], READY, 10, 9, 0)
    assert "수면" in other["primary_recommendation"] and "식사" in other["secondary_recommendation"]


def test_observed_mode_and_zero_gas(records):
    r = recommend(records["stress"], READY, 8, 4, 0, observed=0)
    assert r["supporting_statistics"]["method"] == OBSERVED
    assert r["current_status"]["gas_pct"] == -100
    assert r["current_status"]["gas"] == 0


def test_winning_model_alone_is_insufficient(records):
    record = deepcopy(records["interaction"])
    record.report["fit"]["C"]["coefficients"]["centered_flatulence:centered_stress"]["beta"] = 0.
    result = recommend(record, READY, 12, 4, 0)
    assert result["supporting_statistics"]["best"] == "C"
    assert result["dominant_pattern"] == UNCLEAR


def test_pipeline_unavailable_and_habits():
    record = analyze(example("stress").assign(overeating=0))
    screen = replace(READY, habits=("수면 부족",))
    result = recommend(record, screen, 8, 9, 0)
    assert result["supporting_statistics"]["best"] is None
    assert result["dominant_pattern"] == UNCLEAR
    assert "수면 부족" in result["secondary_recommendation"]
    assert result["current_status"]["predicted_bloating"] is None
    measured = recommend(record, screen, 8, 9, 0, observed=10)
    assert measured["current_status"]["predicted_bloating"] is not None


def test_historical_window_keeps_later_days_out(records):
    frame = records["both"].frame
    start = frame.date.iloc[20].date()
    summary = compare(frame, Plan("관찰", start, 7))
    assert summary["baseline"] == 20 and summary["after"] == 7
    assert summary["rows"]["stress"]["after"] == pytest.approx(frame.stress.iloc[20:27].mean())
    assert summary["rows"]["stress"]["before"] == pytest.approx(frame.stress.iloc[13:20].mean())


def test_flags_missing_and_severity(records):
    r = recommend(records["diet"], Screen(), 12, 3, 0)
    assert "미확인" in r["safety_level"] and not r["secondary_recommendation"]
    for screen in [replace(READY, pain=9), replace(READY, impact="일상생활이 어려움")]:
        assert ALERT in recommend(records["stress"], screen, 8, 8, 0)["primary_recommendation"]
    teen = recommend(records["diet"], replace(READY, age=MINOR), 12, 4, 1)
    assert "소아청소년과" in teen["medical_consultation_options"][0]


def test_screen_does_not_treat_missing_answers_as_no():
    args = dict(intermittent=True, menses_only=False)
    assert symptom_screen(ADULT, 6, 3, [True, True, None], **args) == "문진 미완료"
    assert symptom_screen(ADULT, 6, 3, [True, True, False], **args) == "문진상 증상 요건에 부합"
    assert symptom_screen(ADULT, 6, 2.9, [True]*3, **args) == "부분 충족"
    assert symptom_screen(ADULT, 5, 3, [True]*3, **args) == "부분 충족"
    assert symptom_screen(ADULT, 0, 0, [False]*3, **args) == "현재 자료로는 충족하지 않음"
    assert symptom_screen(MINOR, 2, 4, [True]*3, **args) == "문진 미완료"
    assert symptom_screen(MINOR, 2, 4, [True, False, False], predominant=True, **args) == "문진상 증상 요건에 부합"
    assert symptom_screen(MINOR, 2, 4, [True]*3, predominant=False, **args) == "부분 충족"
    for intermittent, menses in [(False, False), (True, True)]:
        assert "별도 평가" in symptom_screen(ADULT, 8, 4, [True]*3, intermittent=intermittent, menses_only=menses)


def test_axis_interpretation(records):
    from src.recommendation import axis_explanation
    for kind, expected in [("diet", False), ("stress", True), ("close", False)]:
        r = recommend(records[kind], READY, 12, 7, 1)
        e = r["supporting_statistics"]
        assert e["axis"]["linked"] is expected
        assert axis_explanation(e)
    rec = deepcopy(records["interaction"])
    rec.report["spearman"]["스트레스 · 복통"]["rho"] = .6
    rec.report["spearman"]["스트레스 · 복부팽만"]["rho"] = None
    e = recommend(rec, READY, 10, 5, 0)["supporting_statistics"]
    assert e["axis"]["high"] == ["복통"] and e["axis"]["linked"]
    assert "방귀" in axis_explanation(e)
    rec.report["spearman"]["스트레스 · 복통"]["rho"] = None
    assert not recommend(rec, READY, 10, 5, 0)["supporting_statistics"]["axis"]["linked"]


def test_bowel_safeguards(records):
    rec = records["stress"]
    loose = replace(rec, frame=rec.frame.assign(bristol=7))
    for screen in (Screen(), replace(READY, age=MINOR), replace(READY, persistent=True),
                   replace(READY, flags=("bleeding",)), READY):
        result = recommend(loose, screen, 12, 7, 1)
        assert ("5-HT3" in str(result["medical_consultation_options"])) == (screen == READY)
    hard = replace(rec, frame=rec.frame.assign(bristol=1))
    assert "수용성" in recommend(hard, READY, 12, 7, 1)["primary_recommendation"]
    assert ALERT in recommend(hard, replace(READY, pain=9), 12, 7, 1)["primary_recommendation"]


def test_followup_and_refit(records):
    prior = records["stress"]
    d = prior.frame
    start = d.date.iloc[-1].date() + timedelta(days=1)
    new = d.tail(3).assign(date=pd.date_range(start, periods=3), bloating=2.)
    combined = append_diary(d, new)
    summary = compare(combined, Plan("수면 기록", start, 3))
    assert summary["complete"] and summary["before"] == 3
    delta = 2 - d.bloating.tail(3).mean()
    assert summary["rows"]["bloating"]["relative"] == pytest.approx(delta/d.bloating.std())
    assert summary["rows"]["bristol"]["relative"] is None
    updated = analyze(combined)
    result = recommend(updated, READY, 8, 7, 1)
    assert result["supporting_statistics"]["folds"] == 24
    assert updated.profile["means"]["bloating"] == pytest.approx(combined.bloating.mean())
    assert updated.profile["coefficients"] != prior.profile["coefficients"]
    assert len(prior.frame) == 35 and prior.key != updated.key
    for m in "ABC":
        np.testing.assert_allclose(updated.validations[AUTO][1][m].predicted[:21],
                                   prior.validations[AUTO][1][m].predicted)
    for bad in (new.iloc[1:], d.tail(1), new.assign(stress=11)):
        with pytest.raises(ValueError):
            append_diary(d, bad)
