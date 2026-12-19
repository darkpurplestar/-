"""Validated diary snapshots. All updates create a new version in session memory."""

from dataclasses import dataclass
from datetime import date

import pandas as pd

from .models import fit_all
from .personal import AUTO, OBSERVED, make_profile, record_id
from .statistics import correlations, descriptive, person_center
from .upload import COLUMNS, dated_records
from .validation import evaluate


@dataclass
class Record:
    frame: pd.DataFrame
    report: dict
    validations: dict
    profile: dict | None
    key: str

    @property
    def label(self):
        name = str(self.frame.subject.iloc[0]) if "subject" in self.frame else "개인 기록"
        return f"{name} · {self.frame.date.iloc[0]:%Y-%m-%d} ~ {self.frame.date.iloc[-1]:%Y-%m-%d} · {len(self.frame)}일 · {self.key[:6]}"


def period_report(frame, centered):
    return dict(source="uploaded_personal_record", descriptive=descriptive(frame),
                spearman=correlations(frame), **fit_all(centered))


def snapshot(frame, report, validations):
    profile = make_profile(frame, report, validations)
    key = profile["id"] if profile else record_id(frame)
    return Record(frame, report, validations, profile, key)


def analyze(frame):
    """Same pipeline as the original upload view. Input is validated by dated_records."""
    report = period_report(frame, person_center(frame))
    validations = {}
    if len(frame) > 14:
        for mode in (OBSERVED, AUTO):
            validations[mode] = evaluate(frame, pipeline=mode == AUTO)
    return snapshot(frame, report, validations)


def append_diary(frame, rows):
    """Ignore any foreign identifier or precomputed columns in new observations."""
    extra = pd.DataFrame(rows)
    if extra.empty or not set(COLUMNS).issubset(extra):
        raise ValueError("날짜와 8개 항목을 모두 입력하세요.")
    extra = extra.loc[:, list(COLUMNS)].copy()
    cols = list(COLUMNS)
    if "subject" in frame:
        extra["subject"] = frame.subject.iloc[0]
        cols.append("subject")
    both = dated_records(pd.concat([frame[cols], extra], ignore_index=True))
    if both.date.iloc[len(frame)] <= frame.date.max():
        raise ValueError("마지막 관찰일 다음 날부터 이어서 기록하세요.")
    return both


@dataclass(frozen=True)
class Plan:
    action: str
    start: date
    days: int


def compare(frame, plan):
    if not plan.action.strip() or plan.days < 1:
        raise ValueError("조치와 추적 기간을 확인하세요.")
    start = pd.Timestamp(plan.start)
    before = frame.loc[frame.date < start]
    if before.empty or start > frame.date.max() + pd.Timedelta(days=1):
        raise ValueError("조치 전 기록이 필요합니다. 마지막 관찰일 다음 날까지 선택하세요.")
    after = frame.loc[(frame.date >= start) & (frame.date < start + pd.Timedelta(days=plan.days))]
    recent = before.tail(plan.days)
    rows = {}
    for key in COLUMNS[1:]:
        def series(part):
            if key == "bristol":
                part = part.loc[part.bowel_movement > 0]
            return part[key]
        base, pre, post = series(before), series(recent), series(after)
        delta = post.mean() - pre.mean()
        sd = base.std() if len(base) > 1 else None
        rows[key] = dict(before=pre.mean(), after=post.mean(), change=delta,
                         minimum=base.min(), maximum=base.max(), sd=sd,
                         relative=delta / sd if sd is not None and sd > 0 else None)
    return dict(before=len(recent), after=len(after), baseline=len(before), rows=rows,
                complete=len(after) == plan.days)
