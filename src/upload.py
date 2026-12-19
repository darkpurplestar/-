"""Date-based single-person files and the previous day-based CSV format."""

from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from .data import RANGES, check_days

COLUMNS = ("date", "fodmap_total", "flatulence", "bloating", "pain", "stress",
           "overeating", "bowel_movement", "bristol")
ALIASES = {
    "date": ("날짜", "일자"), "fodmap_total": ("fodmap", "FODMAP 총점", "FODMAP 총 노출점수"),
    "flatulence": ("방귀", "방귀 횟수"), "bloating": ("복부팽만", "복부팽만 점수"),
    "pain": ("복통",), "stress": ("스트레스",), "overeating": ("과식", "과식 여부"),
    "bowel_movement": ("bowel_movements", "배변 횟수"), "bristol": ("Bristol stool scale", "브리스톨"),
    "subject": ("대상자", "대상자 ID", "id"),
}
INTERNAL = {"fodmap_total": "fodmap", "bowel_movement": "bowel_movements"}


def read_upload(content, filename):
    """Read only the first worksheet. Never write uploaded data to the project."""
    stream = BytesIO(content)
    if filename.lower().endswith(".xlsx"):
        try:
            with ZipFile(stream) as workbook:
                if sum(entry.file_size for entry in workbook.infolist()) > 32 * 1024**2:
                    raise ValueError("Workbook too large")
            stream.seek(0)
            frame = pd.read_excel(stream, engine="openpyxl", dtype=object)
        except Exception as exc:
            # The parser may include worksheet contents in its exception message.
            raise ValueError("첫 시트를 읽을 수 없습니다. XLSX 형식과 압축 해제 크기(32 MiB 이하)를 확인하세요.") from exc
    elif filename.lower().endswith(".csv"):
        try:
            frame = pd.read_csv(stream, encoding="utf-8-sig", dtype=str, skip_blank_lines=False)
        except UnicodeDecodeError:
            stream.seek(0)
            frame = pd.read_csv(stream, encoding="cp949", dtype=str, skip_blank_lines=False)
    else:
        raise ValueError("CSV 또는 XLSX 파일을 선택하세요.")
    frame.columns = [str(k).strip() for k in frame.columns]
    if frame.empty or frame.columns.has_duplicates:
        raise ValueError("일별 기록과 중복되지 않는 열 이름을 확인하세요.")
    return frame


def default_mapping(frame):
    lookup = {name.casefold(): name for name in frame.columns}
    return {k: next((lookup[x.casefold()] for x in (k, *ALIASES[k])
                     if x.casefold() in lookup), None) for k in (*COLUMNS, "subject")}


def map_columns(frame, mapping):
    missing = [k for k in COLUMNS if not mapping.get(k)]
    if missing:
        raise ValueError("필수 열을 연결하세요 · " + ", ".join(missing))
    selected = {v: k for k, v in mapping.items() if v}
    if len(selected) != sum(bool(v) for v in mapping.values()):
        raise ValueError("하나의 열을 여러 변수에 중복 연결할 수 없습니다.")
    if not set(selected).issubset(frame.columns):
        raise ValueError("업로드한 파일의 열 이름을 확인하세요.")
    return frame[list(selected)].rename(columns=selected)


def split_subjects(frame):
    if "subject" not in frame:
        return {"개인 기록": frame}
    ids = frame.subject.astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any():
        empty = frame.index[ids.isna() | ids.eq("")]
        raise ValueError("subject 결측값 · 원본 행 " + ", ".join(str(i + 2) for i in empty))
    return {str(k): v for k, v in frame.assign(subject=ids).groupby("subject", sort=False)}


@dataclass
class RecordCheck:
    frame: pd.DataFrame
    counts: dict
    ordered: bool | None
    issues: list
    above_recommended: list


def inspect_records(frame):
    """Collect all problems before sorting, retaining original file row numbers."""
    missing = [k for k in COLUMNS if k not in frame]
    if missing:
        raise ValueError("필수 열 누락 · " + ", ".join(missing))
    if frame.empty:
        raise ValueError("기록이 비어 있습니다.")
    if "subject" in frame and frame.subject.nunique(dropna=False) != 1:
        raise ValueError("한 명의 기록만 선택하세요.")
    raw = frame.copy()
    source_rows = raw.index.to_numpy() + 2
    raw = raw.reset_index(drop=True)
    df = raw.copy()
    issues = []
    counts = dict(rows=len(raw), missing=0, duplicate=0, invalid_date=0, numeric=0, bounds=0, gaps=0)

    def issue(mask, column, category, reason):
        indices = np.flatnonzero(mask.fillna(False).to_numpy(dtype=bool))
        counts[category] += len(indices)
        for i in indices:
            value = "빈칸" if category == "missing" else str(raw.at[i, column])
            issues.append((int(source_rows[i]), column, value, reason))

    for key in COLUMNS:
        text = raw[key].astype("string").str.strip()
        blank = text.isna() | text.eq("")
        issue(blank, key, "missing", "결측값")
        if key == "date":
            dates = text.str.replace(r"[./]", "-", regex=True)
            valid = dates.str.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}(?: 00:00:00)?|\d{8}")
            parsed = pd.to_datetime(dates.where(valid), format="mixed", errors="coerce")
            issue(~blank & parsed.isna(), key, "invalid_date", "날짜 형식 오류 · YYYY-MM-DD")
            issue(parsed.notna() & parsed.duplicated(keep=False), key, "duplicate", "날짜 중복")
            df[key] = parsed
            continue
        values = pd.to_numeric(text, errors="coerce").astype(float)
        good = np.isfinite(values)
        issue(~blank & ~good, key, "numeric", "유한한 숫자가 필요합니다.")
        low, high = RANGES[INTERNAL.get(key, key)]
        invalid = values < low
        rule = f"{low} 이상"
        if high is not None:
            invalid |= values > high
            rule = f"{low}~{high}"
        if key in {"flatulence", "bristol", "overeating"}:
            invalid |= values.mod(1).ne(0)
            rule += " 정수"
        issue(good & invalid, key, "bounds", "허용 범위 · " + rule)
        df[key] = values

    ordered = None if df.date.isna().any() else df.date.is_monotonic_increasing
    above = source_rows[df.fodmap_total.gt(20).to_numpy()].tolist()
    if ordered is not None and counts["duplicate"] == 0:
        dates = df.date.sort_values()
        for index in dates.index[dates.diff().gt(pd.Timedelta(days=1))]:
            gap = int(dates.diff().loc[index].days - 1)
            counts["gaps"] += gap
            issues.append((int(source_rows[index]), "date", str(df.date[index].date()),
                           f"연속 날짜 누락 · 이 날짜 직전 {gap}일"))
    return RecordCheck(df, counts, ordered, sorted(issues), above)


def prepare_records(report, days=None):
    if report.issues:
        raise ValueError(" / ".join(f"{i}행 {key} · {why}" for i, key, _, why in report.issues))
    df = report.frame.sort_values("date").reset_index(drop=True)
    if days is not None and len(df) != days:
        raise ValueError(f"연속된 {days}일의 기록이 필요합니다. 현재 {len(df)}행입니다.")
    df["day"] = range(1, len(df) + 1)
    for src, dst in INTERNAL.items():
        df[dst] = df[src]
    return check_days(df, len(df))


def dated_records(frame, days=None):
    return prepare_records(inspect_records(frame), days)
