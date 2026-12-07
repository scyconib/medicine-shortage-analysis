import re
import pandas as pd
EXCL_PAREN = re.compile(
    r"^(\d|pH|수출명|군납명|1회용|바이알|\d+\s*㎖|[\d,\s\-%.]+$)|^[\d,\s\-%.mMlLgG㎖㎎]+$"
)
UNIT = r"(밀리그램|밀리그람|마이크로그램|밀리리터|그램|㎎|㎖|mg|ml|mL|μg|μG|ug|mcg|IU|아이유|단위|%|g|L)"


def ingredient_from_name(name: str):
    n = str(name)
    groups = re.findall(r"\(([^()]*)\)", n) + re.findall(r"<([^<>]*)>", n)
    for g in groups:
        g = g.strip()
        if not g or EXCL_PAREN.search(g) or re.match(r"^(유전자재조합|단클론항체)", g):
            continue
        g = re.sub(r",\s*유전자재조합$", "", g).strip()
        if re.search(r"[가-힣A-Za-z]", g):
            return g, "제품명 괄호"
    return None, None


def brand_base(name: str):
    n = re.split(r"[(<\[]", str(name))[0].strip()
    n = re.sub(r"\d[\d.,/]*\s*" + UNIT + r"?(/\s*\d[\d.,]*\s*" + UNIT + r"?)?", "", n, flags=re.I)
    n = re.sub(r"(/?\s*" + UNIT + r")+$", "", n).strip()
    return n


def norm(s: str):
    s = re.sub(r"\s+", "", s)
    return s.lower()


def form_of(base: str, full: str):
    b = base
    f = str(full)
    if "점안" in b or "점안" in f:
        return "점안제", "점안·점비·흡입제"
    if "점비" in b or "비강" in b or "비강" in f:
        return "점비·비강제", "점안·점비·흡입제"
    if re.search(r"흡입|엘립타|헬러|할러|터부|네뷸|디스커스|인헤일러", b):
        return "흡입제", "점안·점비·흡입제"
    if re.search(r"세립", b):
        return "과립·산·분말", "경구고형제"
    if re.search(r"트로키|로젠즈|츄잉", b):
        return "구강용정제", "경구고형제"
    if re.search(r"프리필드|플렉스터치|플렉스펜|펜$|일회용\s*펜|데포|바이알", b + f):
        return "주사제", "주사제"
    if "건조시럽" in b:
        return "건조시럽", "경구액제"
    if "시럽" in b:
        return "시럽", "경구액제"
    if re.search(r"연고|크림|겔$|겔|로션|패취|패치|스프레이|도포|외용", b):
        return "외용제", "외용제"
    if re.search(r"캡슐|캅셀", b):
        return "캡슐", "경구고형제"
    if "주사" in b or b.endswith("주") or re.search(r"주$", b) or "펜주" in b:
        return "주사제", "주사제"
    if re.search(r"정$|정제$", b) or re.search(r"정(?=\d|\s|$)", b):
        return "정제", "경구고형제"
    if re.search(r"좌제|좌약", b):
        return "좌제", "기타"
    if re.search(r"액$", b):
        return "액", "경구액제"
    if re.search(r"과립|산$|분말|가루", b):
        return "과립·산·분말", "경구고형제"
    if re.search(r"백신|면역글로불린|튜베르쿨린|PPD", f):
        return "주사제(추정)", "주사제"
    return "미분류", "기타"



def join_u(s, n=6):
    u = list(dict.fromkeys([x for x in s if isinstance(x, str) and x]))
    t = " / ".join(u[:n])
    return t + (f" 외 {len(u)-n}건" if len(u) > n else "")


def make_events(d):
    g = d.groupby(["성분제형키", "ENTP_SEQ", "기준일"], dropna=False)
    ev = g.agg(
        성분=("성분(추출)", "first"),
        성분출처=("성분출처", "first"),
        제형=("제형", "first"),
        제형대분류=("제형대분류", "first"),
        업체명=("ENTP_NAME", "first"),
        합쳐진_행수=("ITEM_NAME", "size"),
        품목수=("ITEM_SEQ", "nunique"),
        제품명=("ITEM_NAME", join_u),
        최종공급구분=("LAST_SUPPLY_FLAG", lambda s: "/".join(sorted(set(x for x in s if isinstance(x, str)))) or "(공란)"),
        처리상태=("REPORT_PGS_CODE", lambda s: "/".join(sorted(set(s)))),
        기준일_대체=("기준일_대체여부", "max"),
    ).reset_index()
    ev = ev.rename(columns={"ENTP_SEQ": "업체코드"})
    return ev.sort_values(["성분제형키", "기준일", "업체코드"]).reset_index(drop=True)


def episodes(dates, gap=90):
    ds = sorted(set(dates))
    n, prev = 0, None
    for x in ds:
        if prev is None or (x - prev).days > gap:
            n += 1
        prev = x
    return n


def make_table(ev):
    rows = []
    for k, g in ev.groupby("성분제형키"):
        per_firm = g.groupby("업체코드")["기준일"].nunique()
        flags = g["최종공급구분"]
        rows.append(
            {
                "성분제형키": k,
                "성분": g["성분"].iloc[0],
                "제형": g["제형"].mode().iloc[0],
                "제형대분류": g["제형대분류"].iloc[0],
                "성분출처": g["성분출처"].iloc[0],
                "대표제품명": g["제품명"].iloc[0].split(" / ")[0][:60],
                "사건수": len(g),
                "보고업체수": g["업체코드"].nunique(),
                "품목수": int(g["품목수"].sum()),
                "첫보고일": g["기준일"].min(),
                "마지막보고일": g["기준일"].max(),
                "기간일수": (g["기준일"].max() - g["기준일"].min()).days,
                "에피소드수(90일)": episodes(g["기준일"]),
                "반복여부(사건≥2)": int(len(g) >= 2),
                "고반복(사건≥3)": int(len(g) >= 3),
                "반복여부(에피소드≥2)": int(episodes(g["기준일"]) >= 2),
                "동일업체재보고": int((per_firm >= 2).any()),
                "구분_수입사건수": int(flags.str.contains("수입").sum()),
                "구분_생산사건수": int(flags.str.contains("생산").sum()),
                "구분_공급사건수": int(flags.str.contains("공급").sum()),
                "구분_공란사건수": int((flags == "(공란)").sum()),
            }
        )
    t = pd.DataFrame(rows)
    return t.sort_values(["사건수", "보고업체수", "성분"], ascending=[False, False, True]).reset_index(drop=True)


