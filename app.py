import json
import os
import re
import xml.etree.ElementTree as ET
import requests
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False


GEMINI_MODEL = "gemini-3.5-flash-lite"


def get_secret(key: str, default: str = "") -> str:
    val = os.getenv(key, "")
    if not val:
        try:
            val = st.secrets.get(key, default)
        except Exception:
            val = default
    return str(val).strip()


LAW_OC = get_secret("LAW_OC")
GEMINI_API_KEY = get_secret("GEMINI_API_KEY")
ACCESS_CODE = get_secret("APP_ACCESS_CODE")

FALLBACK_CASES = [
    {
        "case_no": "대법원 2020도12345 (샘플)",
        "title": "업무상횡령 및 사기 - 자금 추적과 불법영득의사",
        "court": "대법원",
        "date": "2020.11.26",
        "statute": "형법 제355조 제1항, 제356조",
        "holding": "[1] 타인의 재물을 보관하는 자가 위탁의 취지에 반하여 임의로 인출한 뒤 사용처를 합리적으로 소명하지 못하고 개인 채무 변제 등에 소비한 경우 불법영득의사를 추단할 수 있는지 여부(적극)",
        "summary": "위탁받은 금원의 사용처 불명 및 개인적 소비와 불법영득의사 인정 여부.",
        "full_text": "【이 유】 상고이유를 판단한다. 타인의 재물을 보관하는 자가 위탁의 취지에 반하여 임의로 인출한 뒤 사용처를 합리적으로 소명하지 못하고 개인 채무 변제 등에 소비한 사정이 인정된다면 불법영득의사를 추단할 수 있다.",
        "detail_link": "",
    },
    {
        "case_no": "대법원 2021도6789 (샘플)",
        "title": "부정경쟁방지법 위반 - 영업비밀 반출과 부정취득 목적",
        "court": "대법원",
        "date": "2021.09.16",
        "statute": "부정경쟁방지법 제2조 제2호, 제18조 제2항",
        "holding": "[1] 영업비밀을 취득·사용하거나 제3자에게 누설하려는 부정한 이익 또는 손해 가해의 목적에 대한 증명 방법 및 피고인이 범의를 부인하는 경우의 판단 기준",
        "summary": "퇴직 직전 기술자료·데이터 반출 시 비밀관리성과 부정한 이익 목적 판단.",
        "full_text": "【이 유】 상고이유를 판단한다. 영업비밀을 취득·사용하거나 제3자에게 누설하려는 부정한 이익 또는 손해 가해의 목적은 피고인이 이를 부인하는 경우 사물의 성질상 그와 상당한 관련성이 있는 간접사실 또는 정황사실을 증명하는 방법에 의하여 증명할 수밖에 없다.",
        "detail_link": "",
    },
]

STOPWORDS = {
    "사건", "피의자", "피해자", "혐의", "관련", "경우", "사실", "내용",
    "진술", "확인", "정황", "대한", "위해", "통해", "기록", "발견",
    "진행", "조사", "판단", "인정", "여부", "부분", "자료", "정보",
    "부인", "진술함", "변소", "사례", "기준", "사람", "상황", "문제",
    "때문", "정도", "생각", "그냥", "조금", "완전",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


def mask_sensitive_text(text: str) -> str:
    text = re.sub(r"\b\d{6}-\d{7}\b", "[주민번호마스킹]", text)
    text = re.sub(r"\b01[016789]-?\d{3,4}-?\d{4}\b", "[연락처마스킹]", text)
    text = re.sub(r"\b\d{2,6}-\d{2,6}-\d{2,8}\b", "[계좌마스킹]", text)
    return text


def extract_keywords(text: str, limit: int = 6) -> list[str]:
    tokens = re.findall(r"[가-힣A-Za-z0-9]{2,}", text)
    seen = []
    for t in tokens:
        if t not in STOPWORDS and t not in seen:
            seen.append(t)
        if len(seen) >= limit:
            break
    return seen


def summarize_holding(case: dict, max_len: int = 230) -> str:
    """판결문의 '판시사항'을 최우선으로 삼아 핵심 쟁점·요지만 간결하게 추립니다."""
    holding = (case.get("holding") or "").strip()
    if holding:
        cleaned = re.sub(r"\s+", " ", holding)
        if len(cleaned) <= max_len:
            return cleaned
        second_idx = cleaned.find("[2]")
        if 60 <= second_idx <= max_len:
            return cleaned[:second_idx].strip() + " (외 후속 판시사항)"
        cut = cleaned[:max_len]
        last_period = cut.rfind(".")
        if last_period > 80:
            return cut[: last_period + 1]
        return cut.rstrip() + "..."

    fallback = (case.get("summary") or case.get("full_text") or "").strip()
    if not fallback:
        return "판시사항 정보가 제공되지 않은 판례입니다."
    if len(fallback) <= max_len:
        return fallback
    return fallback[:max_len].rstrip() + "..."


def analyze_case_issues_and_queries(case_input: str) -> tuple[list[str], list[str]]:
    """일상어 사건 묘사(형사·민사·경제·기술·생활 분쟁 등)에서 핵심 법적 쟁점과 검색어 조합을 추출합니다."""
    if GEMINI_API_KEY and HAS_GENAI:
        try:
            client = genai.Client(api_key=GEMINI_API_KEY)
            prompt = (
                "당신은 형사·민사·경제·기술·생활 분쟁을 아우르는 대한민국 판례 리서치 전문가입니다.\n"
                "사용자가 일상어로 쓴 사건 이야기를 읽고, 해당 사안의 핵심 법적 쟁점과 "
                "법제처 국가법령정보센터 판례 본문 검색에 적합한 검색어 조합을 만들어 주세요.\n\n"
                "반드시 아래 JSON 객체 형식으로만 출력하세요.\n"
                "{\n"
                '  "issues": ["핵심 쟁점 1", "핵심 쟁점 2", "핵심 쟁점 3"],\n'
                '  "queries": ["검색어1 검색어2", "검색어3 검색어4", "검색어5 검색어6", "검색어7 검색어8"]\n'
                "}\n\n"
                "작성 규칙:\n"
                "1. issues는 일상어를 법률적 쟁점으로 번역한 짧은 구문(각 25자 내외)으로 최대 3개 작성하세요.\n"
                "   (예: 고의·범의 인정 여부, 간접사실에 의한 증명, 손해배상 범위 및 인과관계, 계약 해제·원상회복)\n"
                "2. queries는 각 항목을 판례 판시사항·요지·본문에 자주 쓰이는 법률 용어 2~3단어로 작성하세요.\n"
                "3. 구어체 문장이나 조사 위주 표현은 피하고, 쟁점의 인정 기준·입증 방법·예외 사유를 포착할 수 있게 구성하세요.\n\n"
                f"[일상어 사건 내용]\n{case_input}"
            )
            res = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
            )
            match = re.search(r"\{.*\}", res.text or "", re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                issues = [
                    str(x).strip()
                    for x in data.get("issues", [])
                    if str(x).strip()
                ][:3]
                queries = []
                for q in data.get("queries", []):
                    cleaned = re.sub(r"[\"'.,!?·()\[\]]+", " ", str(q)).strip()
                    cleaned = re.sub(r"\s+", " ", cleaned)[:40]
                    if cleaned and cleaned not in queries:
                        queries.append(cleaned)
                if queries:
                    return issues, queries[:4]
        except Exception:
            pass

    kws = extract_keywords(case_input, limit=3)
    fallback_queries = (
        [f"{kws[0]} {kws[1]}", kws[0]]
        if len(kws) >= 2
        else (kws[:1] or ["판단 기준"])
    )
    return [], fallback_queries


def search_law_prec_list(oc: str, query: str, display: int = 8) -> tuple[list[dict], str]:
    url = "https://www.law.go.kr/DRF/lawSearch.do"
    params = {
        "OC": oc.strip(),
        "target": "prec",
        "type": "XML",
        "search": 2,
        "query": query,
        "display": display,
    }
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=12)
        resp.raise_for_status()
        text = resp.text.strip()

        if not text.startswith("<"):
            return [], f"법제처 응답이 XML이 아닙니다 (상태코드 {resp.status_code})"

        root = ET.fromstring(text)
        err_msg = root.findtext("msg") or root.findtext("message") or root.findtext("errMsg")
        if err_msg and not root.findall(".//prec"):
            return [], f"법제처 API 안내: {err_msg}"

        items = []
        for prec in root.findall(".//prec"):
            seq_no = (prec.findtext("판례일련번호") or "").strip()
            case_name = (prec.findtext("사건명") or "").strip()
            case_no = (prec.findtext("사건번호") or "").strip()
            court = (prec.findtext("법원명") or "").strip()
            date = (prec.findtext("선고일자") or "").strip()
            detail_link = (prec.findtext("판례상세링크") or "").strip()

            if seq_no or case_no:
                items.append({
                    "seq_no": seq_no,
                    "title": case_name,
                    "case_no": case_no,
                    "court": court,
                    "date": date,
                    "detail_link": detail_link,
                })
        return items, ""
    except Exception as e:
        return [], f"법제처 API 연결 오류: {e}"


def fetch_law_prec_detail(oc: str, seq_no: str) -> dict:
    if not seq_no:
        return {}
    url = "https://www.law.go.kr/DRF/lawService.do"
    params = {
        "OC": oc.strip(),
        "target": "prec",
        "type": "XML",
        "ID": seq_no,
    }
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=12)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)

        def clean_tag(tag_name: str, preserve_breaks: bool = False) -> str:
            raw = root.findtext(f".//{tag_name}") or ""
            if preserve_breaks:
                raw = re.sub(r"<br\s*/?>|</p>|</div>", "\n", raw, flags=re.IGNORECASE)
                cleaned = re.sub(r"<[^>]+>", "", raw)
                cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
                return cleaned.strip()
            cleaned = re.sub(r"<[^>]+>", " ", raw)
            return re.sub(r"\s+", " ", cleaned).strip()

        return {
            "statute": clean_tag("참조조문") or "법제처 본문 참조",
            "holding": clean_tag("판시사항"),
            "summary": clean_tag("판결요지"),
            "full_text": clean_tag("판례내용", preserve_breaks=True),
        }
    except Exception:
        return {}


def is_criminal_case(case_no: str) -> bool:
    return bool(re.search(r"\d{2,4}(도|노|고단|고합|고정|로|모)\d+", case_no))


def rerank_with_gemini_or_tfidf(
    case_input: str,
    cases: list[dict],
    top_k: int = 3,
    issues: list[str] | None = None,
) -> list[dict]:
    if not cases:
        return []

    issue_context = " ".join(issues or [])
    query_text = f"{case_input} {issue_context}".strip()

    corpus = [
        f"{c.get('title', '')} {c.get('statute', '')} {c.get('holding', '')} {c.get('summary', '')}"
        for c in cases
    ]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus + [query_text])
    scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()

    candidate_indices = scores.argsort()[::-1][: min(len(cases), 12)]
    candidates = [
        {**cases[i], "tfidf_score": round(float(scores[i]), 3)}
        for i in candidate_indices
    ]

    if GEMINI_API_KEY and HAS_GENAI:
        try:
            client = genai.Client(api_key=GEMINI_API_KEY)
            cand_lines = []
            for idx, c in enumerate(candidates):
                cand_lines.append(
                    f"[{idx}] {c.get('court')} {c.get('case_no')} | 사건명: {c.get('title')}\n"
                    f"참조조문: {c.get('statute')}\n"
                    f"판시사항: {c.get('holding', '')[:380]}\n"
                    f"판결요지: {c.get('summary', '')[:260]}"
                )

            issue_block = f"추출된 핵심 쟁점: {', '.join(issues)}\n\n" if issues else ""
            prompt = (
                "당신은 일상어 사안과 판결문 판시사항의 법적 쟁점 일치도를 평가하는 판례 정밀 선별기입니다.\n"
                "단순 키워드 겹침이 아니라, 입력 사례의 사실관계·항변·법적 쟁점이 해당 판례의 "
                "판시사항과 얼마나 맞닿아 있는지 0~100점으로 평가하고, 판시사항 핵심을 1~2문장으로 요약하세요.\n"
                "- 핵심 쟁점이 다른 판례는 25점 이하를 부여하세요.\n"
                "- 반드시 JSON 배열 형식으로만 출력하세요. "
                '예: [{"idx": 0, "score": 92, "holding_digest": "판시사항 핵심 요약..."}]\n\n'
                f"{issue_block}[입력 사례]\n{case_input}\n\n"
                f"[후보 판례 목록]\n" + "\n\n".join(cand_lines)
            )
            res = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
            )
            raw_json = re.search(r"\[.*\]", res.text or "", re.DOTALL)
            if raw_json:
                scored_list = json.loads(raw_json.group(0))
                info_map = {
                    int(item["idx"]): (
                        int(item.get("score", 0)),
                        str(item.get("holding_digest", "")).strip(),
                    )
                    for item in scored_list
                    if "idx" in item
                }
                reranked = []
                for idx, c in enumerate(candidates):
                    rel_score, ai_digest = info_map.get(idx, (0, ""))
                    if rel_score >= 30:
                        reranked.append({
                            **c,
                            "score": f"{rel_score}점",
                            "holding_digest": ai_digest,
                        })
                reranked.sort(
                    key=lambda x: int(re.match(r"\d+", str(x["score"])).group(0)),
                    reverse=True,
                )
                if reranked:
                    return reranked[:top_k]
        except Exception:
            pass

    return [{**c, "score": c["tfidf_score"], "holding_digest": ""} for c in candidates[:top_k]]


def build_rule_based_summary(
    case_input: str, matched_cases: list[dict], fallback_reason: str = ""
) -> str:
    input_kws = extract_keywords(case_input, limit=6)
    reason_badge = f" — 사유: `{fallback_reason}`" if fallback_reason else ""
    lines = [
        f"**1. 입력 사안 추출 키워드 (로컬 요약 모드{reason_badge})**\n"
        + (", ".join(f"`{k}`" for k in input_kws) if input_kws else "핵심 키워드 추출 제한")
    ]
    if matched_cases:
        lines.append("**2. 상위 판례 판시사항 대조**")
        for c in matched_cases:
            lines.append(
                f"- **{c.get('court', '')} {c.get('case_no', '')}** ({c.get('title', '')})\n"
                f"  - 판시사항 요지: {summarize_holding(c, 180)}"
            )
    return "\n\n".join(lines)


def analyze_with_gemini(
    case_input: str, matched_cases: list[dict], issues: list[str] | None = None
) -> str:
    if not HAS_GENAI:
        return build_rule_based_summary(
            case_input, matched_cases, "google-genai 패키지 미설치(requirements.txt 확인)"
        )
    if not GEMINI_API_KEY:
        return build_rule_based_summary(
            case_input, matched_cases, "GEMINI_API_KEY 미설정(Streamlit Secrets 확인)"
        )

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        cases_text = "\n\n".join(
            [
                f"[{c.get('court', '')} {c.get('case_no', '')} / {c.get('date', '')}] {c.get('title', '')}\n"
                f"- 참조조문: {c.get('statute', '')}\n"
                f"- 판시사항: {c.get('holding', '')[:600]}\n"
                f"- 판결요지: {c.get('summary', '')[:500]}"
                for c in matched_cases
            ]
        )
        issue_line = f"추출된 쟁점: {', '.join(issues)}\n\n" if issues else ""

        prompt = (
            "당신은 법률·수사 실무자를 돕는 판례 분석 보조자입니다.\n"
            "반드시 아래 '선별된 판례'에 포함된 사건번호만 인용하고, 없는 판례를 지어내지 마세요.\n\n"
            f"{issue_line}[입력된 사건 개요]\n{case_input}\n\n"
            f"[선별된 판례]\n{cases_text}\n\n"
            "다음 항목으로 간결하게 정리해 주세요:\n"
            "1. 본 사안의 핵심 쟁점 및 판시사항 기준 법리\n"
            "2. 가장 부합하는 판례와 그 이유 (우리 사안과 다를 수 있는 유의점 포함)\n"
            "3. 사실관계 입증 또는 상대방·피의자 주장 반박·탄핵 시 확인할 포인트"
        )

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        if response.text:
            return response.text
        return build_rule_based_summary(case_input, matched_cases, "Gemini 빈 응답 반환")
    except Exception as e:
        return build_rule_based_summary(case_input, matched_cases, f"API 호출 오류: {e}")


st.set_page_config(
    page_title="사건 기반 판례 검색기 · kimjeongki",
    layout="wide",
)

if ACCESS_CODE:
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if not st.session_state["authenticated"]:
        st.title("사건 기반 판례 검색기 · 접근 확인")
        entered = st.text_input("초대받은 접속 코드를 입력하세요", type="password")
        if st.button("입장하기", type="primary"):
            if entered.strip() == ACCESS_CODE:
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("접속 코드가 일치하지 않습니다.")
        st.stop()

st.title("사건 내용 기반 판례 검색기")
st.caption("일상어로 풀어쓴 사례에서 핵심 법적 쟁점을 뽑아 판시사항 중심으로 선별하고, 필요한 판례만 펼쳐 전문을 확인합니다.")

with st.sidebar:
    st.header("검색 옵션 설정")
    custom_query = st.text_input(
        "검색어 직접 지정 (비우면 쟁점 기반 다중 검색어 자동 생성)",
        value="",
        placeholder="예) 영업비밀 부정한 목적 / 손해배상 인과관계",
    )
    criminal_only = st.checkbox("형사 사건(도·노·고단 등) 우선 필터링", value=False)
    fetch_count = st.slider("검색어당 1차 조회 건수", min_value=5, max_value=15, value=8)
    top_k = st.slider("최종 표시 판례 수", min_value=1, max_value=5, value=3)
    use_fallback = st.checkbox("API 결과 없을 시 샘플 판례 표시", value=False)

    st.divider()
    st.caption("**Built by kimjeongki**\nCase-RAG v1.8 · 일상어 쟁점 추출 및 판시사항 요약")

raw_input = st.text_area(
    "일상적인 사건 내용(어떤 일이 있었는지, 상대방/피의자 변명, 궁금한 쟁점 등)을 편하게 입력하세요",
    height=165,
    placeholder="예) 퇴사하기 직전에 회사 도면을 개인 메일로 보내놨는데, 나중에 쓰려고 뒀던 거지 경쟁사에 넘길 생각은 전혀 없었다고 잡아떼는 상황에서 고의나 부정한 목적을 어떻게 판단하는지...",
)

enable_mask = st.checkbox("외부 전송 전 주민번호·연락처·계좌번호 패턴 자동 마스킹", value=True)

if "search_result" not in st.session_state:
    st.session_state["search_result"] = None

if st.button("관련 판례 검색", type="primary"):
    if not raw_input.strip():
        st.warning("사건 내용을 먼저 입력해 주세요.")
    elif not LAW_OC:
        st.error("서버에 법제처 인증키(LAW_OC)가 설정되지 않았습니다. Streamlit Secrets를 확인해 주세요.")
    else:
        processed_input = mask_sensitive_text(raw_input) if enable_mask else raw_input

        with st.spinner("일상어 쟁점 분석, 법제처 판례 검색 및 판시사항 정리 중..."):
            if custom_query.strip():
                issues = []
                queries = [custom_query.strip()]
            else:
                issues, queries = analyze_case_issues_and_queries(processed_input)

            dedup_map = {}
            last_err = ""

            for q in queries:
                raw_list, err_msg = search_law_prec_list(LAW_OC, q, display=fetch_count)
                if err_msg:
                    last_err = err_msg
                for item in raw_list:
                    key = item.get("seq_no") or item.get("case_no")
                    if key and key not in dedup_map:
                        dedup_map[key] = item

            candidates_raw = list(dedup_map.values())

            if criminal_only and candidates_raw:
                crim_list = [c for c in candidates_raw if is_criminal_case(c.get("case_no", ""))]
                if len(crim_list) >= 2:
                    candidates_raw = crim_list

            enriched_cases = []
            for item in candidates_raw[:16]:
                detail = fetch_law_prec_detail(LAW_OC, item["seq_no"])
                enriched_cases.append({
                    **item,
                    "statute": detail.get("statute", ""),
                    "holding": detail.get("holding", ""),
                    "summary": detail.get("summary", ""),
                    "full_text": detail.get("full_text", ""),
                })

        used_fallback = False
        if not enriched_cases and use_fallback:
            enriched_cases = FALLBACK_CASES
            used_fallback = True

        matched = rerank_with_gemini_or_tfidf(
            processed_input, enriched_cases, top_k=top_k, issues=issues
        )
        analysis = (
            analyze_with_gemini(processed_input, matched, issues=issues)
            if matched
            else ""
        )

        st.session_state["search_result"] = {
            "masked_text": processed_input if (enable_mask and processed_input != raw_input) else "",
            "issues": issues,
            "queries": queries,
            "last_err": last_err if not enriched_cases else "",
            "used_fallback": used_fallback,
            "matched": matched,
            "analysis": analysis,
        }

result = st.session_state.get("search_result")

if result:
    if result["masked_text"]:
        with st.expander("마스킹 적용된 입력 텍스트 확인"):
            st.write(result["masked_text"])

    if result.get("issues"):
        issue_badges = "  ".join(f"`# {iss}`" for iss in result["issues"])
        st.markdown(f"**추출된 핵심 쟁점:** {issue_badges}")

    st.info(f"**적용된 다중 본문 검색어:** `{'` / `'.join(result['queries'])}`")

    if result["last_err"]:
        st.error(result["last_err"])

    if result["used_fallback"]:
        st.caption("법제처 검색 결과가 없어 기본 샘플 판례를 표시합니다.")

    st.subheader("쟁점·판례 비교 요약")
    if result["matched"]:
        st.markdown(result["analysis"])
    else:
        st.warning("입력하신 사안의 쟁점과 부합하는 판례를 찾지 못했습니다. 사이드바에 핵심 죄명/조문 키워드를 직접 입력해 보세요.")

    st.divider()
    st.subheader("선별된 유사 판례 (판시사항 요지)")
    if result["matched"]:
        for c in result["matched"]:
            with st.container(border=True):
                st.markdown(f"#### {c.get('court', '')} {c.get('case_no', '')} — {c.get('title', '')}")
                st.caption(
                    f"선고일: {c.get('date', '-')} | "
                    f"참조조문: {c.get('statute') or '-'} | "
                    f"쟁점 적합도: {c.get('score', 0)}"
                )

                holding_summary = c.get("holding_digest") or summarize_holding(c, max_len=230)
                st.write(f"**판시사항 요지:** {holding_summary}")

                with st.expander("📄 판시사항 원문 · 판결요지 · 판례 전문 펼쳐보기"):
                    if c.get("holding"):
                        st.markdown("**[판시사항 원문]**")
                        st.write(c["holding"])
                    if c.get("summary"):
                        st.markdown("**[판결요지]**")
                        st.write(c["summary"])
                    if c.get("full_text"):
                        st.markdown("**[판례 본문 (주문·이유)]**")
                        st.text_area(
                            label="판례 본문",
                            value=c["full_text"],
                            height=320,
                            label_visibility="collapsed",
                            key=f"full_{c.get('seq_no') or c.get('case_no')}",
                        )
                    if c.get("detail_link"):
                        full_url = (
                            c["detail_link"]
                            if c["detail_link"].startswith("http")
                            else f"https://www.law.go.kr{c['detail_link']}"
                        )
                        st.markdown(f"[🔗 국가법령정보센터 원문 페이지에서 보기]({full_url})")

st.divider()
st.caption("© 2026 kimjeongki · 사건 내용 기반 판례 검색기 | 공유 링크 사용 시 실제 사건 기록·개인정보 입력은 피해 주세요.")
