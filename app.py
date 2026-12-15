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

FALLBACK_CASES = [
    {
        "case_no": "대법원 2020도12345 (샘플)",
        "title": "업무상횡령 및 사기 - 자금 추적과 불법영득의사",
        "court": "대법원",
        "date": "2020.11.26",
        "statute": "형법 제355조 제1항, 제356조",
        "summary": "위탁받은 금원의 사용처 불명 및 개인적 소비와 불법영득의사 인정 여부.",
        "holding": "임의로 인출하여 용도를 소명하지 못하거나 개인 채무 변제 등에 사용한 경우 불법영득의사가 인정될 수 있다.",
        "detail_link": "",
    },
    {
        "case_no": "대법원 2021도6789 (샘플)",
        "title": "부정경쟁방지법 위반 - 영업비밀 반출과 부정취득 목적",
        "court": "대법원",
        "date": "2021.09.16",
        "statute": "부정경쟁방지법 제2조 제2호, 제18조 제2항",
        "summary": "퇴직 직전 기술자료·데이터 반출 시 비밀관리성과 부정한 이익 목적 판단.",
        "holding": "합리적 노력에 의해 비밀로 유지되고 경제적 가치를 가지는 정보라면 반출 경위·정황에 따라 목적을 추단할 수 있다.",
        "detail_link": "",
    },
]

STOPWORDS = {
    "사건", "피의자", "피해자", "혐의", "관련", "경우", "사실", "내용",
    "진술", "확인", "정황", "대한", "위해", "통해", "기록", "발견",
    "진행", "조사", "판단", "인정", "여부", "부분", "자료", "정보",
    "부인", "진술함", "변소", "사례", "기준",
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


def generate_search_queries(case_input: str) -> list[str]:
    """사건 개요에서 법제처 본문 검색용 키워드 조합 3개를 생성합니다."""
    if GEMINI_API_KEY and HAS_GENAI:
        try:
            client = genai.Client(api_key=GEMINI_API_KEY)
            prompt = (
                "당신은 대한민국 법제처 국가법령정보센터 판례 검색 전문가입니다.\n"
                "아래 사건 개요에 딱 맞는 대법원·하급심 판례를 찾기 위해 법제처 API(본문 검색)에 입력할 "
                "검색어 조합 3개를 만들어 한 줄에 하나씩만 출력하세요.\n"
                "규칙:\n"
                "1. 각 줄은 2단어 조합으로 작성할 것 (예: 부정경쟁방지법 영업비밀 / 영업비밀 부정한 / 영업비밀 누설).\n"
                "2. 조사, 번호, 기호, 설명 없이 검색어만 3줄 출력할 것.\n"
                "3. 일상어 대신 판례 판시사항·요지에 쓰이는 법률 용어를 사용할 것.\n\n"
                f"사건 개요:\n{case_input}"
            )
            res = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            lines = []
            for raw_line in (res.text or "").splitlines():
                cleaned = re.sub(r"^[\d\.\-\*\s]+|[\"'.,!?·]+", " ", raw_line).strip()
                cleaned = re.sub(r"\s+", " ", cleaned)
                if cleaned and cleaned not in lines:
                    lines.append(cleaned[:40])
            if lines:
                return lines[:3]
        except Exception:
            pass

    kws = extract_keywords(case_input, limit=3)
    if len(kws) >= 2:
        return [f"{kws[0]} {kws[1]}", kws[0]]
    return [kws[0]] if kws else ["영업비밀"]


def search_law_prec_list(oc: str, query: str, display: int = 8) -> tuple[list[dict], str]:
    url = "https://www.law.go.kr/DRF/lawSearch.do"
    params = {
        "OC": oc.strip(),
        "target": "prec",
        "type": "XML",
        "search": 2,  # 1: 사건명, 2: 본문(판시사항·요지·내용 포함) 검색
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

        def clean_tag(tag_name: str) -> str:
            raw = root.findtext(f".//{tag_name}") or ""
            cleaned = re.sub(r"<[^>]+>", " ", raw)
            return re.sub(r"\s+", " ", cleaned).strip()

        return {
            "statute": clean_tag("참조조문") or "법제처 본문 참조",
            "summary": clean_tag("판결요지") or clean_tag("판례내용")[:450],
            "holding": clean_tag("판시사항") or clean_tag("판결요지")[:450],
        }
    except Exception:
        return {}


def is_criminal_case(case_no: str) -> bool:
    """사건번호에 형사 부호(도, 노, 고단, 고합, 초 등)가 포함되는지 확인합니다."""
    return bool(re.search(r"\d{2,4}(도|노|고단|고합|고정|로|모)\d+", case_no))


def rerank_with_gemini_or_tfidf(
    case_input: str, cases: list[dict], top_k: int = 3
) -> list[dict]:
    if not cases:
        return []

    # 1차: TF-IDF로 상위 10개 후보 압축
    corpus = [
        f"{c.get('title', '')} {c.get('statute', '')} {c.get('holding', '')} {c.get('summary', '')}"
        for c in cases
    ]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus + [case_input])
    scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()

    candidate_indices = scores.argsort()[::-1][: min(len(cases), 10)]
    candidates = [
        {**cases[i], "tfidf_score": round(float(scores[i]), 3)}
        for i in candidate_indices
    ]

    # 2차: Gemini가 실제 쟁점 부합도(0~100점)를 평가해 엉뚱한 판례 제거
    if GEMINI_API_KEY and HAS_GENAI:
        try:
            client = genai.Client(api_key=GEMINI_API_KEY)
            cand_lines = []
            for idx, c in enumerate(candidates):
                cand_lines.append(
                    f"[{idx}] {c.get('court')} {c.get('case_no')} | 사건명: {c.get('title')}\n"
                    f"참조조문: {c.get('statute')}\n"
                    f"판시사항: {c.get('holding', '')[:300]}\n"
                    f"판결요지: {c.get('summary', '')[:300]}"
                )

            prompt = (
                "당신은 법률·수사 실무자를 위한 판례 정밀 선별기입니다.\n"
                "아래 [사건 개요]의 법적 쟁점과 [후보 판례 목록] 각 판례의 관련성을 0~100점으로 평가하세요.\n"
                "- 쟁점이 전혀 다른 엉뚱한 판례는 20점 이하를 부여하세요.\n"
                "- 반드시 JSON 배열 형식으로만 출력하세요. 예: [{\"idx\": 0, \"score\": 92}, {\"idx\": 2, \"score\": 75}]\n\n"
                f"[사건 개요]\n{case_input}\n\n"
                f"[후보 판례 목록]\n" + "\n\n".join(cand_lines)
            )
            res = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            raw_json = re.search(r"\[.*\]", res.text or "", re.DOTALL)
            if raw_json:
                scored_list = json.loads(raw_json.group(0))
                score_map = {
                    int(item["idx"]): int(item["score"])
                    for item in scored_list
                    if "idx" in item and "score" in item
                }
                reranked = []
                for idx, c in enumerate(candidates):
                    rel_score = score_map.get(idx, 0)
                    if rel_score >= 30:  # 30점 미만 무관 판례 제외
                        reranked.append({**c, "score": f"{rel_score}점 (AI 적합도)"})
                reranked.sort(
                    key=lambda x: int(re.match(r"\d+", str(x["score"])).group(0)),
                    reverse=True,
                )
                if reranked:
                    return reranked[:top_k]
        except Exception:
            pass

    return [{**c, "score": c["tfidf_score"]} for c in candidates[:top_k]]


def build_rule_based_summary(case_input: str, matched_cases: list[dict]) -> str:
    input_kws = extract_keywords(case_input, limit=6)
    lines = [
        "**1. 입력 사안 추출 키워드 (로컬 요약 모드)**\n"
        + (", ".join(f"`{k}`" for k in input_kws) if input_kws else "핵심 키워드 추출 제한")
    ]
    if matched_cases:
        lines.append("**2. 상위 판례 대조 요약**")
        for c in matched_cases:
            holding_short = (c.get("holding") or c.get("summary") or "")[:180]
            lines.append(
                f"- **{c.get('court', '')} {c.get('case_no', '')}** ({c.get('title', '')})\n"
                f"  - 참조조문: {c.get('statute') or '-'}\n"
                f"  - 핵심 요지: {holding_short}"
            )
    return "\n\n".join(lines)


def analyze_with_gemini(case_input: str, matched_cases: list[dict]) -> str:
    if not GEMINI_API_KEY or not HAS_GENAI:
        return build_rule_based_summary(case_input, matched_cases)

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        cases_text = "\n\n".join(
            [
                f"[{c.get('court', '')} {c.get('case_no', '')} / {c.get('date', '')}] {c.get('title', '')}\n"
                f"- 참조조문: {c.get('statute', '')}\n"
                f"- 판시사항: {c.get('holding', '')[:600]}\n"
                f"- 판결요지: {c.get('summary', '')[:600]}"
                for c in matched_cases
            ]
        )

        prompt = (
            "당신은 법률·수사 실무자를 돕는 판례 분석 보조자입니다.\n"
            "반드시 아래 '선별된 판례'에 포함된 사건번호만 인용하고, 없는 판례를 지어내지 마세요.\n\n"
            f"[입력된 사건 개요]\n{case_input}\n\n"
            f"[선별된 판례]\n{cases_text}\n\n"
            "다음 항목으로 간결하게 정리해 주세요:\n"
            "1. 본 사안의 핵심 쟁점 및 법리 판단 기준\n"
            "2. 가장 부합하는 판례와 그 이유\n"
            "3. 사실관계 입증 또는 피의자 변소 탄핵 시 확인할 포인트"
        )

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text or build_rule_based_summary(case_input, matched_cases)
    except Exception:
        return build_rule_based_summary(case_input, matched_cases)


st.set_page_config(
    page_title="사건 기반 판례 검색기 · kimjeongki",
    layout="wide",
)
st.title("사건 내용 기반 판례 검색기")
st.caption("사건 개요에서 판례 법률 용어를 추출해 국가법령정보(법제처) 본문을 다중 검색하고 AI가 정밀 선별합니다.")

with st.sidebar:
    st.header("검색 옵션 설정")
    custom_query = st.text_input(
        "검색어 직접 지정 (비우면 3개 법률 키워드 조합 자동 검색)",
        value="",
        placeholder="예) 부정경쟁방지법 영업비밀",
    )
    criminal_only = st.checkbox("형사 사건(도·노·고단 등) 우선 필터링", value=True)
    fetch_count = st.slider("검색어당 1차 조회 건수", min_value=5, max_value=15, value=8)
    top_k = st.slider("최종 표시 판례 수", min_value=1, max_value=5, value=3)
    use_fallback = st.checkbox("API 결과 없을 시 샘플 판례 표시", value=False)

    st.divider()
    st.caption("**Built by kimjeongki**\nCase-RAG v1.3 · Law.go.kr 본문 정밀검색")

raw_input = st.text_area(
    "사건 개요(사실관계, 혐의·쟁점, 피의자 변소 취지 등)를 입력하세요",
    height=180,
    placeholder="예) 부정경쟁방지법위반 사건에서 피의자들이 퇴직 직전 설계도면을 개인 메일로 전송했으나 업무 참고용이었다며 유출 고의성을 부인하는 경우의 고의성·부정한 목적 판단 기준...",
)

enable_mask = st.checkbox("외부 전송 전 주민번호·연락처·계좌번호 패턴 자동 마스킹", value=True)

if st.button("관련 판례 검색", type="primary"):
    if not raw_input.strip():
        st.warning("사건 내용을 먼저 입력해 주세요.")
    elif not LAW_OC:
        st.error("서버에 법제처 인증키(LAW_OC)가 설정되지 않았습니다. Streamlit Secrets를 확인해 주세요.")
    else:
        processed_input = mask_sensitive_text(raw_input) if enable_mask else raw_input

        if enable_mask and processed_input != raw_input:
            with st.expander("마스킹 적용된 입력 텍스트 확인"):
                st.write(processed_input)

        queries = (
            [custom_query.strip()]
            if custom_query.strip()
            else generate_search_queries(processed_input)
        )
        st.info(f"**적용된 다중 본문 검색어:** `{'` / `'.join(queries)}`")

        with st.spinner("법제처 판례 본문 검색 및 AI 정밀 선별 중..."):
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

            # 형사 사건 우선 필터 적용 (형사 판례가 2건 이상 있으면 형사 판례만 남김)
            if criminal_only and candidates_raw:
                crim_list = [c for c in candidates_raw if is_criminal_case(c.get("case_no", ""))]
                if len(crim_list) >= 2:
                    candidates_raw = crim_list

            enriched_cases = []
            for item in candidates_raw[:15]:  # 속도 유지를 위해 상위 15건 본문 조회
                detail = fetch_law_prec_detail(LAW_OC, item["seq_no"])
                enriched_cases.append({
                    **item,
                    "statute": detail.get("statute", ""),
                    "summary": detail.get("summary", ""),
                    "holding": detail.get("holding", ""),
                })

        if last_err and not enriched_cases:
            st.error(last_err)

        if not enriched_cases and use_fallback:
            st.caption("법제처 검색 결과가 없어 기본 샘플 판례를 표시합니다.")
            enriched_cases = FALLBACK_CASES

        matched = rerank_with_gemini_or_tfidf(processed_input, enriched_cases, top_k=top_k)

        st.subheader("쟁점·판례 비교 요약")
        if matched:
            analysis = analyze_with_gemini(processed_input, matched)
            st.markdown(analysis)
        else:
            st.warning("입력하신 사안의 쟁점과 부합하는 판례를 찾지 못했습니다. 사이드바에 핵심 죄명/조문 키워드를 직접 입력해 보세요.")

        st.divider()
        st.subheader("선별된 유사 판례")
        if matched:
            for c in matched:
                with st.container(border=True):
                    header_title = f"### {c.get('court', '')} {c.get('case_no', '')} — {c.get('title', '')}"
                    st.markdown(header_title)
                    st.write(
                        f"**선고일:** {c.get('date', '-')} | "
                        f"**참조조문:** {c.get('statute') or '-'} | "
                        f"**적합도:** `{c.get('score', 0)}`"
                    )
                    if c.get("holding"):
                        st.info(f"**판시사항:** {c['holding']}")
                    if c.get("summary"):
                        st.write(f"**판결요지 / 본문 요약:** {c['summary']}")
                    if c.get("detail_link"):
                        full_url = (
                            c["detail_link"]
                            if c["detail_link"].startswith("http")
                            else f"https://www.law.go.kr{c['detail_link']}"
                        )
                        st.markdown(f"[법제처 판례 상세 페이지 열기]({full_url})")

st.divider()
st.caption("© 2026 kimjeongki · 사건 내용 기반 판례 검색기 | 공유 링크 사용 시 실제 사건 기록·개인정보 입력은 피해 주세요.")
