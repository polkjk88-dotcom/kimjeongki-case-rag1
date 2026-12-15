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


DEFAULT_OC = os.getenv("LAW_OC", "rlatjgh260505")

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


def extract_search_query(case_input: str, gemini_key: str = "") -> str:
    api_key = (gemini_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if api_key and HAS_GENAI:
        try:
            client = genai.Client(api_key=api_key)
            prompt = (
                "다음 사건 개요에서 법제처 판례 검색에 가장 적합한 핵심 법률 키워드 1~2개만 "
                "공백으로 구분해 출력하세요. 설명이나 문장 부호는 붙이지 마세요.\n\n"
                f"사건 개요:\n{case_input}"
            )
            res = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            kw = (res.text or "").strip().replace("\n", " ")
            if kw:
                return kw[:60]
        except Exception:
            pass

    keywords = extract_keywords(case_input, limit=2)
    return " ".join(keywords) if keywords else "영업비밀"


def search_law_prec_list(oc: str, query: str, display: int = 8) -> tuple[list[dict], str]:
    url = "http://www.law.go.kr/DRF/lawSearch.do"
    params = {
        "OC": oc.strip(),
        "target": "prec",
        "type": "XML",
        "query": query,
        "display": display,
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)

        err_msg = root.findtext("msg") or root.findtext("message")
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
        return [], f"목록 조회 중 오류: {e}"


def fetch_law_prec_detail(oc: str, seq_no: str) -> dict:
    if not seq_no:
        return {}
    url = "http://www.law.go.kr/DRF/lawService.do"
    params = {
        "OC": oc.strip(),
        "target": "prec",
        "type": "XML",
        "ID": seq_no,
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)

        def clean_tag(tag_name: str) -> str:
            raw = root.findtext(f".//{tag_name}") or ""
            cleaned = re.sub(r"<[^>]+>", " ", raw)
            return re.sub(r"\s+", " ", cleaned).strip()

        return {
            "statute": clean_tag("참조조문") or "법제처 본문 참조",
            "summary": clean_tag("판결요지") or clean_tag("판례내용")[:400],
            "holding": clean_tag("판시사항") or clean_tag("판결요지")[:400],
            "full_text": clean_tag("판례내용"),
        }
    except Exception:
        return {}


def rank_cases_by_similarity(query_text: str, cases: list[dict], top_k: int = 3) -> list[dict]:
    if not cases:
        return []
    corpus = [
        f"{c.get('title', '')} {c.get('statute', '')} {c.get('holding', '')} {c.get('summary', '')}"
        for c in cases
    ]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus + [query_text])

    case_vectors = tfidf_matrix[:-1]
    query_vector = tfidf_matrix[-1]
    scores = cosine_similarity(query_vector, case_vectors).flatten()

    ranked_indices = scores.argsort()[::-1][:top_k]
    results = []
    for idx in ranked_indices:
        results.append({
            **cases[idx],
            "score": round(float(scores[idx]), 3),
        })
    return results


def build_rule_based_summary(case_input: str, matched_cases: list[dict]) -> str:
    input_kws = extract_keywords(case_input, limit=6)
    lines = []

    lines.append(
        "**1. 입력 사안 추출 키워드 (로컬 요약 모드)**\n"
        + (", ".join(f"`{k}`" for k in input_kws) if input_kws else "핵심 키워드 추출 제한")
    )

    if matched_cases:
        lines.append("**2. 상위 판례 대조 요약**")
        for c in matched_cases:
            case_blob = f"{c.get('title', '')} {c.get('statute', '')} {c.get('holding', '')} {c.get('summary', '')}"
            overlap = [k for k in input_kws if k in case_blob]
            overlap_str = ", ".join(overlap) if overlap else "직접 겹치는 단어 적음(유사도 순위 기준)"
            holding_short = (c.get("holding") or c.get("summary") or "")[:180]
            lines.append(
                f"- **{c.get('court', '')} {c.get('case_no', '')}** ({c.get('title', '')}) — "
                f"일치 키워드: *{overlap_str}*\n"
                f"  - 참조조문: {c.get('statute') or '-'}\n"
                f"  - 핵심 요지: {holding_short}"
            )

    lines.append(
        "**3. 검토 체크포인트**\n"
        "- 각 판례의 **사실관계(반출·행위 주체, 시점, 수단, 목적)**와 본 사안의 경위가 일치하는지 비교해 보세요.\n"
        "- 필요 시 아래 **법제처 판례 상세 페이지** 링크에서 원문 전체(판시사항·판결요지·이유)를 확인하세요."
    )
    return "\n\n".join(lines)


def analyze_with_gemini(case_input: str, matched_cases: list[dict], gemini_key: str = "") -> str:
    api_key = (gemini_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key or not HAS_GENAI:
        return build_rule_based_summary(case_input, matched_cases)

    try:
        client = genai.Client(api_key=api_key)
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
            "반드시 아래 '검색된 판례'에 포함된 사건번호만 인용하고, 없는 판례를 지어내지 마세요.\n\n"
            f"[입력된 사건 개요]\n{case_input}\n\n"
            f"[검색된 판례]\n{cases_text}\n\n"
            "다음 항목으로 간결하게 정리해 주세요:\n"
            "1. 본 사안의 핵심 쟁점\n"
            "2. 가장 부합하는 판례와 그 이유\n"
            "3. 사실관계 입증 또는 구별 시 확인할 포인트"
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
st.caption("사건 개요에서 핵심 쟁점 키워드를 뽑아 국가법령정보(법제처) 판례를 검색하고 비교합니다.")

with st.sidebar:
    st.header("검색 및 API 설정")
    oc_input = st.text_input("법제처 인증키 (OC)", value=DEFAULT_OC)
    gemini_key_input = st.text_input(
        "Gemini API 키 (선택 · 없으면 로컬 요약)",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
    )
    custom_query = st.text_input(
        "검색어 직접 지정 (비우면 사건 내용에서 자동 추출)",
        value="",
        placeholder="예) 업무상횡령, 영업비밀, 보이스피싱",
    )
    fetch_count = st.slider("1차 목록 조회 건수", min_value=3, max_value=15, value=6)
    top_k = st.slider("최종 표시 판례 수", min_value=1, max_value=5, value=3)
    use_fallback = st.checkbox("API 결과 없을 시 샘플 판례 표시", value=True)

    st.divider()
    st.caption("**Built by kimjeongki**\nCase-RAG v1.0 · Law.go.kr 연동")

raw_input = st.text_area(
    "사건 개요(사실관계, 혐의·쟁점, 경위 등)를 입력하세요",
    height=180,
    placeholder="예) 퇴사자들이 반납한 노트북에서 영업비밀 유출을 공모한 카카오톡 메시지 송수신 기록이 발견됨...",
)

enable_mask = st.checkbox("외부 전송 전 주민번호·연락처·계좌번호 패턴 자동 마스킹", value=True)

if st.button("관련 판례 검색", type="primary"):
    if not raw_input.strip():
        st.warning("사건 내용을 먼저 입력해 주세요.")
    elif not oc_input.strip():
        st.warning("법제처 인증키(OC)를 입력해 주세요.")
    else:
        processed_input = mask_sensitive_text(raw_input) if enable_mask else raw_input

        if enable_mask and processed_input != raw_input:
            with st.expander("마스킹 적용된 입력 텍스트 확인"):
                st.write(processed_input)

        search_kw = (
            custom_query.strip()
            if custom_query.strip()
            else extract_search_query(processed_input, gemini_key_input)
        )
        st.info(f"**적용된 판례 검색어:** `{search_kw}`")

        with st.spinner("법제처 판례 목록 및 본문을 불러오는 중..."):
            raw_list, err_msg = search_law_prec_list(oc_input, search_kw, display=fetch_count)

            enriched_cases = []
            for item in raw_list:
                detail = fetch_law_prec_detail(oc_input, item["seq_no"])
                enriched_cases.append({
                    **item,
                    "statute": detail.get("statute", ""),
                    "summary": detail.get("summary", ""),
                    "holding": detail.get("holding", ""),
                })

        if err_msg:
            st.warning(err_msg)

        if not enriched_cases and use_fallback:
            st.caption("법제처 검색 결과가 없어 기본 샘플 판례로 유사도 비교를 수행했습니다.")
            enriched_cases = FALLBACK_CASES

        matched = rank_cases_by_similarity(processed_input, enriched_cases, top_k=top_k)

        st.subheader("쟁점·판례 비교 요약")
        analysis = analyze_with_gemini(processed_input, matched, gemini_key_input)
        st.markdown(analysis)

        st.divider()
        st.subheader("검색된 유사 판례")
        if not matched:
            st.write("표시할 판례가 없습니다. 왼쪽 사이드바에서 검색어를 직접 입력해 다시 시도해 보세요.")
        else:
            for c in matched:
                with st.container(border=True):
                    header_title = f"### {c.get('court', '')} {c.get('case_no', '')} — {c.get('title', '')}"
                    st.markdown(header_title)
                    st.write(
                        f"**선고일:** {c.get('date', '-')} | "
                        f"**참조조문:** {c.get('statute') or '-'} | "
                        f"**유사도 점수:** `{c.get('score', 0)}`"
                    )
                    if c.get("holding"):
                        st.info(f"**판시사항:** {c['holding']}")
                    if c.get("summary"):
                        st.write(f"**판결요지 / 본문 요약:** {c['summary']}")
                    if c.get("detail_link"):
                        full_url = (
                            c["detail_link"]
                            if c["detail_link"].startswith("http")
                            else f"http://www.law.go.kr{c['detail_link']}"
                        )
                        st.markdown(f"[법제처 판례 상세 페이지 열기]({full_url})")

st.divider()
st.caption("© 2026 kimjeongki · 사건 내용 기반 판례 검색기 | 공유 링크 사용 시 실제 사건 기록·개인정보 입력은 피해 주세요.")