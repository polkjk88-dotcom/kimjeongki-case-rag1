from datetime import datetime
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
    from google.genai import types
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
ACCESS_CODES_JSON = get_secret("APP_ACCESS_CODES_JSON")
USAGE_LOG_WEBHOOK_URL = get_secret("USAGE_LOG_WEBHOOK_URL")
NAVER_CLIENT_ID = get_secret("NAVER_CLIENT_ID")
NAVER_CLIENT_SECRET = get_secret("NAVER_CLIENT_SECRET")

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
    "때문", "정도", "생각", "그냥", "조금", "완전", "판례", "찾아줘",
}

AD_PENALTY_WORDS = ("무료상담", "변호사선임", "수임료", "광고", "이벤트", "카톡상담", "실시간상담")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


def render_top_creator_banner() -> None:
    st.markdown(
        """
        <div style="
            display: flex;
            justify-content: center;
            align-items: center;
            margin: 2px 0 18px 0;
        ">
            <div style="
                display: inline-flex;
                align-items: center;
                gap: 8px;
                padding: 7px 20px;
                border-radius: 999px;
                background: linear-gradient(135deg, #1e293b 0%, #1d4ed8 55%, #0f766e 100%);
                color: #f8fafc;
                font-size: 0.92rem;
                font-weight: 600;
                letter-spacing: 0.04em;
                box-shadow: 0 4px 14px rgba(29, 78, 216, 0.22);
                border: 1px solid rgba(255, 255, 255, 0.18);
            ">
                <span style="
                    width: 8px;
                    height: 8px;
                    border-radius: 50%;
                    background: #38bdf8;
                    display: inline-block;
                "></span>
                <span>개발자 : 김정기</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def mask_sensitive_text(text: str) -> str:
    text = re.sub(r"\b\d{6}-\d{7}\b", "[주민번호마스킹]", text)
    text = re.sub(r"\b01[016789]-?\d{3,4}-?\d{4}\b", "[연락처마스킹]", text)
    text = re.sub(r"\b\d{2,6}-\d{2,6}-\d{2,8}\b", "[계좌마스킹]", text)
    return text


def parse_user_registry() -> dict[str, dict]:
    if not ACCESS_CODES_JSON:
        return {}
    try:
        raw = json.loads(ACCESS_CODES_JSON)
        if isinstance(raw, dict):
            parsed = {}
            for code, info in raw.items():
                c_str = str(code).strip()
                if not c_str:
                    continue
                if isinstance(info, dict):
                    parsed[c_str] = {
                        "user": str(info.get("user", c_str)).strip() or c_str,
                        "blocked": bool(info.get("blocked", False)),
                    }
                else:
                    parsed[c_str] = {"user": str(info).strip() or c_str, "blocked": False}
            return parsed
    except Exception:
        pass
    return {}


def record_usage_event(event_type: str, user_label: str, detail: str = "") -> None:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = {
        "time": now_str,
        "event": event_type,
        "user": user_label or "익명/미인증",
        "detail": detail[:160],
    }
    if "usage_logs" not in st.session_state:
        st.session_state["usage_logs"] = []
    st.session_state["usage_logs"].append(entry)

    if USAGE_LOG_WEBHOOK_URL:
        try:
            requests.post(USAGE_LOG_WEBHOOK_URL, json=entry, timeout=5)
        except Exception:
            pass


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


def plan_search_from_chat(user_message: str, chat_history: list[dict]) -> dict:
    """대화 맥락을 반영해 새 판례 검색이 필요한지, 핵심 쟁점과 검색어 조합은 무엇인지 자동 결정합니다."""
    recent_context = ""
    for turn in chat_history[-4:]:
        role_label = "사용자" if turn["role"] == "user" else "어시스턴트"
        content_preview = (turn.get("content") or "")[:300]
        recent_context += f"{role_label}: {content_preview}\n"

    if GEMINI_API_KEY and HAS_GENAI:
        try:
            client = genai.Client(api_key=GEMINI_API_KEY)
            prompt = (
                "당신은 대화형 법률·판례 리서치 어시스턴트입니다.\n"
                "사용자의 새 메시지와 직전 대화 맥락을 보고, 법제처 판례 검색이 필요한지 판단하고 "
                "핵심 쟁점과 판례 본문 검색어 조합을 자동으로 구성하세요.\n\n"
                "반드시 아래 JSON 객체 형식으로만 출력하세요.\n"
                "{\n"
                '  "need_search": true,\n'
                '  "criminal_focus": false,\n'
                '  "top_k": 3,\n'
                '  "issues": ["핵심 쟁점 1", "핵심 쟁점 2"],\n'
                '  "queries": ["검색어1 검색어2", "검색어3 검색어4", "검색어5 검색어6", "검색어7 검색어8"]\n'
                "}\n\n"
                "작성 규칙:\n"
                "1. 새 사건·법적 쟁점·판례 요청이 있거나 조건을 바꿔 다시 찾는 대화면 need_search를 true로 두세요.\n"
                "   단순히 직전 답변에 대한 후속 질문·설명 요청이면 need_search를 false로 둘 수 있습니다.\n"
                "2. 사용자가 명시적으로 형사사건 위주로 원하거나 형사 범죄 사안이 뚜렷하면 criminal_focus를 true로, "
                "민사·계약·손해배상·행정·일반 분쟁이 섞이거나 불명확하면 false로 두세요.\n"
                "3. 피의자·상대방이 '몰랐다', '고의가 없었다', '목적이 없었다'고 부인하는 사안이라면, "
                "단순 저장매체·기기 명칭(예: USB, 휴대폰)만 넣지 말고 '간접사실 정황사실 증명', "
                "'미필적 고의 판단 기준', '고의 부인 입증', '부정한 목적 추단' 같은 판례 법리 용어를 우선 포함하세요.\n"
                "4. queries는 판결문 판시사항·요지·본문에 자주 쓰이는 법률 용어 2~3단어로 4개 작성하세요.\n\n"
                f"[직전 대화 요약]\n{recent_context}\n"
                f"[사용자 새 입력]\n{user_message}"
            )
            res = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
            )
            match = re.search(r"\{.*\}", res.text or "", re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                issues = [str(x).strip() for x in data.get("issues", []) if str(x).strip()][:3]
                queries = []
                for q in data.get("queries", []):
                    cleaned = re.sub(r"[\"'.,!?·()\[\]]+", " ", str(q)).strip()
                    cleaned = re.sub(r"\s+", " ", cleaned)[:40]
                    if cleaned and cleaned not in queries:
                        queries.append(cleaned)
                top_k = int(data.get("top_k", 3) or 3)
                top_k = max(1, min(5, top_k))
                if queries:
                    return {
                        "need_search": bool(data.get("need_search", True)),
                        "criminal_focus": bool(data.get("criminal_focus", False)),
                        "top_k": top_k,
                        "issues": issues,
                        "queries": queries[:4],
                    }
        except Exception:
            pass

    kws = extract_keywords(user_message, limit=3)
    fallback_queries = (
        [f"{kws[0]} {kws[1]}", "간접사실 정황사실 증명", "미필적 고의 판단"]
        if len(kws) >= 2
        else ["간접사실 정황사실 증명", "미필적 고의 판단"]
    )
    return {
        "need_search": True,
        "criminal_focus": False,
        "top_k": 3,
        "issues": [],
        "queries": fallback_queries[:4],
    }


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


def search_naver_blog_cases(query: str, display: int = 5) -> list[dict]:
    """네이버 블로그 검색 API로 판례 해설 글을 보조 조회하고 사건번호 단서를 추출합니다."""
    if not (NAVER_CLIENT_ID and NAVER_CLIENT_SECRET):
        return []

    url = "https://openapi.naver.com/v1/search/blog.json"
    headers = {
        "X-Naver-Client-Id": NAVER_CLIENT_ID,
        "X-Naver-Client-Secret": NAVER_CLIENT_SECRET,
    }
    params = {
        "query": f"{query} 판례",
        "display": display,
        "sort": "sim",
    }
    try:
        resp = requests.get(url, headers=headers, params=params, timeout=10)
        resp.raise_for_status()
        raw_items = resp.json().get("items", [])

        scored_items = []
        seen_links = set()
        for it in raw_items:
            link = (it.get("link") or "").strip()
            if not link or link in seen_links:
                continue
            seen_links.add(link)

            title = re.sub(r"<[^>]+>", "", it.get("title") or "").strip()
            desc = re.sub(r"<[^>]+>", "", it.get("description") or "").strip()
            blogger = (it.get("bloggername") or "").strip()
            postdate = (it.get("postdate") or "").strip()

            combined = f"{title} {desc}"
            case_match = re.search(r"\b\d{2,4}[가-힣]{1,3}\d{2,7}\b", combined)
            extracted_no = case_match.group(0) if case_match else ""

            ad_hits = sum(1 for w in AD_PENALTY_WORDS if w in combined)
            quality_score = (2 if extracted_no else 0) - (ad_hits * 2)

            scored_items.append((
                quality_score,
                {
                    "source": "네이버 블로그",
                    "title": title,
                    "description": desc,
                    "link": link,
                    "blogger": blogger,
                    "postdate": postdate,
                    "extracted_case_no": extracted_no,
                },
            ))

        scored_items.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored_items[:3]]
    except Exception:
        return []


def search_gemini_google_grounding(queries: list[str], issues: list[str]) -> list[dict]:
    """별도 CSE 키 없이 기존 GEMINI_API_KEY의 Google Search Grounding으로 웹·블로그 판례 해설과 출처 URL을 탐색합니다."""
    if not (GEMINI_API_KEY and HAS_GENAI and queries):
        return []

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        topic_hint = ", ".join(issues[:2]) if issues else ", ".join(queries[:2])
        prompt = (
            "대한민국 법원 판례와 블로그·법률 칼럼 해설을 구글 검색으로 찾아 정리해 주세요.\n"
            f"검색 키워드: {', '.join(queries[:2])}\n"
            f"핵심 쟁점: {topic_hint}\n\n"
            "실제 검색된 대한민국 판례의 사건번호(예: 2022도12345, 2021다56789)와 "
            "핵심 쟁점·판단 기준을 3줄 이내로 간결하게 요약해 주세요."
        )
        res = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[{"google_search": {}}],
            ),
        )

        summary_text = re.sub(r"\s+", " ", (res.text or "")).strip()
        found_case_nos = re.findall(r"\b\d{2,4}[가-힣]{1,3}\d{2,7}\b", summary_text)

        results = []
        seen_links = set()

        candidates = getattr(res, "candidates", None) or []
        if candidates:
            g_meta = getattr(candidates[0], "grounding_metadata", None)
            chunks = getattr(g_meta, "grounding_chunks", None) or []
            for idx, ch in enumerate(chunks):
                web = getattr(ch, "web", None)
                if not web:
                    continue
                uri = (getattr(web, "uri", "") or "").strip()
                title = (getattr(web, "title", "") or "").strip()
                if not uri or uri in seen_links:
                    continue
                seen_links.add(uri)

                ext_no = found_case_nos[idx] if idx < len(found_case_nos) else (found_case_nos[0] if found_case_nos else "")
                results.append({
                    "source": "구글 웹 검색",
                    "title": title or "구글 검색 판례·해설 출처",
                    "description": summary_text[:180] if idx == 0 else f"관련 웹·블로그 출처 ({title})",
                    "link": uri,
                    "blogger": "Google Grounding",
                    "postdate": "",
                    "extracted_case_no": ext_no,
                })
                if len(results) >= 3:
                    break

        if not results and summary_text:
            ext_no = found_case_nos[0] if found_case_nos else ""
            results.append({
                "source": "구글 웹 검색 요약",
                "title": f"구글 검색 기반 판례 단서 ({topic_hint})",
                "description": summary_text[:220],
                "link": "",
                "blogger": "Google Grounding",
                "postdate": "",
                "extracted_case_no": ext_no,
            })

        return results
    except Exception:
        return []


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
                "- 핵심 쟁점이 다른 판례나, 사용자가 묻지 않은 단순 압수수색 절차·증거능력 판례는 20점 이하를 부여하세요.\n"
                "- 고의·목적·위법성 인식의 증명 방법(간접사실·정황사실, 미필적 고의 등)을 다룬 판례에는 높은 점수를 주세요.\n"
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
        f"**입력 사안 키워드 (로컬 요약 모드{reason_badge})**\n"
        + (", ".join(f"`{k}`" for k in input_kws) if input_kws else "핵심 키워드 추출 제한")
    ]
    if matched_cases:
        lines.append("**상위 판례 판시사항 대조**")
        for c in matched_cases:
            lines.append(
                f"- **{c.get('court', '')} {c.get('case_no', '')}** ({c.get('title', '')})\n"
                f"  - 판시사항 요지: {summarize_holding(c, 180)}"
            )
    return "\n\n".join(lines)


def analyze_conversational_response(
    user_message: str,
    matched_cases: list[dict],
    issues: list[str] | None = None,
    chat_history: list[dict] | None = None,
    blog_notes: list[dict] | None = None,
) -> str:
    """제미나이나 챗GPT처럼 자연스러운 대화체로 쟁점·판시사항·실무 포인트를 설명하고 후속 질문을 제안합니다."""
    if not HAS_GENAI:
        return build_rule_based_summary(
            user_message, matched_cases, "google-genai 패키지 미설치(requirements.txt 확인)"
        )
    if not GEMINI_API_KEY:
        return build_rule_based_summary(
            user_message, matched_cases, "GEMINI_API_KEY 미설정(Streamlit Secrets 확인)"
        )

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        cases_block = ""
        if matched_cases:
            cases_block = "[검색·선별된 공식 판례]\n" + "\n\n".join(
                [
                    f"[{c.get('court', '')} {c.get('case_no', '')} / {c.get('date', '')}] {c.get('title', '')}\n"
                    f"- 참조조문: {c.get('statute', '')}\n"
                    f"- 판시사항: {c.get('holding', '')[:650]}\n"
                    f"- 판결요지: {c.get('summary', '')[:500]}"
                    for c in matched_cases
                ]
            )

        blog_block = ""
        if blog_notes:
            blog_block = "[보조 참고용 웹·블로그 해설 요약]\n" + "\n".join(
                [
                    f"- [{b.get('source', '웹')}] {b.get('title', '')} ({b.get('blogger', '')}): {b.get('description', '')[:160]}"
                    for b in blog_notes[:4]
                ]
            )

        history_lines = []
        for turn in (chat_history or [])[-4:]:
            who = "사용자" if turn["role"] == "user" else "어시스턴트"
            history_lines.append(f"{who}: {(turn.get('content') or '')[:280]}")
        history_text = "\n".join(history_lines)

        issue_text = f"파악된 핵심 쟁점: {', '.join(issues)}\n" if issues else ""

        prompt = (
            "당신은 제미나이나 챗GPT처럼 자연스럽고 명확하게 대화하는 법률·판례 리서치 어시스턴트입니다.\n"
            "딱딱한 양식 나열보다 실무자와 대화하듯 매끄럽게 설명하되, 핵심 법리와 판례 근거는 정확히 짚어 주세요.\n"
            "반드시 아래 '검색·선별된 공식 판례'에 포함된 사건번호만 인용하고, 없는 판례나 사건번호를 지어내지 마세요.\n"
            "웹·블로그 요약은 보조 참고 힌트로만 다루고, 공식 판례 판시사항을 최우선으로 삼으세요.\n\n"
            f"{issue_text}"
            f"[최근 대화]\n{history_text}\n\n"
            f"{cases_block}\n\n"
            f"{blog_block}\n\n"
            f"[사용자 현재 질문/사례]\n{user_message}\n\n"
            "답변 구성 가이드:\n"
            "- 먼저 이 사안에서 어떤 쟁점이 핵심이고, 상대방의 '몰랐다·고의 없다' 주장을 어떻게 다룰지 자연스럽게 짚어 주세요.\n"
            "- 선별된 판례의 판시사항을 바탕으로 판단 기준과 우리 사안 적용 시 주의점(반대·구별 포인트 포함)을 설명하세요.\n"
            "- 마지막에 이어서 물어볼 만한 후속 질문이나 확인 포인트를 한두 줄로 자연스럽게 제안해 주세요."
        )

        res = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        if res.text:
            return res.text
        return build_rule_based_summary(user_message, matched_cases, "Gemini 빈 응답 반환")
    except Exception as e:
        return build_rule_based_summary(user_message, matched_cases, f"API 호출 오류: {e}")


def render_case_cards(cases: list[dict], turn_id: int) -> None:
    st.markdown("**관련 판례 (판시사항 요약 — 펼치면 원문·요지·전문 열람)**")
    for idx, c in enumerate(cases):
        with st.container(border=True):
            st.markdown(f"**{c.get('court', '')} {c.get('case_no', '')}** — {c.get('title', '')}")
            st.caption(
                f"선고일: {c.get('date', '-')} | "
                f"참조조문: {c.get('statute') or '-'} | "
                f"적합도: {c.get('score', 0)}"
            )
            holding_summary = c.get("holding_digest") or summarize_holding(c, max_len=230)
            st.write(f"**판시사항 요지:** {holding_summary}")

            with st.expander("📄 판시사항 원문 · 판결요지 · 판례 전문 보기"):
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
                        height=300,
                        label_visibility="collapsed",
                        key=f"full_{turn_id}_{idx}_{c.get('seq_no') or c.get('case_no')}",
                    )
                if c.get("detail_link"):
                    full_url = (
                        c["detail_link"]
                        if c["detail_link"].startswith("http")
                        else f"https://www.law.go.kr{c['detail_link']}"
                    )
                    st.markdown(f"[🔗 국가법령정보센터 원문 페이지에서 보기]({full_url})")


def render_blog_notes(blog_notes: list[dict]) -> None:
    if not blog_notes:
        return
    with st.expander("📝 참고용 웹·블로그 판례 해설 글 보기 (보조 자료)"):
        st.caption("공식 판결문이 아닌 블로그·웹 해설 자료이므로 원문 판례와 함께 참고해 주세요.")
        for b in blog_notes:
            src_tag = f"[{b.get('source')}] " if b.get("source") else ""
            if b.get("link"):
                st.markdown(f"- **{src_tag}[{b.get('title', '제목 없음')}]({b.get('link')})**")
            else:
                st.markdown(f"- **{src_tag}{b.get('title', '요약')}**")
            meta_bits = [
                x
                for x in [
                    b.get("blogger"),
                    b.get("postdate"),
                    f"추출 사건번호: {b.get('extracted_case_no')}" if b.get("extracted_case_no") else "",
                ]
                if x
            ]
            if meta_bits:
                st.caption(" | ".join(meta_bits))
            if b.get("description"):
                st.write(b["description"])


st.set_page_config(
    page_title="대화형 판례 어시스턴트 · kimjeongki",
    layout="centered",
)

render_top_creator_banner()

user_registry = parse_user_registry()
has_code_gate = bool(user_registry or ACCESS_CODE)

if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = not has_code_gate
if "active_user" not in st.session_state:
    st.session_state["active_user"] = "공용 접속자" if ACCESS_CODE and not user_registry else "기본 사용자"

if has_code_gate and not st.session_state["authenticated"]:
    st.title("대화형 판례 어시스턴트 · 접근 확인")
    entered = st.text_input("초대받은 접속 코드를 입력하세요", type="password")
    if st.button("입장하기", type="primary"):
        code_val = entered.strip()
        if user_registry:
            matched_entry = user_registry.get(code_val)
            if not matched_entry:
                st.error("등록되지 않은 접속 코드입니다.")
                record_usage_event("login_fail", code_val or "빈코드", "미등록 코드")
            elif matched_entry.get("blocked"):
                st.error("사용이 제한(차단)된 접속 코드입니다. 관리자에게 문의해 주세요.")
                record_usage_event("login_blocked", matched_entry.get("user", code_val), "차단된 사용자")
            else:
                st.session_state["authenticated"] = True
                st.session_state["active_user"] = matched_entry.get("user", code_val)
                record_usage_event("login_ok", st.session_state["active_user"], "정상 접속")
                st.rerun()
        else:
            if code_val == ACCESS_CODE:
                st.session_state["authenticated"] = True
                st.session_state["active_user"] = "초대 사용자"
                record_usage_event("login_ok", "초대 사용자", "공용 코드 접속")
                st.rerun()
            else:
                st.error("접속 코드가 일치하지 않습니다.")
                record_usage_event("login_fail", "공용코드오류", "코드 불일치")
    st.stop()


def make_welcome_message() -> dict:
    return {
        "role": "assistant",
        "content": (
            "어떤 사안이나 법적 쟁점이 궁금하신지 편하게 말씀해 주세요. "
            "예를 들어 사실관계나 상대방 변소 내용을 일상어로 풀어 적어 주시면, "
            "관련 판례의 **판시사항**을 중심으로 핵심 기준과 살펴볼 포인트를 정리해 드릴게요."
        ),
        "issues": [],
        "queries": [],
        "cases": [],
        "blog_notes": [],
    }


if "messages" not in st.session_state:
    st.session_state["messages"] = [make_welcome_message()]

with st.sidebar:
    st.caption(f"**접속 중:** {st.session_state['active_user']}")
    if st.button("새 대화 시작", use_container_width=True):
        st.session_state["messages"] = [make_welcome_message()]
        record_usage_event("new_chat", st.session_state["active_user"], "대화 초기화")
        st.rerun()

    st.caption(
        "구글 웹 검색 연동(Gemini): "
        + ("**활성**" if (GEMINI_API_KEY and HAS_GENAI) else "**키 미설정**")
    )
    st.caption(
        "네이버 블로그 보조 검색: "
        + ("**활성**" if (NAVER_CLIENT_ID and NAVER_CLIENT_SECRET) else "**선택(키 미설정)**")
    )

    logs = st.session_state.get("usage_logs", [])
    search_count = sum(1 for x in logs if x.get("event") == "search")
    st.caption(f"현재 세션 검색 횟수: **{search_count}회**")

    if logs:
        with st.expander("접속·검색 기록 보기"):
            for item in reversed(logs[-15:]):
                st.text(f"[{item['time']}] {item['user']} · {item['event']} · {item['detail']}")

    st.divider()
    st.caption("**Built by kimjeongki**\nCase-RAG v2.5 · 대화형 쟁점 분석·판시사항·구글/네이버 보조")

top_col1, top_col2 = st.columns([5, 1])
with top_col1:
    st.title("대화형 판례 어시스턴트")
    st.caption("복잡한 옵션 없이 대화창에 사례나 질문을 편하게 쓰면 쟁점·판시사항을 찾아 답변합니다.")
with top_col2:
    st.write("")
    if st.button("새 대화", key="top_new_chat"):
        st.session_state["messages"] = [make_welcome_message()]
        record_usage_event("new_chat", st.session_state["active_user"], "상단 새 대화")
        st.rerun()

for turn_idx, msg in enumerate(st.session_state["messages"]):
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("issues"):
            badges = "  ".join(f"`# {iss}`" for iss in msg["issues"])
            st.markdown(f"**핵심 쟁점:** {badges}")
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("cases"):
            render_case_cards(msg["cases"], turn_idx)
            if msg.get("queries"):
                st.caption(f"적용 본문 검색어: {' / '.join(msg['queries'])}")
        if msg["role"] == "assistant" and msg.get("blog_notes"):
            render_blog_notes(msg["blog_notes"])

user_prompt = st.chat_input("사례나 질문을 입력하세요 (예: 퇴사 직전 도면 메일 전송 후 업무용이었다고 부인하는 경우...)")

if user_prompt:
    masked_prompt = mask_sensitive_text(user_prompt)
    st.session_state["messages"].append({
        "role": "user",
        "content": masked_prompt,
        "issues": [],
        "queries": [],
        "cases": [],
        "blog_notes": [],
    })

    with st.chat_message("user"):
        st.markdown(masked_prompt)

    with st.chat_message("assistant"):
        if not LAW_OC:
            err_text = "서버에 법제처 인증키(LAW_OC)가 설정되지 않았습니다. Streamlit Secrets를 확인해 주세요."
            st.error(err_text)
            st.session_state["messages"].append({
                "role": "assistant",
                "content": err_text,
                "issues": [],
                "queries": [],
                "cases": [],
                "blog_notes": [],
            })
        else:
            with st.spinner("쟁점 파악, 공식 판례 판시사항 및 웹·블로그 해설 검토 중..."):
                plan = plan_search_from_chat(masked_prompt, st.session_state["messages"])
                issues = plan.get("issues", [])
                queries = plan.get("queries", [])
                top_k = plan.get("top_k", 3)
                criminal_focus = plan.get("criminal_focus", False)

                record_usage_event(
                    "search",
                    st.session_state["active_user"],
                    f"쟁점={', '.join(issues[:2]) or '일반'} | 검색어={', '.join(queries[:3])}",
                )

                matched_cases = []
                blog_notes = []

                if plan.get("need_search", True) and queries:
                    dedup_map = {}
                    for q in queries:
                        raw_list, _ = search_law_prec_list(LAW_OC, q, display=8)
                        for item in raw_list:
                            key = item.get("seq_no") or item.get("case_no")
                            if key and key not in dedup_map:
                                dedup_map[key] = item

                    web_seen = set()
                    if NAVER_CLIENT_ID and NAVER_CLIENT_SECRET:
                        for bq in queries[:2]:
                            for b_item in search_naver_blog_cases(bq, display=5):
                                b_link = b_item.get("link")
                                if b_link and b_link not in web_seen:
                                    web_seen.add(b_link)
                                    blog_notes.append(b_item)

                    for g_item in search_gemini_google_grounding(queries, issues):
                        g_link = g_item.get("link") or g_item.get("title")
                        if g_link and g_link not in web_seen:
                            web_seen.add(g_link)
                            blog_notes.append(g_item)

                    blog_notes = blog_notes[:5]

                    for b_item in blog_notes:
                        ext_no = b_item.get("extracted_case_no")
                        if ext_no:
                            extra_list, _ = search_law_prec_list(LAW_OC, ext_no, display=3)
                            for item in extra_list:
                                key = item.get("seq_no") or item.get("case_no")
                                if key and key not in dedup_map:
                                    dedup_map[key] = item

                    candidates_raw = list(dedup_map.values())
                    if criminal_focus and candidates_raw:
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

                    matched_cases = rerank_with_gemini_or_tfidf(
                        masked_prompt, enriched_cases, top_k=top_k, issues=issues
                    )

                reply_text = analyze_conversational_response(
                    masked_prompt,
                    matched_cases,
                    issues=issues,
                    chat_history=st.session_state["messages"],
                    blog_notes=blog_notes,
                )

            if issues:
                badges = "  ".join(f"`# {iss}`" for iss in issues)
                st.markdown(f"**핵심 쟁점:** {badges}")

            st.markdown(reply_text)

            if matched_cases:
                render_case_cards(matched_cases, len(st.session_state["messages"]))
                if queries:
                    st.caption(f"적용 본문 검색어: {' / '.join(queries)}")

            if blog_notes:
                render_blog_notes(blog_notes)

            st.session_state["messages"].append({
                "role": "assistant",
                "content": reply_text,
                "issues": issues,
                "queries": queries if matched_cases else [],
                "cases": matched_cases,
                "blog_notes": blog_notes,
            })
