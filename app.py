import json, re, datetime, uuid
from pathlib import Path
from typing import Tuple, List, Dict

import streamlit as st
from rapidfuzz import fuzz

# محاولة استخدام langdetect (اختياري)
try:
    from langdetect import detect
except Exception:
    detect = None

# قاعدة المعرفة
KB_PATH = Path(__file__).with_name("kb.json")

# ----------------------- Utilities -----------------------

def normalize(t: str) -> str:
    """تنقية النص من التشكيل والرموز وتوحيد الكتابة"""
    if not t:
        return ""
    t = t.lower()
    # حذف التشكيل والمدود
    t = re.sub(r'[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED\u0640]', '', t)
    # تبسيط اللكنات الفرنسية
    repl = str.maketrans("éèêàâîïôûùç", "eeeaaio uuc")
    t = t.translate(repl)
    # احتفظ بالحروف العربية/اللاتينية والأرقام والمسافات
    t = re.sub(r'[^a-z\u0600-\u06FF0-9\s]', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t

@st.cache_data
def load_kb():
    """تحميل قاعدة المعرفة وتنظيمها"""
    data = json.loads(KB_PATH.read_text(encoding="utf-8"))
    for c in data["conditions"]:
        c["core_norm"]  = [normalize(p) for p in c.get("core", [])]
        c["other_norm"] = [normalize(p) for p in c.get("other", [])]
        c["red_norm"]   = [normalize(p) for p in c.get("red_flags", [])]
    data["global_red_norm"] = [normalize(p) for p in data.get("global_red_flags", [])]
    data["neg_norm"] = [normalize(p) for p in data.get("negations", [])]
    return data

def guess_lang(text: str) -> str:
    """كشف لغة النص (تقريبي)"""
    try:
        if detect:
            return detect(text)
    except Exception:
        pass
    if re.search(r"[\u0600-\u06FF]", text):
        return "ar"
    if re.search(r"\b(le|la|les|des|une|un|de|du|avec|sans|pas)\b", text.lower()):
        return "fr"
    return "unknown"

def is_negated(text_norm: str, phrase_norm: str, negations: List[str], window: int = 3) -> bool:
    """تحقق واش العبارة منفية"""
    words = text_norm.split()
    phrase_words = phrase_norm.split()
    n = len(words)
    m = len(phrase_words)
    for i in range(n - m + 1):
        if words[i:i+m] == phrase_words:
            ctx = words[max(0, i-window):i]
            if any(neg in ctx for neg in negations):
                return True
    return False

def any_red_flags(user_txt: str, kb) -> Tuple[bool, List[str]]:
    """كشف أعلام حمراء"""
    txt = normalize(user_txt)
    hits = []
    for p in kb["global_red_norm"]:
        if fuzz.partial_ratio(p, txt) >= 86 and not is_negated(txt, p, kb["neg_norm"]):
            hits.append(p)
    for c in kb["conditions"]:
        for p in c["red_norm"]:
            if fuzz.partial_ratio(p, txt) >= 86 and not is_negated(txt, p, kb["neg_norm"]):
                hits.append(p)
    return (len(hits) > 0), sorted(set(hits))

def score_condition(user_txt: str, cond, kb) -> Tuple[int, List[str]]:
    """حساب نقاط التشابه للحالة"""
    txt = normalize(user_txt)
    score, hits = 0, []
    for p in cond["core_norm"]:
        if fuzz.partial_ratio(p, txt) >= 83 and not is_negated(txt, p, kb["neg_norm"]):
            score += 2; hits.append(p)
    for p in cond["other_norm"]:
        if fuzz.partial_ratio(p, txt) >= 83 and not is_negated(txt, p, kb["neg_norm"]):
            score += 1; hits.append(p)
    return score, hits

def extract_duration_and_severity(user_txt: str) -> Dict[str, str]:
    """استخراج المدة والشدة والحرارة والألم"""
    out = {"duration": None, "severity": None, "pain": None, "fever": None}
    t = user_txt.lower()
    m = re.search(r"(\d+)\s*(jours|day|days|يوم|أيام|أسبوع|semaines|weeks|ساعات|ساعة|heures|hours)", t)
    if m: out["duration"] = m.group(0)
    if re.search(r"(شديد|قوي|fort|severe|intense)", t): out["severity"] = "high"
    elif re.search(r"(متوسط|moyen|moderate)", t): out["severity"] = "medium"
    elif re.search(r"(خفيف|léger|light|mild)", t): out["severity"] = "low"
    m2 = re.search(r"(\b\d{1,2}\b)\s*/\s*10", t)
    if m2: out["pain"] = m2.group(1)
    m3 = re.search(r"(\b3[89]\.[0-9]|\b4[0-2](?:\.[0-9])?)", t)
    if m3: out["fever"] = m3.group(1)
    return out

def triage_level(has_red: bool, severity: Dict[str, str], risk_score: int) -> str:
    """تقدير مستوى الفرز"""
    if has_red:
        return "🚨 طارئ — توجه فورًا للطوارئ"
    if severity.get("severity") == "high" or (severity.get("fever") and float(severity["fever"]) >= 39.5) or (severity.get("pain") and int(severity["pain"]) >= 8) or risk_score >= 3:
        return "⏱ عاجل — يفضّل استشارة اليوم/غدًا"
    return "🟢 روتيني — راقب الأعراض"

def risk_points_for_condition(cond, profile) -> int:
    """إضافة نقاط حسب عوامل الخطورة"""
    pts, mods = 0, cond.get("risk_modifiers", {})
    if profile.get("age") <= 5 and mods.get("age_lt_5"): pts += mods["age_lt_5"]
    if profile.get("age") >= 65 and mods.get("age_gt_65"): pts += mods["age_gt_65"]
    if profile.get("pregnant") and mods.get("pregnant"): pts += mods["pregnant"]
    if profile.get("chronic") and mods.get("chronic"): pts += mods["chronic"]
    return pts

# ----------------------- UI -----------------------

def main():
    st.set_page_config(page_title="Docteur Virtuel Pro", page_icon="🩺")
    st.title("🩺 Docteur Virtuel — Chatbot Triage")
    st.caption("⚠ هذا مجرد مساعد أولي، ليس بديلاً عن الطبيب الحقيقي.")

    kb = load_kb()

    # إعداد الجلسة
    if "chat" not in st.session_state:
        st.session_state.chat = []

    # Sidebar — الملف الصحي
    st.sidebar.header("👤 ملفك الصحي")
    age = st.sidebar.number_input("العمر", 0, 120, 30)
    sex = st.sidebar.selectbox("الجنس", ["غير محدد", "ذكر", "أنثى"])
    pregnant = st.sidebar.checkbox("حامل؟", value=False) if sex == "أنثى" else False
    chronic = st.sidebar.checkbox("أمراض مزمنة؟", value=False)
    profile = {"age": int(age), "sex": sex, "pregnant": pregnant, "chronic": chronic}

    # Chatbot UI
    st.subheader("💬 الدردشة الطبية")
    for entry in st.session_state.chat:
        st.markdown(f"👤 المستخدم:** {entry['q']}")
        st.markdown(f"🤖 المساعد:** {entry['a']}")

    user_txt = st.text_input("أدخل الأعراض هنا...", "")

    if st.button("أرسل"):
        if not user_txt.strip():
            st.warning("المرجو إدخال أعراض.")
            return

        lang_code = guess_lang(user_txt)
        red, red_list = any_red_flags(user_txt, kb)

        # تحليل النتائج
        results = []
        for c in kb["conditions"]:
            base_score, hits = score_condition(user_txt, c, kb)
            if base_score > 0:
                rpts = risk_points_for_condition(c, profile)
                results.append({
                    "name": c["name"],
                    "score": base_score + rpts,
                    "hits": hits,
                    "advice": c["advice"]
                })

        if not results:
            bot_reply = "❗ ما لقيتش تطابق واضح. حاول توضّح الأعراض (المدة، الشدة، الحرارة…)."
        else:
            results.sort(key=lambda x: x["score"], reverse=True)
            sevinfo = extract_duration_and_severity(user_txt)
            level = triage_level(red, sevinfo, max(r["score"] for r in results))
            top = results[0]
            bot_reply = f"{level}\n\n🔍 أقرب احتمال: *{top['name']}*\n💡 نصيحة: {top['advice']}"

        # حفظ في الجلسة
        st.session_state.chat.append({"q": user_txt, "a": bot_reply})
        st.experimental_rerun()

if __name__ == "_main_":
    main()