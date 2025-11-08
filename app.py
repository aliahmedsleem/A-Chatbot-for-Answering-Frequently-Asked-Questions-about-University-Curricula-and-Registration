# -*- coding: utf-8 -*-
"""
University FAQ Chatbot – Flask backend (High-Recall+Collector)
- Hybrid Search: Embeddings + TF-IDF + BM25
- Arabic normalization & query augmentation
- Fuzzy/Levenshtein fallback
- Candidate collection for admin curation
"""

from flask import Flask, render_template, request, jsonify
from admin_routes import admin_bp
import sqlite3, numpy as np, os, uuid, json, re
from datetime import datetime
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from rapidfuzz.distance import Levenshtein

# -------- Config helpers --------
def load_config(path="config.json"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}
CFG = load_config()

def cfg(key, default=None):
    return CFG.get(key, default)

# -------- Flask / DB / Model --------
app = Flask(__name__)
# ملاحظة: سجلنا البلوبرنت مع url_prefix=/admin في app.run الأساسي عندك (تأكد منه)
app.register_blueprint(admin_bp, url_prefix="/admin")
DB_PATH = 'faqs.db'

print("🔄 تحميل نموذج اللغة...")
MODEL_NAME = cfg("model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
model = SentenceTransformer(MODEL_NAME)

# -------- Arabic normalization --------
AR_DIAC = re.compile(r'[\u0617-\u061A\u064B-\u0652\u0657-\u065F\u0670\u0674]')
def normalize_ar(text: str) -> str:
    if not text: return ""
    t = text
    # إزالة التشكيل والتمطيط
    t = AR_DIAC.sub('', t)
    t = t.replace('ـ', '')
    # توحيد الألف والياء والتاء المربوطة
    t = t.replace('أ','ا').replace('إ','ا').replace('آ','ا')
    t = t.replace('ى','ي').replace('ؤ','و').replace('ئ','ي').replace('ة','ه')
    # أرقام عربية → عربية/إنكليزية موحدة
    ar_nums = '٠١٢٣٤٥٦٧٨٩'
    for i, ch in enumerate(ar_nums):
        t = t.replace(ch, str(i))
    # مسافات إضافية
    t = re.sub(r'\s+', ' ', t).strip().lower()
    return t

def tokenize_simple(text: str):
    return re.findall(r'\w+', text, flags=re.UNICODE)

# -------- Load FAQs --------
def load_faqs():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, question, answer, embedding FROM faqs")
    rows = c.fetchall()
    conn.close()
    faqs = []
    for id_, q, a, emb_blob in rows:
        emb = np.frombuffer(emb_blob, dtype=np.float32)
        faqs.append((id_, q, a, emb))
    return faqs

# -------- Build TF-IDF --------
def build_tfidf_matrix(questions):
    vectorizer = TfidfVectorizer(
        analyzer='word',
        token_pattern=r'\w+',
        ngram_range=(1, 2),
        max_features=16000
    )
    tfidf_matrix = vectorizer.fit_transform(questions) if questions else None
    return vectorizer, tfidf_matrix

# -------- Build BM25 --------
def build_bm25_corpus(questions):
    tokenized = [tokenize_simple(normalize_ar(q)) for q in questions]
    k1 = float(cfg("bm25_k1", 1.5))
    b  = float(cfg("bm25_b", 0.75))
    bm25 = BM25Okapi(tokenized, k1=k1, b=b)
    return bm25, tokenized

# -------- Utilities --------
def normalize_scores(x: np.ndarray) -> np.ndarray:
    if x is None or x.size == 0: return x
    xmin, xmax = x.min(), x.max()
    if xmax - xmin < 1e-8: return np.zeros_like(x)
    return (x - xmin) / (xmax - xmin + 1e-8)

def dynamic_threshold(text: str) -> float:
    # العتبة الدنيا للعرض للمستخدم (يمكن تعديلها من config.json أيضًا)
    base = float(cfg("min_answer_threshold", 0.55))
    n = len(text.split())
    if n <= 2:  return min(base, 0.40)
    if n <= 5:  return max(base - 0.05, 0.45)
    return base

def exact_or_partial_fallback(user_text: str, questions):
    t = normalize_ar(user_text)
    for i, q in enumerate(questions):
        if t == normalize_ar(q):
            return i
    toks = tokenize_simple(t)
    toks = [w for w in toks if len(w) >= 3]
    if not toks: return None
    for i, q in enumerate(questions):
        qn = normalize_ar(q)
        if all(tok in qn for tok in toks):
            return i
    return None

def augment_queries(text: str):
    """
    توسعة السؤال لمزيد من الاسترجاع:
    - تطبيع عربي
    - حذف/إضافة كلمات توقف بسيطة
    - محاولة اختزال السؤال الطويل إلى n-grams
    """
    t = normalize_ar(text)
    variants = {t}

    # إزالة بعض الكلمات الشائعة (خفيفة)
    stop = {'ما','هو','هي','شكد','شلون','كيف','هل','متى','وين','اين','عن','على','الى','في','من','كم','اذا'}
    tokens = [w for w in tokenize_simple(t) if w not in stop]
    if tokens:
        variants.add(" ".join(tokens))

    # n-grams (لو السؤال طويل)
    if len(tokens) >= 6:
        for n in (3,4):
            for i in range(0, len(tokens)-n+1):
                variants.add(" ".join(tokens[i:i+n]))

    return list(variants)

# -------- Hybrid + BM25 rank --------
def rank_candidates(user_text, faqs, vectorizer, tfidf_matrix, bm25, bm25_tokens, alpha=0.7, top_k=6):
    """نعيد مرشحين بدمج Embeddings + TF-IDF + BM25"""
    if not faqs: return [], np.array([])

    # Embeddings
    user_emb = model.encode([user_text], convert_to_numpy=True)[0]
    emb_mat = np.vstack([f[3] for f in faqs])
    emb_scores = (user_emb @ emb_mat.T) / (np.linalg.norm(user_emb) * np.linalg.norm(emb_mat, axis=1))
    emb_n = normalize_scores(emb_scores)

    # TF-IDF
    tfidf_query = vectorizer.transform([user_text]) if vectorizer and tfidf_matrix is not None else None
    tfidf_scores = cosine_similarity(tfidf_query, tfidf_matrix)[0] if tfidf_query is not None else np.zeros_like(emb_scores)
    tfidf_n = normalize_scores(tfidf_scores)

    # BM25
    q_tokens = tokenize_simple(normalize_ar(user_text))
    bm25_scores = np.array(bm25.get_scores(q_tokens)) if bm25 else np.zeros_like(emb_scores)
    bm25_n = normalize_scores(bm25_scores)

    # دمج نهائي: نعطي Embeddings الوزن الأكبر + قليلاً لـ BM25 + TF-IDF
    # يمكن تعديل الأوزان لاحقًا إن أحببت
    combined = (alpha * emb_n) + (0.2 * bm25_n) + ((1 - alpha - 0.2) * tfidf_n)
    idxs = np.argsort(-combined)[:top_k]
    return idxs.tolist(), combined[idxs]

# -------- Routes --------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.get_json() or {}
    user_message = (data.get('message') or '').strip()
    from_suggestion = bool(data.get('from_suggestion', False))

    if not user_message:
        return jsonify({'reply': 'الرجاء إدخال سؤال.', 'suggestions': []})

    faqs = load_faqs()
    if not faqs:
        return jsonify({'reply': 'لا توجد بيانات حالياً في النظام.', 'suggestions': []})

    questions = [f[1] for f in faqs]
    answers   = [f[2] for f in faqs]
    ids       = [f[0] for f in faqs]

    # نبني مفهرسات الاسترجاع
    vectorizer, tfidf_matrix = build_tfidf_matrix(questions)
    bm25, bm25_tokens = build_bm25_corpus(questions)

    # توسعة السؤال (نجرّب عدة صيغ ونأخذ الأفضل)
    alpha = float(cfg("alpha", 0.7))
    variants = augment_queries(user_message)

    best_idx, best_score = None, -1.0
    cand_bundle = []  # (idx, score) لأفضل مرشحين عبر كل الفاريانتس

    for v in variants:
        idxs, scores = rank_candidates(v, faqs, vectorizer, tfidf_matrix, bm25, bm25_tokens, alpha=alpha, top_k=6)
        for i, s in zip(idxs, scores):
            cand_bundle.append((i, float(s)))

    if not cand_bundle:
        reply = "عذرًا، لم أجد أي نتائج في النظام."
        suggestions = []
        matched_id, confidence = None, 0.0
    else:
        # ندمج المرشحين عبر الفاريانتس المختلفة (أعلى نتيجة لكل سؤال)
        best_per_q = {}
        for i, s in cand_bundle:
            best_per_q[i] = max(best_per_q.get(i, -1.0), s)
        # نرتّب ونعيد أفضل N
        sorted_items = sorted(best_per_q.items(), key=lambda x: -x[1])
        top_items = sorted_items[:6]
        best_idx, best_score = top_items[0][0], top_items[0][1]

        thr = dynamic_threshold(user_message)
        if from_suggestion:
            reply = answers[best_idx]; matched_id = ids[best_idx]; confidence = best_score
            suggestions = []
        elif best_score >= thr:
            reply = answers[best_idx]; matched_id = ids[best_idx]; confidence = best_score
            suggestions = []
        else:
            # فَزّي fallback
            fb = exact_or_partial_fallback(user_message, questions)
            if fb is not None:
                reply = answers[fb]; matched_id = ids[fb]; confidence = max(best_score, 0.99)
                suggestions = []
            else:
                # نعرض 3 اقتراحات نصيّة نظيفة (بدون HTML)
                sugg_ids = [i for i,_ in top_items[1:4]]
                suggestions = [questions[i] for i in sugg_ids]
                reply = "لم أجد تطابقاً قاطعاً. اختر أحد الاقتراحات أو أعد صياغة السؤال."
                matched_id, confidence = None, float(best_score)

    # -------- تسجيل المحادثة + التجميع الذكي --------
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        session_id = str(uuid.uuid4())

        # نجمع أفضل المرشحين (نحفظها نص JSON لاستخدامها في لوحة الإدارة)
        top_cands_json = None
        if cand_bundle:
            # خذ أعلى 5 بعد دمج الفاريانتس
            merged = {}
            for i, s in cand_bundle:
                if i not in merged or s > merged[i]:
                    merged[i] = s
            merged = sorted(merged.items(), key=lambda x: -x[1])[:5]
            top_cands_json = json.dumps([
                {"faq_id": int(ids[i]), "question": questions[i], "score": float(s)}
                for i, s in merged
            ], ensure_ascii=False)

        c.execute('''
            INSERT INTO conversations (session_id, timestamp, user_message, bot_reply, matched_faq_id, confidence, top_candidates)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            session_id,
            datetime.now().isoformat(),
            user_message,
            reply,
            (None if 'matched_id' not in locals() else matched_id),
            (0.0 if 'confidence' not in locals() else float(confidence)),
            top_cands_json
        ))

        # وضع الاستكشاف: خزّن السؤال كمعلّق إذا الثقة أقل من collect_threshold
        if bool(cfg("exploration", True)):
            collect_thr = float(cfg("collect_threshold", 0.75))
            if ('confidence' not in locals()) or (confidence < collect_thr) or (matched_id is None):
                # جدول pending_questions (اختياري). إذا لم يكن موجودًا، تجاهل الإدراج.
                try:
                    c.execute("""
                        INSERT INTO pending_questions (question, timestamp)
                        VALUES (?, ?)
                    """, (user_message, datetime.now().isoformat()))
                except Exception:
                    pass

        conn.commit()
        conn.close()
    except Exception as e:
        print("⚠️ خطأ أثناء حفظ المحادثة:", e)

    return jsonify({'reply': reply, 'suggestions': suggestions})

if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    # مهم: استخدمنا url_prefix="/admin" أعلاه
    app.run(debug=True, host='0.0.0.0', port=port)
