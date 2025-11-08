from flask import Blueprint, render_template, request, redirect, url_for, jsonify
import sqlite3
from datetime import datetime
from sentence_transformers import SentenceTransformer
import numpy as np

from config_utils import get_alpha, set_alpha

DB_PATH = 'faqs.db'
admin_bp = Blueprint('admin', __name__, template_folder='templates')

# نموذج خفيف لتوليد embedding عند الإضافة/التعديل
model = SentenceTransformer('sentence-transformers/multi-qa-MiniLM-L6-cos-v1')

def get_conn():
    return sqlite3.connect(DB_PATH)

# لوحة الإدارة: GET /admin
@admin_bp.route('/')
def admin_dashboard():
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT id, question, answer, category FROM faqs ORDER BY id DESC")
    faqs = c.fetchall()
    c.execute("""
        SELECT rowid, timestamp, user_message, confidence
        FROM conversations
        WHERE matched_faq_id IS NULL OR confidence < 0.4
        ORDER BY timestamp DESC
        LIMIT 150
    """)
    unanswered = c.fetchall()
    conn.close()

    current_alpha = get_alpha()
    mode = "High-Recall (α=0.5)" if current_alpha < 0.7 else "Normal (α=0.7)"
    return render_template('admin.html', faqs=faqs, unanswered=unanswered, current_mode=mode)

# إضافة سؤال: POST /admin/add
@admin_bp.route('/add', methods=['POST'])
def add_faq():
    question = request.form['question'].strip()
    answer   = request.form['answer'].strip()
    category = request.form.get('category', 'general').strip() or 'general'
    emb = model.encode(question, convert_to_numpy=True).astype(np.float32)

    conn = get_conn()
    c = conn.cursor()
    c.execute(
        "INSERT INTO faqs (question, answer, category, embedding, created_at) VALUES (?,?,?,?,?)",
        (question, answer, category, emb.tobytes(), datetime.utcnow().isoformat())
    )
    # نظّف سؤال مطابق من المحادثات إن وُجد
    c.execute("DELETE FROM conversations WHERE user_message = ?", (question,))
    conn.commit()
    conn.close()
    return redirect(url_for('admin.admin_dashboard'))

# تعديل سؤال: POST /admin/edit/<id>
@admin_bp.route('/edit/<int:faq_id>', methods=['POST'])
def edit_faq(faq_id):
    question = request.form['question'].strip()
    answer   = request.form['answer'].strip()
    category = request.form.get('category', 'general').strip() or 'general'
    emb = model.encode(question, convert_to_numpy=True).astype(np.float32)

    conn = get_conn()
    c = conn.cursor()
    c.execute(
        "UPDATE faqs SET question=?, answer=?, category=?, embedding=? WHERE id=?",
        (question, answer, category, emb.tobytes(), faq_id)
    )
    conn.commit()
    conn.close()
    return redirect(url_for('admin.admin_dashboard'))

# حذف سؤال: POST /admin/delete/<id>
@admin_bp.route('/delete/<int:faq_id>', methods=['POST'])
def delete_faq(faq_id):
    conn = get_conn()
    c = conn.cursor()
    c.execute("DELETE FROM faqs WHERE id=?", (faq_id,))
    conn.commit()
    conn.close()
    return redirect(url_for('admin.admin_dashboard'))

# تحديث Embeddings: POST /admin/rebuild
@admin_bp.route('/rebuild', methods=['POST'])
def rebuild_embeddings():
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT id, question FROM faqs")
    rows = c.fetchall()
    for faq_id, q in rows:
        emb = model.encode(q, convert_to_numpy=True).astype(np.float32)
        c.execute("UPDATE faqs SET embedding=? WHERE id=?", (emb.tobytes(), faq_id))
    conn.commit()
    conn.close()
    return redirect(url_for('admin.admin_dashboard'))

# قراءة وضع الدقة: GET /admin/mode
@admin_bp.route('/mode', methods=['GET'])
def get_mode():
    a = get_alpha()
    mode = "high" if a < 0.7 else "normal"
    return jsonify({"mode": mode, "alpha": a})

# تبديل/تعيين وضع الدقة: POST /admin/mode
@admin_bp.route('/mode', methods=['POST'])
def change_mode():
    data = request.get_json(silent=True) or {}
    mode = data.get('mode', 'normal')
    set_alpha(0.5 if mode == 'high_recall' else 0.7)
    return jsonify({'status': 'ok', 'mode': mode})

# صفحة الأسئلة المعلّقة: GET /admin/pending
@admin_bp.route('/pending', methods=['GET'])
def pending_questions():
    conn = get_conn()
    c = conn.cursor()
    c.execute("""
        SELECT rowid, timestamp, user_message, confidence
        FROM conversations
        WHERE matched_faq_id IS NULL OR confidence < 0.5
        ORDER BY timestamp DESC
    """)
    pending = c.fetchall()
    conn.close()
    return render_template('pending.html', pending=pending)
