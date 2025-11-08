# -*- coding: utf-8 -*-
"""
تهيئة قاعدة البيانات (faqs.db) بأسئلة وأجوبة عربية + إنجليزية
تستخدم نموذج متعدد اللغات لتوليد Embeddings
"""

import sqlite3
import numpy as np
from sentence_transformers import SentenceTransformer
import os
from datetime import datetime

# --- إعداد المسار -------------------------------------------------
DB_PATH = 'faqs.db'

# حذف القاعدة القديمة إذا كانت موجودة
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

# --- إنشاء الاتصال بقاعدة البيانات --------------------------------
conn = sqlite3.connect(DB_PATH)
c = conn.cursor()

# --- إنشاء الجداول ------------------------------------------------
c.execute('''
          CREATE TABLE faqs
          (
              id        INTEGER PRIMARY KEY AUTOINCREMENT,
              question  TEXT NOT NULL,
              answer    TEXT NOT NULL,
              embedding BLOB
          )
          ''')

c.execute('''
          CREATE TABLE conversations
          (
              id             INTEGER PRIMARY KEY AUTOINCREMENT,
              session_id     TEXT,
              timestamp      TEXT,
              user_message   TEXT,
              bot_reply      TEXT,
              matched_faq_id INTEGER,
              confidence     REAL
          )
          ''')

conn.commit()

# --- تحميل نموذج متعدد اللغات -------------------------------------
print("🔄 تحميل النموذج اللغوي متعدد اللغات...")
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# --- بيانات الأسئلة والأجوبة (عربية + إنجليزية) -------------------
data = [
    # --- أسئلة بالعربية ---
    ("ما هي متطلبات القبول في الجامعة؟",
     "يجب على المتقدمين الحصول على شهادة الإعدادية واستيفاء الحد الأدنى من الدرجات المطلوبة."),

    ("مساء الخير",
     "مساء النور."),

    ("صباح الخير",
     "صباح النور."),

    ("مرحبا",
     "اهلا وسهلا بيك."),

    ("كيف يمكنني التسجيل في المواد الدراسية؟",
     "يمكنك التسجيل عبر البوابة الإلكترونية للطلبة باستخدام رقمك الجامعي وكلمة المرور."),

    ("متى يبدأ الفصل الدراسي؟",
     "يبدأ الفصل الدراسي عادة في شهر أيلول للفصل الأول وشهر شباط للفصل الثاني."),

    ("كيف يمكنني إعادة تعيين كلمة مرور البوابة الإلكترونية؟",
     "يمكنك إعادة تعيين كلمة المرور من خلال الضغط على 'نسيت كلمة المرور' في صفحة الدخول أو التواصل مع الدعم الفني."),

    ("ما هي الرسوم الدراسية للطلبة الدوليين؟",
     "تختلف الرسوم الدراسية حسب البرنامج الدراسي، يمكن مراجعة موقع القبولات للاطلاع على التفاصيل."),

    ("كيف يمكنني التواصل مع شعبة التسجيل؟",
     "يمكنك التواصل عبر البريد الإلكتروني registrar@university.edu أو عبر الهاتف +964-123-4567."),

    # --- أمثلة إنجليزية (تبقى مفيدة للنموذج) ---
    ("What are the admission requirements for undergraduate programs?",
     "Applicants must have a high school diploma and meet the minimum grade requirements set by the university."),

    ("How can I register for courses?",
     "You can register for courses online through the student portal using your university ID and password.")
]

# --- إنشاء Embeddings لكل سؤال ------------------------------------
questions = [q for q, _ in data]
print("🧠 توليد Embeddings للأسئلة...")
embeddings = model.encode(questions, convert_to_numpy=True, show_progress_bar=True)

# --- إدخال البيانات إلى قاعدة البيانات ----------------------------
for (q, a), emb in zip(data, embeddings):
    c.execute("INSERT INTO faqs (question, answer, embedding) VALUES (?, ?, ?)",
              (q, a, emb.tobytes()))

conn.commit()
conn.close()

print("\n✅ تم إنشاء قاعدة البيانات 'faqs.db' بنجاح وتعبئتها بأسئلة عربية وإنجليزية.")
