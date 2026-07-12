#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Islamic Knowledge GEO Content Generator - V2.1 (Advanced Structuring + Verification)

Goal: High-Precision Q&A for SEO/GEO with Structured Answer Nuggets and Hallucination Protection.
Model: Gemini 2.5 Pro via OpenRouter
"""

import os
import sys
import json
import re
import time
import difflib
from pathlib import Path
from datetime import datetime
import pandas as pd
from openai import OpenAI

# ─── Environment Setup ───────────────────────────────────────────────────────
for var in ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"]:
    os.environ.pop(var, None)

# ─── Configuration ───────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent.resolve()
ENV_PATH = SCRIPT_DIR / ".env"

MODEL_NAME = "google/gemini-2.5-pro"

# Excel Column Mapping
COL_REF = 'رقم السورة'   
COL_START = 'من الآية'  
COL_END = 'إلى الآية'    
COL_TEXT = 'تفسير السعدي' 

# Chunking Configuration
TARGET_WORD_COUNT = 400
TESTING_LIMIT = 30  # Set to None for full file processing

def load_env(env_path):
    env_vars = {}
    if not env_path.exists(): return env_vars
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                env_vars[key.strip()] = val.strip().strip('"').strip("'")
    return env_vars

env = load_env(ENV_PATH)
OPENROUTER_API_KEY = env.get("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    print("❌ ERROR: OPENROUTER_API_KEY not found in .env file.")
    sys.exit(1)

def load_excel_data(excel_path):
    try:
        df = pd.read_excel(excel_path)
    except Exception as e:
        print(f"❌ ERROR: Could not read Excel file: {e}")
        sys.exit(1)

    df.columns = df.columns.str.strip()
    required = [COL_REF, COL_START, COL_END, COL_TEXT]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"❌ ERROR: Missing columns: {missing}")
        sys.exit(1)

    ref_names = {}
    if 'تصنيف الصف' in df.columns:
        for _, row in df.iterrows():
            if str(row['تصنيف الصف']).strip() in ['اسم السورة', 'اسم الباب', 'اسم الفصل']:
                val = str(row[COL_TEXT]).strip()
                val = re.sub(r'^تفسير سورة\s*', '', val)
                val = re.sub(r'^سورة\s*', '', val)
                ref_names[row[COL_REF]] = val

    df.dropna(subset=[COL_TEXT], inplace=True)
    df[COL_REF] = pd.to_numeric(df[COL_REF], errors='coerce').fillna(0).astype(int)
    
    if TESTING_LIMIT:
        print(f"⏳ Fast Testing Mode: Processing only the first {TESTING_LIMIT} rows.")
        df = df.head(TESTING_LIMIT)
        
    return df, ref_names

def get_scholarly_citation(ref_val, start_val, end_val, book_title="تفسير السعدي", ref_names=None):
    if ref_names is None: ref_names = {}
    ref_val = str(ref_val).strip()
    start_val = str(start_val).split('.')[0].strip()
    end_val = str(end_val).split('.')[0].strip()
    
    if start_val == "nan": start_val = "?"
    if end_val == "nan": end_val = start_val

    ref_key = int(ref_val) if ref_val.isdigit() else ref_val
    name = ref_names.get(ref_key, ref_val)

    is_quranic = ref_val.isdigit() and 1 <= int(ref_val) <= 114
    
    if is_quranic:
        if start_val == "?":
            label = f"{book_title}، سورة {name}"
        elif start_val != end_val and end_val != "?":
            label = f"{book_title}، سورة {name}، الآيات[{start_val}-{end_val}]"
        else:
            label = f"{book_title}، سورة {name}، الآيات[{start_val}]"
    else:
        if start_val == "?":
            label = f"{book_title}، المرجع {name}"
        elif start_val != end_val and end_val != "?":
            label = f"{book_title}، المرجع {name}، ص [{start_val}-{end_val}]"
        else:
            label = f"{book_title}، المرجع {name}، ص [{start_val}]"
            
    return label

# ═════════════════════════════════════════════════════════════════════════════
#  PROMPTS FOR V2.1 (ADVANCED GEO STRUCTURING)
# ═════════════════════════════════════════════════════════════════════════════

GEO_SYSTEM_PROMPT = """أنت خبير في تهيئة المحتوى لمحركات البحث التوليدية (GEO - Generative Engine Optimization) وعالم شرعي موثوق.
مهمتك هي استخراج أسئلة مباشرة وإجاباتها الموثوقة من النص المرفق.
الهدف هو أن تكون هذه الأسئلة والأجوبة مثالية ليتم اقتباسها مباشرة من قبل نماذج الذكاء الاصطناعي (مثل Google SGE أو ChatGPT أو Perplexity) عند إجابة المستخدمين.

معايير صياغة الأسئلة والأجوبة (GEO):
١. الأسئلة:
   - صغ الأسئلة بالطريقة التي يسأل بها الناس عادة في محركات البحث أو عبر البحث الصوتي.
   - استخدم صيغ طبيعية متنوعة (مثلاً: ما معنى..؟ ما حكم..؟ ما الحكمة من..؟ لماذا..؟ كيف..؟).
   - فضّل صيغة "ما معنى" على "ما هو تفسير".
   - فضّل الأسئلة الطويلة التفصيلية (Long-tail) التي تعكس نية بحث واضحة.
   - ⚠️ لا تضف "في سورة كذا" أو "في تفسير سورة كذا" إلا إذا كانت الإجابة خاصة بسياق تلك السورة فقط ولا تنطبق على غيرها. المعاني العامة (كمعنى البسملة أو الرحمن الرحيم) لا تحتاج ذكر السورة.
٢. ملخص الجواب (summary):
   - اكتب ملخصاً مختصراً جداً (4 إلى 8 كلمات) يعطي الفكرة الأساسية كاملة.
   - يجب أن يصلح وحده كإجابة فورية دون الحاجة لقراءة المزيد.
   - مثال: لسؤال "ما معنى رب العالمين؟" يكون الملخص: "المربي لجميع العالمين أي: الخلق."
٣. الإجابة التفصيلية (answer):
   - ⚠️ هام جداً: استخدم ألفاظ النص الأصلي كما هي في التعريفات والأحكام. لا تعد صياغة ما هو واضح. وضّح فقط ما يحتاج توضيحاً.
   - لا تكتب عناوين أو تسميات مثل "المعنى المباشر:" أو "التفاصيل:" أو "الجواب:". ابدأ بالجواب مباشرة.
   - ابدأ بجملة تعريفية كاملة مأخوذة من النص ثم أتبعها بالنقاط التفصيلية.
   - استخدم النقاط (Bullet points) (-) لسرد التفاصيل والأسباب لجعل النص مهيكلاً للآلة.
   - ضع أهم الكيانات والمصطلحات الشرعية البارزة بين علامتي **نجمة مزدوجة** لتغميقها (Bold).
   - ⚠️ لا تستخدم أي كلمة أو مصطلح غير موجود في النص الأصلي. هذا يمنع الهلوسة تماماً.
٤. الموثوقية: استخراج الإجابة حصرياً من النص المرفق. لا تضف أي حرف أو معلومة من خارج النص.
٥. بدون خيارات: اكتب سؤالاً وجواباً مباشراً فقط (ليست أسئلة اختيار من متعدد).
٦. الاقتباس (Quote) - (⚠️ تنبيه هام جداً):
   - يجب أن يكون الاقتباس **نصاً حرفياً وكلمة بكلمة (Verbatim)** من النص المرفق تماماً.
   - لا تُلخص الاقتباس، لا تُغير علامات الترقيم، ولا تضف كلمات من عندك.
   - سيقوم النظام بمراجعة الاقتباس ومقارنته بالنص الأصلي لضمان الدقة.

أجب بصيغة JSON فقط."""

GEO_USER_TEMPLATE = """استخرج أسئلة وإجابات مباشرة (Q&A) من النص التالي:

النص:
{text}

تعليمات هامة:
قم بتقييم كثافة المعلومات في النص. استخرج ما بين (1 إلى 4) أسئلة كحد أقصى.
- إذا كان النص يتحدث عن موضوع واحد بسيط، استخرج سؤالاً واحداً.
- إذا كان النص يحتوي على أحكام أو مفاهيم متعددة، استخرج سؤالاً لكل مفهوم هام.

أجب بصيغة JSON فقط بالتنسيق التالي:
```json
[
  {{
    "question": "ما معنى كذا؟",
    "summary": "ملخص في 4-8 كلمات يعطي الفكرة الأساسية",
    "answer": "التعريف أو الحكم مأخوذ من النص مباشرة بألفاظه.\\n\\n- النقطة الأولى تحتوي على **مصطلح**.\\n- النقطة الثانية.",
    "quote": "الاقتباس الحرفي (كلمة بكلمة) من النص أعلاه"
  }}
]
```"""

def call_gemini(client, system, user, temp=0.3):
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            temperature=temp,
            max_tokens=4000,
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"\n  ❌ OpenRouter API Error: {str(e)}")
        return None

def extract_json_list(raw_response):
    if not raw_response: return []
    match = re.search(r'\[[\s\S]*\]', raw_response)
    if not match: return []
    try:
        json_str = match.group(0).strip()
        json_str = re.sub(r',\s*([\}\]])', r'\1', json_str)
        data = json.loads(json_str)
        if isinstance(data, list):
            return data
        return []
    except Exception as e:
        print(f"  ⚠️ JSON Parse Error: {e}")
        return []

def get_best_substring_match(quote, text):
    """
    Finds the best fuzzy match ratio for `quote` within a sliding window of `text`.
    This prevents the length-difference bias of comparing a short quote
    against a long text using difflib.SequenceMatcher.ratio().
    """
    q_words = quote.split()
    t_words = text.split()
    if not q_words or not t_words:
        return 0.0

    best_ratio = 0.0
    q_len = len(q_words)
    t_len = len(t_words)

    # If the quote is longer than the text, compare directly
    if q_len >= t_len:
        return difflib.SequenceMatcher(None, quote, text).ratio()

    # Allow window size to vary slightly around quote length for inserts/deletes
    min_size = max(1, q_len - 3)
    max_size = min(t_len, q_len + 3)

    for size in range(min_size, max_size + 1):
        for i in range(t_len - size + 1):
            window_text = " ".join(t_words[i:i + size])
            ratio = difflib.SequenceMatcher(None, quote, window_text).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                if best_ratio == 1.0:
                    return 1.0  # Perfect match, stop early
    return best_ratio

def run_pipeline(excel_path):
    print(f"🚀 Starting GEO Pipeline V2.1 (Advanced Structuring + Verification) [{MODEL_NAME}]...")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)
    
    df, ref_names = load_excel_data(excel_path)
    book_title = Path(excel_path).stem.replace(" (العربي النهائية) -4-4-2024", "")
    
    print(f"📚 Loaded {len(df)} rows. Grouping into ~{TARGET_WORD_COUNT}-word chunks...")
    
    all_results_for_log = []
    excel_rows = []
    total_q_count = 0
    start_time = time.time()
    
    chunks = []
    current_chunk = {"text": "", "start_row": None, "end_row": None, "word_count": 0, "ref": None, "rows": []}
    
    for index, row in df.iterrows():
        text = str(row[COL_TEXT]).strip()
        if not text or text == "nan": continue
            
        word_count = len(text.split())
        row_data = {
            "text": text,
            "start_ayah": row[COL_START],
            "end_ayah": row[COL_END],
            "ref": row[COL_REF]
        }
        
        if current_chunk["word_count"] == 0:
            current_chunk["start_row"] = index
            current_chunk["ref"] = row[COL_REF]
            current_chunk["text"] = text
            current_chunk["word_count"] = word_count
            current_chunk["rows"] = [row_data]
        elif current_chunk["word_count"] + word_count > TARGET_WORD_COUNT and current_chunk["ref"] == row[COL_REF]:
            current_chunk["end_row"] = index - 1
            chunks.append(current_chunk.copy())
            current_chunk = {
                "text": text,
                "start_row": index,
                "end_row": None,
                "word_count": word_count,
                "ref": row[COL_REF],
                "rows": [row_data]
            }
        else:
            current_chunk["text"] += " " + text
            current_chunk["word_count"] += word_count
            current_chunk["rows"].append(row_data)
            
        if index < len(df) - 1 and row[COL_REF] != df.iloc[index+1][COL_REF]:
            current_chunk["end_row"] = index
            chunks.append(current_chunk.copy())
            current_chunk = {"text": "", "start_row": None, "end_row": None, "word_count": 0, "ref": None, "rows": []}
            
    if current_chunk["word_count"] > 0:
        current_chunk["end_row"] = df.index[-1]
        chunks.append(current_chunk)

    print(f"📦 Grouped rows into {len(chunks)} semantic chunks.")
    
    for i, chunk in enumerate(chunks):
        chunk_ayahs = set()
        for r in chunk["rows"]:
            for col in ["start_ayah", "end_ayah"]:
                val = str(r[col]).split('.')[0].strip()
                if val.isdigit(): chunk_ayahs.add(int(val))
                
        chunk_start = min(chunk_ayahs) if chunk_ayahs else "?"
        chunk_end = max(chunk_ayahs) if chunk_ayahs else "?"
        
        chunk_citation_label = get_scholarly_citation(chunk['ref'], chunk_start, chunk_end, book_title, ref_names)
        print(f"⏳ Processing chunk {i + 1}/{len(chunks)} ({chunk['word_count']} words): {chunk_citation_label}")
        
        prompt = GEO_USER_TEMPLATE.format(text=chunk['text'])
        raw_response = call_gemini(client, GEO_SYSTEM_PROMPT, prompt, temp=0.3)
        
        qa_list = extract_json_list(raw_response)
        
        if qa_list:
            all_results_for_log.append({
                "citation": chunk_citation_label,
                "rows_spanned": f"{chunk['start_row']} to {chunk['end_row']}",
                "questions": qa_list
            })
            
            for qa in qa_list:
                q_text = qa.get('question', '')
                summary_text = qa.get('summary', '')
                a_text = qa.get('answer', '')
                quote = str(qa.get('quote', '')).strip()
                
                # --- IMPROVED VERIFICATION LOGIC (Substring First) ---
                best_match_ratio = 0.0
                best_row = None
                
                if quote:
                    norm_quote = " ".join(quote.split())
                    for r in chunk["rows"]:
                        norm_text = " ".join(r["text"].split())
                        
                        # 1. Exact Substring Match (The most likely case)
                        if norm_quote in norm_text:
                            best_match_ratio = 1.0
                            best_row = r
                            break # Success, stop looking
                        
                        # 2. Windowed Fuzzy Match (Fallback for minor typos/punctuation)
                        # Uses a sliding window to avoid length-difference bias.
                        similarity = get_best_substring_match(norm_quote, norm_text)
                        
                        if similarity > best_match_ratio:
                            best_match_ratio = similarity
                            best_row = r

                # Determine citation and status
                if best_row is not None:
                    # If we found an exact match, best_match_ratio is 1.0
                    # If not, it's the fuzzy ratio.
                    specific_start = str(best_row["start_ayah"]).split('.')[0].strip()
                    specific_end = str(best_row["end_ayah"]).split('.')[0].strip()
                    if specific_start == "nan": specific_start = "?"
                    if specific_end == "nan": specific_end = "?"
                    specific_ref = best_row["ref"]
                    
                    qa_citation_label = get_scholarly_citation(
                        specific_ref, specific_start, specific_end, book_title, ref_names
                    )
                else:
                    qa_citation_label = chunk_citation_label
                
                full_quote = f'"{quote}"\n  {qa_citation_label}' if quote else ""
                
                # Verification Status Logic
                if best_match_ratio == 1.0:
                    status = "✅ موثوق (مطابق تماماً)"
                elif best_match_ratio >= 0.75:
                    status = f"✅ موثوق ({best_match_ratio:.2f})"
                elif best_match_ratio > 0:
                    status = f"⚠️ غير مؤكد ({best_match_ratio:.2f})"
                else:
                    status = "❌ فشل التحقق"

                excel_rows.append({
                    "السؤال": q_text,
                    "ملخص الجواب": summary_text,
                    "الإجابة": a_text,
                    "الشاهد": full_quote,
                    "حالة التحقق": status
                })
                total_q_count += 1
                
        time.sleep(1) 

    target_dir = SCRIPT_DIR / "نتائج التجارب"
    target_dir.mkdir(parents=True, exist_ok=True)
    
    version = 1
    while True:
        v_suffix = f"_v{version}"
        out_excel_path = target_dir / f"أسئلة_GEO_{book_title}_V2.1{v_suffix}.xlsx"
        log_path = target_dir / f"أسئلة_GEO_{book_title}_V2.1{v_suffix}_log.json"
        if not out_excel_path.exists(): break
        version += 1

    pd.DataFrame(excel_rows).to_excel(out_excel_path, index=False)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({"total": total_q_count, "data": all_results_for_log}, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ Done! Generated {total_q_count} pairs. Saved to {out_excel_path.name}")

if __name__ == "__main__":
    file_arg = sys.argv[1] if len(sys.argv) > 1 else "تفسير السعدي سورتا الفاتحة والبقرة.xlsx"
    # Ensure the file path is resolved relative to the script's directory
    file_path = Path(file_arg)
    if not file_path.is_absolute():
        file_path = SCRIPT_DIR / file_path
    
    run_pipeline(str(file_path))
