# 문서 RAG 의 다섯 단계 (규칙: docs/rag_rules.md)
import os
import unicodedata

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer


# 1단계 — 문서 읽기
def load_pdfs(folder):
    names = [(unicodedata.normalize('NFC', f), f) for f in os.listdir(folder) if f.lower().endswith('.pdf')]
    pages = []
    for name, real in sorted(names):
        reader = PdfReader(os.path.join(folder, real))
        for no, page in enumerate(reader.pages, start=1):
            text = ' '.join((page.extract_text() or '').split())
            pages.append({'file': name, 'page': no, 'text': text})
    return pages


# 2단계 — 청크 나누기 (쪽 안에서만 300글자씩, 50글자 겹침)
def make_chunks(pages, size=300, overlap=50):
    chunks = []
    for p in pages:
        text, start, n = p['text'], 0, 1
        stem = os.path.splitext(p['file'])[0]
        while start < len(text):
            chunks.append({'id': f"{stem}-p{p['page']}-{n}", 'file': p['file'],
                           'page': p['page'], 'text': text[start:start + size]})
            if start + size >= len(text):
                break
            start += size - overlap
            n += 1
    return chunks


# 3단계 — 색인 만들기 (글자 2개 단위 TF-IDF)
def build_index(chunks):
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 2))
    matrix = vectorizer.fit_transform([c['text'] for c in chunks])
    return {'vectorizer': vectorizer, 'matrix': matrix, 'chunks': chunks}


# 4단계 — 검색 (코사인 유사도 상위 k개)
def search(index, question, k=3):
    q = index['vectorizer'].transform([question])
    scores = (index['matrix'] @ q.T).toarray().ravel()
    order = np.argsort(-scores, kind='stable')[:k]
    return [{'chunk': index['chunks'][i], 'score': round(float(scores[i]), 4)} for i in order]


# 5단계 — 프롬프트 만들기
def build_prompt(question, results):
    lines = ['[시스템] 너는 포켓몬 정보 도우미다.',
             '아래 <자료>에 있는 내용만 근거로 답하라.',
             '자료에 답이 없으면 "제공된 자료에서 찾을 수 없습니다"라고 말하라.',
             '각 문장 끝에 근거 자료 번호를 [1]처럼 붙여라.',
             '',
             '<자료>']
    for n, r in enumerate(results, start=1):
        c = r['chunk']
        lines.append(f"[{n}] ({c['file']} p.{c['page']}) {c['text']}")
    lines += ['</자료>', '', f'[질문] {question}']
    return '\n'.join(lines)
