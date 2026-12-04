# 포켓몬 문서 RAG 대시보드 — rag.py · analysis.py 의 함수 결과를 보여 준다
import os
import sys
import tempfile

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analysis
import rag

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
from check import run_cases  # noqa: E402

GROUP = '10조'  # 조 번호
SIX = [s for s in analysis.STATS if s != '총합']

st.set_page_config(page_title='포켓몬 문서 RAG', layout='wide')
st.title('포켓몬 문서 RAG')


@st.cache_data
def base_pages():
    return rag.load_pdfs(os.path.join(ROOT, 'docs', 'pdf'))


@st.cache_data
def pokemon():
    return analysis.load_data(os.path.join(ROOT, 'data', 'pokemon.csv'))


def uploaded_pages(files):
    # 올린 PDF 도 load_pdfs 와 같은 규칙으로 읽는다
    pages = []
    for f in files:
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, os.path.basename(f.name)), 'wb') as out:
                out.write(f.getvalue())
            try:
                pages += rag.load_pdfs(folder)
            except Exception as e:
                st.sidebar.error(f'{f.name} 을 읽지 못했습니다: {e}')
    return pages


def radar(series, labels):
    fig = go.Figure()
    for name, values in series.items():
        fig.add_trace(go.Scatterpolar(r=list(values) + [values[0]], theta=labels + [labels[0]],
                                      name=name, fill='toself'))
    fig.update_layout(margin=dict(l=80, r=80, t=40, b=30), legend=dict(orientation='h'))
    return fig


def find_stat(question):
    for s in ['특수공격', '특수방어', 'HP', '공격', '방어', '스피드', '총합']:
        if s in question:
            return s
    if any(w in question for w in ['빠르', '빨라', '속도']):
        return '스피드'
    if '체력' in question:
        return 'HP'
    return '총합'


def find_type(question):
    found = []
    for t in analysis.TYPES:
        if t in ['물', '풀', '독', '땅', '악']:
            hits = [question.find(w) for w in [t + '타입', t + ' 타입'] if w in question]
        else:
            hits = [question.find(t)] if t in question else []
        if hits:
            found.append((min(hits), t))
    return min(found)[1] if found else None


def answer_check(question):
    df, stat = pokemon(), find_stat(question)
    names = analysis.find_pokemon(df, question)
    if names:
        for name in names:
            row = df[df['이름'] == name].iloc[0]
            rank = analysis.stat_rank(df, name, stat)
            st.markdown(f'**{name}**')
            a, b, c = st.columns(3)
            a.metric(stat, int(row[stat]))
            b.metric('순위', f"{rank['순위']}위")
            c.metric('상위%', f"{rank['상위%']}%")
            st.plotly_chart(radar({name: [int(row[s]) for s in SIX]}, SIX), key=f'radar_{name}')
        return
    t = find_type(question)
    if t:
        mean = analysis.type_stat_mean(df, stat)[t]
        total = analysis.stat_stats(df, stat)['평균']
        a, b, c = st.columns(3)
        a.metric(f'{t} 타입 포켓몬', f"{int(analysis.type_counts(df)[t])}종")
        b.metric(f'{t} {stat} 평균', f'{mean:.1f}')
        c.metric(f'전체 {stat} 평균', f'{total:.1f}')
        st.plotly_chart(radar({f'{t} 평균': [float(analysis.type_stat_mean(df, s)[t]) for s in SIX],
                               '전체 평균': [analysis.stat_stats(df, s)['평균'] for s in SIX]}, SIX),
                        key='radar_type')
        top = df[(df['타입1'] == t) | (df['타입2'] == t)].sort_values(stat, ascending=False, kind='stable').head(5)
        st.markdown(f'**{t} 타입 {stat} 상위 5**')
        st.dataframe(top[['이름', '구분', stat]], hide_index=True)
        return
    st.info('질문에서 포켓몬 이름이나 타입 이름(예: 드래곤 타입)을 찾지 못했습니다.')


# 옆 메뉴 — PDF 올리기
files = st.sidebar.file_uploader('PDF 올리기', type='pdf', accept_multiple_files=True)
pages = base_pages() + uploaded_pages(files or [])
chunks = rag.make_chunks(pages)
index = rag.build_index(chunks)
st.sidebar.write(f"검색 대상: PDF {len({p['file'] for p in pages})}개 · {len(pages)}쪽 · 청크 {len(chunks)}개")

tab_chat, tab_doc, tab_stat, tab_test = st.tabs(['채팅 RAG', '문서와 청크', '전체 통계', '자체 테스트'])

with tab_chat:
    typed = st.chat_input('질문을 입력하세요')
    if typed:
        st.session_state['question'] = typed
    question = st.session_state.get('question')
    if question:
        st.chat_message('user').write(question)
        left, right = st.columns([3, 2])
        with left:
            results = rag.search(index, question)
            st.subheader('① 검색한 청크 3개')
            st.dataframe(pd.DataFrame([{'순위': n, '출처': f"{r['chunk']['file']} p.{r['chunk']['page']}",
                                        '청크 id': r['chunk']['id'], '점수': f"{r['score']:.4f}",
                                        '내용': r['chunk']['text']}
                                       for n, r in enumerate(results, start=1)]), hide_index=True)
            st.subheader('② RAG 프롬프트')
            st.code(rag.build_prompt(question, results), language=None, wrap_lines=True)
        with right:
            st.subheader('③ 정답 확인 (CSV)')
            answer_check(question)

with tab_doc:
    names = list(dict.fromkeys(p['file'] for p in pages))
    rows = [{'PDF': n, '쪽 수': sum(p['file'] == n for p in pages),
             '청크 수': sum(c['file'] == n for c in chunks)} for n in names]
    rows.append({'PDF': '전체', '쪽 수': len(pages), '청크 수': len(chunks)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    a, b = st.columns([3, 1])
    name = a.selectbox('문서', names)
    page_no = b.selectbox('쪽', [p['page'] for p in pages if p['file'] == name])
    st.markdown('**추출한 글**')
    st.write(next(p['text'] for p in pages if p['file'] == name and p['page'] == page_no))
    st.markdown('**청크**')
    st.table(pd.DataFrame([{'청크 id': c['id'], '글자 수': len(c['text']), '내용': c['text']}
                           for c in chunks if c['file'] == name and c['page'] == page_no]))
    n_rows, n_cols = index['matrix'].shape
    st.write(f'색인: 청크 {n_rows}개 × 글자 조각 {n_cols}종')

with tab_stat:
    df = pokemon()
    a, b, c, d = st.columns(4)
    a.metric('포켓몬 수', f'{len(df):,}')
    b.metric('타입이 하나인 포켓몬 수', int(df['타입2'].isna().sum()))
    c.metric('총합 평균', analysis.stat_stats(df, '총합')['평균'])
    d.metric('공격과 방어의 상관계수', analysis.stat_corr(df, '공격', '방어'))

    left, right = st.columns(2)
    kinds = df['구분'].value_counts()
    left.plotly_chart(px.pie(names=kinds.index, values=kinds.values, hole=0.5, title='구분 비율'),
                      key='donut')
    counts = analysis.type_counts(df)
    tree = px.treemap(names=counts.index, parents=[''] * len(counts), values=counts.values, title='타입별 수')
    tree.update_traces(textinfo='label+value')
    right.plotly_chart(tree, key='treemap')

    left, right = st.columns(2)
    means = analysis.type_stat_mean(df, '총합')
    overall = analysis.stat_stats(df, '총합')['평균']
    fig = radar({'타입 평균': [float(v) for v in means.values], '전체 평균': [overall] * len(means)},
                list(means.index))
    fig.update_layout(title='타입 평균 대 전체 평균 (총합)', margin=dict(t=60))
    left.plotly_chart(fig, key='radar_all')
    right.plotly_chart(px.scatter(df, x='공격', y='방어', hover_name='이름', title='공격 · 방어', opacity=0.6),
                       key='scatter')

with tab_test:
    if st.button('자체 테스트 실행'):
        result = run_cases(rag, analysis, ROOT)
        st.subheader(f"{sum(r['ok'] for r in result)}/{len(result)} 통과")
        st.dataframe(pd.DataFrame([{'번호': r['no'], '단계': r['stage'], '확인하는 것': r['what'],
                                    '실제 결과': r['got'], '판정': '통과' if r['ok'] else '실패'}
                                   for r in result]), hide_index=True, height=460)

st.divider()
st.caption(GROUP)
