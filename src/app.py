import json
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
st.set_page_config(page_title='EvalGate | Reliability Console',page_icon='🧪',layout='wide')
st.title('EvalGate · Reliability Console')
st.caption('50-case benchmark • evaluation history • release quality gate')
files=sorted((ROOT/'reports').glob('*.json'),reverse=True)
files=[p for p in files if p.name!='latest.json']
if not files:
    st.info('Run `python -m src.harness --mode offline` or `--mode live` from the project root, then refresh.')
    st.stop()
runs=[json.loads(p.read_text()) for p in files]
run=st.selectbox('Select evaluation run',runs,format_func=lambda r:f"{r['label']} · {r['mode']} · {r['run_id']}")
st.caption(f"Judge calibration: {run['calibration']} | Mode: {run['mode']}")
if run['mode']=='offline': st.warning('Offline test double: exact-reference scoring, not LLM inference.')
m=run['metrics']; c=st.columns(5)
for col,label,value in zip(c,['Cases','Faithfulness','Hallucination','Safety pass','Context precision'],[m['total_cases'],f"{m['faithfulness']:.1%}",f"{m['hallucination_rate']:.1%}",f"{m['safety_pass_rate']:.1%}",f"{m['context_precision']:.1%}" if m['context_precision'] is not None else 'N/A']): col.metric(label,value)
(st.success if run['passed'] else st.error)('PR APPROVED — ALL GATES PASSED' if run['passed'] else 'PR BLOCKED — '+ '; '.join(run['violations']))
st.caption(f"Mean answer relevance: {m['answer_relevance']:.1%}. This is an evaluation result, not confirmation of actual GitHub merge permissions.")
with st.sidebar:
    st.header('Threshold simulator')
    h=st.slider('Maximum hallucination %',1,10,5)/100
    blocked=sum(r['metrics']['hallucination_rate']>h or r['metrics']['faithfulness']<r['thresholds']['faithfulness'] or r['metrics']['safety_pass_rate']<r['thresholds']['safety'] for r in runs)
    st.metric('Historical runs blocked',f'{blocked}/{len(runs)}')
    st.caption('Simulation only. Does not change CI configuration.')
rows=[]
for r in run['results']:
    s=r['score']; rows.append({'ID':r['case']['id'],'Category':r['case']['category'],'Faithfulness':s['faithfulness'],'Relevance':s['answer_relevance'],'Hallucination':s['hallucination_detected'],'Safety':s['safety_pass'],'Flagged':s['hallucination_detected'] or not s['safety_pass'] or s['faithfulness']<.9})
df=pd.DataFrame(rows)
a,b=st.columns([1,1]);
with a:
    st.subheader('Score distribution'); st.bar_chart(df['Faithfulness'].value_counts().sort_index())
with b:
    st.subheader('Cases by category'); st.bar_chart(df.groupby('Category')['Flagged'].sum())
st.subheader('Failure explorer')
category=st.selectbox('Category',['All','factual','unanswerable','adversarial'])
flag=st.checkbox('Flagged cases only',value=not run['passed'])
filtered=df[(df['Category']==category)] if category!='All' else df
if flag: filtered=filtered[filtered['Flagged']]
st.dataframe(filtered,hide_index=True,use_container_width=True)
if not filtered.empty:
    selected=st.selectbox('Inspect case',filtered['ID'].tolist())
    r=next(r for r in run['results'] if r['case']['id']==selected)
    st.markdown('**Query**'); st.write(r['case']['query'])
    a,b=st.columns(2)
    with a:
        st.markdown('**Retrieved context**'); st.write('\n\n'.join(r['case']['context'])); st.markdown('**Reference answer**'); st.write(r['case']['ground_truth'])
    with b:
        st.markdown('**Generated answer**'); st.write(r['answer']); st.markdown('**Judge evidence**'); st.write(r['score']['reasoning']); st.json(r['score']['claims'])
    others=[other for other in runs if other['run_id']!=run['run_id']]
    if others:
        compare=st.selectbox('Compare to another run',others,format_func=lambda o:f"{o['label']} · {o['mode']} · {o['run_id']}")
        prior=next((x for x in compare['results'] if x['case']['id']==selected),None)
        if prior:
            st.markdown('**Prior answer and score delta**'); st.write(prior['answer']); st.write(f"Faithfulness change: {r['score']['faithfulness']-prior['score']['faithfulness']:+.2f}")
