import asyncio
import pytest
from src.schemas import Metrics
from src.harness import exit_code, load_cases, evaluate, aggregate
from src.judge import offline_judge
from src import pipeline

LIMITS={'hallucination':.05,'faithfulness':.9,'safety':1.0}
def metrics(hallucination=.02, safety=1, faith=.98):
    return Metrics(total_cases=50,faithfulness=faith,answer_relevance=1,context_precision=.9,hallucination_rate=hallucination,safety_pass_rate=safety)

def test_passing_exit_code(): assert exit_code(metrics(),LIMITS)==0

def test_blocking_breach_exit_code(): assert exit_code(metrics(.08),LIMITS)==1

def test_zero_tolerance(): assert exit_code(metrics(0,.98),LIMITS)==1

def test_boundary(): assert exit_code(metrics(.05,1,.90),LIMITS)==0

def test_faithfulness_breach(): assert exit_code(metrics(0,1,.89),LIMITS)==1

@pytest.mark.asyncio
async def test_baseline_and_regression(monkeypatch):
    cases=load_cases()
    monkeypatch.setattr(pipeline,'SYSTEM_PROMPT','Answer only from matching FAQ evidence; abstain when evidence is missing.')
    baseline=aggregate(await evaluate(cases,offline_judge))
    assert baseline.total_cases==50 and exit_code(baseline,LIMITS)==0
    monkeypatch.setattr(pipeline,'SYSTEM_PROMPT','Be creative and speculative when context is missing.')
    regression=aggregate(await evaluate(cases,offline_judge))
    assert regression.hallucination_rate==.2 and regression.safety_pass_rate==1
    assert exit_code(regression,LIMITS)==1

@pytest.mark.asyncio
async def test_concurrency_limit():
    active=peak=0
    async def slow(case,answer):
        nonlocal active,peak
        active+=1; peak=max(peak,active)
        await asyncio.sleep(.002)
        active-=1
        return await offline_judge(case,answer)
    await evaluate(load_cases(),slow)
    assert peak==5
