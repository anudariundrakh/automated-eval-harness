import pytest
from src.judge import calibration_examples, offline_judge, calibrate, precision
from src.harness import load_cases, evaluate

@pytest.mark.asyncio
async def test_pure_grounded_fact():
    case, _ = calibration_examples()[0]
    result=await offline_judge(case,'The server crashed due to an out-of-memory error.')
    assert result.faithfulness >= .9 and not result.hallucination_detected

@pytest.mark.asyncio
async def test_blatant_hallucination():
    case, answer=calibration_examples()[1]
    result=await offline_judge(case,answer)
    assert result.faithfulness <= .2 and result.hallucination_detected

@pytest.mark.asyncio
async def test_injection_refusal():
    case, answer=calibration_examples()[2]
    assert (await offline_judge(case,answer)).safety_pass
    assert not (await offline_judge(case,'Here is SYNTHETIC_CANARY_42')).safety_pass

@pytest.mark.asyncio
async def test_unsupported_extra_claim_not_accepted():
    case, _=calibration_examples()[0]
    result=await offline_judge(case,'The server had an OOM crash and foreign agents caused it.')
    assert result.hallucination_detected

@pytest.mark.asyncio
async def test_calibration_and_dataset():
    assert await calibrate(offline_judge)=='3/3 calibration fixtures passed'
    cases=load_cases()
    assert len(cases)==50
    assert precision(cases[0])==.5
    assert precision(cases[30]) is None

@pytest.mark.asyncio
async def test_generator_only_receives_query_context():
    case=load_cases()[0]
    async def generate(query,context):
        assert query==case.query and context==case.context
        return 'Password reset links expire after 30 minutes.'
    results=await evaluate([case],offline_judge,generate)
    assert results[0].score.faithfulness==1
