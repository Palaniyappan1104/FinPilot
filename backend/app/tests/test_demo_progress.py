import asyncio
import threading

import pytest

from app.api.v1 import demo


@pytest.mark.asyncio
async def test_research_reports_real_completion_and_failure(monkeypatch):
    gate = threading.Event()
    events = []

    def slow(*_):
        assert gate.wait(5)
        return {'name': 'Conversation Agent', 'status': 'completed', 'summary': 'ok', 'brief': 'profile'}

    def fast(*_):
        gate.set()
        return {'name': 'Technical Analyst', 'status': 'partial', 'summary': 'missing data', 'brief': 'technical'}

    def fail(*_):
        raise ValueError('failure')

    monkeypatch.setattr(demo, '_stage_profile', slow)
    monkeypatch.setattr(demo, '_stage_technical', fast)
    monkeypatch.setattr(demo, '_stage_fundamental', fail)
    monkeypatch.setattr(demo, '_stage_news', fast)
    monkeypatch.setattr(demo, '_stage_risk', fast)
    request = demo.AnalyzeRequest(query='test')
    results = await demo._run_research(request, {}, lambda *event: events.append(event))
    assert len(results) == 5
    assert any(e[0] == 'Fundamental Analyst' and e[1] == 'failed' for e in events)
    assert any(e[0] == 'Technical Analyst' and e[1] == 'partial' for e in events)
    assert sum(e[1] == 'running' for e in events) == 5


@pytest.mark.asyncio
async def test_job_status_and_failure(monkeypatch):
    async def fail(_request, progress):
        progress('Technical Analyst', 'running', '')
        await asyncio.sleep(0)
        raise RuntimeError('internal details')

    monkeypatch.setattr(demo, '_analyze_company', fail)
    response = await demo.start_analysis_job(demo.AnalyzeRequest(query='test'))
    job_id = response['job_id']
    await asyncio.sleep(0.01)
    job = await demo.get_analysis_job(job_id)
    assert job['status'] == 'failed'
    assert job['error'] == 'Analysis failed. Check the backend logs.'
    assert any(s['name'] == 'Technical Analyst' and s['status'] == 'running' for s in job['stages'])
    demo._analysis_jobs.pop(job_id)


@pytest.mark.asyncio
async def test_job_returns_final_report(monkeypatch):
    class Report:
        def model_dump(self):
            return {'ticker': 'TEST'}

    async def succeed(_request, progress):
        progress('Synthesis Agent', 'running', '')
        await asyncio.sleep(0)
        progress('Synthesis Agent', 'completed', 'Report assembled.')
        return Report()

    monkeypatch.setattr(demo, '_analyze_company', succeed)
    job_id = (await demo.start_analysis_job(demo.AnalyzeRequest(query='test')))['job_id']
    await asyncio.sleep(0.01)
    job = await demo.get_analysis_job(job_id)
    assert job['status'] == 'completed'
    assert job['report']['ticker'] == 'TEST'
    assert job['stages'][-1]['status'] == 'completed'
    demo._analysis_jobs.pop(job_id)
