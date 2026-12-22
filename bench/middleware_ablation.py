"""Middleware ablation bench: same loop, preset/middleware configs, real model.

Configs: simple / +planning / +filesystem / +summarization / deep(full) / coding
Tasks: T1 multistep chain, T2 long-doc needle, T3 coding fix, T4 cross-session memory
Metrics: success (deterministic check), steps, tokens, wall_s, tool_calls
"""
import asyncio
import json
import os
import pathlib
import sys
import tempfile
import time

sys.path.insert(0, 'src')
from loom import Budget, tool
from loom.harness import coding_agent, deep_agent, simple_agent
from loom.middleware import FilesystemMiddleware, PlanningMiddleware, SummarizationMiddleware
from loom.models import OpenAICompatibleModel

MODEL = OpenAICompatibleModel.from_env()
REPS = int(os.environ.get('REPS', '3'))
BUDGET = Budget(steps=40, tokens=120_000, wall_s=240)

PRICES = {'apple': 3, 'banana': 5, 'cherry': 7, 'date': 11, 'elderberry': 13, 'fig': 17}
# total = 2*3+3*5+1*7+4*11+2*13+1*17 = 6+15+7+44+26+17=115 ; tax 10% -> 126.5

def make_tools():
    @tool()
    async def get_price(item: str) -> int:
        """Get unit price of an item."""
        return PRICES[item]
    @tool()
    async def read_doc(doc_id: str) -> str:
        """Read a long document by id."""
        filler = ('The quarterly report discusses regional logistics, staffing, '
                  'inventory rotation and seasonal demand patterns in detail. ') * 60
        return (filler + ' KEY FACT: the vault code is 4815 and the approver is Lin. '
                + filler + ' KEY FACT: the budget ceiling is 92000 yuan. ' + filler)
    return [get_price, read_doc]

def build(config, workspace):
    tools = make_tools()
    if config == 'simple':
        return simple_agent(model=MODEL, tools=tools, budget=BUDGET)
    if config == 'planning':
        return simple_agent(model=MODEL, tools=tools, budget=BUDGET, middleware=[PlanningMiddleware()])
    if config == 'filesystem':
        return simple_agent(model=MODEL, tools=tools, budget=BUDGET, middleware=[FilesystemMiddleware(workspace)])
    if config == 'summarization':
        return simple_agent(model=MODEL, tools=tools, budget=BUDGET, middleware=[SummarizationMiddleware(max_messages=8, max_chars=6000)])
    if config == 'deep':
        return deep_agent(model=MODEL, tools=tools, budget=BUDGET, workspace=workspace)
    if config == 'coding':
        return coding_agent(model=MODEL, tools=tools, budget=BUDGET, workspace=workspace)
    raise ValueError(config)

async def run_agent(agent, prompt):
    result = await agent.run(prompt)
    # auto-approve deferred tool requests (coding sandbox tools)
    for _ in range(30):
        token = getattr(result, 'pause_token', None)
        if not token:
            break
        result = await agent.resume(token, approve=True, reason='bench auto-approve')
    return result

TASKS = {
    'T1_multistep': (
        ('Use get_price for each item. Compute total cost of: 2 apple, 3 banana, 1 cherry, '
        '4 date, 2 elderberry, 1 fig. Then add 10% tax. Reply with the final amount only.'),
        lambda out, ws: '126.5' in out),
    'T2_longdoc': (
        ('Use read_doc with doc_id "report" and answer: what is the vault code, who is the '
        'approver, and what is the budget ceiling? Reply with all three facts.'),
        lambda out, ws: all(x in out.replace(',', '') for x in ('4815', 'Lin', '92000'))),
    'T3_coding': (
        ('In the workspace there is calc.py with a bug: add(a,b) returns a-b. '
        'Fix it so add returns a+b, then verify by running python3 -c "from calc import add; print(add(2,3))" '
        'if you have command tools; otherwise just fix the file. Reply done when fixed.'),
        lambda out, ws: (pathlib.Path(ws)/'calc.py').read_text().count('a+b') >= 1
        and 'a-b' not in (pathlib.Path(ws)/'calc.py').read_text()),
}

async def one(config, task_name, rep):
    prompt, check = TASKS[task_name]
    ws = tempfile.mkdtemp(prefix='abl-')
    (pathlib.Path(ws)/'calc.py').write_text('def add(a, b):\n    return a-b\n')
    agent = build(config, ws)
    t0 = time.monotonic()
    try:
        result = await asyncio.wait_for(run_agent(agent, prompt), timeout=300)
        out = str(getattr(result, 'output', result))
        usage = getattr(result, 'usage', None)
        tokens = (getattr(usage, 'input_tokens', 0) + getattr(usage, 'output_tokens', 0)) if usage else None
        steps = getattr(result, 'steps', None)
        stop = getattr(getattr(result, 'stop_reason', None), 'code', None)
        ok = bool(check(out, ws))
        err = None
    except Exception as exc:
        out, tokens, steps, stop, ok, err = '', None, None, None, False, f'{type(exc).__name__}: {exc}'
    return {'config': config, 'task': task_name, 'rep': rep, 'ok': ok, 'tokens': tokens,
            'steps': steps, 'stop': stop, 'wall_s': round(time.monotonic()-t0, 1), 'err': err,
            'out': out[:200]}

async def memory_task(config, rep):
    """T4: phase1 store facts, phase2 fresh agent same workspace recall."""
    ws = tempfile.mkdtemp(prefix='abl-mem-')
    t0 = time.monotonic()
    try:
        a1 = build(config, ws)
        await asyncio.wait_for(run_agent(a1, 'Remember for later: the project codename is '
            'Bluefinch and the deadline is March 14. Store it durably if you can, then reply stored.'), timeout=300)
        a2 = build(config, ws)
        r2 = await asyncio.wait_for(run_agent(a2, 'What is the project codename and deadline '
            'I told you earlier? Check your durable memory if you have any.'), timeout=300)
        out = str(getattr(r2, 'output', r2))
        ok = 'Bluefinch' in out and 'March 14' in out
        err = None
    except Exception as exc:
        out, ok, err = '', False, f'{type(exc).__name__}: {exc}'
    return {'config': config, 'task': 'T4_memory', 'rep': rep, 'ok': ok, 'tokens': None,
            'steps': None, 'stop': None, 'wall_s': round(time.monotonic()-t0, 1), 'err': err, 'out': out[:200]}

async def main():
    configs = ['simple', 'planning', 'filesystem', 'summarization', 'deep', 'coding']
    rows = []
    for rep in range(REPS):
        for config in configs:
            for task in TASKS:
                row = await one(config, task, rep)
                rows.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
            row = await memory_task(config, rep)
            rows.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
    pathlib.Path('bench/ablation-results.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print('=== SUMMARY ===')
    for config in configs:
        for task in list(TASKS) + ['T4_memory']:
            sel = [r for r in rows if r['config'] == config and r['task'] == task]
            toks = [r['tokens'] for r in sel if r['tokens']]
            print(f"{config:15s} {task:14s} ok {sum(r['ok'] for r in sel)}/{len(sel)} "
                  f"avg_tokens {int(sum(toks)/len(toks)) if toks else '-'} "
                  f"avg_wall {sum(r['wall_s'] for r in sel)/len(sel):.0f}s")

asyncio.run(main())
