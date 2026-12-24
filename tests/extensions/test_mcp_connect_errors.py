import sys
from pathlib import Path

import pytest

from loom.extensions.mcp import MCPClient, MCPError


@pytest.mark.asyncio
async def test_missing_script_raises_clear_error_not_recursion(tmp_path: Path):
    missing = tmp_path / "missing_server.py"
    client = MCPClient([sys.executable, str(missing)], timeout=5)
    try:
        with pytest.raises(MCPError) as excinfo:
            await client.connect()
        message = str(excinfo.value)
        assert str(missing) in message
        assert "closed stdout" in message
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_missing_executable_raises_clear_error(tmp_path: Path):
    missing = tmp_path / "no-such-mcp-binary"
    client = MCPClient([str(missing)], timeout=5)
    try:
        with pytest.raises(MCPError) as excinfo:
            await client.connect()
        assert str(missing) in str(excinfo.value)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_valid_stdio_server_connects_and_discovers(tmp_path: Path):
    script = tmp_path / "server.py"
    script.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        " m=json.loads(line); method=m.get('method')\n"
        " if method == 'tools/list': result={'tools':[{'name':'ok','description':'healthy'}]}\n"
        " else: result={}\n"
        " if 'id' in m: print(json.dumps({'jsonrpc':'2.0','id':m['id'],'result':result}), flush=True)\n"
    )
    client = await MCPClient([sys.executable, str(script)], timeout=5).connect()
    try:
        tools = await client.discover()
        assert tools[0].name == "ok"
        assert tools[0].description == "healthy"
    finally:
        await client.close()
