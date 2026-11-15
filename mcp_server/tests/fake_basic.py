import os
from pydantic import BaseModel
from rs_tool_contracts.models import Envelope
from rs_tool_contracts.protocol import Operation


class Request(BaseModel):
    pass


class Result(BaseModel):
    pid: int


def one(request, assets, run_id, cancel):
    return Envelope[Result](tool_id="fixture_read_one", run_id=run_id, result=Result(pid=os.getpid()))


def two(request, assets, run_id, cancel):
    return Envelope[Result](tool_id="fixture_read_two", run_id=run_id, result=Result(pid=os.getpid()))


ONE = Operation("fixture_read_one", "One", "Test", Request, Envelope[Result], one, True)
TWO = Operation("fixture_read_two", "Two", "Test", Request, Envelope[Result], two, True)
