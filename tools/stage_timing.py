"""Thread-local, exclusive monotonic stage durations; no ROS clock arithmetic."""
from contextlib import contextmanager
from functools import wraps
import threading
import time

_local=threading.local()


@contextmanager
def recording():
    prior=getattr(_local,'state',None)
    state={'durations':{},'stack':[]}
    _local.state=state
    try:
        yield state['durations']
    finally:
        _local.state=prior


@contextmanager
def stage(name):
    state=getattr(_local,'state',None)
    if state is None:
        yield
        return
    frame=[time.monotonic(),0.]
    state['stack'].append(frame)
    try:
        yield
    finally:
        elapsed=time.monotonic()-frame[0]
        state['stack'].pop()
        state['durations'][name]=state['durations'].get(name,0.)+max(0.,elapsed-frame[1])
        if state['stack']:
            state['stack'][-1][1]+=elapsed


def measured(name):
    def decorate(function):
        @wraps(function)
        def call(*args,**kwargs):
            with stage(name):
                return function(*args,**kwargs)
        return call
    return decorate
