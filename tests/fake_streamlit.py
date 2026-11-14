"""Minimal stand-in for the Streamlit API, used ONLY to smoke-run app.py where streamlit is not installed.
It returns widget defaults, can 'click' named buttons and records messages. It does not validate real Streamlit behaviour."""
from __future__ import annotations

import types


class _SS(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


class Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Progress(Ctx):
    def progress(self, *a, **k): return self
    def empty(self): return None


def make(page: str, clicks: set[str] = frozenset(), uploads=None, texts=None):
    m = types.ModuleType("streamlit")
    m.session_state = _SS()
    m.messages = []
    texts = texts or {}

    def opts(o):
        return list(o) if o is not None else []

    def first(options, index=0):
        o = opts(options)
        return o[index] if o else None

    def cache(*a, **k):
        def deco(fn):
            memo = {}
            def w(*args, **kw):
                key = repr((args, sorted(kw.items())))
                if key not in memo:
                    memo[key] = fn(*args, **kw)
                return memo[key]
            return w
        return deco(a[0]) if a and callable(a[0]) else deco

    def msg(kind):
        def f(text="", *a, **k):
            m.messages.append((kind, str(text)))
        return f

    def radio(label, options, index=0, **k):
        if "Navigate" in label:
            return page
        key = k.get("key")
        if key and key in m.session_state and m.session_state[key] in opts(options):
            return m.session_state[key]
        return first(options, index)

    def selectbox(label, options, index=0, **k):
        key = k.get("key")
        o = opts(options)
        if key and key in m.session_state and m.session_state[key] in o:
            return m.session_state[key]
        return o[index] if o else None

    def multiselect(label, options, default=None, **k):
        key = k.get("key")
        if key and key in m.session_state:
            return m.session_state[key]
        return default or []

    def button(label, *a, **k):
        if k.get("disabled"):
            return False
        if k.get("on_click") and label in clicks:
            k["on_click"](*k.get("args", ()))
        return label in clicks

    def text_area(label, *a, **k):
        key = k.get("key")
        return m.session_state.get(key, "") if key else ""

    def columns(spec, **k):
        return [Ctx_widget() for _ in range(spec if isinstance(spec, int) else len(spec))]

    class Ctx_widget(Ctx):
        def __getattr__(self, name):
            return getattr(m, name)

    m.set_page_config = lambda **k: None
    m.cache_resource = cache
    m.cache_data = cache
    m.sidebar = Ctx_widget()
    m.radio = radio

    def segmented_control(label, options, default=None, **k):
        key = k.get("key")
        o = opts(options)
        if key and key in m.session_state and m.session_state[key] in o:
            return m.session_state[key]
        return default if default is not None else (o[0] if o else None)
    m.segmented_control = segmented_control
    m.selectbox = selectbox
    m.multiselect = multiselect
    m.checkbox = lambda label, value=False, **k: (label in clicks) or value
    m.slider = lambda label, mn=0, mx=1, value=None, *a, **k: value if value is not None else mn
    m.number_input = lambda label, mn=0, mx=1, value=None, *a, **k: value if value is not None else mn
    m.text_input = lambda label, value="", **k: texts.get(label, value)
    m.text_area = text_area
    m.button = button
    m.download_button = lambda *a, **k: False
    m.date_input = lambda label, value=None, **k: value
    m.file_uploader = lambda *a, **k: uploads
    m.columns = columns
    m.tabs = lambda names: [Ctx_widget() for _ in names]
    m.expander = lambda *a, **k: Ctx_widget()
    m.container = lambda *a, **k: Ctx_widget()
    m.column_config = types.SimpleNamespace(**{n: (lambda *a, **k: None) for n in (
        "NumberColumn", "ProgressColumn", "TextColumn", "DatetimeColumn", "LinkColumn", "BarChartColumn")})
    m.spinner = lambda *a, **k: Ctx()
    m.progress = lambda *a, **k: _Progress()
    m.secrets = {}
    for kind in ("error", "warning", "info", "success"):
        setattr(m, kind, msg(kind))
    for name in ("write", "caption", "markdown", "metric", "subheader", "header", "title", "divider", "dataframe", "bar_chart",
                 "line_chart", "pyplot", "text", "code", "json", "rerun", "stop", "image", "link_button", "vega_lite_chart"):
        setattr(m, name, lambda *a, **k: None)
    m.rerun = lambda: None
    return m
