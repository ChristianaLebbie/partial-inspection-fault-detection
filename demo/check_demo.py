"""Run from the repository root with python demo/check_demo.py."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=90)
def verify():
    app.run()
    errors = [e.message for e in app.exception] + [e.value for e in app.error]
    if errors or not app.title:
        raise RuntimeError(errors or "No page title")
    print("PASS", app.title[0].value, flush=True)

verify()
import core
for name, (event, seed, clock) in core.scenarios().items():
    data, info = core.run(event, seed, 1.0)
    row = data[data.time <= clock].iloc[-1]
    if name == "history":
        assert row.leak and row.alarm_ama and not row.alarm_current
    if name == "alarm":
        assert row.leak and row.alarm_combined
    if name == "before":
        assert not row.leak
    print(name, event, seed, clock, flush=True)
for page in ["inspection", "alarms", "sensors", "replay", "validation", "model", "monitor"]:
    app.switch_page(f"app_pages/{page}.py")
    verify()

for i, scenario in enumerate(["before", "alarm", "history", "compare"], 1):
    app.switch_page("app_pages/monitor.py").run()
    app.button(key=f"guide_{i}").click()
    verify()
    ctx = app.session_state["ctx"]
    assert ctx["clock"] == core.scenarios()[scenario][2], ctx["clock"]
    if scenario == "alarm":
        assert any(w.value.startswith("Replay alarm") for w in app.warning)
    if scenario == "history":
        assert app.success, "Expected the history-only detection message"
