"""Run from the repository root with python demo/check_demo.py."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=90)
def verify():
    app.run()
    errors = [e.message for e in app.exception] + [e.value for e in app.error]
    if errors or not (app.title or app.subheader):
        raise RuntimeError(errors or "No page title")
    print("PASS", (app.title or app.subheader)[0].value, flush=True)

verify()
for mode, expected in [("Original inspection", 1), ("Add pressures", 3), ("Read all groups", 2)]:
    app.segmented_control(key="evidence_mode").set_value(mode)
    verify()
    hits = sum("Leak detected" in el.proto.body for el in app.get("html"))
    assert hits == expected, (mode, hits)
    for radio, decision in zip(app.radio, {"Original inspection":[1,0,1], "Add pressures":[0,0,0], "Read all groups":[0,1,0]}[mode]):
        radio.set_value(["Detected", "Missed"][decision])
    next(b for b in app.button if b.label == "Record observation").click()
    verify()
assert len(app.session_state["case_log"]) == 3
assert all(row["Result"] == "Pass" for rows in app.session_state["case_log"].values() for row in rows)
app.button(key="explain_replay").click()
verify()
assert app.table
for study in ["Engine tests", "Truck fleet", "Compressor", "Hidden faults"]:
    app.segmented_control(key="study_view").set_value(study)
    verify()
    if study == "Engine tests":
        assert abs(next(x.value for x in app.dataframe if "PR-AUC" in x.value.columns).iloc[0, 0] - 0.965124) < 1e-6
        next(r for r in app.radio if r.label == "Held-out engines").set_value("FD004")
        verify()
        assert abs(next(x.value for x in app.dataframe if "PR-AUC" in x.value.columns).iloc[0, 0] - 0.954166) < 1e-6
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
