import csv
import io
import streamlit as st
from robustcompute.application import database

st.title("Research tools")
st.caption("For project evaluation and trace-backed research. This section is not protected by authentication; navigation is not access control.")

experiments,trace,evaluation=st.tabs(["Application runs","Trace replay","Evaluation and export"])
with experiments:
    rows=database.list_experiments(limit=200)
    if not rows:
        st.info("No application runs have been recorded. Live runs appear here after the routing service is connected.")
    else:
        st.dataframe([{k:r.get(k) for k in ("created_at","experiment_id","status","model_name","routing_strategy","selected_action")} for r in rows],width="stretch",hide_index=True)
        selected=st.selectbox("Run details",[r["experiment_id"] for r in rows],format_func=lambda ident:f"{ident} · {next(r['status'] for r in rows if r['experiment_id']==ident)}")
        detail=database.get_experiment(selected)
        st.json({"provider":detail["metadata"].get("provider"),"route":detail.get("selected_action"),"metrics":detail["metrics"],"error":detail.get("error")})
        output=io.StringIO(); fields=["experiment_id","created_at","status","model_name","routing_strategy","selected_action","prompt","response","metrics","metadata","error"]
        writer=csv.DictWriter(output,fieldnames=fields); writer.writeheader()
        for row in rows: writer.writerow({**row,"metrics":row["metrics"],"metadata":row["metadata"]})
        st.download_button("Export these runs as CSV",output.getvalue(),"robustcompute-runs.csv","text/csv",icon=":material/download:")

with trace:
    st.write("Replay the existing held-out traces and inspect the project's recorded routing decisions and outcomes.")
    st.page_link("pages/8_Offline Trace Replay.py",label="Open offline trace replay",icon=":material/history:")

with evaluation:
    st.write("The repository contains recorded evaluation results, but it does not expose a live dataset runner. This workspace will not mark an evaluation complete without one.")
    st.page_link("pages/8_Offline Trace Replay.py",label="Review existing held-out evaluations",icon=":material/analytics:")
