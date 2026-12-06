import os
import streamlit as st
from robustcompute.application import database
from robustcompute.application.inference import adapter_status, display_service_endpoint, reset_adapter, validate_service_endpoint

st.title("Settings")
st.write("RobustCompute sends prompts to an inference service that owns routing and model execution. This workspace does not load a model locally.")

environment_endpoint=os.environ.get("ROBUSTCOMPUTE_REMOTE_INFERENCE_URL")
saved_endpoint=database.get_app_setting("inference_service_endpoint")
effective_endpoint=display_service_endpoint(environment_endpoint or saved_endpoint)

with st.form("inference_service_settings"):
    endpoint=st.text_input("Inference service URL",value=effective_endpoint,
        disabled=bool(environment_endpoint),placeholder="https://your-service.example")
    st.caption("The URL must not include credentials or query parameters. If the service needs a token, provide ROBUSTCOMPUTE_REMOTE_INFERENCE_TOKEN in the process environment.")
    save=st.form_submit_button("Save connection",disabled=bool(environment_endpoint),icon=":material/save:")

if save:
    try:
        normalized=validate_service_endpoint(endpoint) if endpoint.strip() else None
        database.set_app_setting("inference_service_endpoint",normalized)
        reset_adapter()
        saved_endpoint=normalized
        st.success("Connection settings saved.")
    except ValueError as exc:
        st.error(str(exc))

if saved_endpoint and not environment_endpoint:
    if st.button("Clear saved URL",icon=":material/delete:"):
        database.set_app_setting("inference_service_endpoint",None)
        reset_adapter()
        st.rerun()
if environment_endpoint:
    st.caption("The endpoint is managed by ROBUSTCOMPUTE_REMOTE_INFERENCE_URL in the process environment.")

st.subheader("Connection")
status=adapter_status(force_refresh=True)
if status.get("available"):
    st.success("Inference service connected")
else:
    st.warning(status.get("reason","Inference service is not available."))

supported=status.get("supported_modes") or []
st.write("**Default routing:** Automatic")
st.write("**Automatic route available:**", "Yes" if "automatic" in supported else "No")
if status.get("provider"): st.write("**Provider reported by service:**",status["provider"])
models=status.get("models") or []
if models: st.write("**Models reported by service:**",", ".join(str(model) for model in models))
elif status.get("model_name"): st.write("**Model reported by service:**",status["model_name"])
if status.get("available") and "automatic" not in supported:
    st.info("The service must advertise `automatic` in supported_modes before the chat workspace can send requests.")
st.caption("Credentials are read from environment variables and are never shown or stored in the experiment database.")

with st.expander("Project research tools"):
    st.caption("For project evaluation and trace inspection. These links organize the interface; they do not restrict access.")
    st.page_link("app_pages/research.py",label="Application runs and evaluation",icon=":material/science:")
    st.page_link("pages/8_Offline Trace Replay.py",label="Offline trace replay",icon=":material/history:")
