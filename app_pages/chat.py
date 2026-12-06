import uuid
import streamlit as st
from robustcompute.application import database
from robustcompute.application.inference import adapter_status
from robustcompute.application.service import execute_prompt

st.title("RobustCompute")
st.caption("Ask a question. The connected routing service chooses how to handle it.")

if "conversation_id" not in st.session_state:
    st.session_state["conversation_id"]=None
if "chat_history_selector" not in st.session_state:
    st.session_state["chat_history_selector"]=None

def select_conversation():
    st.session_state["conversation_id"]=st.session_state.get("chat_history_selector")

with st.sidebar:
    if st.button("New chat",icon=":material/edit_square:",width="stretch"):
        conversation_id=database.create_conversation()
        st.session_state["conversation_id"]=conversation_id
        st.session_state["chat_history_selector"]=conversation_id
        st.rerun()
    conversations=database.list_conversations(limit=30)
    choices=[None]+[item["conversation_id"] for item in conversations]
    titles={item["conversation_id"]:item["title"] for item in conversations}
    active=st.session_state.get("conversation_id")
    if active in choices and st.session_state.get("chat_history_selector")!=active:
        st.session_state["chat_history_selector"]=active
    st.selectbox("Recent chats",choices,
        format_func=lambda item:"Choose a conversation" if item is None else titles[item],
        key="chat_history_selector",on_change=select_conversation)

service=adapter_status()
automatic_ready=bool(service.get("available") and "automatic" in service.get("supported_modes",[]))
if not automatic_ready:
    if service.get("available"):
        st.info("The inference service is connected, but it does not offer automatic routing yet. Chat is paused until that route is available.")
    else:
        st.info("Connect a RobustCompute inference service in Settings to start chatting. No local model will be loaded and no response will be simulated.")
    st.page_link("app_pages/settings.py",label="Open connection settings",icon=":material/settings:")

conversation_id=st.session_state.get("conversation_id")
messages=database.list_messages(conversation_id) if conversation_id else []
if not messages:
    st.write("Start a new conversation when the automatic routing service is ready.")

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        execution=message.get("execution") or {}
        if message["role"]=="assistant" and execution:
            with st.expander("Execution details"):
                for key,label in (("provider","Provider"),("model","Model"),("route","Route")):
                    if execution.get(key): st.write(f"**{label}:** {execution[key]}")
                if execution.get("explanation"): st.write(execution["explanation"])
                metrics=execution.get("metrics") or {}
                provenance=execution.get("metric_provenance") or {}
                for name,value in metrics.items():
                    label=provenance.get(name)
                    st.write(f"**{name.replace('_',' ')}:** {value}"+(f" · {label}" if label else ""))
                if metrics and not provenance: st.caption("The service did not label metric provenance.")
                st.caption("Only details returned by the inference service are shown.")

prompt=st.chat_input("Message RobustCompute",disabled=not automatic_ready,
                     max_chars=20000,key="chat_prompt")
if prompt:
    prompt=prompt.strip()
    if not prompt:
        st.warning("Enter a message before sending.")
    else:
        conversation_id=st.session_state.get("conversation_id")
        if not conversation_id:
            conversation_id=database.create_conversation(prompt[:72])
            st.session_state["conversation_id"]=conversation_id
        database.add_message(conversation_id,"user",prompt)
        request_id=str(uuid.uuid4())
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Selecting a route and waiting for the inference service…"):
                try:
                    result=execute_prompt(prompt,"automatic",request_id)
                    database.add_message(conversation_id,"assistant",result["response"],
                        experiment_id=result["experiment_id"],execution=result["execution"])
                    st.markdown(result["response"])
                    with st.expander("Execution details"):
                        for key,label in (("provider","Provider"),("model","Model"),("route","Route")):
                            if result["execution"].get(key): st.write(f"**{label}:** {result['execution'][key]}")
                        if result["execution"].get("explanation"): st.write(result["execution"]["explanation"])
                        metrics=result["execution"].get("metrics") or {}
                        provenance=result["execution"].get("metric_provenance") or {}
                        for name,value in metrics.items():
                            label=provenance.get(name)
                            st.write(f"**{name.replace('_',' ')}:** {value}"+(f" · {label}" if label else ""))
                        if metrics and not provenance: st.caption("The service did not label metric provenance.")
                        st.caption("Only details returned by the inference service are shown.")
                except Exception as exc:
                    st.error(f"The request could not be completed: {exc}")
