"""SQLite persistence for application-created experiments; trace files are untouched."""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

def database_path():
    path=Path(os.environ.get("ROBUSTCOMPUTE_DB","data/application/experiments.sqlite3"))
    return path if path.is_absolute() else Path.cwd()/path

def connect(path=None):
    db=path or database_path(); db.parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(str(db),timeout=10); conn.row_factory=sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON"); return conn

@contextmanager
def _connection(path=None):
    conn=connect(path)
    try:
        with conn: yield conn
    finally: conn.close()

def initialize(path=None):
    with _connection(path) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS experiments (
          experiment_id TEXT PRIMARY KEY, request_id TEXT UNIQUE, created_at TEXT NOT NULL,
          prompt TEXT, dataset_id TEXT, model_name TEXT, routing_strategy TEXT,
          selected_action TEXT, response TEXT, status TEXT NOT NULL,
          metrics_json TEXT NOT NULL, metadata_json TEXT NOT NULL, error TEXT)""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_experiments_created ON experiments(created_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_experiments_status ON experiments(status)")
        conn.execute("""CREATE TABLE IF NOT EXISTS conversations (
          conversation_id TEXT PRIMARY KEY, title TEXT NOT NULL,
          created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS messages (
          message_id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL,
          role TEXT NOT NULL CHECK(role IN ('user','assistant')),
          content TEXT NOT NULL, created_at TEXT NOT NULL,
          experiment_id TEXT, execution_json TEXT NOT NULL DEFAULT '{}',
          FOREIGN KEY(conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE)""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id,created_at)")
        conn.execute("""CREATE TABLE IF NOT EXISTS app_settings (
          setting_key TEXT PRIMARY KEY, setting_value TEXT NOT NULL,
          updated_at TEXT NOT NULL)""")

def create_experiment(record,path=None):
    initialize(path)
    vals={"experiment_id":record["experiment_id"],"request_id":record.get("request_id"),
      "created_at":record.get("created_at",datetime.now(timezone.utc).isoformat()),"prompt":record.get("prompt"),
      "dataset_id":record.get("dataset_id"),"model_name":record.get("model_name"),
      "routing_strategy":record.get("routing_strategy"),"selected_action":record.get("selected_action"),
      "response":record.get("response"),"status":record["status"],
      "metrics_json":json.dumps(record.get("metrics",{}),allow_nan=False),
      "metadata_json":json.dumps(record.get("metadata",{}),allow_nan=False),"error":record.get("error")}
    with _connection(path) as conn:
        conn.execute("INSERT INTO experiments VALUES (:experiment_id,:request_id,:created_at,:prompt,:dataset_id,:model_name,:routing_strategy,:selected_action,:response,:status,:metrics_json,:metadata_json,:error)",vals)
    return get_experiment(vals["experiment_id"],path)

def _decode(row):
    item=dict(row); item["metrics"]=json.loads(item.pop("metrics_json")); item["metadata"]=json.loads(item.pop("metadata_json")); return item

def get_experiment(experiment_id,path=None):
    initialize(path)
    with _connection(path) as conn: row=conn.execute("SELECT * FROM experiments WHERE experiment_id=?",(experiment_id,)).fetchone()
    return _decode(row) if row else None

def list_experiments(limit=100,offset=0,search=None,status=None,path=None):
    initialize(path); clauses=[]; params=[]
    if search: clauses.append("(prompt LIKE ? OR experiment_id LIKE ? OR model_name LIKE ?)"); params.extend([f"%{search}%"]*3)
    if status: clauses.append("status=?"); params.append(status)
    where=" WHERE "+" AND ".join(clauses) if clauses else ""
    with _connection(path) as conn:
        rows=conn.execute(f"SELECT * FROM experiments{where} ORDER BY created_at DESC LIMIT ? OFFSET ?",(*params,limit,offset)).fetchall()
    return [_decode(row) for row in rows]

def analytics_summary(path=None):
    total=0; completed=0; actions={}; sums={k:0.0 for k in ("latency_ms","input_tokens","output_tokens","peak_memory_mb","avg_gpu_utilization","energy_j")}; counts={k:0 for k in sums}
    with _connection(path) as conn:
        rows=conn.execute("SELECT status,selected_action,metrics_json FROM experiments")
        for row in rows:
            total+=1
            if row["status"]!="completed": continue
            completed+=1
            action=row["selected_action"]
            if action: actions[action]=actions.get(action,0)+1
            for key,value in json.loads(row["metrics_json"]).items():
                if key in sums and isinstance(value,(int,float)) and not isinstance(value,bool):
                    sums[key]+=float(value); counts[key]+=1
    averages={key:(sums[key]/counts[key] if counts[key] else None) for key in sums}
    return {"total_experiments":total,"completed_experiments":completed,"action_distribution":actions,"averages":averages}

def create_conversation(title="New conversation",path=None):
    initialize(path); now=datetime.now(timezone.utc).isoformat(); conversation_id=str(uuid4())
    with _connection(path) as conn:
        conn.execute("INSERT INTO conversations VALUES (?,?,?,?)",(conversation_id,title,now,now))
    return conversation_id

def list_conversations(limit=30,path=None):
    initialize(path)
    with _connection(path) as conn:
        rows=conn.execute("SELECT conversation_id,title,created_at,updated_at FROM conversations ORDER BY updated_at DESC LIMIT ?",(limit,)).fetchall()
    return [dict(row) for row in rows]

def update_conversation_title(conversation_id,title,path=None):
    initialize(path)
    with _connection(path) as conn:
        conn.execute("UPDATE conversations SET title=?,updated_at=? WHERE conversation_id=?",
                     (title[:80],datetime.now(timezone.utc).isoformat(),conversation_id))

def add_message(conversation_id,role,content,experiment_id=None,execution=None,path=None):
    if role not in {"user","assistant"}: raise ValueError("role must be user or assistant")
    initialize(path); now=datetime.now(timezone.utc).isoformat(); message_id=str(uuid4())
    with _connection(path) as conn:
        conn.execute("INSERT INTO messages VALUES (?,?,?,?,?,?,?)",
                     (message_id,conversation_id,role,content,now,experiment_id,json.dumps(execution or {},allow_nan=False)))
        conn.execute("UPDATE conversations SET updated_at=? WHERE conversation_id=?",(now,conversation_id))
    return {"message_id":message_id,"conversation_id":conversation_id,"role":role,"content":content,
            "created_at":now,"experiment_id":experiment_id,"execution":execution or {}}

def list_messages(conversation_id,limit=500,path=None):
    initialize(path)
    with _connection(path) as conn:
        rows=conn.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY created_at LIMIT ?",(conversation_id,limit)).fetchall()
    return [{**dict(row),"execution":json.loads(row["execution_json"])} for row in rows]

def get_app_setting(key,path=None):
    initialize(path)
    with _connection(path) as conn:
        row=conn.execute("SELECT setting_value FROM app_settings WHERE setting_key=?",(key,)).fetchone()
    return row["setting_value"] if row else None

def set_app_setting(key,value,path=None):
    initialize(path); now=datetime.now(timezone.utc).isoformat()
    with _connection(path) as conn:
        if value is None:
            conn.execute("DELETE FROM app_settings WHERE setting_key=?",(key,))
        else:
            conn.execute("INSERT INTO app_settings VALUES (?,?,?) ON CONFLICT(setting_key) DO UPDATE SET setting_value=excluded.setting_value,updated_at=excluded.updated_at",(key,value,now))
