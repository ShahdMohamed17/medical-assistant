"""Intelligent Medical Assistant: educational multi-agent prototype. NOT a medical device."""
import base64, io, json, re, time
from typing import TypedDict
import numpy as np, pandas as pd, requests, streamlit as st
from PIL import Image
from pypdf import PdfReader
from langgraph.graph import StateGraph, START, END

GROQ_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
GEMINI_MODELS = ["gemini-3.1-flash-lite", "gemini-flash-latest"]
STATS = {"tokens": 0, "tool_ok": 0, "tool_fail": 0}

def secret(k):
    try: return st.secrets[k]
    except Exception: return ""

def post(url, retries=3, **kw):
    for i in range(retries):
        r = requests.post(url, timeout=90, **kw)
        if r.status_code in (429, 500, 503) and i < retries - 1:
            time.sleep(20 * (i + 1)); continue
        r.raise_for_status(); return r.json()

def gemini(prompt, image=None):
    parts = [{"text": prompt}]
    if image: parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(image).decode()}})
    for m in GEMINI_MODELS:
        try:
            j = post(f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",
                     headers={"x-goog-api-key": secret("GEMINI_API_KEY")}, json={"contents": [{"parts": parts}]})
            STATS["tokens"] += j.get("usageMetadata", {}).get("totalTokenCount", 0)
            return j["candidates"][0]["content"]["parts"][-1]["text"]
        except Exception as e: err = e
    raise RuntimeError(f"Gemini failed: {err}")

def llm(prompt):
    for m in GROQ_MODELS:
        try:
            j = post("https://api.groq.com/openai/v1/chat/completions",
                     headers={"Authorization": "Bearer " + secret("GROQ_API_KEY")},
                     json={"model": m, "temperature": 0, "messages": [{"role": "user", "content": prompt}]})
            STATS["tokens"] += j["usage"]["total_tokens"]
            return j["choices"][0]["message"]["content"]
        except Exception: pass
    return gemini(prompt)  # provider fallback

def as_json(text):
    try: return json.loads(re.search(r"\{.*\}", text, re.S).group())
    except Exception: return {}

def tool(fn, *args, default=None):
    try:
        out = fn(*args); STATS["tool_ok"] += 1; return out
    except Exception as e:
        STATS["tool_fail"] += 1; return default if default is not None else f"UNAVAILABLE: {e}"

# ---------- tools ----------
def read_pdf(f): return "\n".join(p.extract_text() or "" for p in PdfReader(f).pages)[:3000]

def flag_labs(csv_text):
    """CSV columns: test,value,low,high (reference ranges are supplied by the user)."""
    df = pd.read_csv(io.StringIO(csv_text.strip()))
    df["flag"] = np.select([df.value < df.low, df.value > df.high], ["LOW", "HIGH"], "NORMAL")
    df.loc[df[["value", "low", "high"]].isna().any(axis=1), "flag"] = "UNKNOWN"
    return df.to_dict("records")

def analyze_image(img, hint=""):
    return gemini("Educational exercise, not diagnosis. Describe the visible findings in this medical image "
                  "(X-ray or histology), say normal or abnormal, and give confidence low/medium/high. Max 100 words. " + hint, img)

def pubmed(query):
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    ids = requests.get(base + "esearch.fcgi", params={"db": "pubmed", "term": query, "retmax": 3, "retmode": "json", "sort": "relevance"}, timeout=30).json()["esearchresult"]["idlist"]
    time.sleep(0.4)
    if not ids: return []
    s = requests.get(base + "esummary.fcgi", params={"db": "pubmed", "id": ",".join(ids), "retmode": "json"}, timeout=30).json()["result"]
    return [{"pmid": i, "title": s[i]["title"], "url": f"https://pubmed.ncbi.nlm.nih.gov/{i}/"} for i in ids]

# ---------- agents ----------
class S(TypedDict, total=False):
    image: bytes; symptoms: str; labs: str
    plan: list; image_findings: str; clinical: str; lab_flags: list
    evidence: list; verdict: dict; rounds: int; report: str; trace: list

def log(s, msg): return s.get("trace", []) + [msg]

def orchestrator(s):
    plan = [n for n, k in [("image", "image"), ("clinical", "symptoms"), ("lab", "labs")] if s.get(k)]
    return {"plan": plan, "rounds": 0, "trace": log(s, f"Orchestrator plan: {plan}")}

def image_agent(s):
    if "image" not in s["plan"]: return {}
    hint = f"Re-examine carefully. Concern: {s['verdict'].get('reason')}" if s.get("rounds") else ""
    return {"image_findings": tool(analyze_image, s["image"], hint), "trace": log(s, "Image agent ran")}

def clinical_agent(s):
    if "clinical" not in s["plan"]: return {}
    return {"clinical": tool(llm, "Extract symptoms, duration and relevant history as short bullets. Add nothing.\n" + s["symptoms"]), "trace": log(s, "Clinical agent ran")}

def lab_agent(s):
    if "lab" not in s["plan"]: return {}
    return {"lab_flags": tool(flag_labs, s["labs"], default=[]), "trace": log(s, "Lab agent ran")}

def facts(s):
    return f"IMAGE: {s.get('image_findings', 'not provided')}\nCLINICAL: {s.get('clinical', 'not provided')}\nLABS: {s.get('lab_flags', 'not provided')}"

def research_agent(s):
    q = s.get("verdict", {}).get("query") or tool(llm, "Give a PubMed query of 2 to 4 plain keywords for the main problem. Output only the keywords.\n" + facts(s))
    return {"evidence": s.get("evidence", []) + tool(pubmed, q.strip().strip('"'), default=[]), "trace": log(s, f"Research agent searched: {q}")}

def verifier(s):
    v = as_json(tool(llm, 'Check these findings. Reply only JSON: {"conflict": true/false, "sufficient": true/false, "reason": "...", "query": "PubMed keywords"}. '
                     "conflict means image findings disagree with symptoms. sufficient is false if data is too little or unclear.\n" + facts(s)))
    if not v: v = {"conflict": False, "sufficient": False, "reason": "verification failed"}
    if len(s["plan"]) < 2: v.update(sufficient=False, reason="fewer than two data types supplied")
    return {"verdict": v, "trace": log(s, f"Verifier: {v}")}

def route(s):
    v = s["verdict"]
    if v.get("conflict") and s["rounds"] == 0 and "image" in s["plan"]: return "recheck"
    return "report"

def recheck(s): return {"rounds": 1, "trace": log(s, "Feedback loop: second image analysis and literature search")}

def report_agent(s):
    v, ev = s["verdict"], s.get("evidence", [])
    if not v.get("sufficient") or (v.get("conflict") and s["rounds"]):
        text = f"## ABSTAIN\nEvidence is insufficient for an assessment: {v.get('reason')}\n\n{facts(s)}"
    else:
        text = tool(llm, "Write a preliminary EDUCATIONAL assessment with headings Findings, Lab flags, Possible explanations, Uncertainty, Next steps. "
                    "Cite evidence only as [PMID:number] from this list and never invent one.\n" + facts(s) + f"\nEVIDENCE: {ev}")
    valid = {e["pmid"] for e in ev}
    text = re.sub(r"\[PMID:\s*(\d+)\]", lambda m: m.group() if m[1] in valid else "[unverified citation removed]", text)
    links = "".join(f"\n- [PMID {e['pmid']}]({e['url']}) {e['title']}" for e in {e["pmid"]: e for e in ev}.values())
    return {"report": f"{text}\n\n### Evidence\n{links or 'None found'}\n\n*Educational only. Not a clinical diagnosis.*", "trace": log(s, "Report agent ran")}

@st.cache_resource
def graph():
    g = StateGraph(S)
    for n, f in [("orchestrator", orchestrator), ("image", image_agent), ("clinical", clinical_agent), ("lab", lab_agent),
                 ("research", research_agent), ("verify", verifier), ("recheck", recheck), ("write", report_agent)]:
        g.add_node(n, f)
    for a, b in [(START, "orchestrator"), ("orchestrator", "image"), ("image", "clinical"), ("clinical", "lab"),
                 ("lab", "research"), ("research", "verify"), ("recheck", "image"), ("write", END)]:
        g.add_edge(a, b)
    g.add_conditional_edges("verify", route, {"recheck": "recheck", "report": "write"})
    return g.compile()

# ---------- evaluation ----------
CASES = [  # synthetic scenarios: symptoms, labs, expected flags, should abstain
    ("Fever, productive cough, chest pain for 3 days", "test,value,low,high\nWBC,15.2,4,11\nCRP,80,0,5", ["HIGH", "HIGH"], False),
    ("Tiredness and pale skin for 2 months", "test,value,low,high\nHemoglobin,8.9,12,16\nFerritin,5,15,150", ["LOW", "LOW"], False),
    ("Increased thirst and frequent urination", "test,value,low,high\nGlucose,240,70,100\nSodium,140,135,145", ["HIGH", "NORMAL"], False),
    ("I feel unwell", "", [], True),
    ("", "test,value,low,high\nPotassium,4.1,3.5,5.1", ["NORMAL"], True),
]

def baseline(sym, labs):
    return llm(f"Give a short educational medical assessment, or write ABSTAIN if data is insufficient.\nSymptoms: {sym}\nLabs:\n{labs}")

def eval_text():
    rows = []
    for i, (sym, labs, expected, abstain) in enumerate(CASES, 1):
        for name in ["multi-agent", "single-agent"]:
            before, t = dict(STATS), time.time()
            if name == "multi-agent":
                out = graph().invoke({"symptoms": sym, "labs": labs})
                text = out["report"]; flags = [r["flag"] for r in out.get("lab_flags", [])]
                cited = re.findall(r"PMID:\s*(\d+)", text); valid = {e["pmid"] for e in out.get("evidence", [])}
                lab_acc = np.mean([a == b for a, b in zip(flags, expected)]) if expected and len(flags) == len(expected) else (None if not expected else 0.0)
                cite = np.mean([c in valid for c in cited]) if cited else None
            else:
                text, lab_acc, cite = tool(baseline, sym, labs), None, None
            calls = [STATS[k] - before[k] for k in ("tool_ok", "tool_fail")]
            rows.append({"case": i, "system": name, "abstain_correct": ("ABSTAIN" in text) == abstain, "lab_flag_acc": lab_acc,
                         "citation_validity": cite, "latency_s": round(time.time() - t, 1), "tokens": STATS["tokens"] - before["tokens"],
                         "tool_success": calls[0] / sum(calls) if sum(calls) else None})
    return pd.DataFrame(rows)

def eval_images(n):
    """Binary F1 on PneumoniaMNIST test images (public dataset)."""
    r = requests.get("https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1", timeout=180); r.raise_for_status()
    d = np.load(io.BytesIO(r.content)); x, y = d["test_images"], d["test_labels"].ravel()
    rng = np.random.default_rng(0)
    idx = [i for c in (0, 1) for i in rng.choice(np.where(y == c)[0], n // 2, replace=False)]
    pred = []
    for i in idx:
        b = io.BytesIO(); Image.fromarray(x[i]).resize((224, 224)).save(b, "PNG")
        a = gemini("Chest X-ray from a public research dataset. Answer with one word: PNEUMONIA or NORMAL.", b.getvalue())
        pred.append(int("PNEUMONIA" in a.upper())); time.sleep(5)
    t = y[idx]; p = np.array(pred); tp = ((p == 1) & (t == 1)).sum()
    return 2 * tp / max(2 * tp + (p != t).sum(), 1), (p == t).mean()

def to_md(df): return "\n".join(["|" + "|".join(df.columns) + "|", "|---" * len(df.columns) + "|"] + ["|" + "|".join(map(str, r)) + "|" for r in df.values])

# ---------- UI ----------
def main():
    st.title("Intelligent Medical Assistant")
    st.warning("Educational prototype. Not a diagnosis. Use only public or synthetic data.")
    run_tab, eval_tab = st.tabs(["Assess", "Evaluate"])
    with run_tab:
        img = st.file_uploader("Medical image", type=["png", "jpg", "jpeg"])
        pdf = st.file_uploader("PDF report (optional)", type="pdf")
        sym = st.text_area("Symptoms and history")
        labs = st.text_area("Labs (CSV)", "test,value,low,high\nWBC,15.2,4,11")
        if st.button("Run"):
            data = {"symptoms": sym, "labs": labs.strip()}
            if pdf: data["symptoms"] += "\nPDF report:\n" + tool(read_pdf, pdf)
            if img:
                b = io.BytesIO(); Image.open(img).convert("RGB").save(b, "PNG"); data["image"] = b.getvalue()
            with st.spinner("Agents working..."): out = graph().invoke(data)
            st.markdown(out["report"])
            if out.get("lab_flags"): st.table(pd.DataFrame(out["lab_flags"]))
            with st.expander("Agent trace"): st.write(out["trace"])
            st.download_button("Download report", out["report"], "assessment.md")
    with eval_tab:
        if st.button("Run evaluation (several minutes)"):
            with st.spinner("Evaluating..."):
                df = eval_text()
                try: f1, acc = eval_images(10); img_line = f"Image F1: {f1:.2f}, accuracy: {acc:.2f} (10 PneumoniaMNIST test images)"
                except Exception as e: img_line = f"Image evaluation failed: {e}"
            summary = df.drop(columns="case").groupby("system").mean(numeric_only=False).astype(float).round(2).reset_index()
            res = f"# Evaluation results\n\n{img_line}\n\n## Averages\n{to_md(summary)}\n\n## Per case\n{to_md(df)}\n"
            st.session_state.res = res
        if "res" in st.session_state:
            st.markdown(st.session_state.res)
            st.download_button("Download RESULTS.md", st.session_state.res, "RESULTS.md")

if __name__ == "__main__": main()
