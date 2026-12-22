import base64
from collections import Counter
from io import BytesIO
import math
import re
import json
import os
import shutil
from pathlib import Path

import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from pypdf import PdfReader
from docx import Document
from PIL import Image
import pytesseract

try:
    import winreg
except ImportError:
    winreg = None


def find_tesseract():
    executable = shutil.which("tesseract")
    if executable:
        return executable

    candidate_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    if winreg is not None:
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Tesseract-OCR") as key:
                install_dir = winreg.QueryValueEx(key, "InstallDir")[0]
                candidate_paths.append(str(Path(install_dir) / "tesseract.exe"))
        except OSError:
            pass

    for candidate in candidate_paths:
        if Path(candidate).is_file():
            return candidate
    return None

tesseract_executable = find_tesseract()
if tesseract_executable:
    pytesseract.pytesseract.tesseract_cmd = tesseract_executable

st.set_page_config(page_title="Agentic Multi-Hop RAG", page_icon="🔎", layout="wide")
st.title("Agentic RAG with Multi-Hop Reasoning")
st.write("Upload documents, ask a question, and let the system retrieve evidence in multiple hops.")

# ---------- Document extraction ----------
def extract_text(uploaded_file):
    name = uploaded_file.name
    suffix = Path(name).suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(uploaded_file)
        pages = []
        for page_no, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {page_no}]\n{text}")
        return "\n".join(pages)

    if suffix == ".docx":
        doc = Document(uploaded_file)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    if suffix == ".txt":
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")

    if suffix in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}:
        try:
            image = Image.open(uploaded_file)
        except Exception as exc:
            raise RuntimeError(f"Could not open image {name}: {exc}") from exc

        extracted_pages = []
        try:
            frame_count = getattr(image, "n_frames", 1)
            for frame_number in range(frame_count):
                if frame_count > 1:
                    image.seek(frame_number)
                page = image.convert("RGB")
                text = pytesseract.image_to_string(page).strip()
                if text:
                    label = f"[Image page {frame_number + 1}]" if frame_count > 1 else "[Image text]"
                    extracted_pages.append(f"{label}\n{text}")
        except pytesseract.TesseractNotFoundError as exc:
            raise RuntimeError(
                "OCR engine Tesseract is not installed. Install Tesseract OCR and retry."
            ) from exc
        finally:
            image.close()

        return "\n".join(extracted_pages)

    return ""

def make_chunks(text, filename, chunk_size=850, overlap=140):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append({
                "text": piece,
                "source": filename,
                "chunk_id": len(chunks) + 1
            })
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks

# ---------- Retrieval ----------
def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return words + [f"{left}_{right}" for left, right in zip(words, words[1:])]

def make_tfidf_vector(tokens, idf):
    counts = Counter(tokens)
    weights = {
        term: (1 + math.log(count)) * idf[term]
        for term, count in counts.items()
        if term in idf
    }
    magnitude = math.sqrt(sum(weight * weight for weight in weights.values()))
    if magnitude:
        weights = {term: weight / magnitude for term, weight in weights.items()}
    return weights

def build_index(chunks):
    tokenized_chunks = [tokenize(chunk["text"]) for chunk in chunks]
    document_frequency = Counter(
        term for tokens in tokenized_chunks for term in set(tokens)
    )
    if not document_frequency:
        raise ValueError("No searchable text was found in the uploaded documents.")

    document_count = len(chunks)
    idf = {
        term: math.log((1 + document_count) / (1 + frequency)) + 1
        for term, frequency in document_frequency.items()
    }
    return {
        "idf": idf,
        "vectors": [make_tfidf_vector(tokens, idf) for tokens in tokenized_chunks],
    }

def retrieve(query, chunks, index, top_k=4):
    query_vector = make_tfidf_vector(tokenize(query), index["idf"])
    scores = [
        sum(weight * query_vector.get(term, 0.0) for term, weight in vector.items())
        for vector in index["vectors"]
    ]
    indexes = sorted(range(len(scores)), key=lambda i: (scores[i], i), reverse=True)[:top_k]
    return [(chunks[i], scores[i]) for i in indexes]

# ---------- LLM ----------
def groq_chat(api_key, messages, model_name):
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.2
    }
    response = requests.post(url, headers=headers, json=payload, timeout=90)
    if response.status_code != 200:
        raise RuntimeError(f"LLM API error ({response.status_code}): {response.text[:500]}")
    return response.json()["choices"][0]["message"]["content"]


def image_data_url(image_data):
    with Image.open(BytesIO(image_data)) as image:
        image.seek(0)
        image = image.convert("RGB")
        image.thumbnail((2048, 2048))
        while True:
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=85, optimize=True)
            if len(buffer.getvalue()) <= 4 * 1024 * 1024:
                break
            image = image.resize(
                (max(1, int(image.width * 0.8)), max(1, int(image.height * 0.8))),
                Image.Resampling.LANCZOS,
            )
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def analyze_images(api_key, question, images, evidence, model_name):
    image_analyses = []
    for batch_start in range(0, len(images), 3):
        batch = images[batch_start:batch_start + 3]
        prompt = f"""
Answer the user's question by examining the attached image(s) and, when relevant, the document evidence.
Question: {question}
Document evidence:
{evidence or "No text evidence was found in the uploaded documents."}

For damage questions, clearly separate visible observations from possible causes, then suggest practical and safe next steps or repair options. Do not claim certainty about hidden damage or its cause. If the image is unclear, say what additional views or information are needed. For potentially structural, electrical, fire, or vehicle-safety hazards, prioritize keeping people safe and consulting a qualified professional rather than risky DIY repair instructions.
Cite image observations using the exact image filenames shown below. Cite document claims using their source labels.
"""
        content = [{"type": "text", "text": prompt}]
        for image in batch:
            content.extend([
                {"type": "text", "text": f"Image filename: {image['name']}"},
                {
                    "type": "image_url",
                    "image_url": {"url": image_data_url(image["data"])}
                },
            ])
        image_analyses.append(
            groq_chat(api_key, [{"role": "user", "content": content}], model_name)
        )

    return "\n\n".join(image_analyses)


def plan_next_query(api_key, question, evidence, hop, model_name):
    prompt = f"""
You are the planning agent in a multi-hop document question-answering system.
Original question: {question}
Current hop: {hop}
Evidence collected so far:
{evidence}

Decide whether another retrieval step is needed.
Return ONLY valid JSON in this exact format:
{{"need_more": true, "query": "one focused search query"}}
or
{{"need_more": false, "query": ""}}

Use need_more=false if the evidence is sufficient to answer, or if another search is unlikely to help.
Do not invent facts. Search for the next missing fact, not the whole original question.
"""
    raw = groq_chat(api_key, [{"role": "user", "content": prompt}], model_name)
    # Handle occasional code fences around JSON.
    raw = raw.strip().replace("```json", "").replace("```", "").strip()
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return {"need_more": False, "query": ""}
    try:
        result = json.loads(match.group(0))
        return {
            "need_more": bool(result.get("need_more", False)),
            "query": str(result.get("query", "")).strip()
        }
    except Exception:
        return {"need_more": False, "query": ""}

def generate_answer(api_key, question, evidence, model_name):
    prompt = f"""
Answer the user's question using ONLY the evidence below.
If the evidence is insufficient, clearly say that the uploaded documents do not contain enough information.
Cite every important claim using the source labels exactly as provided, for example [Source: policy.pdf, chunk 2].
Do not make up citations.

Question: {question}

Evidence:
{evidence}

Write a clear, concise answer and then a short "Sources" list.
"""
    return groq_chat(api_key, [{"role": "user", "content": prompt}], model_name)


def get_configured_api_key():
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if api_key:
        return api_key

    try:
        return st.secrets.get("GROQ_API_KEY", "").strip()
    except StreamlitSecretNotFoundError:
        return ""


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    api_key = get_configured_api_key()
    if api_key:
        st.caption("Using the server-configured Groq API key.")
    else:
        api_key = st.text_input(
            "Groq API key",
            type="password",
            help="Your key is used for LLM requests and is not saved by this app.",
        )
    model_name = st.text_input(
        "Groq model",
        value="openai/gpt-oss-20b",
        key="groq_model",
    )
    vision_model_name = st.text_input(
        "Groq vision model",
        value="qwen/qwen3.8-27b",
        help="Used to answer questions about image contents and visible damage.",
    )
    st.caption("Images are sent to Groq when you submit a question.")
    max_hops = st.slider("Maximum retrieval hops", 1, 5, 3)
    top_k = st.slider("Chunks per retrieval", 2, 8, 4)
    st.caption("Retrieval: TF-IDF keyword matching (pure Python; no PyTorch required)")

# ---------- Upload and index ----------
uploaded_files = st.file_uploader(
    "Upload PDF, DOCX, TXT, or image documents",
    type=["pdf", "docx", "txt", "png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff", "webp"],
    accept_multiple_files=True
)

if uploaded_files:
    st.caption("After selecting files, click Process documents before asking a question.")
    if st.button("Process documents", type="primary"):
        with st.spinner("Reading documents and preparing images..."):
            all_chunks = []
            images = []
            for file in uploaded_files:
                suffix = Path(file.name).suffix.lower()
                try:
                    if suffix in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}:
                        image_data = file.getvalue()
                        with Image.open(BytesIO(image_data)) as image:
                            image.verify()
                        images.append({"name": file.name, "data": image_data})
                    text = extract_text(file)
                    all_chunks.extend(make_chunks(text, file.name))
                except Exception as exc:
                    st.error(f"Could not read {file.name}: {exc}")

            if not all_chunks and not images:
                st.error("No readable text or supported images were found in the uploaded files.")
            else:
                try:
                    index = build_index(all_chunks) if all_chunks else None
                except ValueError as exc:
                    st.error(f"Could not index document text: {exc}")
                else:
                    st.session_state["chunks"] = all_chunks
                    st.session_state["index"] = index
                    st.session_state["images"] = images
                    st.success(
                        f"Ready to answer questions using {len(all_chunks)} text chunks "
                        f"and {len(images)} image(s)."
                    )

if "chunks" in st.session_state or "images" in st.session_state:
    st.info(
        f"Documents ready: {len(st.session_state.get('chunks', []))} text chunks, "
        f"{len(st.session_state.get('images', []))} image(s)."
    )

# ---------- Ask and run agentic loop ----------
question = st.text_input("Enter your question")

if st.button("Ask question", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    elif "chunks" not in st.session_state and "images" not in st.session_state:
        st.warning("Upload your files, then click Process documents before asking a question.")
    elif not api_key:
        st.warning("Enter your Groq API key in the sidebar.")
    else:
        chunks = st.session_state.get("chunks", [])
        index = st.session_state.get("index")
        images = st.session_state.get("images", [])
        collected = []
        seen = set()
        search_query = question

        try:
            if chunks and index:
                for hop in range(1, max_hops + 1):
                    st.subheader(f"Retrieval hop {hop}")
                    results = retrieve(search_query, chunks, index, top_k)
                    new_count = 0
                    for chunk, score in results:
                        key = (chunk["source"], chunk["chunk_id"])
                        if key not in seen:
                            seen.add(key)
                            collected.append((chunk, score, hop))
                            new_count += 1
                    st.write(f"Search query: **{search_query}**")
                    st.write(f"New evidence chunks found: {new_count}")

                    evidence_text = "\n\n".join(
                        f"[Source: {c['source']}, chunk {c['chunk_id']}, similarity {score:.3f}]\n{c['text']}"
                        for c, score, _ in collected
                    )

                    if hop == max_hops:
                        break

                    decision = plan_next_query(api_key, question, evidence_text, hop, model_name)
                    if not decision["need_more"] or not decision["query"]:
                        st.write("Agent decision: enough evidence collected (or no useful next query).")
                        break

                    search_query = decision["query"]
                    st.write(f"Agent's next sub-question: **{search_query}**")

            final_evidence = "\n\n".join(
                f"[Source: {c['source']}, chunk {c['chunk_id']}]\n{c['text']}"
                for c, _, _ in collected
            )

            st.subheader("Final answer")
            if images:
                answer = analyze_images(
                    api_key, question, images, final_evidence, vision_model_name
                )
            else:
                answer = generate_answer(api_key, question, final_evidence, model_name)
            st.markdown(answer)

            if collected:
                with st.expander("Evidence collected during retrieval"):
                    for chunk, score, hop in collected:
                        st.markdown(
                            f"**Hop {hop} — {chunk['source']} — chunk {chunk['chunk_id']} "
                            f"(similarity: {score:.3f})**"
                        )
                        st.write(chunk["text"])

        except Exception as exc:
            st.error(str(exc))

st.divider()
st.caption("Prototype note: this is an academic implementation. Test citation correctness and answer quality before reporting evaluation results.")
