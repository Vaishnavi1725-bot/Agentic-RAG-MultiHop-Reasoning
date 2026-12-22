# Agentic RAG with Multi-Hop Reasoning over Multiple Documents

## What this prototype implements
- PDF, DOCX, and TXT document upload
- Text extraction and overlapping chunk creation
- Pure-Python TF-IDF keyword retrieval with unigram and bigram matching
- Similarity-based retrieval
- LLM planning agent that decides whether another retrieval hop is needed
- Iterative retrieval using a generated sub-question
- Final answer grounded in retrieved passages, with source labels
- Evidence display for inspection

This follows the proposed workflow in the Review 1 PPT: document ingestion, chunking/indexing, query planning, iterative retrieval, answer generation, and verification/evidence display.

## Requirements
- Python 3.10 or newer
- Internet connection for installing packages and calling the Groq API
- A Groq API key

## Windows setup (VS Code terminal / Command Prompt)

1. Extract the ZIP file.
2. Open the extracted `agentic_rag_project` folder in VS Code.
3. Create a virtual environment:

   ```bat
   py -3.13 -m venv venv
   ```

4. Activate it:

   ```bat
   venv\Scripts\activate
   ```

5. Install packages:

   ```bat
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

6. Run the application:

   ```bat
   streamlit run app.py
   ```

7. The browser will open. Add your Groq API key in the left sidebar.
8. Upload two or more PDF/DOCX/TXT documents and click **Process documents**.
9. Enter a question that needs information from more than one document and click **Ask question**.

## Getting an API key
Create an API key through the Groq developer console. Keep it private. Do not paste it into source code or share it.

## Deploying the app

The app reads `GROQ_API_KEY` from the deployment environment or Streamlit secrets. When configured, the key is kept server-side and visitors do not need to enter it. If no server key is configured, the local sidebar key input remains available.

### Streamlit Community Cloud

1. Push this project to a GitHub repository. Do not include your API key, `.streamlit/secrets.toml`, or virtual environments.
2. Create a Streamlit app from the repository and set `app.py` as the main file.
3. Add this to the app's secrets settings:

   ```toml
   GROQ_API_KEY = "your-groq-api-key"
   ```

4. Configure the app's sharing/access settings for you and the people you invite.

### Docker (VPS or a container host)

Build and run the included Docker image. Set the key as an environment variable on the host; do not bake it into the image.

```sh
docker build -t agentic-rag .
docker run --rm -p 8501:8501 -e GROQ_API_KEY="your-groq-api-key" agentic-rag
```

Restrict access using your host's private-app controls or an authenticated reverse proxy before exposing a shared-key deployment.

### Usage and API limits

The app does not set a per-user or daily request quota, so it can be used repeatedly. This does not make the Groq API unlimited: Groq enforces plan-specific rate and usage limits, and hosting providers may also limit capacity. A question may make multiple API calls depending on the number of retrieval hops. Check your provider's current limits and billing, and keep a shared-key deployment private or authenticated to prevent unexpected usage.

## Suggested test
Document A:
`Product X was developed by Company Y.`

Document B:
`Company Y is headquartered in Country Z.`

Question:
`Which country is the headquarters country of the company that developed Product X?`

Expected reasoning:
- Hop 1 finds that Product X was developed by Company Y.
- The planner asks for Company Y's headquarters.
- Hop 2 finds Country Z.
- The final response should cite both documents.

## Important limitations
- This is a working prototype, not a claim of proven accuracy.
- Scanned/image-only PDFs may need OCR; this version extracts selectable PDF text.
- Retrieval uses in-memory TF-IDF vectors, suitable for a small academic demo. It does not load PyTorch, scikit-learn, or download an embedding model. A persistent FAISS/Chroma index can be added later.
- The LLM planner and answer generator depend on the selected Groq model and API availability.
- The prototype displays retrieved evidence, but citation correctness and answer support must be manually evaluated.
- Do not upload confidential or private documents to an external API without permission.

## Evaluation ideas for your research
Compare this agentic version with one-shot RAG using the same documents and questions. Record:
- Answer correctness / Exact Match or F1
- Retrieval Precision@k / Recall@k
- Citation correctness and evidence coverage
- Number of retrieval hops
- Response time and API cost
- Cases where evidence is missing or the system should abstain
