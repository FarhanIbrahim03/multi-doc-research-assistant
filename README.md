# 🧠 Multi-Document Research Assistant

A **Retrieval-Augmented Generation (RAG)**-powered research assistant that helps you analyze and query multiple PDFs intelligently.  
Built using **LangChain**, **FAISS**, and **Gemini 2.0 Flash**.

---

## 🚀 Features
- 📂 Upload and process multiple PDF documents  
- 🧩 Build a FAISS vector database for semantic search  
- 💬 Ask research questions in natural language  
- 🧠 Maintains **conversation memory** for contextual follow-ups  
- ⚡ Powered by **Gemini 2.0 Flash** for fast, intelligent responses  

---

## 🧰 Tech Stack
- **Python 3.10+**
- **Streamlit** – Frontend UI  
- **LangChain** + **FAISS** – Document retrieval  
- **Google Generative AI (Gemini 2.0 Flash)** – LLM inference  
- **Sentence Transformers** – Text embeddings  

---

## ⚙️ Setup Instructions

1️⃣ Clone the repository
```bash
git clone https://github.com/FarhanIbrahim03/multi-doc-research-assistant.git
cd multi-doc-research-assistant
```

2️⃣ Create a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate   # (Mac/Linux)
.venv\Scripts\activate      # (Windows)
```

3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

4️⃣ Add your environment variables
```bash
Create a file named .env in the root directory:
GOOGLE_API_KEY=your_google_api_key_here
```

5️⃣ Run the app
```bash
streamlit run app.py
```
🖼️ App Preview
<img width="2437" height="1464" alt="image" src="https://github.com/user-attachments/assets/4530f951-fad7-4411-b592-511d44f85da7" />

👨‍💻 Author
**Farhan M**  
🔗 [LinkedIn](https://www.linkedin.com/in/farhan-m03/) &nbsp;|&nbsp; 🐙 [GitHub](https://github.com/FarhanIbrahim03)
