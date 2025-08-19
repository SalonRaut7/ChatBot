# 📚 ChatBot with Document Q&A + Appointment Booking

This project is a **Streamlit-based AI Chatbot** built with **LangChain** and **Google Gemini**.  
It can:
- Allow you to **upload documents (PDF, TXT, DOCX, etc.)** and ask questions directly from the uploaded content.
- Handle **appointment booking** 

---

## 🚀 Features
- 📂 **Document Q&A** – Upload a file and query it.
- 🧠 **Conversational Memory** – Keeps context of the chat.
- 📞 **Appointment Booking** – Users can book calls with name, email, phone, and date/time.

---

## 📦 Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/ChatBot_basic.git
   cd ChatBot_basic
   ```
2. Activate virtual environment:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate   # Linux/Mac
    .venv\Scripts\activate      # Windows
    ```
3. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
4. Create .env file and add:
    ```bash
    GOOGLE_API_KEY="your_api_key"
    ```
