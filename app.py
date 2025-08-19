import os
import re
import json
import uuid
from datetime import datetime
import dateparser
from dotenv import load_dotenv
load_dotenv() 



import streamlit as st

from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

USE_GEMINI = bool(os.getenv("GOOGLE_API_KEY"))


if USE_GEMINI:
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

else:
    raise RuntimeError("Set either GOOGLE_API_KEY or OPENAI_API_KEY environment variable.")

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader


def load_docs_from_uploaded_files(uploaded_files):
    """Load docs from PDFs/DOCX/TXT Streamlit uploads."""
    docs = []
    temp_dir = "tmp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    for uf in uploaded_files:
        path = os.path.join(temp_dir, uf.name)
        with open(path, "wb") as f:
            f.write(uf.getbuffer())
        ext = uf.name.lower().split(".")[-1]
        if ext == "pdf":
            loader = PyPDFLoader(path)
        elif ext in ("docx", "doc"):
            loader = Docx2txtLoader(path)
        elif ext in ("txt", "md"):
            loader = TextLoader(path, encoding="utf-8")
        else:
            st.warning(f"Unsupported file type: {uf.name}")
            continue
        docs.extend(loader.load())
    return docs


def build_vector_store(documents):
    """Chunk docs and build FAISS with chosen embeddings."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)
    if USE_GEMINI:
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    return FAISS.from_documents(chunks, embeddings)


def make_llm():
    if USE_GEMINI:
        # Use Google Gemini LLM
        return ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.2)
   


# Regex patterns for validation
EMAIL_RE = re.compile(r"^[^\s@]+@[a-zA-Z0-9-]+\.[a-zA-Z]{2,}$")
PHONE_RE = re.compile(r"^\+?\d[\d\-\s]{8,}$")  

def validate_email(email: str) -> bool:
    return bool(EMAIL_RE.match(email.strip()))

def normalize_phone(phone: str) -> str:
    digits = re.sub(r"[^\d]", "", phone)
    if phone.strip().startswith("+"):
        return "+" + digits
    return digits

def validate_phone(phone: str) -> bool:
    p = normalize_phone(phone)
    return 10 <= len(p.replace("+", "")) <= 15

def parse_natural_date_to_iso(date_text: str, user_tz: str = "Asia/Kathmandu") -> str | None:
    """
    Convert phrases like 'next Monday', 'tomorrow 3pm' to YYYY-MM-DD.
    Returns None if not parseable.
    """
    if not date_text:
        return None
    settings = {
        "TIMEZONE": user_tz,
        "RETURN_AS_TIMEZONE_AWARE": False,
        "PREFER_DATES_FROM": "future",
        "RELATIVE_BASE": datetime.now(),
        "DATE_ORDER": "YMD",
    }
    dt = dateparser.parse(date_text, settings=settings)
    if not dt:
        return None
    return dt.strftime("%Y-%m-%dT%H:%M")

# field extraction using LLM
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from langchain.prompts import PromptTemplate

def extract_inline_form_fields(llm, user_text: str):
    """
    Use LLM to pull {name, email, phone, date_text} from a single message
    like: 'call me next Monday, I’m Alex, +9779801..., alex@x.com'
    """
    schemas = [
        ResponseSchema(name="name", description="Full name if present, else empty"),
        ResponseSchema(name="email", description="Email if present, else empty"),
        ResponseSchema(name="phone", description="Phone if present, else empty"),
        ResponseSchema(name="date_text", description="Natural language date if present, else empty"),
    ]
    parser = StructuredOutputParser.from_response_schemas(schemas)
    format_instructions = parser.get_format_instructions()
    template = """Extract any contact/book-appointment fields from the user's message.

User message:
{user_text}

{format_instructions}
Only include values found explicitly in the user message; otherwise leave empty."""
    prompt = PromptTemplate(
        template=template,
        input_variables=["user_text"],
        partial_variables={"format_instructions": format_instructions},
    )
    res = llm.invoke(prompt.format(user_text=user_text))
    try:
        return parser.parse(res.content)
    except Exception:
        return {"name": "", "email": "", "phone": "", "date_text": ""}


# Bookings and appointments
APPT_FILE = "appointments.json"

def save_appointment(record: dict):
    data = []
    if os.path.exists(APPT_FILE):
        with open(APPT_FILE, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = []
    data.append(record)
    with open(APPT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# Streamlit
st.set_page_config(page_title="Doc Q&A + Appointment Agent", page_icon="🤖", layout="wide")
st.title("🤖 Document Q&A + 📞 Appointment Agent")

with st.sidebar:
    st.subheader("1) Upload your data documents")
    uploads = st.file_uploader(
        "Drop PDFs / DOCX / TXT", type=["pdf", "docx", "doc", "txt", "md"], accept_multiple_files=True
    )
    build_btn = st.button("Build / Rebuild Index")

    st.divider()
    st.subheader("LLM Backend")
    if USE_GEMINI:
        st.success("Using Google Gemini")
    else:
        st.error("No LLM configured")

# Session state
if "vector" not in st.session_state:
    st.session_state.vector = None
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history",
        input_key="question",   # track user input
        output_key="answer",    # store LLM output
        return_messages=True,
    )
if "qa" not in st.session_state:
    st.session_state.qa = None
if "appt_state" not in st.session_state:
    st.session_state.appt_state = {"active": False, "name": "", "email": "", "phone": "", "date_text": "", "date_iso": ""}

# Build index
if build_btn:
    if not uploads:
        st.warning("Please upload at least one document.")
    else:
        with st.spinner("Reading and indexing documents..."):
            docs = load_docs_from_uploaded_files(uploads)
            if not docs:
                st.error("No documents loaded. Check file types.")
            else:
                st.session_state.vector = build_vector_store(docs)
                llm = make_llm()
                st.session_state.qa = ConversationalRetrievalChain.from_llm(
                    llm=llm,
                    retriever=st.session_state.vector.as_retriever(search_kwargs={"k": 4}),
                    memory=st.session_state.memory,
                    return_source_documents=True,
                    output_key="answer", 
                )
                st.success("Index built! Ask questions in the chat.")

# Chat area
st.subheader("Chat")
chat_container = st.container()
user_msg = st.chat_input("Ask about your documents, or say 'call me' / 'book appointment'...")

def show_sources(src_docs):
    with st.expander("Sources"):
        for d in src_docs:
            st.markdown(f"- **{d.metadata.get('source','(unknown)')}** (p. {d.metadata.get('page', '?')})")

def maybe_start_appointment_flow(llm, text: str):
    # Detect intent
    intents = ["call me", "book appointment", "book a call", "contact me", "schedule a call", "call back"]
    if any(phrase in text.lower() for phrase in intents):
        st.session_state.appt_state["active"] = True
        # Try to auto-extract from the same message
        extracted = extract_inline_form_fields(llm, text)
        for k in ["name", "email", "phone", "date_text"]:
            st.session_state.appt_state[k] = st.session_state.appt_state[k] or extracted.get(k, "")
        return True
    return False

def continue_appointment_turn():
    s = st.session_state.appt_state

    # Name
    if not s["name"]:
        st.chat_message("assistant").write("Sure—what's your **name**?")
        return

    # Email
    if not s["email"]:
        st.chat_message("assistant").write("Got it. What's your **email**?")
        return
    if s["email"] and not validate_email(s["email"]):
        st.chat_message("assistant").write("Hmm, that email looks invalid. Please enter a valid **email**:")
        s["email"] = ""
        return

    # Phone
    if not s["phone"]:
        st.chat_message("assistant").write("Thanks! What's your **phone number** (with country code if possible)?")
        return
    if s["phone"] and not validate_phone(s["phone"]):
        st.chat_message("assistant").write("That phone number seems incorrect. Please enter a valid **phone**:")
        s["phone"] = ""
        return

    # Date & Time
    if not s["date_text"]:
        st.chat_message("assistant").write(
            "When should we call? Please include **date and time**, e.g., 'next Monday 2 PM', 'tomorrow 3:30 PM'."
        )
        return

    # Parse datetime with time enforcement
    def parse_natural_datetime_to_iso(date_text: str, user_tz: str = "Asia/Kathmandu") -> str | None:
        if not date_text:
            return None
        settings = {
            "TIMEZONE": user_tz,
            "RETURN_AS_TIMEZONE_AWARE": True,
            "PREFER_DATES_FROM": "future",
            "RELATIVE_BASE": datetime.now(),
            "DATE_ORDER": "YMD",
        }
        dt = dateparser.parse(date_text, settings=settings)
        if not dt:
            return None
        # Enforce time
        if dt.hour == 0 and dt.minute == 0:
            return None
        return dt.isoformat()

    dt_iso = parse_natural_datetime_to_iso(s["date_text"])
    if not dt_iso:
        st.chat_message("assistant").write(
            "I couldn't understand that date and time. Try something like **next Monday 2 PM**."
        )
        s["date_text"] = ""
        return

    s["datetime_iso"] = dt_iso

    # Save appointment
    record = {
        "id": str(uuid.uuid4()),
        "name": s["name"].strip(),
        "email": s["email"].strip(),
        "phone": normalize_phone(s["phone"]),
        "date_text": s["date_text"],
        "datetime_iso": s["datetime_iso"],
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    save_appointment(record)

    st.chat_message("assistant").success(
        f"✅ Appointment booked for **{record['datetime_iso']}**.\n\n"
        f"**Name:** {record['name']}\n**Email:** {record['email']}\n**Phone:** {record['phone']}"
    )

    # Reset flow
    st.session_state.appt_state = {"active": False, "name": "", "email": "", "phone": "", "date_text": "", "datetime_iso": ""}


# Display prior chat history
if st.session_state.memory and st.session_state.memory.chat_memory.messages:
    for m in st.session_state.memory.chat_memory.messages:
        role = "assistant" if m.type == "ai" else "user"
        st.chat_message(role).write(m.content)

if user_msg:
    llm = make_llm()

    # If appointment flow is active, treat the incoming message as filling the next missing field
    if st.session_state.appt_state["active"]:
        # Heuristics: try to classify which field is being answered.
        # If we still miss name:
        a = st.session_state.appt_state
        if not a["name"]:
            a["name"] = user_msg.strip()
        elif not a["email"]:
            # If user typed a phrase, try to pull email out
            em = re.findall(r"[\w\.-]+@[\w\.-]+\.\w+", user_msg)
            a["email"] = em[0] if em else user_msg.strip()
        elif not a["phone"]:
            a["phone"] = user_msg.strip()
        elif not a["date_text"]:
            a["date_text"] = user_msg.strip()

        continue_appointment_turn()

    else:
        # Detect if current message should start appointment flow
        started = maybe_start_appointment_flow(llm, user_msg)
        if started:
            continue_appointment_turn()
        else:
            if not st.session_state.qa:
                st.warning("Upload documents and click 'Build / Rebuild Index' first.")
            else:
                with st.chat_message("user"):
                    st.write(user_msg)
                with st.chat_message("assistant"):
                    out = st.session_state.qa.invoke({"question": user_msg})
                    st.write(out["answer"])
                    show_sources(out.get("source_documents", []))

# booking button
st.divider()
if st.button("📞 Book an appointment"):
    st.session_state.appt_state["active"] = True
    continue_appointment_turn() 
