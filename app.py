# =========================================================
# AI CUSTOMER SUPPORT SaaS - SINGLE FILE MVP (FASTAPI)
# =========================================================

# -------------------------
# IMPORTS & CONFIG
# -------------------------
from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy import create_engine, Column, Integer, String, Text, Boolean, ForeignKey
from sqlalchemy.orm import sessionmaker, declarative_base, Session
from passlib.context import CryptContext
from jose import jwt, JWTError
from pydantic import BaseModel, EmailStr
from datetime import datetime, timedelta
import openai
import os
import re
import uuid

# -------------------------
# ENV / SETTINGS
# -------------------------
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./mvp.db")
SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-key")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

openai.api_key = OPENAI_API_KEY

# -------------------------
# DATABASE
# -------------------------
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

# -------------------------
# MODELS
# -------------------------
class Company(Base):
    __tablename__ = "companies"
    id = Column(Integer, primary_key=True)
    name = Column(String)
    email = Column(String, unique=True)
    password_hash = Column(String)
    bot_enabled = Column(Boolean, default=True)

class FAQ(Base):
    __tablename__ = "faqs"
    id = Column(Integer, primary_key=True)
    company_id = Column(Integer, ForeignKey("companies.id"))
    content = Column(Text)

class Conversation(Base):
    __tablename__ = "conversations"
    id = Column(Integer, primary_key=True)
    company_id = Column(Integer)
    session_id = Column(String, unique=True)

class Message(Base):
    __tablename__ = "messages"
    id = Column(Integer, primary_key=True)
    conversation_id = Column(Integer)
    sender = Column(String)
    content = Column(Text)

Base.metadata.create_all(bind=engine)

# -------------------------
# AUTH UTILS
# -------------------------
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security = HTTPBearer()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def hash_password(password: str):
    return pwd_context.hash(password)

def verify_password(password: str, hashed: str):
    return pwd_context.verify(password, hashed)

def create_token(company_id: int):
    payload = {
        "sub": company_id,
        "exp": datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def get_company_id(credentials: HTTPAuthorizationCredentials):
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        return payload["sub"]
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")

# -------------------------
# SCHEMAS
# -------------------------
class Signup(BaseModel):
    name: str
    email: EmailStr
    password: str

class Login(BaseModel):
    email: EmailStr
    password: str

class FAQIn(BaseModel):
    content: str

class ChatIn(BaseModel):
    company_id: int
    session_id: str
    message: str

# -------------------------
# AI LOGIC
# -------------------------
SYSTEM_PROMPT = (
    "You are a polite customer support assistant. "
    "If the user writes in Arabic, respond in Arabic. "
    "Otherwise respond in English. "
    "Answer concisely using the provided knowledge base."
)

def sanitize(text: str):
    return re.sub(r"[^\w\s\.\?\!\u0600-\u06FF]", "", text)

def ai_reply(faq: str, history: str, user_msg: str):
    prompt = f"""
{SYSTEM_PROMPT}

Knowledge Base:
{faq}

Conversation:
{history}

User: {user_msg}
Assistant:
"""
    res = openai.Completion.create(
        engine="text-davinci-003",
        prompt=prompt,
        max_tokens=150,
        temperature=0.6
    )
    return res.choices[0].text.strip()

# -------------------------
# APP
# -------------------------
app = FastAPI()

# -------------------------
# AUTH ROUTES
# -------------------------
@app.post("/signup")
def signup(data: Signup, db: Session = Depends(get_db)):
    if db.query(Company).filter_by(email=data.email).first():
        raise HTTPException(status_code=400, detail="Email exists")
    company = Company(
        name=data.name,
        email=data.email,
        password_hash=hash_password(data.password)
    )
    db.add(company)
    db.commit()
    return {"token": create_token(company.id), "company_id": company.id}

@app.post("/login")
def login(data: Login, db: Session = Depends(get_db)):
    company = db.query(Company).filter_by(email=data.email).first()
    if not company or not verify_password(data.password, company.password_hash):
        raise HTTPException(status_code=400, detail="Invalid credentials")
    return {"token": create_token(company.id), "company_id": company.id}

# -------------------------
# DASHBOARD ROUTES
# -------------------------
@app.post("/faq")
def upload_faq(
    data: FAQIn,
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    cid = get_company_id(credentials)
    db.query(FAQ).filter_by(company_id=cid).delete()
    db.add(FAQ(company_id=cid, content=data.content))
    db.commit()
    return {"status": "ok"}

@app.get("/conversations")
def conversations(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    cid = get_company_id(credentials)
    return db.query(Conversation).filter_by(company_id=cid).all()

# -------------------------
# CHAT API (FOR WIDGET)
# -------------------------
@app.post("/chat")
def chat(data: ChatIn, db: Session = Depends(get_db)):
    company = db.query(Company).filter_by(id=data.company_id, bot_enabled=True).first()
    if not company:
        raise HTTPException(status_code=403, detail="Bot disabled")

    convo = db.query(Conversation).filter_by(session_id=data.session_id).first()
    if not convo:
        convo = Conversation(company_id=data.company_id, session_id=data.session_id)
        db.add(convo)
        db.commit()

    user_msg = sanitize(data.message)
    db.add(Message(conversation_id=convo.id, sender="user", content=user_msg))
    db.commit()

    faq = db.query(FAQ).filter_by(company_id=data.company_id).first()
    history_msgs = db.query(Message).filter_by(conversation_id=convo.id).all()
    history = "\n".join([f"{m.sender}: {m.content}" for m in history_msgs])

    reply = ai_reply(faq.content if faq else "", history, user_msg)
    db.add(Message(conversation_id=convo.id, sender="bot", content=reply))
    db.commit()

    return {"reply": reply}

# -------------------------
# SIMPLE DASHBOARD (HTML)
# -------------------------
@app.get("/")
def dashboard():
    return """
<!DOCTYPE html>
<html>
<body>
<h2>AI Customer Support MVP</h2>
<p>Use API endpoints:</p>
<ul>
<li>POST /signup</li>
<li>POST /login</li>
<li>POST /faq</li>
<li>POST /chat</li>
</ul>
</body>
</html>
"""

# -------------------------
# SIMPLE CHAT WIDGET (JS)
# -------------------------
@app.get("/widget.js")
def widget():
    return """
(function(){
  const companyId = window.COMPANY_ID;
  const sid = Math.random().toString(36).slice(2);
  const box = document.createElement('div');
  box.innerHTML = `
    <div style="position:fixed;bottom:20px;right:20px;width:300px;border:1px solid #ccc;background:#fff">
      <div id="msgs" style="height:200px;overflow:auto"></div>
      <input id="msg" style="width:70%"/>
      <button id="send">Send</button>
    </div>`;
  document.body.appendChild(box);
  document.getElementById('send').onclick = async () => {
    const m = document.getElementById('msg').value;
    document.getElementById('msgs').innerHTML += '<p>You: '+m+'</p>';
    const r = await fetch('/chat',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({company_id:companyId,session_id:sid,message:m})
    });
    const j = await r.json();
    document.getElementById('msgs').innerHTML += '<p>Bot: '+j.reply+'</p>';
  }
})();
"""
