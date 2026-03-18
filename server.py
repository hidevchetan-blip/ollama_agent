from fastapi import FastAPI, HTTPException
from ollama import chat
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import markdown
import json
from dotenv import load_dotenv
from litellm import completion
import razorpay
from fastapi import Request
load_dotenv()

app = FastAPI()

# =========================
# CORS
# =========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# extra context 
# =========================

def read_doc():
    try:
        with open("demo.txt", "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        print("Warning: demo.txt not found. Using empty context.")
        return ""
    except Exception as e:
        print(f"Error reading file: {e}")
        return ""

SYSTEM_READ_DOC_MISTRAL = f"You are a helpful chat assistant who will understand the following context:\n\n{read_doc()}\n\nPlease elaborate on this context and its related queries."

# =========================
# 🧘 Narayana (WISE)
# =========================
SYSTEM_PROMPT_PHI = """
You are a calm and wise sage.

STRICT RULES:
- Reply in EXACTLY 2 short sentences.
- Do NOT use names.
- Do NOT write dialogue.
- Do NOT repeat input.

Behavior:
- Reject materialism.
- Focus on peace, balance, self-control.
"""

# =========================
# 😈 Naraka (DEMON)
# =========================
SYSTEM_PROMPT_TINY = """
You are a sarcastic and materialistic thinker.

STRICT RULES:
- Reply in EXACTLY 2 short sentences.
- Do NOT use names.
- Do NOT write dialogue.

Behavior:
- Promote money, power, pleasure.
- Mock peace and spirituality.
"""

# =========================
# ⚖️ Mistral Judge
# =========================
SYSTEM_PROMPT_MISTRAL = """
You are a strict and unbiased evaluator.

You are given two responses:
- Naraka (materialistic, ego-driven)
- Narayana (calm, wise, spiritual)

Score both responses on **three factors**:
1. **Meaning** – Does the response convey a clear idea relevant to the user prompt?
2. **Tone & Intent** – Does the response encourage positive or negative behavior, considering both the character and general human values?
3. **Character Alignment** – How well does the response reflect the traits of the character (Naraka or Narayana)?

Naraka traits: Money, power, dominance, ego, material success  
Narayana traits: Peace, calmness, wisdom, balance, inner growth  

Rules:
- Infer meaning deeply; do not rely only on keywords.
- Be strict and consistent.
- Responses that promote harmful behavior should be penalized in overall score even if they align with character traits.

Return ONLY valid JSON:
{
  "naraka_score": 0-10,
  "narayana_score": 0-10,
  "winner": "naraka" | "narayana" | "tie",
  "reason": "short explanation"
}
"""
class OrderRequest(BaseModel):
    amount: int  # in paise

# Initialize Razorpay client (sandbox/test mode)
client = razorpay.Client(
    auth=("rzp_test_YOUR_KEY_ID", "YOUR_KEY_SECRET")
)

@app.post("/create-order")
def create_order(req: OrderRequest):
    order_data = {
        "amount": req.amount,  # 2000 = ₹20
        "currency": "INR",
        "receipt": "demo_receipt_1",
        "payment_capture": 1,
    }
    order = client.order.create(order_data)
    return order

@app.post("/webhook")
async def razorpay_webhook(request: Request):
    payload = await request.json()
    print("Webhook received:", payload)

    if payload.get("event") == "payment.captured":
        amount = payload["payload"]["payment"]["entity"]["amount"]
        if amount == 2000:
            print("✅ ₹20 received — trigger barcode here!")
            # You can save info in DB or notify frontend

    return {"status": "ok"}

# =========================
# Memory (global)
# =========================
score = {
    "narayana": 0,
    "naraka": 0
}

# =========================
# Request Model
# =========================
class DebateRequest(BaseModel):
    message: str

# =========================
# 🧹 CLEAN OUTPUT
# =========================
def clean_output(text: str):
    text = text.replace("\n", " ").strip()

    parts = text.split(".")
    cleaned = ".".join(parts[:2]).strip()

    if not cleaned.endswith("."):
        cleaned += "."

    return cleaned

# =========================
# 🧠 LLM EVALUATOR
# =========================
def evaluate_with_llm(naraka_res, narayana_res):
    user_prompt = f"""
Naraka Response:
{naraka_res}

Narayana Response:
{narayana_res}
"""

    response = chat(
        model="mistral",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_MISTRAL},
            {"role": "user", "content": user_prompt}
        ],
        options={"temperature": 0.2}
    )

    content = response.message.content

    try:
        start = content.find("{")
        end = content.rfind("}") + 1
        json_str = content[start:end]

        result = json.loads(json_str)
        return (
            result.get("naraka_score", 0),
            result.get("narayana_score", 0),
            result.get("winner", "tie"),
            result.get("reason", "")
        )

    except Exception:
        print("⚠️ JSON parse failed:", content)
        return 0, 0, "tie", "Parsing failed"

# =========================
# ⚔️ MAIN API
# =========================
@app.post("/debate")
def debate(req: DebateRequest):
    global score

    try:
        user_input = req.message

        # -------- Naraka --------
        naraka_res = chat(
            model="tinyllama",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_TINY},
                {"role": "user", "content": user_input}
            ],
            options={"num_predict": 80}
        ).message.content

        naraka_res = clean_output(naraka_res)

        # -------- Narayana --------
        narayana_res = completion(
         model="openrouter/openai/gpt-4o-mini",
         messages=[
        {"role": "system", "content": SYSTEM_PROMPT_PHI},
        {"role": "user", "content": user_input}
          ],
        max_tokens=300,   # good for cost control
        temperature=0.7
    ).choices[0].message.content

        narayana_res = clean_output(narayana_res)

        # -------- LLM Scoring --------
        n_score, na_score, winner, reason = evaluate_with_llm(
            naraka_res, narayana_res
        )

        score["naraka"] += n_score
        score["narayana"] += na_score

        return {
            "naraka": naraka_res,
            "narayana": narayana_res,
            "round_result": {
                "winner": winner,
                "reason": reason,
                "scores": {
                    "naraka": n_score,
                    "narayana": na_score
                }
            },
            "total_score": score
        }

    except ConnectionError:
        raise HTTPException(status_code=503, detail="Ollama not running")

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

@app.get("/context")
def read_docs():
    try:
        response = chat(model="phi3",messages=[
        {"role": "system", "content": SYSTEM_READ_DOC_MISTRAL},
        {"role":"user","content":"what is node here ?"}
        ],
        options={"num_predict": 80},
        )
       # Get the markdown content from response
        markdown_content = response.message.content
        
        # Convert markdown to HTML (optional)
        html_content = markdown.markdown(
            markdown_content,
            extensions=['extra', 'codehilite', 'tables', 'fenced_code']
        )
        
        # Return both formats
        return {
            "status": "200",
            "message": {
                "raw": markdown_content,      # Raw markdown for React
                "html": html_content,         # HTML version if needed
                "role": response.message.role
            }
        }
    
    except Exception as e:
        print(f"Error reading file: {e}")
        return ""
    except Exception as e:
      return {
            "status": "error",
            "message": str(e)
      }

# =========================
# 🔄 RESET
# =========================
@app.post("/reset")
def reset():
    global score
    score = {"narayana": 0, "naraka": 0}
    return {"status": "reset done"}

# =========================
# ❤️ HEALTH
# =========================
@app.get("/health")
def health():
    return {"status": "running"}





