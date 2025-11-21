import os
import re
import json
import uuid
import base64
import shutil
import tempfile
from typing import List, Optional, Tuple, Any
import requests
from fastapi import FastAPI, HTTPException, File, UploadFile, Form, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from google import genai

from ad_store import get_ad, save_ad, get_last_ad

# ======================================================
# Load Environment Variables
# ======================================================
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not found in environment (.env).")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in environment (.env).")

# ======================================================
# Initialize Clients
# ======================================================
client = OpenAI(api_key=OPENAI_API_KEY)
genai_client = genai.Client(api_key=GEMINI_API_KEY)

# ======================================================
# FastAPI App Setup
# ======================================================
DATA_DIR = "ads_data"
os.makedirs(DATA_DIR, exist_ok=True)

app = FastAPI(title="Post Generator API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict later, e.g., ["http://127.0.0.1:8000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ======================================================
# Request Models
# ======================================================
class GenerateRequest(BaseModel):
    product_info: str


class ReviewRequest(BaseModel):
    uid: str
    feedback: str = ""
    regenerate: bool = False


class FacebookPostRequest(BaseModel):
    image: str
    caption: str
    hashtags: Optional[List[str]] = None
    page_id: str
    page_access_token: str


# ======================================================
# Utility Functions
# ======================================================
def save_to_folder(ad: dict):
    """Save all images (versions) and log to folder named after UID."""
    uid = ad["uid"]
    folder = os.path.join(DATA_DIR, uid)
    os.makedirs(folder, exist_ok=True)

    for v in ad.get("versions", []):
        img_path = os.path.join(folder, f"image_v{v['version']}.png")
        with open(img_path, "wb") as f:
            f.write(base64.b64decode(v["image"].split(",")[1]))

    log_path = os.path.join(folder, "log.json")
    with open(log_path, "w") as f:
        json.dump(ad, f, indent=2)


def delete_folder(uid: str):
    """Delete an ad’s folder and all its data."""
    folder = os.path.join(DATA_DIR, uid)
    if os.path.exists(folder):
        shutil.rmtree(folder)


# ======================================================
# Gemini Helper
# ======================================================
def generate_gemini_image(prompt: str, n: int = 1) -> List[Tuple[str, bytes]]:
    """
    Use genai_client.models.generate_content(...) to generate images.
    Returns a list of (data_uri, raw_bytes).
    """
    try:
        response = genai_client.models.generate_content(
            model="gemini-2.5-flash-image-preview",
            contents=[prompt],
        )
    except Exception as e:
        raise RuntimeError(f"Gemini image request failed: {e}")

    results: List[Tuple[str, bytes]] = []

    # Handle both object-style and dict-like responses
    candidates = getattr(response, "candidates", None)
    if not candidates and isinstance(response, dict):
        candidates = response.get("candidates", [])

    if not candidates:
        raise RuntimeError("No candidates returned from Gemini")

    for cand in list(candidates)[:n]:
        parts = getattr(getattr(cand, "content", None), "parts", None)
        if not parts and isinstance(cand, dict):
            content = cand.get("content")
            if isinstance(content, dict):
                parts = content.get("parts", [])

        if not parts:
            continue

        found = False
        for part in parts:
            try:
                # Object-style inline_data
                if hasattr(part, "inline_data") and part.inline_data:
                    inline = part.inline_data
                    raw_data = getattr(inline, "data", None)
                    if raw_data:
                        if isinstance(raw_data, str):
                            s = raw_data.split(",", 1)[1] if raw_data.startswith("data:") else raw_data
                            raw = base64.b64decode(s)
                        else:
                            raw = bytes(raw_data)
                        b64 = base64.b64encode(raw).decode()
                        data_uri = f"data:image/png;base64,{b64}"
                        results.append((data_uri, raw))
                        found = True
                        break
            except Exception:
                pass

            try:
                # Dict-like inline_data
                if isinstance(part, dict) and "inline_data" in part:
                    dd = part["inline_data"].get("data")
                    if dd:
                        s = dd.split(",", 1)[1] if isinstance(dd, str) and dd.startswith("data:") else dd
                        raw = base64.b64decode(s)
                        b64 = base64.b64encode(raw).decode()
                        data_uri = f"data:image/png;base64,{b64}"
                        results.append((data_uri, raw))
                        found = True
                        break
            except Exception:
                pass

            try:
                # Data URI text fallback
                if isinstance(part, str) and part.startswith("data:image"):
                    b64_part = part.split(",", 1)[1]
                    raw = base64.b64decode(b64_part)
                    data_uri = f"data:image/png;base64,{b64_part}"
                    results.append((data_uri, raw))
                    found = True
                    break
            except Exception:
                pass

        if not found:
            try:
                cand_text = str(getattr(cand, "content", "")) if hasattr(cand, "content") else json.dumps(cand)
                if "base64," in cand_text:
                    tail = cand_text.split("base64,")[-1]
                    possible = tail.split('"')[0].split("'")[0].split("}")[0]
                    raw = base64.b64decode("".join(possible.split()))
                    b64 = base64.b64encode(raw).decode()
                    results.append((f"data:image/png;base64,{b64}", raw))
            except Exception:
                pass

    if not results:
        raise RuntimeError("No image data found in Gemini response")

    return results[:n]


# ======================================================
# Routes
# ======================================================

@app.post("/generate")
def generate_for_frontend(request: GenerateRequest):
    """Generate a caption, hashtags, and image for a product."""
    try:
        prompt = f"""
        You are an expert social media assistant. Based on the product info,
        return JSON with:
        - caption (2–3 sentences)
        - hashtags (5–7)
        - image_prompt (detailed Gemini prompt)
        Product Info: "{request.product_info}"
        """
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )

        content_json = json.loads(response.choices[0].message.content)

        generated = generate_gemini_image(content_json["image_prompt"], n=1)
        data_uri, _ = generated[0]

        ad_data = {
            "uid": str(uuid.uuid4()),
            "caption": content_json["caption"],
            "hashtags": content_json["hashtags"],
            "prompt": content_json["image_prompt"],
            "versions": [{"version": 1, "image": data_uri}],
        }

        saved = save_ad(ad_data)
        save_to_folder(saved)
        return {"success": True, "data": saved}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")


@app.post("/review-ad")
def review_ad(request: ReviewRequest):
    """Handle ad review and regeneration."""
    ad = get_ad(request.uid)
    if not ad:
        raise HTTPException(status_code=404, detail="Ad not found.")

    feedback_text = request.feedback or ""
    version_to_use = None

    # Determine requested version using GPT
    if feedback_text.strip():
        try:
            current_versions = [v["version"] for v in ad.get("versions", [])]
            previous_version = current_versions[-2] if len(current_versions) >= 2 else current_versions[0]

            analysis_prompt = f"""
            You are an assistant that ONLY returns a version number.
            Rules:
            - "first" -> 1
            - "previous" -> {previous_version}
            - "latest"/"last" -> {current_versions[-1]}
            - "vN" -> N
            - Ordinals (second=2, third=3, etc.)
            - Return 0 if unclear.
            Available: {', '.join(map(str, current_versions))}
            Feedback: "{feedback_text}"
            """

            analysis_resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": analysis_prompt}],
                max_tokens=5,
            )

            result = analysis_resp.choices[0].message.content.strip()
            if result.isdigit() and int(result) in current_versions:
                version_to_use = int(result)
        except Exception:
            pass

    if version_to_use:
        selected_version = next((v for v in ad.get("versions", []) if v["version"] == version_to_use), None)
        if selected_version:
            return {"message": f"Returning version {version_to_use}", "image": selected_version["image"]}
        raise HTTPException(status_code=404, detail=f"Version {version_to_use} not found.")

    if request.regenerate:
        last_version = ad.get("versions", [])[-1]["version"] if ad.get("versions") else 0
        new_version = last_version + 1
        new_prompt = f"{ad['prompt']} — Adjusted based on feedback: {feedback_text}"

        try:
            generated = generate_gemini_image(new_prompt, n=1)
            new_data_uri, _ = generated[0]
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Image regeneration failed: {e}")

        ad.setdefault("versions", []).append({"version": new_version, "image": new_data_uri})
        ad.update({"prompt": new_prompt, "review_feedback": feedback_text})

        saved = save_ad(ad)
        save_to_folder(saved)
        return {"message": f"Review complete, saved as v{new_version}", "ad": saved}

    return {"message": "No regeneration requested", "ad": ad}


@app.delete("/end-chat/{uid}")
def end_chat(uid: str):
    """Delete all data for a specific ad session."""
    delete_folder(uid)
    return {"message": f"Chat {uid} ended and data deleted."}


# ======================================================
# Facebook Posting
# ======================================================
def post_to_facebook_page(req: FacebookPostRequest):
    """Post an image to a Facebook Page using Graph API."""
    message = req.caption
    if req.hashtags:
        message += " " + " ".join(req.hashtags)

    url = f"https://graph.facebook.com/v23.0/{req.page_id}/photos"

    if req.image.startswith("http"):
        data = {"url": req.image, "caption": message, "access_token": req.page_access_token, "published": "true"}
        response = requests.post(url, data=data)
    else:
        try:
            image_data = base64.b64decode(req.image)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid base64 image string")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(image_data)
            tmp.flush()
            tmp_name = tmp.name

        with open(tmp_name, "rb") as f:
            files = {"source": f}
            data = {"caption": message, "access_token": req.page_access_token, "published": "true"}
            response = requests.post(url, data=data, files=files)

        os.remove(tmp_name)

    if response.status_code not in [200, 201]:
        try:
            error_detail = response.json()
        except Exception:
            error_detail = response.text
        raise HTTPException(
            status_code=response.status_code,
            detail={"error": "Facebook API error", "detail": error_detail},
        )

    return response.json()


@app.post("/facebook/post")
async def post_to_facebook(
    picture: UploadFile = File(...),
    caption: str = Form(...),
    hashtags: Optional[str] = Form(None),
    page_id: str = Form(...),
    page_access_token: str = Form(...),
):
    content = await picture.read()
    encoded_image = base64.b64encode(content).decode()

    req = FacebookPostRequest(
        image=encoded_image,
        caption=caption,
        hashtags=hashtags.split(" ") if hashtags else [],
        page_id=page_id,
        page_access_token=page_access_token,
    )

    fb_response = post_to_facebook_page(req)
    return {"status": "success", "facebook_response": fb_response}


# ======================================================
# Caption Generation
# ======================================================
@app.post("/generate_caption")
def generate_caption(data: dict):
    """Generate caption and hashtags from an image description."""
    try:
        prompt = f"""
        You are a social media assistant.
        Based on the image description below, generate:
        - A short, catchy caption (2-3 sentences)
        - 5-7 relevant hashtags
        Image description: "{data.get('image_info', '')}"
        Return as JSON with keys: caption, hashtags
        """

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )

        content = json.loads(response.choices[0].message.content)
        return {"success": True, "caption": content["caption"], "hashtags": content["hashtags"]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Caption generation failed: {e}")


# ======================================================
# Facebook Insights
# ======================================================
@app.get("/post-insights")
def get_post_insights(
    post_id: str = Query(..., description="Facebook Post ID"),
    page_id: str = Query(..., description="Facebook Page ID"),
    access_token: str = Query(..., description="Facebook Access Token"),
):
    """Fetch Facebook post analytics from the Graph API."""
    
    url = f"https://graph.facebook.com/v23.0/{page_id}_{post_id}/insights"

    params = {
        "metric": (
            "post_impressions,post_impressions_paid,post_impressions_organic,"
            "post_impressions_viral,post_impressions_nonviral,post_clicks,post_clicks_by_type,"
            "post_reactions_like_total,post_reactions_love_total,post_reactions_wow_total,"
            "post_reactions_haha_total,post_reactions_sorry_total,post_reactions_anger_total"
        ),
        "access_token": access_token,
    }

    response = requests.get(url, params=params)
    data = response.json()

    if response.status_code != 200:
        raise HTTPException(status_code=response.status_code, detail=data)

    insights = {
        metric["name"]: metric.get("values", [{}])[0].get("value")
        for metric in data.get("data", [])
    }

    return {
        "page_id": page_id,
        "post_id": post_id,
        "insights": insights
    }
# ======================================================
# Facebook Page Verification
# ======================================================
GRAPH_BASE = "https://graph.facebook.com"
API_VERSION = "v19.0"
SYSTEM_USER_TOKEN_ENV = os.getenv("SYSTEM_USER_TOKEN")


def list_pages_raw(system_token: str):
    """Return list of pages accessible by the system user token."""
    if not system_token:
        raise ValueError("system_token is required")

    url = f"{GRAPH_BASE}/{API_VERSION}/me/accounts"
    params = {"access_token": system_token, "limit": 200}
    r = requests.get(url, params=params)

    try:
        data = r.json()
    except Exception:
        raise RuntimeError(f"Invalid response listing pages: {r.text}")

    if r.status_code != 200:
        raise RuntimeError(json.dumps(data))

    return data.get("data", [])


class BusinessProfileRequest(BaseModel):
    business_profile_id: str


@app.get("/pages")
async def list_pages(token: Optional[str] = None):
    """List pages accessible by the provided system user token."""
    system_token = token or SYSTEM_USER_TOKEN_ENV
    if not system_token:
        raise HTTPException(
            status_code=400,
            detail="No system user token provided. Pass ?token=... or set SYSTEM_USER_TOKEN in env.",
        )

    try:
        pages = list_pages_raw(system_token)
        return {"pages": pages}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/facebook")
async def verify_business_profile(request: BusinessProfileRequest):
    """Verify if a Business Profile ID exists among accessible Facebook pages."""
    system_token = SYSTEM_USER_TOKEN_ENV
    if not system_token:
        raise HTTPException(status_code=400, detail="SYSTEM_USER_TOKEN not configured on server.")

    try:
        pages = list_pages_raw(system_token)
        match = next((p for p in pages if str(p.get("id")) == request.business_profile_id), None)

        if match:
            return {
                "status": "success",
                "message": "Authenticated successfully",
                "page_name": match.get("name"),
            }
        raise HTTPException(status_code=404, detail="Business Profile ID not found among accessible pages.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
from datetime import datetime
import httpx
from typing import Dict, List, Optional, Set
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException



class FBRequest(BaseModel):
    page_id: str
    post_id: str
    access_token: str
    contact_email: str
    post_caption: Optional[str] = None  # NEW: Post caption for context
    post_hashtags: Optional[str] = None  # NEW: Hashtags for context
    company_name: Optional[str] = "our company"  # NEW: Your company name
    platform: Optional[str] = None

GRAPH_URL = "https://graph.facebook.com/v20.0"

# Track which comments we've already replied to (comment_id -> our_reply_id)
fb_replied_comments: Dict[str, str] = {}
fb_bot_reply_ids: Set[str] = set()





def should_reply_to_message(message: str) -> bool:
    """Check if message warrants a reply (filter out very short/empty messages)"""
    if not message or len(message.strip()) < 2:
        return False
    
    # Don't reply to automated messages
    automated_phrases = [
        "automated reply",
        "auto reply",
        "this is a bot"
    ]
    message_lower = message.lower()
    if any(phrase in message_lower for phrase in automated_phrases):
        return False
    
    return True


async def generate_ai_reply(
    message: str,
    contact_email: str,
    user_name: str,
    post_context: Dict[str, str]
) -> str:
    """
    Generate contextual AI reply based on:
    - User's comment
    - Post caption and hashtags (what the post is about)
    - Detected keywords and intent
    """
    message_lower = message.lower()
    
    # Extract context
    post_caption = post_context.get("caption", "")
    post_hashtags = post_context.get("hashtags", "")
    company_name = post_context.get("company_name", "our company")
    
    # Build context understanding from post
    post_topic = f"{post_caption} {post_hashtags}".lower()
    
    # Detect what the post is about
    is_about_ai = any(word in post_topic for word in ["ai", "artificial intelligence", "machine learning", "automation", "chatbot"])
    is_about_software = any(word in post_topic for word in ["software", "development", "app", "web", "custom software"])
    is_about_service = any(word in post_topic for word in ["service", "solution", "consulting"])
    
    # PRIORITY 1: Direct questions about services/products
    service_keywords = ["provide", "offer", "do you have", "can you", "are you", "service", "solution"]
    if any(keyword in message_lower for keyword in service_keywords):
        
        # AI/Automation related inquiry
        if any(word in message_lower for word in ["ai", "agent", "automation", "chatbot", "bot", "intelligent"]):
            return (
                f"Hi {user_name}! 👋 Yes, we specialize in AI Agent development and automation solutions! "
                f"We can build custom AI agents, chatbots, and intelligent automation systems tailored to your needs. "
                f"Let's discuss your project - reach out at {contact_email}! 🚀"
            )
        
        # Software development inquiry
        if any(word in message_lower for word in ["software", "app", "website", "web", "develop", "build"]):
            return (
                f"Hi {user_name}! 👋 Absolutely! We provide custom software development services including "
                f"web apps, mobile apps, and enterprise solutions. "
                f"Contact us at {contact_email} to discuss your project requirements! 💻"
            )
        
        # Generic service inquiry
        return (
            f"Hi {user_name}! 👋 Yes, we'd love to help! We offer {post_caption[:100] if post_caption else 'custom solutions'}. "
            f"Please reach out at {contact_email} to discuss your specific needs! 🎯"
        )
    
    # PRIORITY 2: Pricing/cost inquiries
    pricing_keywords = ["price", "cost", "how much", "payment", "fee", "charge", "rate", "quote", "budget"]
    if any(keyword in message_lower for keyword in pricing_keywords):
        return (
            f"Hi {user_name}! Thanks for your interest! 💼 "
            f"Our pricing varies based on project scope and requirements. "
            f"Email us at {contact_email} with your project details, and we'll send you a custom quote! 📧"
        )
    
    # PRIORITY 3: Contact/reach out requests
    contact_keywords = ["contact", "email", "reach", "call", "phone", "get in touch", "message"]
    if any(keyword in message_lower for keyword in contact_keywords):
        return (
            f"Hi {user_name}! 📧 You can reach us at {contact_email}. "
            f"We typically respond within 24 hours. Looking forward to connecting with you! 🤝"
        )
    
    # PRIORITY 4: Interest/curiosity expressions
    interest_keywords = ["interested", "tell me more", "want to know", "curious", "info", "information", "details"]
    if any(keyword in message_lower for keyword in interest_keywords):
        if is_about_ai:
            return (
                f"Hi {user_name}! 🤖 We'd love to share more about our AI solutions! "
                f"We build intelligent agents, automation systems, and custom AI tools. "
                f"Email {contact_email} and let's explore how AI can transform your business! ✨"
            )
        elif is_about_software:
            return (
                f"Hi {user_name}! 💻 We specialize in custom software development - from web apps to mobile solutions. "
                f"Reach out at {contact_email} and we'll share more details about how we can help! 🚀"
            )
        else:
            return (
                f"Hi {user_name}! Thanks for your interest! 🌟 "
                f"We'd be happy to share more details about our services. "
                f"Contact us at {contact_email} and let's chat! 💬"
            )
    
    # PRIORITY 5: Questions (general)
    if "?" in message or any(word in message_lower for word in ["how", "what", "when", "where", "why", "which"]):
        return (
            f"Hi {user_name}! 👋 Great question! "
            f"To give you the most accurate answer, please email us at {contact_email} with more details. "
            f"We're here to help! 🤝"
        )
    
    # PRIORITY 6: Positive engagement (likes, appreciation)
    positive_keywords = ["great", "awesome", "amazing", "love", "nice", "good", "excellent", "thank", "thanks"]
    if any(keyword in message_lower for keyword in positive_keywords):
        return (
            f"Thank you so much, {user_name}! 🙏 We really appreciate your support! "
            f"If you ever need {company_name}'s services, feel free to reach out at {contact_email}! 💙"
        )
    
    # PRIORITY 7: Negative feedback
    negative_keywords = ["bad", "poor", "terrible", "worst", "disappointing", "issue", "problem", "complaint"]
    if any(keyword in message_lower for keyword in negative_keywords):
        return (
            f"Hi {user_name}, we're sorry to hear that. 😔 "
            f"Your feedback is important to us. Please contact us directly at {contact_email} "
            f"so we can address your concerns properly. 🤝"
        )
    
    # DEFAULT: Generic but contextual reply
    if is_about_ai:
        return (
            f"Hi {user_name}! 🤖 Thanks for engaging with our AI solutions post! "
            f"If you're interested in AI agents or automation, reach out at {contact_email}. "
            f"We'd love to discuss how we can help! 🚀"
        )
    elif is_about_software:
        return (
            f"Hi {user_name}! 💻 Thanks for your comment! "
            f"We specialize in custom software development. "
            f"Contact us at {contact_email} if you have any projects in mind! 🎯"
        )
    else:
        return (
            f"Hi {user_name}! Thanks for your comment! 🌟 "
            f"Feel free to reach out at {contact_email} if you have any questions or need assistance! 🤝"
        )


async def post_reply_to_facebook(
    client: httpx.AsyncClient,
    comment_id: str,
    reply_message: str,
    access_token: str
) -> Optional[str]:
    """Post a reply to a Facebook comment and return the reply ID"""
    reply_url = f"{GRAPH_URL}/{comment_id}/comments"
    payload = {
        "message": reply_message,
        "access_token": access_token
    }
    
    try:
        reply_res = await client.post(reply_url, data=payload)
        
        if reply_res.status_code == 200:
            reply_data = reply_res.json()
            reply_id = reply_data.get("id")
            if reply_id:
               fb_bot_reply_ids.add(reply_id)
               return reply_id
        else:
            print(f"Failed to post reply to {comment_id}: {reply_res.text}")
            return None
            
    except Exception as e:
        print(f"Exception posting reply to {comment_id}: {str(e)}")
        return None


async def process_single_comment(
    comment_data: Dict,
    page_id: str,
    client: httpx.AsyncClient,
    access_token: str,
    contact_email: str,
    post_context: Dict[str, str],
    results: List[Dict]
) -> None:
    """Process a single comment (top-level or reply) and generate auto-reply if needed"""
    
    comment_id = comment_data.get("id")
    message = comment_data.get("message", "").strip()
    from_info = comment_data.get("from", {})
    
    from_id = from_info.get("id")
    user_name = from_info.get("name", "User")
    
    # Skip if no comment ID or message
    if not comment_id or not message:
        return
    
    # Skip if this is the page itself commenting
    if str(from_id) == str(page_id):
        print(f"Skipping page's own comment: {comment_id}")
        return
    
    # Skip if this is one of our bot's replies
    if comment_id in fb_bot_reply_ids:
        print(f"Skipping bot's own reply: {comment_id}")
        return
    
    # Skip if we've already replied to this comment
    if comment_id in fb_replied_comments:
        print(f"Already replied to comment {comment_id}, skipping")
        return
    
    # Check if message should get a reply
    if not should_reply_to_message(message):
        print(f"Message too short or automated, skipping: {comment_id}")
        return
    
    # Generate AI reply with post context
    ai_reply = await generate_ai_reply(message, contact_email, user_name, post_context)
    
    # Post reply to Facebook
    reply_id = await post_reply_to_facebook(client, comment_id, ai_reply, access_token)
    
    if reply_id:
        # Mark this comment as replied
        fb_replied_comments[comment_id] = reply_id
        
        results.append({
            "status": "success",
            "comment_id": comment_id,
            "user": user_name,
            "user_message": message,
            "bot_reply": ai_reply,
            "reply_id": reply_id
        })
        print(f"Successfully replied to {user_name}'s comment {comment_id}")
    else:
        results.append({
            "status": "failed",
            "comment_id": comment_id,
            "user": user_name,
            "user_message": message,
            "error": "Failed to post reply"
        })


@app.post("/process_facebook_comments")
async def process_facebook_comments(req: FBRequest):
    """
    Main endpoint to process Facebook post comments and generate auto-replies.
    
    NOW WITH POST CONTEXT for better AI replies!
    """
    
    page_id = req.page_id
    post_id = req.post_id
    access_token = req.access_token
    contact_email = req.contact_email
    
    # Build post context for AI understanding
    post_context = {
        "caption": req.post_caption or "",
        "hashtags": req.post_hashtags or "",
        "company_name": req.company_name or "our company"
    }
    
    # Construct full post ID (format: pageId_postId)
    full_post_id = f"{page_id}_{post_id}"
    
    results = []
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        # Fetch comments with nested replies
        comments_url = (
            f"{GRAPH_URL}/{full_post_id}/comments"
            f"?fields=id,message,created_time,from{{id,name}},comments{{id,message,created_time,from{{id,name}}}}"
            f"&access_token={access_token}"
            f"&limit=100"
        )
        
        try:
            fb_resp = await client.get(comments_url)
            
            if fb_resp.status_code != 200:
                raise HTTPException(
                    status_code=fb_resp.status_code,
                    detail=f"Facebook API error: {fb_resp.text}"
                )
            
            data = fb_resp.json()
            comments = data.get("data", [])
            
            print(f"Fetched {len(comments)} top-level comments")
            print(f"Post context: {post_context}")
            
            # Process each top-level comment
            for comment in comments:
                # Process the main comment
                await process_single_comment(
                    comment, page_id, client, access_token, contact_email, post_context, results
                )
                
                # Process nested replies (sub-comments)
                nested_comments = comment.get("comments", {}).get("data", [])
                for nested_comment in nested_comments:
                    await process_single_comment(
                        nested_comment, page_id, client, access_token, contact_email, post_context, results
                    )
            
            # Summary statistics
            successful = sum(1 for r in results if r.get("status") == "success")
            failed = sum(1 for r in results if r.get("status") == "failed")
            
            return {
                "status": "completed",
                "post_context": post_context,
                "total_processed": len(results),
                "successful_replies": successful,
                "failed_replies": failed,
                "details": results
            }
            
        except httpx.HTTPError as e:
            raise HTTPException(status_code=500, detail=f"HTTP error: {str(e)}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error processing comments: {str(e)}")


@app.get("/stats")
async def get_stats():
    """Get statistics about bot activity"""
    return {
        "total_comments_replied": len(fb_replied_comments),
        "bot_replies_tracked": len(fb_bot_reply_ids),
        "replied_comment_ids": list(fb_replied_comments.keys())
    }


@app.post("/reset")
async def reset_tracking():
    """Reset all tracking (useful for testing or fresh start)"""
    fb_replied_comments.clear()
    fb_bot_reply_ids.clear()
    return {"status": "tracking reset", "message": "All reply tracking has been cleared"}


# Request model for Instagram
class InstaRequest(BaseModel):
    post_id: str
    access_token: str
    contact_email: str
    post_data: Optional[Dict] = None  # Includes caption, hashtags, image URL
    company_name: Optional[str] = "our company"
    platform: Optional[str] = "instagram"

INSTAGRAM_GRAPH_URL = "https://graph.facebook.com/v24.0"

# Track which comments we've already replied to (comment_id -> our_reply_id)
insta_replied_comments: Dict[str, str] = {}
# Track our bot's reply IDs to avoid replying to ourselves
insta_bot_reply_ids: Set[str] = set()

def should_reply_to_message(message: str) -> bool:
    """Check if message warrants a reply (filter out very short/empty messages)"""
    if not message or len(message.strip()) < 2:
        return False
    automated_phrases = ["automated reply", "auto reply", "this is a bot"]
    message_lower = message.lower()
    return not any(phrase in message_lower for phrase in automated_phrases)

async def generate_ai_reply(
    message: str,
    contact_email: str,
    user_name: str,
    post_context: Dict[str, str]
) -> str:
    """Generate contextual AI reply based on user comment and post data"""
    message_lower = message.lower()
    post_caption = post_context.get("caption", "")
    post_hashtags = post_context.get("hashtags", "")
    company_name = post_context.get("company_name", "our company")
    post_topic = f"{post_caption} {post_hashtags}".lower()

    # Simple keyword matching (same logic as FB bot)
    if any(word in message_lower for word in ["price", "cost", "quote", "budget"]):
        return f"Hi {user_name}! 💼 Please email us at {contact_email} for pricing and quotes!"
    if any(word in message_lower for word in ["contact", "email", "reach"]):
        return f"Hi {user_name}! 📧 You can reach us at {contact_email}. Looking forward to connecting!"
    if any(word in message_lower for word in ["ai", "automation", "bot"]):
        return f"Hi {user_name}! 🤖 We offer AI and automation solutions. Contact {contact_email} to learn more!"
    if "?" in message or any(word in message_lower for word in ["how", "what", "when", "why"]):
        return f"Hi {user_name}! 👋 Great question! Please email {contact_email} for details."
    # Default reply
    return f"Hi {user_name}! Thanks for engaging! Reach out at {contact_email} for more info."

async def post_reply_to_instagram(
    client: httpx.AsyncClient,
    comment_id: str,
    reply_message: str,
    access_token: str
) -> Optional[str]:
    """Post a reply to an Instagram comment"""
    reply_url = f"{INSTAGRAM_GRAPH_URL}/{comment_id}/replies"
    payload = {
        "message": reply_message,
        "access_token": access_token
    }
    try:
        res = await client.post(reply_url, data=payload)
        if res.status_code == 200:
            reply_id = res.json().get("id")
            if reply_id:
                insta_bot_reply_ids.add(reply_id)
                return reply_id
        else:
            print(f"Failed to post reply to {comment_id}: {res.text}")
            return None
    except Exception as e:
        print(f"Exception posting reply to {comment_id}: {str(e)}")
        return None

async def process_insta_single_comment(
    comment_data: Dict,
    client: httpx.AsyncClient,
    access_token: str,
    contact_email: str,
    post_context: Dict[str, str],
    results: List[Dict]
):
    """Process a single Instagram comment and generate auto-reply if needed"""
    comment_id = comment_data.get("id")
    message = comment_data.get("text", "").strip()
    user_name = comment_data.get("username", "User")

    if not comment_id or not message or comment_id in insta_bot_reply_ids or comment_id in insta_replied_comments:
        return

    if not should_reply_to_message(message):
        return

    ai_reply = await generate_ai_reply(message, contact_email, user_name, post_context)
    reply_id = await post_reply_to_instagram(client, comment_id, ai_reply, access_token)

    if reply_id:
        insta_replied_comments[comment_id] = reply_id
        results.append({
            "status": "success",
            "comment_id": comment_id,
            "user": user_name,
            "user_message": message,
            "bot_reply": ai_reply,
            "reply_id": reply_id
        })
    else:
        results.append({
            "status": "failed",
            "comment_id": comment_id,
            "user": user_name,
            "user_message": message,
            "error": "Failed to post reply"
        })

@app.post("/process_instagram_comments")
async def process_instagram_comments(req: InstaRequest):
    """Process Instagram post comments and generate auto-replies"""
    access_token = req.access_token
    post_id = req.post_id
    contact_email = req.contact_email
    post_context = {
        "caption": req.post_data.get("caption", "") if req.post_data else "",
        "hashtags": req.post_data.get("hashtags", "") if req.post_data else "",
        "company_name": req.company_name
    }

    results = []
    async with httpx.AsyncClient(timeout=30.0) as client:
        comments_url = (
            f"{INSTAGRAM_GRAPH_URL}/{post_id}?fields=comments{{id,text,username,timestamp,replies{{id,text,username,timestamp}}}}"
            f"&access_token={access_token}"
        )
        try:
            resp = await client.get(comments_url)
            if resp.status_code != 200:
                raise HTTPException(status_code=resp.status_code, detail=f"Instagram API error: {resp.text}")
            data = resp.json()
            comments = data.get("comments", {}).get("data", [])
            for comment in comments:
                await process_insta_single_comment(comment, client, access_token, contact_email, post_context, results)
                nested_comments = comment.get("replies", {}).get("data", [])
                for nested in nested_comments:
                    await process_insta_single_comment(nested, client, access_token, contact_email, post_context, results)
            return {
                "status": "completed",
                "total_processed": len(results),
                "successful_replies": sum(1 for r in results if r["status"] == "success"),
                "failed_replies": sum(1 for r in results if r["status"] == "failed"),
                "details": results
            }
        except httpx.HTTPError as e:
            raise HTTPException(status_code=500, detail=f"HTTP error: {str(e)}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error processing comments: {str(e)}")

@app.post("/reset_instagram_tracking")
async def reset_instagram_tracking():
    insta_replied_comments.clear()
    insta_bot_reply_ids.clear()
    return {"status": "tracking reset", "message": "All Instagram reply tracking cleared"}

@app.get("/instagram_stats")
async def get_instagram_stats():
    return {
        "total_comments_replied": len(insta_replied_comments),
        "bot_replies_tracked": len(insta_bot_reply_ids),
        "replied_comment_ids": list(insta_replied_comments.keys())
    }