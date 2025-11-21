import os
import json
import base64
import shutil
import uuid
from typing import List, Optional, Tuple, Any
from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from ad_store import get_ad, save_ad, get_last_ad  
import requests ,re
import tempfile

# Gemini SDK 
from google import genai

# ---------------------------
# Load keys
# ---------------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not found in environment (.env).")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in environment (.env).")

# OpenAI client for text 
client = OpenAI(api_key=OPENAI_API_KEY)

# Gemini client for images using genai SDK 
genai_client = genai.Client(api_key=GEMINI_API_KEY)

# ---------------------------
# App + data dir
# ---------------------------
DATA_DIR = "ads_data"
os.makedirs(DATA_DIR, exist_ok=True)

app = FastAPI(title="Post Generator API")

# ---------------------------
# Request Models
# ---------------------------
class GenerateRequest(BaseModel):
    product_info: str

class ReviewRequest(BaseModel):
    uid: str
    feedback: str = ""
    regenerate: bool = False

class FacebookPostRequest(BaseModel):
    image: str                    # Required (URL or base64 string)
    caption: str                  # Required caption
    hashtags: Optional[List[str]] = None
    page_id: str
    page_access_token: str        # PAGE access token

# ---------------------------
# Utilities: saving / deleting
# ---------------------------
def save_to_folder(ad: dict):
    """Save all images (versions) + log to folder named after uid"""
    uid = ad["uid"]
    folder = os.path.join(DATA_DIR, uid)
    os.makedirs(folder, exist_ok=True)

    # Save all image versions 
    for v in ad.get("versions", []):
        img_path = os.path.join(folder, f"image_v{v['version']}.png")
        with open(img_path, "wb") as f:
            f.write(base64.b64decode(v["image"].split(",")[1]))

    # Save log
    log_path = os.path.join(folder, "log.json")
    with open(log_path, "w") as f:
        json.dump(ad, f, indent=2)

def delete_folder(uid: str):
    folder = os.path.join(DATA_DIR, uid)
    if os.path.exists(folder):
        shutil.rmtree(folder)

# ---------------------------
# Gemini helper function
# ---------------------------
def generate_gemini_image(prompt: str, n: int = 1) -> List[Tuple[str, bytes]]:
    """
    Use genai_client.models.generate_content(...) to generate images.
    Returns a list of (data_uri, raw_bytes). Uses the SDK response shape you provided.
    """
    try:
        response = genai_client.models.generate_content(
            model="gemini-2.5-flash-image-preview",
            contents=[prompt],
        )
    except Exception as e:
        raise RuntimeError(f"Gemini image request failed: {e}")

    results: List[Tuple[str, bytes]] = []

    # Normalize candidate access for both object-style SDK responses and dict-like fallbacks
    candidates = None
    # object-style
    if hasattr(response, "candidates"):
        candidates = response.candidates
    else:
        # dict fallback
        try:
            candidates = response.get("candidates", None) if isinstance(response, dict) else None
        except Exception:
            candidates = None

    if not candidates or not isinstance(candidates, (list, tuple)):
        raise RuntimeError("No candidates returned from Gemini")

    for cand in list(candidates)[:n]:
        parts = None
        # object-style
        if hasattr(cand, "content"):
            content = cand.content
            if hasattr(content, "parts"):
                parts = content.parts
            else:
                # try dict-like
                try:
                    parts = content.get("parts", None) if isinstance(content, dict) else None
                except Exception:
                    parts = None
        else:
            # dict-like candidate
            try:
                content = cand.get("content", None) if isinstance(cand, dict) else None
                if isinstance(content, dict) and "parts" in content:
                    parts = content["parts"]
            except Exception:
                parts = None

        if not parts:
            # nothing to extract from this candidate; skip
            continue

        
        found = False
        for part in parts:
            
            try:
                if hasattr(part, "inline_data") and getattr(part, "inline_data") is not None:
                    inline = part.inline_data
                    
                    raw = None
                    if hasattr(inline, "data") and inline.data is not None:
                        raw_candidate = inline.data
                        # If it's bytes-like, use directly
                        if isinstance(raw_candidate, (bytes, bytearray)):
                            raw = bytes(raw_candidate)
                        # If it's a base64 string, decode
                        elif isinstance(raw_candidate, str):
                            s = raw_candidate
                            if s.startswith("data:"):
                                s = s.split(",", 1)[1]
                            raw = base64.b64decode(s)
                    if raw:
                        b64 = base64.b64encode(raw).decode("utf-8")
                        data_uri = f"data:image/png;base64,{b64}"
                        results.append((data_uri, raw))
                        found = True
                        break
            except Exception:
                # continue to other patterns
                pass

            # dict-like part: part may be a dict containing inline_data -> {'inline_data': {'data': '<base64>'}}
            try:
                if isinstance(part, dict) and "inline_data" in part and isinstance(part["inline_data"], dict):
                    dd = part["inline_data"].get("data")
                    if dd:
                        if isinstance(dd, (bytes, bytearray)):
                            raw = bytes(dd)
                        else:
                            s = dd
                            if s.startswith("data:"):
                                s = s.split(",", 1)[1]
                            raw = base64.b64decode(s)
                        b64 = base64.b64encode(raw).decode("utf-8")
                        data_uri = f"data:image/png;base64,{b64}"
                        results.append((data_uri, raw))
                        found = True
                        break
            except Exception:
                pass

            # Another fallback: part may be a text string containing a data URI
            try:
                if isinstance(part, str):
                    s = part
                    if s.startswith("data:image"):
                        b64_part = s.split(",", 1)[1]
                        raw = base64.b64decode(b64_part)
                        data_uri = f"data:image/png;base64,{b64_part}"
                        results.append((data_uri, raw))
                        found = True
                        break
            except Exception:
                pass

        if not found:
            
            try:
                cand_text = None
                if hasattr(cand, "content"):
                    # try converting to string and searching
                    cand_text = str(cand.content)
                elif isinstance(cand, dict):
                    cand_text = json.dumps(cand)
                if cand_text and "base64" in cand_text:
                    # very rough heuristic to extract after "base64," occurrence
                    if "base64," in cand_text:
                        tail = cand_text.split("base64,")[-1]
                        # trim by common delimiters
                        possible = tail.split('"')[0].split("'")[0].split("}")[0]
                        possible_clean = "".join(possible.split())
                        raw = base64.b64decode(possible_clean)
                        b64 = base64.b64encode(raw).decode("utf-8")
                        results.append((f"data:image/png;base64,{b64}", raw))
                        continue
            except Exception:
                pass

    if not results:
        raise RuntimeError("No image data found in Gemini response")

    # Ensure exactly n results (truncate if more)
    return results[:n]

# ---------------------------
# /generate Route
# ---------------------------
@app.post("/generate")
def generate_for_frontend(request: GenerateRequest):
    try:
        prompt = f"""
        You are an expert social media assistant. Based on the product info, 
        return a JSON with:
        - caption: engaging caption (2–3 sentences)
        - hashtags: list of 5–7 relevant hashtags
        - image_prompt: a detailed Gemini prompt

        Product Info: "{request.product_info}"
        """
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )

        content_json = json.loads(response.choices[0].message.content)

        # --- Generate image with Gemini (SDK generate_content) ---
        generated = generate_gemini_image(content_json["image_prompt"], n=1)
        data_uri, raw_bytes = generated[0]

        ad_data = {
            "uid": str(uuid.uuid4()),
            "caption": content_json["caption"],
            "hashtags": content_json["hashtags"],
            "prompt": content_json["image_prompt"],
            "versions": [{"version": 1, "image": data_uri}]
        }

        saved = save_ad(ad_data)
        # save the PNG by decoding data_uri 
        save_to_folder(saved)
        return {"success": True, "data": saved}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

# ---------------------------
# /review-ad Route
# ---------------------------
@app.post("/review-ad")
def review_ad(request: ReviewRequest):
    ad = get_ad(request.uid)
    if not ad:
        raise HTTPException(status_code=404, detail="Ad not found.")

    feedback_text = request.feedback or ""
    version_to_use = None

    # -------------------
    # 1️⃣ Strict GPT-based version parsing
    # -------------------
    if feedback_text.strip():
        try:
            current_versions = [v['version'] for v in ad.get('versions', [])]

           
            if len(current_versions) >= 2:
                previous_version = current_versions[-2]  # second-to-last
            else:
                previous_version = current_versions[0]   # only one version exists

            analysis_prompt = f"""
You are an assistant that ONLY returns a single number representing the image version the user wants. 
Rules:
- If the user says "first", return 1.
- If the user says "previous" or "last pic before current", return {previous_version}.
- If the user says "latest" or "last" or "most recent", return {current_versions[-1]}.
- If the user specifies "vN" (like v2 or v3), return N.
- If the user mentions ordinals like "second" or "third", map them to version numbers: first=1, second=2, third=3.
- ONLY return a number. Do NOT return any text, punctuation, or explanation.
- If you cannot determine a version, return 0.

Available versions: {', '.join(map(str, current_versions))}

User feedback: "{feedback_text}"
"""
            analysis_resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": analysis_prompt}],
                max_tokens=5
            )
            result = analysis_resp.choices[0].message.content.strip()
            if result.isdigit() and int(result) in current_versions:
                version_to_use = int(result)
        except Exception:
            pass  # fallback if GPT fails

    # -------------------
    # 2️⃣ Return requested version if determined
    # -------------------
    if version_to_use:
        selected_version = next((v for v in ad.get("versions", []) if v["version"] == version_to_use), None)
        if selected_version:
            return {"message": f"Returning version {version_to_use}", "image": selected_version["image"]}
        else:
            raise HTTPException(status_code=404, detail=f"Version {version_to_use} not found.")

    # -------------------
    # 3️⃣ Regenerate image if requested
    # -------------------
    if request.regenerate:
        # Regenerate based on feedback
        last_version_number = ad.get("versions", [])[-1]["version"] if ad.get("versions") else 0
        new_version_number = last_version_number + 1
        new_prompt = f"{ad['prompt']} — Adjusted based on feedback: {feedback_text}"

        try:
            generated = generate_gemini_image(new_prompt, n=1)
            new_data_uri, new_raw = generated[0]
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Image regeneration failed: {e}")

        ad.setdefault("versions", []).append({"version": new_version_number, "image": new_data_uri})
        ad["prompt"] = new_prompt
        ad["review_feedback"] = feedback_text

        saved = save_ad(ad)
        save_to_folder(saved)
        return {"message": f"Review complete, saved as v{new_version_number}", "ad": saved}

    # -------------------
    # 4️⃣ No regeneration or retrieval
    # -------------------
    return {"message": "No regeneration requested", "ad": ad}

# ---------------------------
# /end-chat Route
# ---------------------------
@app.delete("/end-chat/{uid}")
def end_chat(uid: str):
    delete_folder(uid)
    return {"message": f"Chat {uid} ended and data deleted."}

# ---------------------------
# Facebook helper + route (unchanged behavior)
# ---------------------------
def post_to_facebook_page(req: FacebookPostRequest):
    """
    Post an image to a Facebook Page using Graph API v23.0.
    Supports both image URLs and base64-encoded images.
    """
    message = req.caption
    if req.hashtags:
        message += " " + " ".join(req.hashtags)

    url = f"https://graph.facebook.com/v23.0/{req.page_id}/photos"

    # Case 1: Direct image URL
    if req.image.startswith("http"):
        data = {
            "url": req.image,
            "caption": message,
            "access_token": req.page_access_token,
            "published": "true"
        }
        response = requests.post(url, data=data)

    # Case 2: Base64-encoded image
    else:
        try:
            image_data = base64.b64decode(req.image)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid base64 image string")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
            tmp_file.write(image_data)
            tmp_file.flush()
            tmp_file_name = tmp_file.name

        with open(tmp_file_name, "rb") as f:
            files = {"source": f}
            data = {
                "caption": message,
                "access_token": req.page_access_token,
                "published": "true"
            }
            response = requests.post(url, data=data, files=files)

        os.remove(tmp_file_name)

    # Handle errors
    if response.status_code not in [200, 201]:
        try:
            error_detail = response.json()
        except Exception:
            error_detail = response.text
        raise HTTPException(
            status_code=response.status_code,
            detail={
                "error": "Facebook API error",
                "detail": error_detail
            }
        )

    return response.json()


@app.post("/facebook/post")
async def post_to_facebook(
    picture: UploadFile = File(...),
    caption: str = Form(...),
    hashtags: Optional[str] = Form(None),
    page_id: str = Form(...),
    page_access_token: str = Form(...)
):
    content = await picture.read()
    encoded_image = base64.b64encode(content).decode("utf-8")

    req = FacebookPostRequest(
        image=encoded_image,   # base64 string
        caption=caption,
        hashtags=hashtags.split(" ") if hashtags else [],
        page_id=page_id,
        page_access_token=page_access_token,
    )

    fb_response = post_to_facebook_page(req)
    return {"status": "success", "facebook_response": fb_response}

from fastapi.responses import JSONResponse

@app.get("/get-post-analytics")
def get_post_analytics(post_link: str, access_token: str):
    try:
        # Extract numeric IDs from post link
        match = re.search(r"facebook\.com/(\d+)/posts/(\d+)", post_link)
        if not match:
            raise HTTPException(status_code=400, detail="Invalid post link")

        full_post_id = f"{match.group(1)}_{match.group(2)}"

        # Metrics to fetch (start small; you can expand later)
        metrics = "post_impressions"
        url = f"https://graph.facebook.com/v23.0/{full_post_id}/insights?metric={metrics}&access_token=EAAKUMG5U7gIBPkfqZBMmz6rePJP27lpUBofTKpm5ppUC9dfZBxY0EBj0FHBLNYTsBzjXXW7lDe7LruHNsn9MIHjmMZA3X78CLqZBaZB0aJBHoQGOdNXH6wx0mVRlOkvgziPH6PEcu2rvG73YGyK4IZAff1OQlFdhieFNPoZA6FnVoRuJZASfhZCQoGUbTaKWmF18HKdvzZAk8E"

        res = requests.get(url)
        data = res.json()
        
        # If Facebook API error
        if "error" in data:
            return JSONResponse(status_code=400, content=data)

        # Simplify response for frontend
        simplified = {
            "post_id": full_post_id,
            "analytics": [
                {
                    "metric": item["name"],
                    "value": item["values"][0]["value"],
                    "title": item["title"],
                    "description": item["description"]
                }
                for item in data.get("data", [])
            ]
        }

        return simplified

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))