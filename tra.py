from langchain.llms.base import LLM
import requests
import re
# Replace with your valid Sarvam API Key
SARVAM_API_KEY = "sk_ntja0eyf_ujEDi5ssCTobVtz50OXecDAP"

# Custom Sarvam Hindi LLM class
class SarvamHindiLLM(LLM):
    def _call(self, prompt: str, stop=None):
        url = "https://api.sarvam.ai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {SARVAM_API_KEY}"}
        payload = {
            "model": "sarvam-m",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7
        }

        try:
            response = requests.post(url, json=payload, headers=headers, timeout=15)
            data = response.json()
            if "choices" in data and data["choices"]:
                return data["choices"][0]["message"]["content"]
            elif "error" in data:
                return f"⚠️ Sarvam API error: {data['error']['message']}"
            else:
                return None
        except Exception as e:
            return f"⚠️ Sarvam request failed: {str(e)}"

    @property
    def _identifying_params(self):
        return {"model": "sarvam-hindi"}

    @property
    def _llm_type(self):
        return "sarvam"


sarvam_llm = SarvamHindiLLM()

def detect_language(text):
    hindi_chars = re.findall(r'[\u0900-\u097F]', text)
    if len(hindi_chars) / max(len(text), 1) > 0.2:
        return "hi"
    else:
        return "en"


# Google Translate API (Free & public)
def google_translate(text, source_lang, target_lang):
    url = "https://translate.googleapis.com/translate_a/single"
    params = {"client": "gtx", "sl": source_lang, "tl": target_lang, "dt": "t", "q": text}
    try:
        res = requests.get(url, params=params, timeout=10)
        data = res.json()
        return "".join([t[0] for t in data[0]])
    except Exception as e:
        return f"⚠️ Google Translate failed: {str(e)}"


# English → Hindi
def translate_english_to_hindi(text):
    prompt = f"Translate the following English text into Hindi:\n\n{text}"
    sarvam_result = sarvam_llm._call(prompt)

    if sarvam_result and not sarvam_result.startswith("⚠️"):
        return sarvam_result.strip()
    else:
        return google_translate(text, "en", "hi")


# Hindi → English
def translate_hindi_to_english(text):
    prompt = f"Translate the following Hindi text into English:\n\n{text}"
    sarvam_result = sarvam_llm._call(prompt)

    if sarvam_result and not sarvam_result.startswith("⚠️"):
        return sarvam_result.strip()
    else:
        return google_translate(text, "hi", "en")


# # Test both directions
# en_text = "I love learning about artificial intelligence and data science."
# hi_text = "मुझे कृत्रिम बुद्धिमत्ता और डेटा विज्ञान के बारे में सीखना पसंद है।"

# print("🔹 English → Hindi:", translate_english_to_hindi(en_text))
# print("\n🔹 Hindi → English:", translate_hindi_to_english(hi_text))
