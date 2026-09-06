from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
import os
import re
from groq import Groq

# Load environment variables from the .env file in the root
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

# Initialize Flask, explicitly pointing to the templates folder one level up
app = Flask(__name__, template_folder='../templates')

def clean_ai_text(value):
    """Remove markdown noise from short model-generated display fields."""
    cleaned = re.sub(r'[*_`#]+', '', str(value or ''))
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip(' -:')

def clean_chat_text(value):
    """Remove hidden reasoning tags before sending a chat answer to the browser."""
    cleaned = str(value or '')
    cleaned = re.sub(r'<think>.*?</think>', '', cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r'<think>.*$', '', cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r'</think>', '', cleaned, flags=re.IGNORECASE)
    return cleaned.strip()

@app.route('/')
def home():
    """Renders the landing page."""
    return render_template('app.html')

@app.route('/dashboard')
def dashboard():
    """Renders the dashboard integrated with the camera."""
    return render_template('app.html')

@app.route('/education')
def education():
    """Renders the recycling center education guide."""
    return render_template('app.html')

@app.route('/activity')
def activity():
    """Renders the interactive sorting activity."""
    return render_template('app.html')

@app.route('/location')
def location():
    """Renders location-based recycling guidance."""
    return render_template('app.html')

@app.route('/chat', methods=['POST'])
def chat():
    """Answers recycling questions through Groq without exposing the API key."""
    try:
        data = request.get_json() or {}
        message = str(data.get('message', '')).strip()
        if not message:
            return jsonify({'error': 'A message is required.'}), 400

        api_key = os.environ.get('GROQ_API_KEY')
        if not api_key:
            return jsonify({'error': 'GROQ_API_KEY is not configured on the server.'}), 500

        history = data.get('history', [])
        messages = [
            {
                'role': 'system',
                'content': (
                    'You are Sortwise, a concise and practical recycling assistant. '
                    'Answer the user directly, explain uncertainty, and remind them that '
                    'accepted materials vary by municipality. Give safe disposal guidance '
                    'for batteries, electronics, chemicals, and other specialist items. '
                    'Do not claim to know local rules unless the user provides a location. '
                    'Return only the final user-facing answer. Never include private reasoning, '
                    'analysis, chain-of-thought, or <think> tags.'
                ),
            }
        ]
        for item in history[-8:]:
            if isinstance(item, dict) and item.get('role') in {'user', 'assistant'} and item.get('content'):
                messages.append({'role': item['role'], 'content': str(item['content'])})
        messages.append({'role': 'user', 'content': message})

        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=messages,
            temperature=0.4,
            max_tokens=500,
        )
        answer = clean_chat_text(completion.choices[0].message.content)
        return jsonify({'answer': answer or 'I could not generate an answer. Please try again.'})
    except Exception as error:
        return jsonify({'error': str(error)}), 500

@app.route('/analyze-waste', methods=['POST'])
def analyze_waste():
    """Analyzes the image using Groq API to determine if it's recyclable."""
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image provided.'}), 400

        base64_image = data['image']
        
        # Strip the prefix if present (e.g., data:image/jpeg;base64,) to ensure clean payload
        if "base64," in base64_image:
            base64_image = base64_image.split("base64,")[1]

        # Initialize Groq client
        client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

        # Keep the strict prompt so the AI eventually outputs the format we want to parse
        prompt_text = (
            "Identify the main object in this image and give practical, cautious recycling guidance. "
            "For mixed-material objects, list the separable parts and what to do with each part. "
            "End your response with exactly these eight lines; use semicolons between multiple items:\n"
            "Object: [Name of object]\n"
            "Material: [Main material]\n"
            "Recyclable: [YES/NO]\n"
            "Disposal: [Short practical disposal instruction]\n"
            "Preparation: [Cleaning, separating, or preparation steps]\n"
            "Components: [Part: guidance; Part: guidance, or None]\n"
            "Alternative: [Compost, reuse, or specialist drop-off guidance]\n"
            "Impact: [Estimated grams of CO2e avoided and liters of water saved if correctly recycled, or 0]"
        )

        # Send to the correct multimodal vision model using the native image_url format
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            model="qwen/qwen3.6-27b"
        )

        # Extract the raw response text
        raw_result = chat_completion.choices[0].message.content
        
        # Use Regular Expressions to cleanly extract only the target lines
        object_match = re.search(r'(?i)object:\s*(.*)', raw_result)
        material_match = re.search(r'(?i)material:\s*(.*)', raw_result)
        recyclable_match = re.search(r'(?i)recyclable:\s*(YES|NO)', raw_result)
        disposal_match = re.search(r'(?i)disposal:\s*(.*)', raw_result)
        preparation_match = re.search(r'(?i)preparation:\s*(.*)', raw_result)
        components_match = re.search(r'(?i)components:\s*(.*)', raw_result)
        alternative_match = re.search(r'(?i)alternative:\s*(.*)', raw_result)
        impact_match = re.search(r'(?i)impact:\s*(.*)', raw_result)
        
        # If we successfully found both lines, format them perfectly. 
        # Otherwise, fallback to the raw text just in case the AI format completely changed.
        if object_match and material_match and recyclable_match and disposal_match:
            clean_result = {
                'object': clean_ai_text(object_match.group(1)),
                'material': clean_ai_text(material_match.group(1)),
                'recyclable': recyclable_match.group(1).strip().upper(),
                'disposal': clean_ai_text(disposal_match.group(1)),
                'preparation': clean_ai_text(preparation_match.group(1)) if preparation_match else 'Check the item is empty, clean, and dry where appropriate.',
                'components': clean_ai_text(components_match.group(1)) if components_match else 'None identified.',
                'alternative': clean_ai_text(alternative_match.group(1)) if alternative_match else 'Check your local waste authority for specialist options.',
                'impact': clean_ai_text(impact_match.group(1)) if impact_match else '0',
            }
        else:
            clean_result = {
                'object': 'Unknown item',
                'material': 'Unknown material',
                'recyclable': 'UNKNOWN',
                'disposal': clean_ai_text(raw_result),
                'preparation': 'Review local guidance before disposing of this item.',
                'components': 'Unknown.',
                'alternative': 'Check your local waste authority for specialist options.',
                'impact': '0',
            }

        return jsonify({'result': clean_result})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Local testing execution
if __name__ == '__main__':
    app.run(debug=True)