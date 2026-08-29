from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
import os
import re
from groq import Groq

# Load environment variables from the .env file in the root
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

# Initialize Flask, explicitly pointing to the templates folder one level up
app = Flask(__name__, template_folder='../templates')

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
            "Identify the main object in this image and explain how to dispose of it. "
            "End your response with exactly these four lines:\n"
            "Object: [Name of object]\n"
            "Material: [Main material]\n"
            "Recyclable: [YES/NO]\n"
            "Disposal: [Short practical disposal instruction]"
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
        
        # If we successfully found both lines, format them perfectly. 
        # Otherwise, fallback to the raw text just in case the AI format completely changed.
        if object_match and material_match and recyclable_match and disposal_match:
            clean_result = {
                'object': object_match.group(1).strip(),
                'material': material_match.group(1).strip(),
                'recyclable': recyclable_match.group(1).strip().upper(),
                'disposal': disposal_match.group(1).strip(),
            }
        else:
            clean_result = {
                'object': 'Unknown item',
                'material': 'Unknown material',
                'recyclable': 'UNKNOWN',
                'disposal': raw_result.strip(),
            }

        return jsonify({'result': clean_result})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Local testing execution
if __name__ == '__main__':
    app.run(debug=True)