import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()
client = InferenceClient(api_key=os.getenv("HF_API_TOKEN"))

# Test the Intent Router logic
# Updated message logic for strict output
messages = [
    {
        "role": "system", 
        "content": (
            "You are a strict intent classifier for the MD Cyborg app. "
            "Classify user input into EXACTLY one of these categories: "
            "[side_effect, dose_question, lifestyle_coaching, meal_analysis, emergency]. "
            "Return ONLY the category name in this JSON format: {'intent': 'category_name'}"
        )
    },
    {"role": "user", "content": "How should I change my exercise routine now that I'm on Ozempic?"}
]

response = client.chat.completions.create(
    model="meta-llama/Llama-3.1-8B-Instruct",
    messages=messages,
    max_tokens=100
)

print(f"Router Classification: {response.choices[0].message.content}")