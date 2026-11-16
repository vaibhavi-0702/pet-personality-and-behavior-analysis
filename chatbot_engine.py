import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (only happens the first time)
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# --- THE KNOWLEDGE BASE ---
# We assign a list of synonyms to each topic. 
# The engine will score the user's message against these.
KNOWLEDGE_BASE = {
    "not_eating": {
        "synonyms": ["eat", "eating", "food", "kibble", "dinner", "breakfast", "hungry", "appetite", "refuse", "starve", "fussy", "bowl"],
        "responses": [
            "Loss of appetite can be caused by stress, dental pain, or stomach issues. Try warming their food or mixing in a little wet food. If they refuse food for more than 24 hours, please see a vet immediately. 🩺"
        ]
    },
    "trauma_stress": {
        "synonyms": ["stress", "stressed", "trauma", "scared", "fear", "anxious", "anxiety", "family", "fight", "yelling", "abuse", "shaking", "hiding", "hide", "nervous", "pacing"],
        "responses": [
            "Pets are deeply affected by family trauma, loud noises, and routine changes. Create a quiet, safe space (like a crate with a blanket), keep their schedule consistent, and give them space. Do not force them to interact if they hide. 💜"
        ]
    },
    "travel_anxiety": {
        "synonyms": ["travel", "car", "trip", "flight", "airplane", "moving", "move", "vacation", "suitcase", "ride", "driving", "crate"],
        "responses": [
            "Travel anxiety is common. Try using calming pheromone sprays in their carrier and take short practice drives. For long flights or moves, consult your vet about anti-nausea or mild anti-anxiety medication. ✈️"
        ]
    },
    "loss_grief": {
        "synonyms": ["loss", "mate", "died", "death", "passed", "grieving", "grief", "gone", "missing", "lonely", "alone", "depressed"],
        "responses": [
            "Pets grieve just like humans. They may whine, search the house, or lose their appetite. Give them extra comfort, maintain their routine, and give them time. If they stop eating entirely for days, consult your vet. 🌈"
        ]
    },
    "illness_sick": {
        "synonyms": ["sick", "ill", "illness", "vomit", "vomiting", "diarrhea", "fever", "lethargic", "tired", "weak", "poison", "chocolate", "grape", "toxin"],
        "responses": [
            "Vomiting, lethargy, diarrhea, or shaking are signs of illness or poisoning. Ensure they have fresh water and contact your vet or an emergency animal hospital immediately. 🚑"
        ]
    },
    "aggression": {
        "synonyms": ["aggressive", "aggression", "bite", "biting", "growl", "snarl", "attack", "mean", "snap", "growling"],
        "responses": [
            "Aggression is usually fear-based or caused by pain. Do not punish them. Give them space, avoid direct eye contact, and consult a professional dog behaviorist to safely identify the trigger. 🐕‍🦺"
        ]
    },
    "skin_allergy": {
        "synonyms": ["itch", "itching", "scratch", "scratching", "allergy", "rash", "skin", "flea", "fleas", "chewing", "bald", "hair loss"],
        "responses": [
            "Constant scratching or biting at the skin could be allergies, fleas, or a skin infection. Check for fleas and consult your vet for proper allergy medication or a soothing medicated bath. 🌿"
        ]
    },
    "potty_issues": {
        "synonyms": ["poop", "pee", "potty", "accident", "house training", "peeing", "urine", "stool", "constipation", "straining"],
        "responses": [
            "Sudden accidents in the house can be a sign of a urinary tract infection (UTI), stress, or a territory issue. If they are straining to pee or there is blood, see a vet immediately as UTIs are painful. 💧"
        ]
    },
    "relaxed_happy": {
        "synonyms": ["relaxed", "calm", "chill", "happy", "sleeping", "content", "good", "playing", "wagging", "purring", "joy"],
        "responses": [
            "That's wonderful! A relaxed pet is a happy pet. Keep up their routine, give them plenty of love, and maintain a calm, enriching environment. 🌟"
        ]
    }
}

GREETINGS = ["hi", "hello", "hey", "hola", "greetings", "morning", "evening"]
GREETING_RESPONSE = "Hi there! I'm FurSense Bot 🐾. You can ask me things like 'Why is my dog not eating?', 'How to handle travel stress?', or 'My dog is grieving his mate'."
DEFAULT_RESPONSE = "I'm not quite sure I understood that symptom. As an AI, I can't diagnose medical conditions. Could you rephrase that, or please consult a vet for professional advice. 🩺"

def get_chatbot_response(user_message):
    # 1. Clean and tokenize the message
    user_message = user_message.lower()
    tokens = word_tokenize(user_message)
    
    # 2. Remove stop words and lemmatize (e.g., "eating" -> "eat")
    cleaned_tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words and w.isalnum()]
    
    # 3. Check for greetings first
    if any(greet in cleaned_tokens for greet in GREETINGS):
        return GREETING_RESPONSE

    # 4. Score the message against our Knowledge Base
    best_match = None
    highest_score = 0

    for topic, data in KNOWLEDGE_BASE.items():
        # Count how many synonyms match the user's words
        score = sum(1 for word in cleaned_tokens if word in data["synonyms"])
        
        # Bonus score if the exact topic name is in the message
        if topic.replace("_", " ") in user_message:
            score += 2
            
        if score > highest_score:
            highest_score = score
            best_match = topic

    # 5. Return the best match response if we found one
    if highest_score > 0 and best_match:
        import random
        # If you add multiple responses to a topic, it picks one randomly
        return random.choice(KNOWLEDGE_BASE[best_match]["responses"])
    
    # 6. Fallback
    return DEFAULT_RESPONSE

# Test it out locally if you run this file directly
if __name__ == "__main__":
    print("Test 1:", get_chatbot_response("My dog is turning his nose up at his kibble."))
    print("Test 2:", get_chatbot_response("He's really shaken up since we moved houses."))
    print("Test 3:", get_chatbot_response("Why is he constantly scratching his ears?"))