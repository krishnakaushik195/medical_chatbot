# main.py

import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

DATASET_FILE = "qa_dataset.json"

# --- 0. Load & Save Dataset ---
def load_dataset():
    """Load Q/A dataset from file if exists."""
    if os.path.exists(DATASET_FILE):
        with open(DATASET_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_dataset(dataset):
    """Save Q/A dataset to file."""
    with open(DATASET_FILE, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)


# --- 1. Load Documents into a Dictionary ---
def load_documents_to_dict(directory_path):
    print(f"Loading documents from: {directory_path}")
    documents = {}
    for filename in os.listdir(directory_path):
        if filename.endswith(".txt"):
            tag = os.path.splitext(filename)[0]  # filename without extension
            filepath = os.path.join(directory_path, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                documents[tag] = f.read()
    if not documents:
        print("No documents found. Please check the directory and file extensions.")
    return documents


# --- 2. First Gemini Call: Predict the Document Tag ---
def predict_tag_with_gemini(client, question, tags):
    print("First Gemini Call: Predicting tag...")

    tags_list = ", ".join(tags)
    prompt = f"""
    Given the user's question, identify the most relevant medical specialty
    from the following list. Respond with ONLY the specialty.

    Question: "{question}"

    Available Specialties: [{tags_list}]
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash", contents=prompt
        )
        predicted_tag = response.text.strip().lower()
        for tag in tags:
            if tag.lower() in predicted_tag:
                return tag
        return "general_health"
    except Exception as e:
        print(f"Error during tag prediction: {e}")
        return "general_health"


# --- 3. Second Gemini Call: Generate Answer from Selected Document ---
def get_answer_with_gemini(client, question, context):
    print("Second Gemini Call: Generating answer...")

    prompt = f"""
    Please answer the user's question using ONLY the information in 'Context'.
    Do not use external knowledge. If the answer is not found in the context,
    reply that you cannot answer based on the provided information.

    Context:
    ---
    {context}
    ---

    Question: {question}
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-pro", contents=prompt
        )
        return response.text.strip()
    except Exception as e:
        print(f"Error during answer generation: {e}")
        return "Sorry, I encountered an error while generating the answer."


# --- 4. Web Search with Gemini's Built-in Tool ---
def web_search(client, query):
    print(f"\nPerforming web search for: '{query}'")
    try:
        grounding_tool = types.Tool(google_search=types.GoogleSearch())
        config = types.GenerateContentConfig(tools=[grounding_tool])

        response = client.models.generate_content(
            model="gemini-2.5-flash", contents=query, config=config
        )
        return response.text.strip()
    except Exception as e:
        return f"Error during web search: {e}"


# --- 5. Main Chat Loop ---
def main():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print("Error: GEMINI_API_KEY not found in your .env file.")
        return

    client = genai.Client(api_key=api_key)

    # Load docs & dataset
    doc_directory = "."
    documents_dict = load_documents_to_dict(doc_directory)
    dataset = load_dataset()

    if not documents_dict:
        print("Error: No .txt document files found in the current folder.")
        return

    available_tags = list(documents_dict.keys())
    conversation_history = []

    print("\n--- Medical Q&A Chatbot (2-Step Gemini + Memory) ---")
    print("Ask a question or type 'exit' to quit.")

    while True:
        user_input = input("\n> You: ")
        if user_input.lower() == "exit":
            break

        # Step 0: Check dataset first
        if user_input in dataset:
            cached_answer = dataset[user_input]["answer"]
            print(f"\n< Bot (From Memory): {cached_answer}")
            continue

        # Step 1: Predict tag
        predicted_tag = predict_tag_with_gemini(client, user_input, available_tags)
        print(f"Predicted Tag: {predicted_tag}")

        # Step 2: Select context
        document_context = documents_dict.get(predicted_tag)
        if not document_context:
            print(f"< Bot: I could not find information for '{predicted_tag}'.")
            continue

        # Step 3: Answer
        answer = get_answer_with_gemini(client, user_input, document_context)
        print(f"\n< Bot: (From: {predicted_tag}.txt) {answer}")

        # Store conversation (dataset + history)
        dataset[user_input] = {"answer": answer, "tag": predicted_tag, "source": "document"}
        save_dataset(dataset)

        conversation_history.append(
            {"question": user_input, "answer": answer, "tag": predicted_tag}
        )

        # Satisfaction check
        satisfaction = input("\n> Were you satisfied with the answer? (yes/no): ").lower()
        if satisfaction == "no":
            web_result = web_search(client, user_input)
            print(f"< Bot (Web Search): {web_result}")

            # Save web search answer too
            dataset[user_input] = {"answer": web_result, "tag": "web_search", "source": "web"}
            save_dataset(dataset)

    # End - Print session history
    print("\n--- Conversation History ---")
    for entry in conversation_history:
        print(f"Q: {entry['question']}\nA: {entry['answer']} (Tag: {entry['tag']})\n")


if __name__ == "__main__":
    main()
