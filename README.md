# Medical Q&A Chatbot with Gemini and FastAPI

This project is a smart, context-aware medical Question & Answering chatbot built with Python, FastAPI, and Google's Gemini models.

It uses a Retrieval-Augmented Generation (RAG) approach. When a user asks a question, the system first classifies it into a medical specialty (e.g., "dermatology", "cardiology") and then uses a local document corresponding to that specialty as context to generate a precise answer. If the user is unsatisfied with the answer, the system can perform a web search as a fallback.

## Features

-   **AI-Powered Topic Classification**: Uses `gemini-1.5-flash` to intelligently categorize user questions into predefined medical specialties.
-   **Retrieval-Augmented Generation (RAG)**: Answers questions based on the content of local `.txt` files, ensuring domain-specific and controlled responses.
-   **Feedback Loop**: Includes a `/feedback` endpoint where users can indicate if they are satisfied. Unsatisfactory answers trigger a web search using Gemini for a more comprehensive response.
-   **Persistent Memory**: Caches all question-answer pairs in a `qa_dataset.json` file to provide instant answers for previously asked questions.
-   **Web Search Fallback**: Integrates Google Search via the Gemini API as a tool to find answers not available in the local documents.
-   **Live Document Reloading**: The `/reload-docs` endpoint allows you to update the knowledge base (`.txt` files) without restarting the server.
-   **Conversation History**: Keeps an in-memory log of the current session's interactions, accessible via the `/history` endpoint.

## How It Works

The application follows a specific workflow to answer a user's question:

1.  **Receive Question**: A user submits a question to the `/ask` endpoint.
2.  **Check Cache**: The system first checks if the exact question exists in `qa_dataset.json`. If yes, it returns the cached answer immediately.
3.  **Classify Tag**: If not cached, the system sends the question to Gemini Flash to determine the most relevant medical specialty (tag) from the available `.txt` files.
4.  **Retrieve Context**: It loads the content from the corresponding `.txt` file (e.g., `dermatology.txt`).
5.  **Generate Answer**: The question and the retrieved context are sent to Gemini Pro with a prompt instructing it to answer *only* using the provided information.
6.  **Save and Respond**: The newly generated answer is saved to the cache (`qa_dataset.json`) and returned to the user.
7.  **Handle Feedback**: If the user is unsatisfied (calls `/feedback` with `satisfied: false`), the system performs a web search for the original question, updates the cache with the new web-sourced answer, and returns it.

## Project Structure

.
├── .env                  # Your secret API key
├── main.py               # The FastAPI application logic
├── requirements.txt      # Python dependencies
├── qa_dataset.json       # Cache/database of Q&A pairs (auto-generated)
|
├── cardiology.txt        # Your custom knowledge base for cardiology
├── dermatology.txt       # Your custom knowledge base for dermatology
└── general_health.txt    # A fallback knowledge base


---

## Running the Application

Follow these steps to get the server running locally.

### 1. Prerequisites

-   Python 3.8+
-   A Google Gemini API Key. You can get one from [Google AI Studio](https://aistudio.google.com/app/apikey).

### 2. Setup

**Clone the repository (or save the code):**
If you have this project in a folder, navigate to it in your terminal.

**Create a virtual environment (recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
Install the dependencies:
Create a file named requirements.txt with the content provided below. Then, install them using pip:

Bash

pip install -r requirements.txt
Create the environment file:
Create a file named .env in the same directory as main.py and add your Gemini API key:

# .env
GEMINI_API_KEY="YOUR_GEMINI_API_KEY_HERE"
Create knowledge base documents:
The application relies on local .txt files for its knowledge. Create at least one file. The name of the file (without the .txt extension) will become the "tag".

For example, create dermatology.txt:

Plaintext

# dermatology.txt
Acne is a common skin condition that happens when hair follicles under the skin become clogged.
Symptoms include whiteheads, blackheads, and pimples.
Treatment often involves topical creams containing benzoyl peroxide or salicylic acid. For severe cases, a dermatologist might prescribe oral antibiotics or isotretinoin.
And cardiology.txt:

Plaintext

# cardiology.txt
Hypertension, or high blood pressure, is a condition where the force of the blood against the artery walls is too high.
A normal blood pressure reading is less than 120/80 mmHg.
Lifestyle changes such as a low-salt diet, regular exercise, and stress management are key to treatment. Medications like ACE inhibitors or beta-blockers may also be prescribed.
3. Run the Server
Launch the application using uvicorn:

Bash

uvicorn main:app --reload
main: The file main.py.

app: The FastAPI() object created in main.py.

--reload: This makes the server restart after code changes, which is great for development.

The server should now be running on http://127.0.0.1:8000.

4. Interact with the API
You can access the interactive API documentation at http://127.0.0.1:8000/docs.

Alternatively, you can use a tool like curl or Postman.

Example 1: Ask a question about dermatology

Bash

curl -X POST "[http://127.0.0.1:8000/ask](http://127.0.0.1:8000/ask)" \
-H "Content-Type: application/json" \
-d '{"question": "What are the treatments for acne?"}'
Example 2: Give negative feedback to trigger a web search

Bash

curl -X POST "[http://127.0.0.1:8000/feedback](http://127.0.0.1:8000/feedback)" \
-H "Content-Type: application/json" \
-d '{"question": "What are the treatments for acne?", "satisfied": false}'
Example 3: Check conversation history

Bash

curl -X GET "[http://127.0.0.1:8000/history](http://127.0.0.1:8000/history)"

### requirements.txt

Create a file named `requirements.txt` and paste the following content into it.

```text
# requirements.txt
fastapi
uvicorn[standard]
google-generativeai
python-dotenv
