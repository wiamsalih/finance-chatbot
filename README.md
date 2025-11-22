# FinBot - Financial Literacy Chatbot

FinBot is an AI-powered financial assistant designed to improve financial literacy and accessibility. It helps users answer financial questions, track stock market trends, and learn through curated videos, articles, and interactive tools.

## Features

-   **AI Chatbot**: Ask any financial question and get answers powered by a RAG (Retrieval-Augmented Generation) system.
-   **Top Stocks**: View real-time data for the top 5 gaining stocks.
-   **Learning Hub**: Access curated YouTube videos and articles on investing, budgeting, and more.
-   **Tools & Quizzes**:
    -   **Compound Interest Calculator**: Visualize how your savings grow over time.
    -   **Financial Literacy Quiz**: Test your knowledge with interactive questions.

## Tech Stack

-   **Backend**: Python, Flask
-   **AI/ML**: Haystack (RAG pipeline), FAISS (Vector Store)
-   **Frontend**: HTML, CSS, JavaScript (Chart.js for visualizations)
-   **API**: Alpha Vantage (Stock market data)

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/YOUR_USERNAME/finance-chatbot.git
    cd finance-chatbot
    ```

2.  Create and activate a virtual environment:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

4.  Run the application:
    ```bash
    python3 app.py
    ```

5.  Open your browser and go to `http://localhost:10000`.

## License

This project is open source and available under the [MIT License](LICENSE).
