from flask import Flask, jsonify, render_template, request
from langchain_ollama import ChatOllama
from werkzeug.exceptions import BadRequest

from chatbot import answer_question, df


def create_app(llm=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    chat_model = (
        llm
        if llm is not None
        else ChatOllama(model="llama3.2", temperature=0)
    )

    @app.get("/")
    def index():
        return render_template("index.html", student_count=len(df))

    @app.post("/api/chat")
    def chat():
        if not request.is_json:
            return jsonify(error="Send the message as JSON."), 415

        try:
            payload = request.get_json()
        except BadRequest:
            return jsonify(error="The request body must contain valid JSON."), 400

        if not isinstance(payload, dict):
            return jsonify(error="The request body must be a JSON object."), 400

        message = payload.get("message")
        if not isinstance(message, str) or not message.strip():
            return jsonify(error="Enter a message before sending."), 400
        if len(message) > 2000:
            return jsonify(error="Messages must be 2,000 characters or fewer."), 413

        response = answer_question(message.strip(), chat_model)
        if not isinstance(response, str) or not response.strip():
            return jsonify(error="The assistant returned an empty response."), 502

        return jsonify(response=response)

    @app.errorhandler(500)
    def internal_server_error(_error):
        return jsonify(
            error="The assistant could not complete the request. Check the server logs."
        ), 500

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify(error="The request is too large."), 413

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5055, debug=False)
