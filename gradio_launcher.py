"""Start the Gradio page for asking questions: uv run python gradio_launcher.py

The API must already be running (it is started by docker compose).
"""

from src.gradio_app import main

if __name__ == "__main__":
    main()
