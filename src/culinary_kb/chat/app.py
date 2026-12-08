"""The Gradio chat app: a Chat tab, Add Restaurant, Add Recipe and About. Needs the ``ui`` extra."""

from __future__ import annotations

from typing import Callable, Optional

from ..llm import ChatLLM
from .bot import handle_message

ABOUT_TEXT = """
## About This Chatbot

This chatbot uses a multi-agent AI system to suggest restaurants and recipes.

### Features
- **Six specialized agents** analyse your preferences, the candidate options, trends, food styles and nutrition.
- **Vector search** over the restaurant and recipe index finds the closest options (when the app runs with `--retrieve`).
- **Editable database**: add restaurants from the Add Restaurant tab.

### How to use
1. Go to the **Chat** tab and describe what you're looking for.
2. Read the recommendations. Each one gives its reasons.
3. Use **Add Restaurant** to add places to the database, then run `index` to make them searchable.

Recommendations take about a minute, because the agents run one step after another.
"""


def build_app(
    llm: ChatLLM,
    recommend: Callable,
    add_restaurant: Callable,
    add_recipe: Callable,
    allow_vague: bool = False,
    answer_fn: Optional[Callable] = None,
):
    """Build the Gradio interface. ``recommend`` and the add functions are passed in, so tests can replace them.

    ``allow_vague`` turns on clarifying questions for requests too open to recommend from (``chat --ask-when-vague``).
    """
    import gradio as gr

    def chat(message: str, history) -> str:
        if answer_fn is not None:  # the generator + critic experiment (chat --architecture generator-critic)
            return answer_fn(message, llm, recommend, history, allow_vague=allow_vague).reply
        return handle_message(message, llm, recommend, history, allow_vague=allow_vague)

    with gr.Blocks(title="Food Recommendation Chatbot", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🍽️ Food Recommendation Chatbot\n\nYour assistant for restaurant and recipe recommendations.")

        with gr.Tabs():
            with gr.Tab("💬 Chat"):
                gr.ChatInterface(
                    fn=chat,
                    examples=[
                        "I'm looking for vegetarian restaurants",
                        "Suggest some easy recipes for dinner",
                        "I want spicy Thai food recommendations",
                        "What can you help me with?",
                    ],
                    title="Chat with the Recommendation Assistant",
                    description="Describe your food preferences and I'll suggest restaurants or recipes.",
                )

            with gr.Tab("➕ Add Restaurant"):
                gr.Markdown("### Add a restaurant to the database\nRun `index` after adding so it appears in search.")
                with gr.Row():
                    with gr.Column():
                        rest_name = gr.Textbox(label="Restaurant name")
                        rest_cuisine = gr.Textbox(label="Cuisine type")
                        rest_price = gr.Dropdown(choices=["$", "$$", "$$$", "$$$$"], label="Price range")
                    with gr.Column():
                        rest_location = gr.Textbox(label="Location")
                        rest_description = gr.Textbox(label="Description", lines=4)
                add_rest_btn = gr.Button("Add restaurant", variant="primary")
                rest_output = gr.Textbox(label="Status", interactive=False)
                add_rest_btn.click(
                    fn=add_restaurant,
                    inputs=[rest_name, rest_cuisine, rest_price, rest_location, rest_description],
                    outputs=rest_output,
                )

            with gr.Tab("➕ Add Recipe"):
                gr.Markdown("### Add a recipe\nNot supported yet. Recipes come from the lab 2 data.")
                recipe_name = gr.Textbox(label="Recipe name")
                add_recipe_btn = gr.Button("Add recipe")
                recipe_output = gr.Textbox(label="Status", interactive=False)
                add_recipe_btn.click(fn=add_recipe, inputs=[recipe_name], outputs=recipe_output)

            with gr.Tab("ℹ️ About"):
                gr.Markdown(ABOUT_TEXT)

    return demo
