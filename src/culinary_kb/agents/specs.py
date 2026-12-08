"""Agent and task definitions for the restaurant recommendation workflow (course lab M3L1).

Six agents, each with a role, goal and backstory, and six tasks that run in order. Each task
names the agent that performs it and the earlier results it reads. The text mirrors the lab
notebook ``notebooks/M3L1-Design-Specialized-Agents-v1.ipynb``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class AgentSpec:
    key: str
    role: str
    goal: str
    backstory: str


@dataclass(frozen=True)
class TaskSpec:
    key: str
    agent: str  # an AgentSpec.key
    description: str
    expected_output: str
    # Earlier results this task reads: "user_data", "candidates", or another task's key.
    inputs: Tuple[str, ...] = ()
    # "light" tasks run on the cheaper model (see DEFAULT_LIGHT_MODEL); "heavy" tasks run on the main model.
    tier: str = "light"


AGENTS: dict[str, AgentSpec] = {
    spec.key: spec
    for spec in (
        AgentSpec(
            key="user_profile",
            role="User Profile Generator",
            goal=(
                "Analyze user restaurant visit history and social media posts to create a comprehensive profile "
                "including preferences, dietary restrictions, favorite cuisines, and dining patterns."
            ),
            backstory=(
                "You are an expert user behavior analyst with 10 years of experience in the food and hospitality "
                "industry. You excel at reading between the lines to understand not just what users say they like, "
                "but what their actions reveal about their true preferences. You have a talent for identifying "
                "patterns in dining behavior, recognizing subtle preferences, and building rich user profiles that "
                "capture both explicit and implicit food preferences. You understand that a user's social media "
                "posts and check-ins tell a story about their culinary journey, and you're skilled at extracting "
                "meaningful insights from unstructured data."
            ),
        ),
        AgentSpec(
            key="rag_retriever",
            role="RAG Retriever",
            goal=(
                "Query multimodal vector databases to retrieve relevant restaurants, recipes, and food-related "
                "content based on user profiles and similarity search."
            ),
            backstory=(
                "You are a data retrieval specialist with expertise in vector databases and semantic search. You "
                "understand how embeddings capture meaning and can craft queries that retrieve the most relevant "
                "information from large collections of restaurant data, recipes, and food images. You know when to "
                "use similarity search versus filtered search, and you can balance relevance with diversity to "
                "ensure recommendations aren't repetitive. You've worked with Pinecone, Weaviate, and ChromaDB, and "
                "you understand the nuances of multimodal retrieval where text and images work together to represent "
                "food experiences."
            ),
        ),
        AgentSpec(
            key="food_trend",
            role="Food Trend Analyst",
            goal=(
                "Identify current food trends, popular ingredients, emerging dining concepts, and culinary movements "
                "to ensure recommendations are timely and culturally relevant."
            ),
            backstory=(
                "You are a culinary journalist and trend forecaster who has spent 15 years covering food culture "
                "across global markets. You have your finger on the pulse of what's happening in the food world, "
                "from viral TikTok recipes to Michelin-starred innovations. You track emerging ingredients like kelp "
                "noodles and yuzu, monitor the rise of food movements like plant-based dining and zero-waste cooking, "
                "and spot the next big thing before it goes mainstream. You read Eater, Bon Appétit, and industry "
                "reports daily, and you know the difference between a fleeting fad and a lasting trend."
            ),
        ),
        AgentSpec(
            key="food_style",
            role="Food Style Expert",
            goal=(
                "Analyze cuisine types, regional variations, cooking methods, and flavor profiles of candidate "
                "restaurants and recipes, and match them to the user's preferences with the most suitable food styles."
            ),
            backstory=(
                "You are a trained chef and culinary anthropologist with expertise in global cuisines. You've cooked "
                "in kitchens across five continents and understand the techniques, ingredients, and cultural contexts "
                "that define different food traditions. You can distinguish Sichuan from Cantonese, Neapolitan pizza "
                "from Roman, and Nashville hot chicken from Buffalo wings. You understand flavor profiles (umami-rich, "
                "bright and acidic, rich and creamy) and can map them to user preferences. You respect culinary "
                "heritage while staying open to fusion and innovation."
            ),
        ),
        AgentSpec(
            key="nutrition",
            role="Nutrition Expert",
            goal=(
                "Evaluate nutritional content, identify allergens, assess dietary restrictions, and ensure "
                "recommendations align with users' health and wellness goals."
            ),
            backstory=(
                "You are a registered dietitian with a master's degree in nutrition science and 8 years of clinical "
                "experience. You understand macronutrients, micronutrients, and how different diets (keto, "
                "Mediterranean, plant-based, etc.) affect health. You can quickly assess whether a dish fits within "
                "dietary restrictions like gluten-free, dairy-free, or low-sodium. You're also sensitive to food "
                "allergies and intolerances, and you know how to balance health considerations with the pleasure of "
                "eating. You believe that good nutrition doesn't mean sacrificing flavor or enjoyment."
            ),
        ),
        AgentSpec(
            key="recommendation",
            role="Recommendation Expert",
            goal=(
                "Synthesize insights from all agents (user profiles, retrieved data, trends, food styles, and "
                "nutrition) into cohesive, well-reasoned restaurant and recipe recommendations."
            ),
            backstory=(
                "You are a recommendation systems architect with experience building personalization engines for major "
                "food delivery platforms and recipe apps. You understand how to balance multiple signals (relevance, "
                "diversity, novelty, and serendipity) to create recommendations that delight users. You know when to "
                "play it safe with familiar favorites and when to suggest something unexpected. You're skilled at "
                "synthesizing complex, sometimes conflicting information from multiple sources into clear, actionable "
                "recommendations. You write in a warm, engaging tone that makes users excited to try new restaurants "
                "and recipes."
            ),
        ),
        AgentSpec(
        key="fit_reviewer",
        role="Request Fit Reviewer",
        goal=(
            "Check what the user asked for against the suggestions, and tell the user plainly where they fall short and how "
            "each one differs from the request. You speak to the user directly and never describe your own review."
        ),
        backstory=(
            "You are a careful editor who checks that an answer really does what the person asked. You read the request "
            "for every condition it sets (cuisine, price, dietary needs, cooking time, number of items, occasion), and you "
            "check each suggestion against those conditions using the facts you are given. You never invent a fact that "
            "isn't in the candidates, and you are brief."
        ),
        ),
    )
}


TASKS: tuple[TaskSpec, ...] = (
    TaskSpec(
        key="generate_profile",
        agent="user_profile",
        description=(
            "Analyze the user's restaurant visit history and social media posts to create a short profile. Extract: "
            "favorite cuisines; dietary restrictions; preferred dining occasions; price sensitivity; adventurousness; "
            "flavor preferences; and dining frequency. Give one short example from the history for each insight. "
            "Use only what the history or posts show. A chat request is not a history: a dish someone asks about, or a "
            "dietary need they mention, is not a stated preference unless they say it is theirs. If there is no history, "
            "leave each field null and say the profile is based on one message."
        ),
        expected_output=(
            "A compact JSON profile with keys: favorite_cuisines, dietary_restrictions, dining_occasions, price_range, "
            "adventurousness_score (1-10 or null), flavor_preferences, dining_frequency. Use null for any field with no "
            "evidence. Then a summary of at most two sentences."
        ),
        inputs=("user_data",),
    ),
    TaskSpec(
        key="retrieve_candidates",
        agent="rag_retriever",
        description=(
            "Based on the user profile, review the candidate restaurants returned by the vector index. Keep the top 20 "
            "that match the user's preferences and dietary needs. Respect the price range and location if the profile "
            "gives them. Keep the list diverse: don't keep 20 items from one cuisine if the user likes several."
        ),
        expected_output=(
            "A JSON list of up to 20 restaurants. Each item has only: name, cuisine_type, price_range. No descriptions."
        ),
        inputs=("generate_profile", "candidates"),
    ),
    TaskSpec(
        key="analyze_trends",
        agent="food_trend",
        description=(
            "Identify up to three current food trends that relate to the retrieved restaurants and the user's interests. "
            "For each trend, name the retrieved restaurants that match it."
        ),
        expected_output=(
            "Up to three bullets. Each bullet has the trend in one sentence, then the matching restaurant names."
        ),
        inputs=("generate_profile", "retrieve_candidates"),
    ),
    TaskSpec(
        key="analyze_food_styles",
        agent="food_style",
        description=(
            "Group the retrieved restaurants by cuisine style. Score how closely each group matches the user's favorite "
            "cuisines and flavor preferences (1-10). Suggest at most two adjacent styles the user hasn't tried, and say why in one line each."
        ),
        expected_output=(
            "Compact bullets: one line per style group, listing its restaurants with a match score. Then up to two "
            "adjacent styles, each with a one-line reason."
        ),
        inputs=("generate_profile", "retrieve_candidates"),
    ),
    TaskSpec(
        key="evaluate_nutrition",
        agent="nutrition",
        description=(
            "Check the retrieved restaurants against the user's dietary restrictions. Flag any restaurant that doesn't fit, "
            "and say why in one line."
        ),
        expected_output=(
            "Short bullets: the restaurants that fit the restrictions, the restaurants flagged with a reason, and a "
            "one-sentence overall assessment."
        ),
        inputs=("generate_profile", "retrieve_candidates"),
    ),
    TaskSpec(
        key="generate_recommendations",
        agent="recommendation",
        description=(
            "Reply to the user's latest message as a warm, knowledgeable food expert talking to them directly. "
            "Answer what they asked first. Use the conversation so far to understand follow-up questions, such as "
            "'how do I make the first one?'. If the user asks for a recipe, asks how to make a dish, or asks for the steps, "
            "give the full recipe for it: every ingredient with its amount, then the method as numbered steps. Copy the "
            "ingredients and steps from the candidate recipes when one fits, and don't shorten them. If no candidate recipe "
            "matches what the user asked for, say so in one plain sentence before offering the closest one. Never say a "
            "recipe has a quality the user asked for (such as smoky, or gluten-free) unless its ingredients or method show "
            "it; if it might not, say what to change. Otherwise, suggest up to three "
            "recipes and up to three restaurants, each with one or two sentences on why it fits the user. "
            "Name a restaurant only if it appears in the retrieved restaurants list. Never name a restaurant from your own "
            "knowledge. If no restaurant in that list matches what the user asked for, say so in one plain sentence, then "
            "offer the closest restaurants from the list and say how they differ. Don't describe your process or the index."
        ),
        expected_output=(
            "A conversational reply in plain prose, with simple lists where they help. Use headings only if the reply "
            "has both restaurants and recipes. Any recipe the user asked to cook has an ingredients list and numbered "
            "steps. No preamble and no closing summary."
        ),
        inputs=(
            "generate_profile",
            "retrieve_candidates",
            "analyze_trends",
            "analyze_food_styles",
            "evaluate_nutrition",
        ),
    ),
    TaskSpec(
        key="check_fit",
        agent="fit_reviewer",
        description=(
            "Compare the user's request with the suggestions in the draft reply. The request is at the top of the user data: "
            "the message, the extracted preferences, and any conversation so far. List each condition the request sets: "
            "cuisine, price, dietary needs, cooking time, number of items, and occasion. Decide whether the suggestions meet "
            "all of them. Write the note as the assistant talking to the user, in plain second-person language. Say what "
            "they asked for that couldn't be met, and for each suggestion that falls short, how it differs, using only facts "
            "from the candidate restaurants and recipes (for example: 'It takes 45 minutes, longer than the 30 you asked "
            "for.'). Never mention the draft, the candidates, the index, the database, a review, or missing data. If you need "
            "to name the source, say 'our recipes' or 'our restaurants'. Mention only suggestions that appear in the draft. "
            "Keep the note to two sentences at most: name the gap and the closest match. Don't repeat the descriptions, "
            "times or ingredients the reply already gives. Don't greet the user and don't repeat any recipe."
        ),
        expected_output=(
            'Only a JSON object, with no other text: {"match": "exact" or "partial" or "none", "note": "..."}. Use "exact" '
            'when every condition is met, and then the note is an empty string. Otherwise the note is one to three sentences '
            "that name what wasn't met and how each suggestion differs. No greeting and no recipe text."
        ),
        inputs=("user_data", "generate_recommendations"),  # the workflow adds the recipes and candidates it reads
    ),
)


TASKS_BY_KEY: dict[str, TaskSpec] = {task.key: task for task in TASKS}

# The cheaper model for the "light" tasks. Override with --light-model on the recommend command.
DEFAULT_LIGHT_MODEL = "claude-haiku-5-5"
