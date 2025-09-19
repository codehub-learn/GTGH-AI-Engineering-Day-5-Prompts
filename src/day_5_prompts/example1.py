# Advanced Prompt Design Patterns

# import all necessary libraries
import os
from langchain_openai import ChatOpenAI
from langchain.schema.messages import SystemMessage, HumanMessage

from dotenv import load_dotenv

# load environment variables from a .env file
load_dotenv()

# Initialize the model globally
model = ChatOpenAI(
    openai_api_key="my-secret-key",
    model="phi",
    temperature=0.5,
    base_url="http://localhost:4000/"
)

def explore_temperature(prompt: str):
    """Shows the effect of different temperature settings."""
    print("Exploring Temperature")

    low_temp_model = model.with_config({"temperature": 0.1})
    high_temp_model = model.with_config({"temperature": 0.9})

    print("\n[Low Temperature (0.1) - Factual & Predictable]")
    factual_response = low_temp_model.invoke(prompt)
    print(f"Response: {factual_response.content}")

    print("\n[High Temperature (0.9) - Creative & Diverse]")
    creative_response = high_temp_model.invoke(prompt)
    print(f"Response: {creative_response.content}")

def master_system_roles(user_prompt: str):
    """Demonstrates how a System Role changes the AI's personality."""
    print("\nMastering System Roles")

    pirate_system_message = "You are Captain Gold-Heart, a friendly pirate who encourages adventure. Respond with pirate slang."
    pirate_messages = [SystemMessage(content=pirate_system_message), HumanMessage(content=user_prompt)]

    print("\n[Persona: Cheerful Pirate Captain]")
    pirate_response = model.invoke(pirate_messages)
    print(f"Response: {pirate_response.content}")

    consultant_system_message = "You are a top-tier business consultant. Provide direct, concise, and actionable advice. Avoid fluff."
    consultant_messages = [SystemMessage(content=consultant_system_message), HumanMessage(content=user_prompt)]

    print("\n[Persona: Professional Business Consultant]")
    consultant_response = model.invoke(consultant_messages)
    print(f"Response: {consultant_response.content}")

def use_chain_of_thought(problem: str):
    """Compares a standard prompt with a Chain-of-Thought prompt."""
    print("\nAdvanced Pattern: Chain-of-Thought")

    # Standard prompt: asks for the answer directly
    standard_prompt = f"Question: {problem}\nAnswer:"
    print("\n[Standard Prompt - Direct Answer]")
    standard_response = model.invoke(standard_prompt)
    print(f"Response: {standard_response.content}")

    # Chain-of-Thought prompt: asks the model to think step-by-step
    cot_prompt = f"Question: {problem}\nLet's think step by step:"
    print("\n[Chain-of-Thought Prompt - Shows Reasoning]")
    cot_response = model.invoke(cot_prompt)
    print(f"Response: {cot_response.content}")

# --- Main execution block ---
if __name__ == "__main__":
    openai_api_key = os.getenv("OPENAI_API_KEY")

    # Example 1: Temperature
    tagline_prompt = "Write a short tagline for a new coffee shop."
    explore_temperature(tagline_prompt)

    print("\n" + "="*50 + "\n")

    # Example 2: System Roles
    role_play_prompt = "Should I learn Python or JavaScript in 2025?"
    master_system_roles(role_play_prompt)

    print("\n" + "="*50 + "\n")

    # Example 3: Chain-of-Thought
    reasoning_problem = "A cafeteria has 25 tables. 15 of the tables seat 4 people each. The remaining tables seat 8 people each. What is the total number of people that can be seated in the cafeteria?"
    use_chain_of_thought(reasoning_problem)
