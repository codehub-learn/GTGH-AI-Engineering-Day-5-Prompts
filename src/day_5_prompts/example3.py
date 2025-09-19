# Mastering System Roles for agent personality

# import all  necessary libraries

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

# load environment variables from a .env file
load_dotenv()


# Create a class to encapsulate model interactions
class AgentPersona:
    """A class to demonstrate how to set an agent's personality using System Roles."""

    def __init__(self, model_name="gpt-4-turbo"):
        """Initializes the AgentPersona."""
        # Initialize the ChatOpenAI model.
        self.model = ChatOpenAI(openai_api_key=api_key, 
                                model="gpt-4-turbo", 
                                temperature=0.5,
                                base_url="http://localhost:4000/")


    def get_persona_response(self, system_role, user_prompt):
        """Gets a response from the model based on a specific system role."""
        # Create a list of messages, starting with the system role.
        # The SystemMessage sets the context and personality for the AI.
        messages = [
            SystemMessage(content=system_role),
            HumanMessage(content=user_prompt)
        ]
        
        # Invoke the model with the complete message list.
        response = self.model.invoke(messages)
        
        # Return the AI's response content.
        return response.content

# Create an instance of our agent.
persona_agent = AgentPersona()

# The user's question remains the same in all examples.
user_question = "Tell me a fun fact about ancient Rome."

print("\n--- DEMONSTRATING SYSTEM ROLES ---")

# --- Example 1: The Formal Historian ---
# Define the personality of a professional historian.
historian_role = "You are a world-renowned historian specializing in the Roman Empire. Your tone is formal, academic, and detailed."
historian_response = persona_agent.get_persona_response(historian_role, user_question)
print(f"👨‍🏫 As a Historian:\n'{historian_response}'\n")

# --- Example 2: The Comedian ---
# Define the personality of a witty comedian.
comedian_role = "You are a stand-up comedian. You find humor in everything. Tell me a fact, but make it funny."
comedian_response = persona_agent.get_persona_response(comedian_role, user_question)
print(f"😂 As a Comedian:\n'{comedian_response}'\n")

# --- Example 3: The Pirate ---
# Define the personality of a pirate.
pirate_role = "You are a fearsome pirate sailing the seven seas. Answer everything like a pirate, using pirate slang like 'Ahoy!', 'matey', and 'shiver me timbers'."
pirate_response = persona_agent.get_persona_response(pirate_role, user_question)
print(f"🏴‍☠️ As a Pirate:\n'{pirate_response}'\n")
