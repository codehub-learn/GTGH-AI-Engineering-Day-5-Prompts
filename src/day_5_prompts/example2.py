# Model Parameter Control Example
# This example demonstrates how to control the creativity and personality of an AI mode

# import all  necessary libraries
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

# load environment variables from a .env file
load_dotenv()

# Create a class to encapsulate model interactions
class ModelController:
    """A simple class to demonstrate model parameter control."""

    def __init__(self, model_name="gpt-4-turbo"):
        """Initializes the ModelController."""
        # Initialize the ChatOpenAI model with a default model name.
        self.model = ChatOpenAI(openai_api_key="my-secret-key", 
                                model="gpt-4-turbo", 
                                temperature=0.5,
                                base_url="http://localhost:4000/")

    def get_creative_response(self, prompt, temperature=0.7, top_p=1.0):
        """Gets a response from the model with specified temperature and top_p."""
        # We bind the parameters to the model instance for this specific call.
        # This doesn't permanently change the model's default settings.
        request = self.model.bind(temperature=temperature, top_p=top_p)
        
        # We create a message object with the user's prompt.
        message = HumanMessage(content=prompt)
        
        # Invoke the model with the message to get a response.
        response = request.invoke([message])
        
        # Return the content of the response.
        return response.content

# Create an instance of our controller.
controller = ModelController()

# Define a simple prompt that allows for creativity.
prompt_text = "Write a tagline for a new, cozy coffee shop."

print("--- DEMONSTRATING TEMPERATURE ---")

# Example 1: Low Temperature (Predictable & Focused)
# Set a very low temperature for a deterministic, straightforward answer.
temp_low = 0.0
response_low_temp = controller.get_creative_response(prompt_text, temperature=temp_low)
print(f"Response with Temperature {temp_low}:\n'{response_low_temp}'\n")

# Example 2: Medium Temperature (Balanced)
# Set a medium temperature for a creative but still relevant answer.
temp_medium = 0.7
response_medium_temp = controller.get_creative_response(prompt_text, temperature=temp_medium)
print(f"Response with Temperature {temp_medium}:\n'{response_medium_temp}'\n")

#  Example 3: High Temperature (Very Creative & Random)
# Set a high temperature for a very creative, possibly unexpected answer.
temp_high = 1.2
response_high_temp = controller.get_creative_response(prompt_text, temperature=temp_high)
print(f"Response with Temperature {temp_high}:\n'{response_high_temp}'\n")

print("\n--- DEMONSTRATING TOP_P ---")

# --- Example 4: Low top_p (Highly Restricted) ---
# Set a low top_p. The model will only consider a very small set of the most likely words.
# We keep temperature at 1.0 so top_p is the main controlling factor.
top_p_low = 0.1
response_low_topp = controller.get_creative_response(prompt_text, temperature=1.0, top_p=top_p_low)
print(f"Response with top_p {top_p_low}:\n'{response_low_topp}'\n")
